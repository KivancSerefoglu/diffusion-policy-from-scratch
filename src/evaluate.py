"""Closed-loop evaluation of a trained policy in the gym-pusht simulator.

Receding-horizon control (paper Sec. 3.1), with the timing convention of the
training windows (dataset.py):

    training window, T_o = 2, T_p = 16, T_a = 8, current step t:
        observations   o[t-1], o[t]                 window indices 0, 1
        actions        a[t-1], a[t], ..., a[t+14]   window indices 0 .. 15
    so the action for the current step is at index T_o - 1 = 1, NOT 0.
    Index 0 is the action that was already executed before o[t].

    loop:
        1. take the latest T_o observations (repeat o[0] at the start, the same
           padding the dataset uses for the first window of an episode)
        2. sample T_p normalized actions from the policy
        3. keep indices [T_o - 1, T_o - 1 + T_a)  ->  a[t], ..., a[t+7]
        4. map them from [-1, 1] back to simulator pixels
        5. execute them one by one, recording every new observation
        6. replan from the new latest T_o observations (o[t+7], o[t+8])
    until the env terminates (coverage > 0.95) or 300 steps have passed.

tests/test_evaluate.py replays demonstrations through `rollout` to check
this convention against the dataset.

Metrics per episode: max / mean (over steps) / final coverage, success
(max coverage >= threshold), max env reward clip(coverage / 0.95, 0, 1),
latency of each action-chunk prediction, and the number of network
evaluations (NFE). Results go to <run>/eval/<checkpoint>_<sampler>/.

Run from the repo root:
  python src/evaluate.py outputs/state_unet/checkpoints/latest.pt                 # DDPM-100
  python src/evaluate.py outputs/state_unet/checkpoints/latest.pt --inference_steps 10
"""

import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np
import torch

from dataset import executed_action_slice, load_stats, lowdim_obs_from_state, normalize
from train import load_policy, resolve_device

WORKSPACE = 512.0  # gym-pusht coordinates are pixels of a 512 x 512 workspace


# ---------------------------------------------------------------------------
# environment and observations
# ---------------------------------------------------------------------------

def make_env(render=False, obs_type="state"):
    import gymnasium as gym
    import gym_pusht  # noqa: F401  (registers the env)
    # rgb_array is required for pixel observations; frames are only drawn
    # when env.render() is called (videos) or pixels are observed.
    return gym.make("gym_pusht/PushT-v0", obs_type=obs_type, render_mode="rgb_array")


class LowdimObsBuilder:
    """History of raw env states [T_o, 5] -> policy batch {"obs": [1, T_o, 20]}."""

    obs_type = "state"

    def __init__(self, stats):
        self.stats = stats

    def __call__(self, history, device):
        o = lowdim_obs_from_state(np.stack(history), self.stats).astype(np.float32)
        return {"obs": torch.from_numpy(o)[None].to(device)}


class ImageObsBuilder:
    """History of env obs {"pixels": [96, 96, 3] uint8, "agent_pos": [2]} ->
    {"image": [1, T_o, 3, 96, 96] in [0, 1], "agent_pos": [1, T_o, 2] normalized},
    the same preprocessing as PushTDataset in image mode."""

    obs_type = "pixels_agent_pos"

    def __init__(self, stats):
        self.stats = stats

    def __call__(self, history, device):
        img = np.stack([h["pixels"] for h in history]).astype(np.float32) / 255.0
        pos = normalize(np.stack([h["agent_pos"] for h in history]), self.stats["agent_pos"])
        return {"image": torch.from_numpy(img).permute(0, 3, 1, 2)[None].to(device),
                "agent_pos": torch.from_numpy(pos.astype(np.float32))[None].to(device)}


def obs_builder_for(mode, stats):
    return {"lowdim": LowdimObsBuilder, "image": ImageObsBuilder}[mode](stats)


class NFECounter:
    """Counts forward calls of the noise-prediction network."""

    def __init__(self, policy):
        self.count = 0
        net = getattr(policy, "unet", None) or getattr(policy, "net", None)
        self.handle = net.register_forward_hook(self._hook) if net is not None else None

    def _hook(self, *_):
        self.count += 1

    def close(self):
        if self.handle is not None:
            self.handle.remove()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_to_state(env, state):
    """Reset so that the env's reported state equals `state` [5].

    gym-pusht's reset_to_state sets the block position before its angle, so
    the reported block position ends up offset by an angle-dependent amount.
    Reset once, measure the offset, and reset again with it subtracted.
    """
    state = np.asarray(state, dtype=np.float64)
    env.reset(options={"reset_to_state": state})
    fixed = state.copy()
    fixed[2:4] -= sim_state(env)[2:4] - state[2:4]
    return env.reset(options={"reset_to_state": fixed})


def sim_state(env):
    """[agent_x, agent_y, block_x, block_y, block_angle], for any obs_type."""
    u = env.unwrapped
    return np.array([*u.agent.position, *u.block.position, u.block.angle % (2 * np.pi)])


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------

@torch.no_grad()
def rollout(policy, env, obs_builder, seed, sampler=None, max_steps=300,
            device=torch.device("cpu"), reset_state=None, record=False):
    """Run one episode. Returns a dict of metrics (and frames if record).

    reset_state: optional raw env state [5] to start from (used by the tests
    to replay demonstrations); otherwise the env is reset with `seed`.
    """
    if reset_state is not None:
        obs, info = reset_to_state(env, reset_state)
    else:
        obs, info = env.reset(seed=seed)
    history = deque([obs] * policy.n_obs_steps, maxlen=policy.n_obs_steps)
    exec_slice = executed_action_slice(policy.n_obs_steps, policy.n_action_steps)
    g = torch.Generator(device=device).manual_seed(seed)
    nfe = NFECounter(policy)

    states, coverage, rewards, latencies, nfes, frames = [sim_state(env)], [], [], [], [], []
    executed = []  # every action sent to the env, in pixels
    plan = None
    if record:
        frames.append(draw_frame(env.render(), plan, None, exec_slice, 0.0, 0))
    steps, done = 0, False
    while steps < max_steps and not done:
        batch = obs_builder(history, device)
        n0 = nfe.count
        sync(device)
        t0 = time.perf_counter()
        pred = policy.predict_action(batch, sampler, generator=g)
        plan_norm = pred["action_pred_norm"][0]                   # [T_p, A] in [-1, 1]
        chunk_norm = plan_norm[exec_slice]                        # [T_a, A], starts at step t
        chunk = policy.unnormalize_action(chunk_norm).cpu().numpy()  # simulator pixels
        sync(device)
        latencies.append(time.perf_counter() - t0)
        nfes.append(nfe.count - n0)
        plan = policy.unnormalize_action(plan_norm).cpu().numpy()

        for i, a in enumerate(chunk):
            obs, reward, terminated, truncated, info = env.step(a)
            executed.append(a)
            history.append(obs)
            states.append(sim_state(env))
            coverage.append(float(info["coverage"]))
            rewards.append(float(reward))
            steps += 1
            done = terminated or truncated
            if record:
                frames.append(draw_frame(env.render(), plan, exec_slice.start + i, exec_slice,
                                         coverage[-1], steps))
            if done or steps >= max_steps:
                break
    nfe.close()

    out = {"seed": seed, "steps": steps, "max_coverage": max(coverage),
           "mean_coverage": float(np.mean(coverage)), "final_coverage": coverage[-1],
           "max_reward": max(rewards), "chunks": len(latencies),
           "latency_ms_mean": 1e3 * float(np.mean(latencies)),
           "latency_ms_median": 1e3 * float(np.median(latencies)),
           "nfe_per_chunk": float(np.mean(nfes)), "nfe_total": int(np.sum(nfes)),
           "latencies_ms": [1e3 * t for t in latencies], "states": np.stack(states),
           "actions": np.stack(executed)}
    if record:
        out["frames"] = frames
    return out


# ---------------------------------------------------------------------------
# video
# ---------------------------------------------------------------------------

def draw_frame(frame, plan, current_index, exec_slice, coverage, step):
    """Overlay the 16-step plan (blue), the executed chunk (orange) and the
    action being executed now (red) on a rendered frame."""
    import cv2
    img = np.ascontiguousarray(frame[..., ::-1])  # RGB -> BGR for cv2
    scale = img.shape[1] / WORKSPACE
    if plan is not None:
        pts = [(int(x * scale), int(y * scale)) for x, y in plan]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(img, p, q, (200, 120, 40), 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            in_chunk = exec_slice.start <= i < exec_slice.stop
            color = (0, 140, 255) if in_chunk else (200, 120, 40)
            cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
        if current_index is not None:
            cv2.circle(img, pts[current_index], 8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"step {step:3d}  coverage {coverage:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def save_video(frames, path, fps=10):
    import cv2
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


# ---------------------------------------------------------------------------
# evaluation over many seeds
# ---------------------------------------------------------------------------

def summarize(results, success_threshold=0.95):
    def mean(k):
        return float(np.mean([r[k] for r in results]))
    max_cov = np.array([r["max_coverage"] for r in results])
    all_lat = np.concatenate([r["latencies_ms"] for r in results])
    return {
        "episodes": len(results),
        "mean_max_coverage": float(max_cov.mean()),
        "mean_mean_coverage": mean("mean_coverage"),
        "mean_final_coverage": mean("final_coverage"),
        "success_threshold": success_threshold,
        "success_rate": float((max_cov >= success_threshold).mean()),
        "mean_max_reward": mean("max_reward"),
        "latency_ms_per_chunk_mean": float(np.mean(all_lat)),
        "latency_ms_per_chunk_median": float(np.median(all_lat)),
        "latency_ms_per_chunk_p95": float(np.percentile(all_lat, 95)),
        "nfe_per_chunk": mean("nfe_per_chunk"),
        "nfe_per_episode": mean("nfe_total"),
        "steps_per_episode": mean("steps"),
    }


CSV_FIELDS = ["seed", "steps", "max_coverage", "mean_coverage", "final_coverage", "max_reward",
              "chunks", "latency_ms_mean", "latency_ms_median", "nfe_per_chunk", "nfe_total"]


def evaluate(ckpt_path, episodes=50, first_seed=100000, inference_steps=None, use_ema=True,
             device="cuda", max_steps=300, videos=5, success_threshold=0.95, out_dir=None,
             n_action_steps=None):
    device = resolve_device(device)
    policy, cfg = load_policy(ckpt_path, device, use_ema=use_ema)
    max_ta = policy.horizon - policy.n_obs_steps + 1
    if n_action_steps and not 1 <= n_action_steps <= max_ta:
        raise ValueError(f"n_action_steps must be in [1, {max_ta}] for T_p={policy.horizon}")
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path)))
    stats = load_stats(os.path.join(run_dir, "norm_stats.npz"))
    sampler = policy.make_sampler(inference_steps)
    if sampler is None:
        sampler_name = "direct"                       # MLP baseline: one forward pass
    elif sampler is policy.noise_scheduler:
        sampler_name = f"ddpm{sampler.num_train_timesteps}"
    else:
        sampler_name = f"ddim{inference_steps}"
    if n_action_steps:                                # T_a ablation at evaluation time
        policy.n_action_steps = n_action_steps
        sampler_name += f"_ta{n_action_steps}"
    tag = f"{os.path.splitext(os.path.basename(ckpt_path))[0]}_{sampler_name}{'' if use_ema else '_noema'}"
    out_dir = out_dir or os.path.join(run_dir, "eval", tag)
    os.makedirs(os.path.join(out_dir, "videos"), exist_ok=True)

    obs_builder = obs_builder_for(cfg.mode, stats)
    env = make_env(render=videos > 0, obs_type=obs_builder.obs_type)
    results = []
    for i in range(episodes):
        seed = first_seed + i
        r = rollout(policy, env, obs_builder, seed, sampler, max_steps, device, record=i < videos)
        if "frames" in r:
            save_video(r.pop("frames"), os.path.join(out_dir, "videos", f"seed{seed}.mp4"))
        r.pop("states")
        r.pop("actions")
        results.append(r)
        print(f"[{i + 1:3d}/{episodes}] seed {seed}  steps {r['steps']:3d}  "
              f"max_cov {r['max_coverage']:.3f}  mean_cov {r['mean_coverage']:.3f}  "
              f"latency {r['latency_ms_mean']:.1f} ms  nfe/chunk {r['nfe_per_chunk']:.0f}", flush=True)
    env.close()

    summary = summarize(results, success_threshold)
    summary.update(checkpoint=os.path.abspath(ckpt_path), sampler=sampler_name, ema=use_ema,
                   first_seed=first_seed, n_action_steps=policy.n_action_steps,
                   policy=cfg.policy, mode=cfg.mode)
    with open(os.path.join(out_dir, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary, results, out_dir


def main():
    p = argparse.ArgumentParser(description="Closed-loop Push-T evaluation")
    p.add_argument("checkpoint")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--first_seed", type=int, default=100000,
                   help="seeds first_seed .. first_seed + episodes - 1")
    p.add_argument("--inference_steps", type=int, default=None, help="DDIM steps; default = DDPM")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--videos", type=int, default=5, help="record the first N episodes")
    p.add_argument("--success_threshold", type=float, default=0.95)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--n_action_steps", type=int, default=None,
                   help="override T_a at evaluation (ablation); must be <= T_p - T_o + 1")
    args = p.parse_args()

    summary, _, out_dir = evaluate(args.checkpoint, args.episodes, args.first_seed,
                                   args.inference_steps, not args.no_ema, args.device,
                                   args.max_steps, args.videos, args.success_threshold, args.out_dir,
                                   args.n_action_steps)
    print(json.dumps(summary, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
