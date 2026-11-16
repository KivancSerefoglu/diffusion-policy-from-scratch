"""Diffusion Policy vs the MLP behavior-cloning baseline.

Question: does the diffusion action head handle multiple valid action
trajectories better than direct L2 regression?

1. Closed-loop rollouts on the same fixed seeds: success, coverage, inference
   latency, network evaluations.
2. Multimodality on held-out validation windows. For each observation the
   diffusion policy draws S action sequences from different noise; the MLP
   gives its single deterministic sequence. On the executed T_a steps:
     diversity_px        RMS spread of the S samples around their mean
     best_of_S_rmse_px   distance from the demo to the closest sample
     mean_sample_rmse_px average distance of a sample to the demo
     sample_mean_rmse_px distance of the *average* sample to the demo
                         (what an L2 regressor converges to: mode averaging)
     multimodal_frac     share of observations whose samples split into two
                         clusters (2-means) more clearly than 95% of splits of
                         a single Gaussian with the same mean and covariance
3. Temporal consistency of the executed actions in the rollouts:
     step_px   mean ||a[t+1] - a[t]||       (speed of the commanded target)
     jerk_px   mean ||a[t+1] - 2a[t] + a[t-1]||
     boundary_ratio  step size at chunk boundaries (first action of a new
               chunk vs the last of the previous) / step size within chunks;
               about 1 means re-planning does not cause jumps.
   The human demonstrations of the validation episodes are the reference.
4. Figure: the observations with the most spread, with the S diffusion plans,
   the MLP plan and the demonstrated actions drawn on the rendered scene.

Run from the repo root:
  python src/experiments/compare_policies.py \
      --diffusion outputs/state_unet/checkpoints/ema_epoch0500.pt \
      --mlp outputs/mlp_state/checkpoints/ema_epoch1000.pt --name state_e500
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataset import executed_action_slice, load_stats, make_datasets, unnormalize  # noqa: E402
from evaluate import (WORKSPACE, make_env, obs_builder_for, reset_to_state, rollout,  # noqa: E402
                      summarize)
from train import load_policy, resolve_device, to_device  # noqa: E402


# ---------------------------------------------------------------------------
# multimodality
# ---------------------------------------------------------------------------

def two_means_separation(x, iters=10):
    """x [S, D] -> separation of the best 2-cluster split:
    distance between the two centers / RMS within-cluster spread."""
    d = torch.cdist(x, x)
    i, j = divmod(int(d.argmax()), d.shape[1])            # farthest pair as initial centers
    centers = torch.stack([x[i], x[j]])
    for _ in range(iters):
        assign = torch.cdist(x, centers).argmin(1)
        for c in range(2):
            if (assign == c).any():
                centers[c] = x[assign == c].mean(0)
    within = (x - centers[assign]).pow(2).sum(1).mean().sqrt().clamp_min(1e-6)
    return float((centers[0] - centers[1]).norm() / within)


def gaussian_null_separation(x, draws=50, q=0.95, seed=0):
    """q-quantile of the 2-means separation of samples from a single Gaussian
    with the same mean and covariance as x. A unimodal but elongated cloud
    already has a sizeable separation, so x is called multimodal only when its
    separation exceeds this null."""
    x = x.double()
    mean = x.mean(0)
    cov = torch.cov(x.T) + 1e-6 * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    L = torch.linalg.cholesky(cov)
    g = torch.Generator().manual_seed(seed)
    seps = [two_means_separation((mean + torch.randn(x.shape, generator=g, dtype=x.dtype).to(x.device) @ L.T)
                                 .float())
            for _ in range(draws)]
    return float(np.quantile(seps, q))


@torch.no_grad()
def multimodality(diffusion, mlp, val_ds, n_windows, n_samples, sampler, device, seed=0, chunk=32):
    ids = np.linspace(0, len(val_ds) - 1, min(n_windows, len(val_ds))).astype(int)
    sl = executed_action_slice(diffusion.n_obs_steps, diffusion.n_action_steps)
    g = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for batch in DataLoader(Subset(val_ds, ids), batch_size=chunk):
        batch = to_device(batch, device)
        w = batch["action"].shape[0]
        target = diffusion.unnormalize_action(batch["action"])[:, sl]                # [W, Ta, 2]
        rep = {k: v.repeat_interleave(n_samples, 0) for k, v in batch.items()}
        samples = diffusion.predict_action(rep, sampler, generator=g)["action_pred"]
        samples = samples.view(w, n_samples, -1, 2)                                   # [W, S, Tp, 2]
        mlp_pred = mlp.predict_action(batch)["action_pred"]                           # [W, Tp, 2]
        for k in range(w):
            s = samples[k, :, sl]                                                      # [S, Ta, 2]
            t = target[k]
            rmse = (s - t).pow(2).sum(-1).mean(-1).sqrt()                              # [S]
            mean = s.mean(0)
            rows.append({
                "window": int(ids[len(rows)]),
                "diversity_px": float((s - mean).pow(2).sum(-1).mean().sqrt()),
                "best_of_S_rmse_px": float(rmse.min()),
                "mean_sample_rmse_px": float(rmse.mean()),
                "sample_mean_rmse_px": float((mean - t).pow(2).sum(-1).mean().sqrt()),
                "mlp_rmse_px": float((mlp_pred[k, sl] - t).pow(2).sum(-1).mean().sqrt()),
                "separation": two_means_separation(s.flatten(1)),
                "null_separation_q95": gaussian_null_separation(s.flatten(1)),
                "plans": samples[k].cpu().numpy(), "mlp_plan": mlp_pred[k].cpu().numpy(),
                "demo_plan": diffusion.unnormalize_action(batch["action"][k]).cpu().numpy(),
            })
    keys = ["diversity_px", "best_of_S_rmse_px", "mean_sample_rmse_px", "sample_mean_rmse_px", "mlp_rmse_px"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary["multimodal_frac"] = float(np.mean([r["separation"] > r["null_separation_q95"] for r in rows]))
    summary["mean_separation"] = float(np.mean([r["separation"] for r in rows]))
    summary["mean_null_separation_q95"] = float(np.mean([r["null_separation_q95"] for r in rows]))
    summary.update(windows=len(rows), samples=n_samples)
    return summary, rows


# ---------------------------------------------------------------------------
# temporal consistency
# ---------------------------------------------------------------------------

def smoothness(actions, chunk=None):
    a = np.asarray(actions, dtype=np.float64)
    step = np.linalg.norm(np.diff(a, axis=0), axis=-1)                 # step[i] = |a[i+1] - a[i]|
    jerk = np.linalg.norm(a[2:] - 2 * a[1:-1] + a[:-2], axis=-1)
    out = {"step_px": float(step.mean()), "jerk_px": float(jerk.mean())}
    if chunk:
        boundary = np.zeros(len(step), dtype=bool)
        boundary[chunk - 1::chunk] = True                               # a[k*chunk] vs a[k*chunk - 1]
        if boundary.any() and (~boundary).any():
            out["boundary_step_px"] = float(step[boundary].mean())
            out["within_step_px"] = float(step[~boundary].mean())
            out["boundary_ratio"] = out["boundary_step_px"] / max(out["within_step_px"], 1e-9)
    return out


def mean_dicts(ds):
    keys = set.intersection(*(set(d) for d in ds))
    return {k: float(np.mean([d[k] for d in ds])) for k in sorted(keys)}


def run_rollouts(policy, cfg, stats, sampler, seeds, device):
    builder = obs_builder_for(cfg.mode, stats)
    env = make_env(obs_type=builder.obs_type)
    results, smooth = [], []
    for s in seeds:
        r = rollout(policy, env, builder, s, sampler, 300, device)
        smooth.append(smoothness(r.pop("actions"), policy.n_action_steps))
        r.pop("states")
        results.append(r)
    env.close()
    return summarize(results), mean_dicts(smooth), results


def demonstration_smoothness(val_ds):
    """Same metrics on the human demonstrations of the validation episodes."""
    actions = unnormalize(val_ds.action_n, val_ds.stats["action"])
    episodes = sorted({(int(s), int(e)) for s, e, _ in val_ds.index})
    return mean_dicts([smoothness(actions[s:e]) for s, e in episodes]), len(episodes)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

def draw_examples(rows, val_ds, path, n=4):
    import cv2
    best = sorted(rows, key=lambda r: -r["diversity_px"])[:n]
    env = make_env()
    tiles = []
    for r in best:
        frame_ids = val_ds._frame_ids(r["window"])
        reset_to_state(env, val_ds.state[frame_ids[val_ds.n_obs_steps - 1]])
        img = np.ascontiguousarray(env.render()[..., ::-1])
        scale = img.shape[1] / WORKSPACE

        def poly(canvas, plan, color, width):
            pts = (np.asarray(plan) * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, color, width, cv2.LINE_AA)

        overlay = img.copy()
        for plan in r["plans"]:
            poly(overlay, plan, (220, 120, 30), 2)                       # diffusion samples: blue
        img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
        poly(img, r["demo_plan"], (60, 170, 60), 3)                      # demonstration: green
        poly(img, r["mlp_plan"], (40, 40, 220), 3)                       # MLP: red
        cv2.putText(img, f"window {r['window']}  spread {r['diversity_px']:.0f}px  sep {r['separation']:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        tiles.append(img)
    env.close()
    while len(tiles) % 2:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.putText(grid, "blue: diffusion samples   green: demonstration   red: MLP",
                (10, grid.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(path, grid)


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--diffusion", required=True)
    p.add_argument("--mlp", required=True)
    p.add_argument("--name", required=True, help="output folder under outputs/comparison/")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--first_seed", type=int, default=100000)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--windows", type=int, default=256)
    p.add_argument("--inference_steps", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wait", action="store_true", help="wait for the diffusion checkpoint")
    args = p.parse_args()

    while args.wait and not os.path.exists(args.diffusion):
        time.sleep(60)
    device = resolve_device(args.device)
    out_dir = os.path.join("outputs", "comparison", args.name)
    os.makedirs(out_dir, exist_ok=True)

    diffusion, cfg = load_policy(args.diffusion, device)
    mlp, mlp_cfg = load_policy(args.mlp, device)
    assert cfg.mode == mlp_cfg.mode, "compare policies with the same observation type"
    stats = load_stats(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.diffusion))),
                                    "norm_stats.npz"))
    sampler = diffusion.make_sampler(args.inference_steps)
    _, val_ds = make_datasets(cfg.zarr_path, mode=cfg.mode, horizon=cfg.horizon,
                              n_obs_steps=cfg.n_obs_steps, n_action_steps=cfg.n_action_steps,
                              val_ratio=cfg.val_ratio)

    print("multimodality on validation windows ...", flush=True)
    mm, rows = multimodality(diffusion, mlp, val_ds, args.windows, args.samples, sampler, device)
    draw_examples(rows, val_ds, os.path.join(out_dir, "multimodal_examples.png"))

    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    report = {"diffusion_checkpoint": args.diffusion, "mlp_checkpoint": args.mlp,
              "sampler": f"ddim{args.inference_steps}", "multimodality": mm}
    for name, policy, smp in (("diffusion", diffusion, sampler), ("mlp", mlp, None)):
        print(f"rollouts: {name} ...", flush=True)
        summ, smooth, _ = run_rollouts(policy, cfg, stats, smp, seeds, device)
        report[name] = {"rollouts": summ, "temporal": smooth}
    demo, n_eps = demonstration_smoothness(val_ds)
    report["demonstrations"] = {"temporal": demo, "episodes": n_eps}

    with open(os.path.join(out_dir, "comparison.json"), "w") as f:
        json.dump(report, f, indent=2)

    d, m = report["diffusion"], report["mlp"]
    print(f"\n{'':28}{'diffusion':>12}{'MLP':>12}{'demos':>10}")
    for label, key in (("mean max coverage", "mean_max_coverage"), ("success rate", "success_rate"),
                       ("mean max reward", "mean_max_reward"),
                       ("latency ms / chunk", "latency_ms_per_chunk_mean"), ("NFE / chunk", "nfe_per_chunk")):
        print(f"{label:28}{d['rollouts'][key]:>12.3f}{m['rollouts'][key]:>12.3f}")
    for label, key in (("step px", "step_px"), ("jerk px", "jerk_px"), ("chunk boundary ratio", "boundary_ratio")):
        demo_v = demo.get(key, float("nan"))
        print(f"{label:28}{d['temporal'][key]:>12.2f}{m['temporal'][key]:>12.2f}{demo_v:>10.2f}")
    print(f"\nmultimodality on {mm['windows']} validation windows, {mm['samples']} samples each:")
    for k in ("diversity_px", "best_of_S_rmse_px", "mean_sample_rmse_px", "sample_mean_rmse_px", "mlp_rmse_px",
              "mean_separation", "mean_null_separation_q95", "multimodal_frac"):
        print(f"  {k:24}{mm[k]:.3f}")
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
