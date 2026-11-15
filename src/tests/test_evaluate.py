"""Tests for the closed-loop rollout in evaluate.py.

The key test replays human demonstrations through `rollout`: a stand-in
policy returns the demo's own 16-step action window for the current step,
and the rollout must
  * hand the policy exactly the dataset's observations o[t-1], o[t], and
  * execute the right chunk so the simulator reproduces the demo.
A copy of the policy that is shifted by one step must make the replay
diverge (negative control), which shows the test can detect an off-by-one.

Run from the repo root:  pytest src/tests/test_evaluate.py -v
"""

import os

import numpy as np
import pytest
import torch

from dataset import load_pusht_zarr, make_datasets, normalize, unnormalize
from evaluate import LowdimObsBuilder, make_env, rollout, save_video, summarize
from models.diffusion_policy import build_lowdim_policy

ZARR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "pusht", "pusht_cchi_v7_replay.zarr")
pytestmark = pytest.mark.skipif(not os.path.isdir(ZARR), reason="Push-T zarr not downloaded")
pytest.importorskip("gym_pusht")

TO, TA, TP = 2, 8, 16


@pytest.fixture(scope="module")
def raw():
    return load_pusht_zarr(ZARR)


@pytest.fixture(scope="module")
def stats():
    return make_datasets(ZARR, mode="lowdim", horizon=TP, n_obs_steps=TO, n_action_steps=TA)[0].stats


@pytest.fixture(scope="module")
def env():
    e = make_env(render=True)
    yield e
    e.close()


def episode(raw, stats, e):
    ends = raw["episode_ends"]
    s0, s1 = (0 if e == 0 else int(ends[e - 1])), int(ends[e])
    obs = np.concatenate([normalize(raw["keypoint"][s0:s1].reshape(s1 - s0, -1), stats["keypoint"]),
                          normalize(raw["agent_pos"][s0:s1], stats["agent_pos"])], axis=-1)
    return {"state": raw["state"][s0:s1], "action": raw["action"][s0:s1],
            "action_n": normalize(raw["action"][s0:s1], stats["action"]).astype(np.float32),
            "obs_n": obs.astype(np.float32)}


class ReplayPolicy:
    """Returns the demo's action window for the current step, like a perfect
    policy trained on these exact windows. offset shifts it by whole steps."""

    def __init__(self, demo, stats, offset=0):
        self.demo, self.stats, self.offset = demo, stats, offset
        self.n_obs_steps, self.n_action_steps, self.horizon = TO, TA, TP
        self.calls, self.obs_errors = 0, []

    def unnormalize_action(self, a):
        return unnormalize(a, self.stats["action"])

    def predict_action(self, batch, sampler=None, generator=None):
        L = len(self.demo["action"])
        t = self.calls * TA                                  # env step of this query
        expected = self.demo["obs_n"][np.clip([t - 1, t], 0, L - 1)]
        self.obs_errors.append(np.abs(batch["obs"][0].numpy() - expected).max())
        start = t - (TO - 1) + self.offset                   # window index 0 = step t-1
        ids = np.clip(np.arange(start, start + TP), 0, L - 1)
        self.calls += 1
        return {"action_pred_norm": torch.from_numpy(self.demo["action_n"][ids])[None]}


@pytest.mark.parametrize("ep", [0, 57, 150])
def test_replay_through_rollout_reproduces_demo(raw, stats, env, ep):
    demo = episode(raw, stats, ep)
    policy = ReplayPolicy(demo, stats)
    r = rollout(policy, env, LowdimObsBuilder(stats), seed=0, max_steps=len(demo["action"]),
                reset_state=demo["state"][0])
    n = min(len(r["states"]), len(demo["state"]))  # states[i] = after i actions
    err = np.abs(r["states"][:n, :4] - demo["state"][:n, :4]).max()
    assert err < 0.5, f"replay diverged by {err:.2f} px"
    # Observation timing: at every query the policy saw o[t-1], o[t] of the demo
    # (0.02 normalized ~ 2 px is the keypoint-rebuild tolerance from test_dataset).
    assert max(policy.obs_errors) < 0.02
    assert r["max_coverage"] > 0.85


def test_off_by_one_chunk_is_detected(raw, stats, env):
    """Executing the chunk one step too late must break the replay."""
    demo = episode(raw, stats, 57)
    policy = ReplayPolicy(demo, stats, offset=1)
    r = rollout(policy, env, LowdimObsBuilder(stats), seed=0, max_steps=len(demo["action"]),
                reset_state=demo["state"][0])
    n = min(len(r["states"]), len(demo["state"]))  # states[i] = after i actions
    assert np.abs(r["states"][:n, :2] - demo["state"][:n, :2]).max() > 2.0


def test_rollout_metrics_nfe_and_video(stats, env, tmp_path):
    torch.manual_seed(0)
    policy = build_lowdim_policy(horizon=TP, n_obs_steps=TO, n_action_steps=TA,
                                 step_embed_dim=32, down_dims=(32, 64, 128)).eval()
    policy.set_action_stats(stats["action"])
    r = rollout(policy, env, LowdimObsBuilder(stats), seed=3, sampler=policy.make_sampler(5),
                max_steps=20, record=True)
    assert r["steps"] == 20 and r["chunks"] == 3          # 8 + 8 + 4 steps
    assert r["nfe_per_chunk"] == 5 and r["nfe_total"] == 15
    assert len(r["frames"]) == 21                          # reset frame + one per step
    assert 0 <= r["max_coverage"] <= 1 and r["max_coverage"] >= r["mean_coverage"] - 1e-9
    path = os.path.join(tmp_path, "ep.mp4")
    save_video(r["frames"], path)
    assert os.path.getsize(path) > 1000

    s = summarize([r, {**r, "max_coverage": 0.97}], success_threshold=0.95)
    assert s["success_rate"] == 0.5 and s["episodes"] == 2


def test_rollout_is_reproducible_per_seed(stats, env):
    torch.manual_seed(0)
    policy = build_lowdim_policy(horizon=TP, n_obs_steps=TO, n_action_steps=TA,
                                 step_embed_dim=32, down_dims=(32, 64, 128)).eval()
    policy.set_action_stats(stats["action"])
    run = lambda: rollout(policy, env, LowdimObsBuilder(stats), seed=11, max_steps=16,
                          sampler=policy.make_sampler(4))["states"]
    assert np.array_equal(run(), run())
