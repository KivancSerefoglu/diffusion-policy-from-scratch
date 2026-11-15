"""Tests for dataset.py that matter for training and closed-loop evaluation.

The full PASS/FAIL report over every window lives in check_dataset.py; these
tests cover shapes, leakage, the lowdim observation rebuilt from env state,
and agreement between the zarr data and the gym-pusht simulator.

Run from the repo root:  pytest src/tests/test_dataset.py -v
Skipped if the dataset is not downloaded.
"""

import os

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dataset import (executed_action_slice, load_pusht_zarr, lowdim_obs_from_state,
                     make_datasets, unnormalize)

ZARR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "pusht", "pusht_cchi_v7_replay.zarr")
pytestmark = pytest.mark.skipif(not os.path.isdir(ZARR), reason="Push-T zarr not downloaded")

TO, TA, TP = 2, 8, 16


@pytest.fixture(scope="module")
def raw():
    return load_pusht_zarr(ZARR)


@pytest.fixture(scope="module")
def lowdim(raw):
    return make_datasets(ZARR, mode="lowdim", horizon=TP, n_obs_steps=TO, n_action_steps=TA)


@pytest.fixture(scope="module")
def image(raw):
    return make_datasets(ZARR, mode="image", horizon=TP, n_obs_steps=TO, n_action_steps=TA)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

def test_lowdim_batch_shapes(lowdim):
    batch = next(iter(DataLoader(lowdim[0], batch_size=4)))
    assert batch["obs"].shape == (4, TO, 20)
    assert batch["action"].shape == (4, TP, 2)
    assert batch["obs"].dtype == batch["action"].dtype == torch.float32


def test_image_batch_shapes(image):
    batch = next(iter(DataLoader(image[0], batch_size=4)))
    assert batch["image"].shape == (4, TO, 3, 96, 96)
    assert batch["agent_pos"].shape == (4, TO, 2)
    assert batch["action"].shape == (4, TP, 2)
    assert 0.0 <= batch["image"].min() and batch["image"].max() <= 1.0


# ---------------------------------------------------------------------------
# Leakage and normalization
# ---------------------------------------------------------------------------

def test_no_episode_leakage(lowdim):
    train, val = lowdim
    assert not set(train.episodes) & set(val.episodes)


def test_val_uses_train_stats(lowdim):
    train, val = lowdim
    assert val.stats is train.stats


def test_train_actions_span_minus_one_to_one(lowdim):
    a = lowdim[0].action_n
    assert np.allclose(a.min(0), -1, atol=1e-5) and np.allclose(a.max(0), 1, atol=1e-5)


def test_action_roundtrip(lowdim):
    train = lowdim[0]
    back = unnormalize(torch.from_numpy(train.action_n), train.stats["action"])
    assert np.abs(back.numpy() - train.action).max() < 1e-3


# ---------------------------------------------------------------------------
# Temporal alignment
# ---------------------------------------------------------------------------

def test_executed_slice():
    assert executed_action_slice(2, 8) == slice(1, 9)
    assert executed_action_slice(1, 8) == slice(0, 8)


def test_current_obs_pairs_with_current_action(lowdim):
    """In a mid-episode window, window index T_o-1 is the current step t:
    the obs there is frame t and the first executed action is action[t]."""
    train = lowdim[0]
    i = 100  # well inside the first training episode
    ids = train._frame_ids(i)
    assert np.all(np.diff(ids) == 1), "pick a window without padding"
    sample = train[i]
    t = ids[TO - 1]
    np.testing.assert_allclose(sample["obs"][TO - 1, 18:].numpy(), train.agent_pos_n[t])
    np.testing.assert_allclose(sample["action"][executed_action_slice(TO, TA)][0].numpy(), train.action_n[t])


def test_lowdim_obs_from_state_matches_dataset(lowdim):
    """Evaluation builds the observation from env state; it must equal the
    dataset's observation (keypoints are rebuilt from the block pose)."""
    train = lowdim[0]
    rebuilt = lowdim_obs_from_state(train.state, train.stats)
    stored = np.concatenate([train.keypoint_n, train.agent_pos_n], axis=-1)
    assert rebuilt.shape == stored.shape == (len(train.state), 20)
    err = np.abs(rebuilt - stored)
    # 99.9% of values agree to < 0.2 px; a handful of recorded frames are off
    # by up to ~2 px (0.009 normalized), negligible against the 512 px workspace.
    assert np.quantile(err, 0.999) < 1e-3
    assert err.max() < 0.02


# ---------------------------------------------------------------------------
# Agreement with the gym-pusht simulator
# ---------------------------------------------------------------------------

def reset_to_dataset_state(env, state):
    """Reset gym-pusht so that its reported state equals `state`.

    gym-pusht's reset_to_state sets the block position before its angle
    (kept for legacy data), so the reported block position ends up offset. The
    offset depends only on the angle, so reset once, measure it, and reset
    again with the position shifted back.
    """
    obs, _ = env.reset(seed=0, options={"reset_to_state": state})
    fixed = np.array(state, dtype=np.float64)
    fixed[2:4] -= obs[2:4] - state[2:4]
    obs, info = env.reset(seed=0, options={"reset_to_state": fixed})
    return obs, info


@pytest.fixture(scope="module")
def env():
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("gym_pusht")
    e = gym.make("gym_pusht/PushT-v0", obs_type="state")
    yield e
    e.close()


@pytest.mark.parametrize("episode", [0, 57, 150])
def test_replay_demo_reproduces_dataset(env, raw, episode):
    """Stepping a demo's actions in the simulator must reproduce the recorded
    states. This confirms action units (raw pixels), control rate, and that
    action[t] is applied after observing state[t]."""
    ends = raw["episode_ends"]
    s0 = 0 if episode == 0 else int(ends[episode - 1])
    s1 = int(ends[episode])
    states, actions = raw["state"], raw["action"]

    obs, _ = reset_to_dataset_state(env, states[s0])
    assert np.abs(obs - states[s0]).max() < 1e-2
    coverage = []
    for t in range(s0, s1):
        obs, _, _, _, info = env.step(actions[t])
        coverage.append(info["coverage"])
        if t + 1 < s1:
            assert np.abs(obs[:4] - states[t + 1][:4]).max() < 0.5, f"diverged at step {t - s0}"
    # Every human demo ends with the T mostly on target. Measured over all 206
    # demos: max coverage 0.86-0.97 (mean 0.90); only ~3% exceed the env's 0.95
    # success threshold, so raw "coverage >= 0.95" is not a usable success rate.
    assert max(coverage) > 0.85
