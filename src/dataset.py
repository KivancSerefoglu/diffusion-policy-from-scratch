"""Push-T dataset loader for Diffusion Policy.

Reads the official Push-T zarr release (pusht_cchi_v7_replay.zarr) and turns
each demonstration into fixed-length training windows:

    window of T_p consecutive steps starting at index s
    observations: first T_o steps of the window
    actions:      all T_p steps of the window

Two observation modes:
    "lowdim": 9 T-block keypoints (18) + agent position (2) = 20 dims per step
    "image":  96x96 RGB image + agent position (2) per step

All low-dimensional values are min-max normalized to [-1, 1]; images are
scaled to [0, 1]. Normalization stats are kept so actions predicted by the
policy can be mapped back to environment coordinates.
"""

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def compute_stats(x):
    """Per-dimension min and max over all frames. x: (N, D)."""
    return {"min": x.min(axis=0), "max": x.max(axis=0)}


def normalize(x, stats):
    """Map x from [min, max] to [-1, 1] per dimension."""
    span = stats["max"] - stats["min"]
    span = np.where(span < 1e-8, 1.0, span)  # avoid divide-by-zero on constant dims
    return 2.0 * (x - stats["min"]) / span - 1.0


def unnormalize(x, stats):
    """Inverse of normalize. Works on numpy arrays or torch tensors."""
    span = stats["max"] - stats["min"]
    span = np.where(span < 1e-8, 1.0, span)
    if isinstance(x, torch.Tensor):
        span = torch.as_tensor(span, dtype=x.dtype, device=x.device)
        lo = torch.as_tensor(stats["min"], dtype=x.dtype, device=x.device)
        return (x + 1.0) / 2.0 * span + lo
    return (x + 1.0) / 2.0 * span + stats["min"]


def save_stats(stats, path):
    """Save normalization stats to .npz so rollout can unnormalize actions.

    stats is a two-level dict {key: {name: array}}; besides min/max it also
    holds the block keypoint frame used to rebuild lowdim observations.
    """
    flat = {f"{key}__{name}": arr for key, value in stats.items() for name, arr in value.items()}
    np.savez(path, **flat)


def load_stats(path):
    """Inverse of save_stats."""
    flat = np.load(path)
    stats = {}
    for name in flat.files:
        key, bound = name.split("__")
        stats.setdefault(key, {})[bound] = flat[name]
    return stats


# ---------------------------------------------------------------------------
# Block keypoints <-> block pose
# ---------------------------------------------------------------------------
# The zarr release stores 9 keypoints on the T block, but gym-pusht does not
# expose them (its "environment_state" is the 8 polygon corners instead). The
# 9 keypoints are rigidly attached to the block, so they can be rebuilt from
# the block pose (x, y, angle) that both the zarr ("data/state") and the env
# (obs_type="state") provide:
#
#     keypoint_world = block_xy + R(angle) @ keypoint_local
#
# keypoint_local (9, 2) is estimated once from the training frames.

def fit_block_keypoints(keypoint, block_pose):
    """Estimate the 9 keypoints in the block's own frame.

    keypoint:   (N, 18) world keypoints
    block_pose: (N, 3)  block x, y, angle
    Returns (9, 2) local coordinates (mean over frames of R(-angle) (kp - xy)).
    """
    kp = keypoint.reshape(len(keypoint), -1, 2).astype(np.float64)
    d = kp - block_pose[:, None, :2]
    c = np.cos(block_pose[:, 2])[:, None]
    s = np.sin(block_pose[:, 2])[:, None]
    local_x = c * d[..., 0] + s * d[..., 1]
    local_y = -s * d[..., 0] + c * d[..., 1]
    return np.stack([local_x, local_y], axis=-1).mean(axis=0).astype(np.float32)


def block_keypoints_from_pose(block_pose, keypoint_local):
    """World keypoints (..., 18) from block pose (..., 3) and local frame (9, 2)."""
    block_pose = np.asarray(block_pose, dtype=np.float64)
    c = np.cos(block_pose[..., 2])[..., None]
    s = np.sin(block_pose[..., 2])[..., None]
    lx, ly = keypoint_local[:, 0], keypoint_local[:, 1]
    x = block_pose[..., 0:1] + c * lx - s * ly
    y = block_pose[..., 1:2] + s * lx + c * ly
    kp = np.stack([x, y], axis=-1)                       # (..., 9, 2)
    return kp.reshape(*kp.shape[:-2], -1).astype(np.float32)


def lowdim_obs_from_state(state, stats):
    """Normalized lowdim observation (..., 20) from a raw state (..., 5).

    state = [agent_x, agent_y, block_x, block_y, block_angle], as returned by
    gym-pusht with obs_type="state". The layout matches PushTDataset: 18
    keypoint values followed by the 2 agent position values.
    """
    state = np.asarray(state, dtype=np.float32)
    kp = block_keypoints_from_pose(state[..., 2:5], stats["block_keypoints"]["local"])
    return np.concatenate([
        normalize(kp, stats["keypoint"]),
        normalize(state[..., :2], stats["agent_pos"]),
    ], axis=-1).astype(np.float32)


def executed_action_slice(n_obs_steps, n_action_steps):
    """Which entries of a predicted action window are executed in closed loop.

    A window covers time steps t-(T_o-1) ... t-(T_o-1)+T_p-1 where t is the
    current step (the latest observation sits at window index T_o-1). The
    action for the current step is therefore window index T_o-1, and the T_a
    executed actions are [T_o-1, T_o-1+T_a). Executing [0, T_a) instead would
    replay an action that belongs to the previous step.
    """
    start = n_obs_steps - 1
    return slice(start, start + n_action_steps)


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------

def load_pusht_zarr(path):
    """Load the arrays we need from the zarr release into memory.

    Returns a dict with:
        state         (N, 5)  float32, agent x, y, block x, y, block angle
        agent_pos     (N, 2)  float32, pixels in the 512x512 workspace
        keypoint      (N, 18) float32, 9 (x, y) points on the T block
        action        (N, 2)  float32, target agent position
        img           (N, 96, 96, 3) uint8
        episode_ends  (E,)    int64, exclusive end index of each episode
    """
    root = zarr.open(path, mode="r")
    state = root["data/state"][:]          # agent_x, agent_y, block_x, block_y, block_angle
    keypoint = root["data/keypoint"][:]    # (N, 9, 2)
    action = root["data/action"][:]
    episode_ends = root["meta/episode_ends"][:]

    # Images are stored as float32 in [0, 255]; uint8 cuts memory by 4x.
    img = root["data/img"][:]
    assert img.max() > 1.0, "expected image values in [0, 255]"
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)

    return {
        "state": state.astype(np.float32),
        "agent_pos": state[:, :2].astype(np.float32),
        "keypoint": keypoint.reshape(len(keypoint), -1).astype(np.float32),
        "action": action.astype(np.float32),
        "img": img,
        "episode_ends": episode_ends.astype(np.int64),
    }


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------

def make_window_index(episode_ends, horizon, n_obs_steps, n_action_steps):
    """List every valid training window as (episode_start, episode_end, s).

    s is the window start relative to the episode and may run past either
    edge; those positions are filled by repeating the first or last frame.
    Starting at -(n_obs_steps - 1) lets the policy learn the first decision
    of an episode, where fewer than n_obs_steps past frames exist. Ending at
    L - horizon + n_action_steps - 1 places the episode's last real frame at
    window index horizon - n_action_steps; with the default horizons
    (T_o=2, T_a=8, T_p=16) the executed slice [T_o-1, T_o-1+T_a) = [1, 9)
    therefore always lies inside the real episode and only the tail of the
    window, which is never executed, is padded.

    The window set depends on n_action_steps, so for a T_a ablation train
    once with the default and vary T_a only at evaluation time.
    """
    index = []
    start = 0
    for end in episode_ends:
        length = end - start
        s_min = -(n_obs_steps - 1)
        s_max = length - horizon + (n_action_steps - 1)
        s_max = max(s_max, s_min)  # very short episodes still get one window
        for s in range(s_min, s_max + 1):
            index.append((start, end, s))
        start = end
    return np.array(index, dtype=np.int64)


def split_episodes(episode_ends, val_ratio, seed):
    """Split episode ids into train and validation sets (no frame overlap)."""
    n = len(episode_ends)
    rng = np.random.default_rng(seed)
    ids = rng.permutation(n)
    n_val = int(round(n * val_ratio))
    return np.sort(ids[n_val:]), np.sort(ids[:n_val])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PushTDataset(Dataset):
    """Windows of (observation history, future action sequence) from Push-T.

    Args:
        zarr_path:      path to pusht_cchi_v7_replay.zarr
        mode:           "lowdim" or "image"
        horizon:        T_p, length of the predicted action sequence
        n_obs_steps:    T_o, number of past observations the policy sees
        n_action_steps: T_a, actions executed before re-planning
        split:          "train", "val" or "all"
        val_ratio:      fraction of episodes held out for validation
        seed:           seed for the episode split
        stats:          normalization stats to reuse (pass the train set's
                        stats to the val set); computed from this split if None
        raw:            output of load_pusht_zarr, to avoid reloading
    """

    def __init__(self, zarr_path, mode="lowdim", horizon=16, n_obs_steps=2,
                 n_action_steps=8, split="train", val_ratio=0.1, seed=0,
                 stats=None, raw=None):
        assert mode in ("lowdim", "image")
        assert split in ("train", "val", "all")
        self.mode = mode
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps

        raw = raw if raw is not None else load_pusht_zarr(zarr_path)
        ends = raw["episode_ends"]
        starts = np.concatenate([[0], ends[:-1]])

        if split == "all":
            episodes = np.arange(len(ends))
        else:
            train_ids, val_ids = split_episodes(ends, val_ratio, seed)
            episodes = train_ids if split == "train" else val_ids
        self.episodes = episodes

        # Keep only the frames of the chosen episodes, then rebuild episode_ends
        # for that subset so window indices stay contiguous.
        frames = np.concatenate([np.arange(starts[e], ends[e]) for e in episodes])
        sub_ends = np.cumsum([ends[e] - starts[e] for e in episodes])

        self.state = raw["state"][frames]
        self.agent_pos = raw["agent_pos"][frames]
        self.keypoint = raw["keypoint"][frames]
        self.action = raw["action"][frames]
        self.img = raw["img"][frames] if mode == "image" else None

        # Stats come from the training data only, so validation stays unseen.
        if stats is None:
            stats = {
                "agent_pos": compute_stats(self.agent_pos),
                "keypoint": compute_stats(self.keypoint),
                "action": compute_stats(self.action),
                # Geometry, not a normalizer: lets evaluation rebuild the 18
                # keypoint values from the env's block pose.
                "block_keypoints": {"local": fit_block_keypoints(self.keypoint, self.state[:, 2:5])},
            }
        self.stats = stats

        self.agent_pos_n = normalize(self.agent_pos, stats["agent_pos"]).astype(np.float32)
        self.keypoint_n = normalize(self.keypoint, stats["keypoint"]).astype(np.float32)
        self.action_n = normalize(self.action, stats["action"]).astype(np.float32)

        self.index = make_window_index(sub_ends, horizon, n_obs_steps, n_action_steps)

    def __len__(self):
        return len(self.index)

    def _frame_ids(self, i):
        """Absolute frame ids for window i, edge-padded inside its episode."""
        ep_start, ep_end, s = self.index[i]
        rel = np.arange(s, s + self.horizon)
        rel = np.clip(rel, 0, ep_end - ep_start - 1)
        return ep_start + rel

    def __getitem__(self, i):
        ids = self._frame_ids(i)
        obs_ids = ids[: self.n_obs_steps]

        sample = {"action": torch.from_numpy(self.action_n[ids])}  # (T_p, 2)

        if self.mode == "lowdim":
            obs = np.concatenate([self.keypoint_n[obs_ids], self.agent_pos_n[obs_ids]], axis=-1)
            sample["obs"] = torch.from_numpy(obs)  # (T_o, 20)
        else:
            img = self.img[obs_ids].astype(np.float32) / 255.0      # (T_o, 96, 96, 3)
            sample["image"] = torch.from_numpy(img).permute(0, 3, 1, 2)  # (T_o, 3, 96, 96)
            sample["agent_pos"] = torch.from_numpy(self.agent_pos_n[obs_ids])  # (T_o, 2)

        return sample


def make_datasets(zarr_path, mode="lowdim", **kwargs):
    """Build train and val datasets that share one load and the train stats."""
    raw = load_pusht_zarr(zarr_path)
    train = PushTDataset(zarr_path, mode=mode, split="train", raw=raw, **kwargs)
    val = PushTDataset(zarr_path, mode=mode, split="val", raw=raw, stats=train.stats, **kwargs)
    return train, val


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/pusht/pusht_cchi_v7_replay.zarr"
    for mode in ("lowdim", "image"):
        train, val = make_datasets(path, mode=mode)
        print(f"[{mode}] train episodes={len(train.episodes)} windows={len(train)} | "
              f"val episodes={len(val.episodes)} windows={len(val)}")
        sample = train[0]
        for key, value in sample.items():
            print(f"  {key:10s} {tuple(value.shape)} "
                  f"min={value.min().item():.3f} max={value.max().item():.3f}")
