"""Verify dataset.py against the raw Push-T zarr data and save the results.

Every check recomputes the expected value directly from the raw arrays
(without going through PushTDataset) and compares it with what the dataset
returns. Run from the repo root:

    python src/check_dataset.py data/pusht/pusht_cchi_v7_replay.zarr

Writes to outputs/:
    norm_stats.npz      normalization stats of the training split
    dataset_check.txt   PASS/FAIL report for every check
    window_check.png    camera frames with the 16 target actions overlaid
"""

import os
import sys

import numpy as np

from dataset import (PushTDataset, load_pusht_zarr, load_stats, save_stats,
                     split_episodes, unnormalize)

HORIZON, N_OBS, N_ACT = 16, 2, 8
OUT_DIR = "outputs"

results = []


def check(name, ok, detail=""):
    line = f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "")
    results.append((ok, line))
    print(line)


def expected_windows(start, end):
    """Frame ids of every window in one episode, computed from the definition."""
    length = end - start
    windows = []
    for s in range(-(N_OBS - 1), length - HORIZON + N_ACT):  # s_max = L - T_p + T_a - 1
        rel = np.clip(np.arange(s, s + HORIZON), 0, length - 1)
        windows.append(start + rel)
    return windows


def manual_normalize(x, lo, hi):
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def main(zarr_path):
    os.makedirs(OUT_DIR, exist_ok=True)
    raw = load_pusht_zarr(zarr_path)
    ends = raw["episode_ends"]
    starts = np.concatenate([[0], ends[:-1]])

    train = PushTDataset(zarr_path, mode="lowdim", split="train", raw=raw)
    val = PushTDataset(zarr_path, mode="lowdim", split="val", raw=raw, stats=train.stats)
    train_img = PushTDataset(zarr_path, mode="image", split="train", raw=raw)

    # ---- Split ------------------------------------------------------------
    print("\n== Split")
    tr_ids, va_ids = set(train.episodes), set(val.episodes)
    check("train and val share no episodes", not (tr_ids & va_ids))
    check("train + val cover all episodes", len(tr_ids | va_ids) == len(ends),
          f"{len(tr_ids)} + {len(va_ids)} = {len(ends)}")
    re_tr, re_va = split_episodes(ends, 0.1, 0)
    check("split is reproducible with the same seed",
          np.array_equal(re_tr, train.episodes) and np.array_equal(re_va, val.episodes))

    # ---- Normalization ----------------------------------------------------
    print("\n== Normalization")
    train_frames = np.concatenate([np.arange(starts[e], ends[e]) for e in train.episodes])
    for key in ("agent_pos", "keypoint", "action"):
        x = raw[key][train_frames]
        ok = (np.allclose(train.stats[key]["min"], x.min(0))
              and np.allclose(train.stats[key]["max"], x.max(0)))
        check(f"{key}: stats equal raw train min/max", ok,
              f"action min={x.min(0).round(1)}, max={x.max(0).round(1)}" if key == "action" else "")

    for key, arr in (("agent_pos", train.agent_pos_n), ("keypoint", train.keypoint_n),
                     ("action", train.action_n)):
        lo, hi = arr.min(0), arr.max(0)
        check(f"{key}: train values span exactly [-1, 1] per dim",
              np.allclose(lo, -1, atol=1e-5) and np.allclose(hi, 1, atol=1e-5))

    va_lo, va_hi = val.action_n.min(), val.action_n.max()
    check("action: val values stay near [-1, 1] (uses train stats)",
          va_lo > -1.2 and va_hi < 1.2, f"val range [{va_lo:.3f}, {va_hi:.3f}]")

    back = unnormalize(train.action_n, train.stats["action"])
    err = np.abs(back - train.action).max()
    check("action: unnormalize(normalize(x)) == x", err < 1e-3, f"max error {err:.2e} px")

    stats_path = os.path.join(OUT_DIR, "norm_stats.npz")
    save_stats(train.stats, stats_path)
    loaded = load_stats(stats_path)
    ok = all(np.array_equal(loaded[k][b], train.stats[k][b]) for k in train.stats for b in ("min", "max"))
    check("stats survive save_stats / load_stats", ok, stats_path)

    # ---- Windowing ----------------------------------------------------------
    print("\n== Windowing")
    # Expected windows, built from the raw episode boundaries of the train split.
    expected, sub_start = [], 0
    count_ok = True
    for e in train.episodes:
        length = ends[e] - starts[e]
        wins = expected_windows(sub_start, sub_start + length)
        count_ok &= len(wins) == length - HORIZON + N_ACT + N_OBS - 1  # = L - 7
        expected.extend(wins)
        sub_start += length
    check("windows per episode = L - T_p + T_a + T_o - 1 (= L - 7)", count_ok)
    check("total window count matches", len(expected) == len(train), f"{len(train)} windows")

    got = np.stack([train._frame_ids(i) for i in range(len(train))])
    check("frame ids of every window match the definition", np.array_equal(got, np.stack(expected)))

    # Map subset frame ids back to raw ids to compare against raw data.
    sub_to_raw = train_frames
    ep_of_frame = np.concatenate([np.full(ends[e] - starts[e], e) for e in train.episodes])
    same_ep = all(len(set(ep_of_frame[w])) == 1 for w in got)
    check("no window mixes two episodes", same_ep)

    first_of_ep = np.concatenate([[0], np.cumsum([ends[e] - starts[e] for e in train.episodes])[:-1]])
    first_windows = [i for i in range(len(train)) if train.index[i][2] == -(N_OBS - 1)]
    pad_ok = all(got[i][0] == got[i][1] == first_of_ep[k] for k, i in enumerate(first_windows))
    check("first window of each episode repeats frame 0 (start padding)", pad_ok)

    last_ok = True
    for i in range(len(train)):
        ep_start, ep_end, s = train.index[i]
        exec_last = s + N_OBS - 1 + N_ACT - 1  # last executed action, relative
        last_ok &= exec_last <= ep_end - ep_start - 1 or s == -(N_OBS - 1)
    check("executed actions (T_a) never fall in end padding", bool(last_ok))

    # Values: every lowdim sample equals the raw data normalized by hand.
    st = train.stats
    val_ok = True
    for i in range(len(train)):
        raw_ids = sub_to_raw[got[i]]
        sample = train[i]
        exp_action = manual_normalize(raw["action"][raw_ids], st["action"]["min"], st["action"]["max"])
        obs_ids = raw_ids[:N_OBS]
        exp_obs = np.concatenate([
            manual_normalize(raw["keypoint"][obs_ids], st["keypoint"]["min"], st["keypoint"]["max"]),
            manual_normalize(raw["agent_pos"][obs_ids], st["agent_pos"]["min"], st["agent_pos"]["max"]),
        ], axis=-1)
        val_ok &= np.allclose(sample["action"].numpy(), exp_action, atol=1e-5)
        val_ok &= np.allclose(sample["obs"].numpy(), exp_obs, atol=1e-5)
    check("every lowdim sample (obs, action) equals raw data", bool(val_ok), f"{len(train)} samples")

    rng = np.random.default_rng(0)
    img_ok = True
    for i in rng.choice(len(train_img), 200, replace=False):
        raw_ids = sub_to_raw[train_img._frame_ids(i)][:N_OBS]
        exp_img = raw["img"][raw_ids].astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        img_ok &= np.allclose(train_img[i]["image"].numpy(), exp_img)
    check("image samples equal raw frames / 255", bool(img_ok), "200 random samples")

    # ---- Report and figure ---------------------------------------------------
    n_fail = sum(not ok for ok, _ in results)
    summary = f"\n{len(results) - n_fail}/{len(results)} checks passed"
    print(summary)
    with open(os.path.join(OUT_DIR, "dataset_check.txt"), "w") as f:
        f.write("\n".join(line for _, line in results) + summary + "\n")

    save_window_figure(train_img, raw, sub_to_raw, first_windows)
    return n_fail


def save_window_figure(ds, raw, sub_to_raw, first_windows):
    """Draw the latest observation frame with the window's actions on top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = [first_windows[0], first_windows[0] + 20, first_windows[1] + 40, len(ds) - 1]
    titles = ["episode start (padded)", "mid episode", "another episode", "last window"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    scale = 96.0 / 512.0  # actions live in the 512x512 workspace, images are 96x96
    for ax, i, title in zip(axes, picks, titles):
        ids = sub_to_raw[ds._frame_ids(i)]
        now = ids[N_OBS - 1]
        ax.imshow(raw["img"][now])
        act = raw["action"][ids] * scale
        ax.plot(act[:, 0], act[:, 1], "-", color="white", lw=1, alpha=0.7)
        ax.scatter(act[:, 0], act[:, 1], s=8, c="tab:blue", label="all 16 actions", zorder=2)
        ax.scatter(act[N_OBS - 1:N_OBS - 1 + N_ACT, 0], act[N_OBS - 1:N_OBS - 1 + N_ACT, 1],
                   s=18, c="tab:orange", label="executed (T_a=8)", zorder=3)
        pos = raw["agent_pos"][now] * scale
        ax.scatter(*pos, s=60, facecolors="none", edgecolors="red", label="agent now", zorder=4)
        ax.set_title(f"{title}\nwindow {i}, frames {ids[0]}..{ids[-1]}", fontsize=9)
        ax.axis("off")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "window_check.png")
    fig.savefig(path, dpi=120)
    print(f"saved {path}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/pusht/pusht_cchi_v7_replay.zarr"
    sys.exit(1 if main(path) else 0)
