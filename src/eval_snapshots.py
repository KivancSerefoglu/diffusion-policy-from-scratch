"""Evaluate every EMA snapshot of one or more runs as it appears.

Polls <run>/checkpoints/ema_epoch*.pt and runs evaluate.evaluate on each
snapshot that has no <run>/eval/<snapshot>_<sampler>/summary.json yet.
The per-snapshot summaries give a success-vs-epoch curve (the paper reports
closed-loop performance over training checkpoints rather than loss).

Run from the repo root:
  python src/eval_snapshots.py outputs/state_unet outputs/image_unet_e1000 \
      --inference_steps 10 --until 2026-11-16T09:00
"""

import argparse
import glob
import os
import time
from datetime import datetime, timezone

from evaluate import evaluate


def pending(run_dirs, tag, raw_weights=False):
    """(checkpoint, use_ema) pairs without a summary yet."""
    todo = []
    for run in run_dirs:
        for ckpt in sorted(glob.glob(os.path.join(run, "checkpoints", "ema_epoch*.pt"))):
            stem = os.path.splitext(os.path.basename(ckpt))[0]
            # Diffusion runs are saved as <stem>_ddim10, the MLP baseline as <stem>_direct.
            done = [os.path.join(run, "eval", f"{stem}_{t}", "summary.json") for t in (tag, "direct")]
            if not any(os.path.exists(d) for d in done):
                todo.append((ckpt, True))
            noema = os.path.join(run, "eval", f"{stem}_{tag}_noema", "summary.json")
            if raw_weights and not os.path.exists(noema) and has_raw_weights(ckpt):
                todo.append((ckpt, False))
    return todo


_raw_cache = {}


def has_raw_weights(ckpt):
    if ckpt not in _raw_cache:
        import torch
        _raw_cache[ckpt] = "policy" in torch.load(ckpt, map_location="cpu", weights_only=False)
    return _raw_cache[ckpt]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--inference_steps", type=int, default=10)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--videos", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--until", default=None, help="UTC time to stop, e.g. 2026-11-16T09:00")
    p.add_argument("--poll", type=int, default=60, help="seconds between checks")
    p.add_argument("--raw_weights", action="store_true",
                   help="also evaluate the raw (non-EMA) weights of snapshots that store them")
    args = p.parse_args()

    tag = f"ddim{args.inference_steps}"
    deadline = (datetime.fromisoformat(args.until).replace(tzinfo=timezone.utc)
                if args.until else None)
    while deadline is None or datetime.now(timezone.utc) < deadline:
        todo = pending(args.runs, tag, args.raw_weights)
        if not todo:
            time.sleep(args.poll)
            continue
        ckpt, use_ema = todo[0]
        s, _, out = evaluate(ckpt, episodes=args.episodes, inference_steps=args.inference_steps,
                             device=args.device, videos=args.videos, use_ema=use_ema)
        print(f"{ckpt} [{'ema' if use_ema else 'raw'}]: max_cov {s['mean_max_coverage']:.3f}  "
              f"success {s['success_rate']:.2f}  reward {s['mean_max_reward']:.3f}  -> {out}", flush=True)


if __name__ == "__main__":
    main()
