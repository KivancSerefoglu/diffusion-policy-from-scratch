"""Inference-time ablations from the project proposal, on one trained checkpoint.

None of these need retraining:
  * sampler / number of denoising steps: DDIM 5, 10, 20, 50 and DDPM 100
  * action execution horizon T_a in {1, 4, 8, 15}  (T_p = 16, T_o = 2, so at
    most T_p - T_o + 1 = 15 predicted actions start at the current step; the
    proposal's T_a = 16 is not possible with T_p = 16)
  * EMA weights vs the raw training weights

Each setting runs evaluate.evaluate on the same 50 fixed seeds; results are
collected in <run>/eval/ablations_<preset>.csv.

Run from the repo root (optionally waiting for a checkpoint to appear):
  python src/experiments/ablations.py outputs/state_unet/checkpoints/ema_epoch3000.pt --wait
  python src/experiments/ablations.py <ckpt> --preset final_ddpm
"""

import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluate import evaluate  # noqa: E402

PRESETS = {
    "full": (
        [dict(inference_steps=s) for s in (5, 10, 20, 50)]
        + [dict(inference_steps=None)]                                   # DDPM-100
        + [dict(inference_steps=10, n_action_steps=ta) for ta in (1, 4, 15)]
        + [dict(inference_steps=10, use_ema=False)]
    ),
    "final_ddpm": [dict(inference_steps=None)],
    "ema": [dict(inference_steps=10), dict(inference_steps=10, use_ema=False)],
    "final_both": [dict(inference_steps=None), dict(inference_steps=10)],
}

FIELDS = ["setting", "sampler", "n_action_steps", "ema", "mean_max_coverage", "mean_mean_coverage",
          "success_rate", "mean_max_reward", "latency_ms_per_chunk_mean", "nfe_per_chunk", "out_dir"]


def describe(kw):
    parts = ["ddpm100" if kw.get("inference_steps") is None else f"ddim{kw['inference_steps']}"]
    if kw.get("n_action_steps"):
        parts.append(f"ta{kw['n_action_steps']}")
    if kw.get("use_ema") is False:
        parts.append("noema")
    return "_".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--preset", default="full", choices=PRESETS)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--videos", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wait", action="store_true", help="wait until the checkpoint exists")
    args = p.parse_args()

    while args.wait and not os.path.exists(args.checkpoint):
        time.sleep(60)
    time.sleep(5)  # let a just-written file settle

    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.checkpoint)))
    out_csv = os.path.join(run_dir, "eval", f"ablations_{args.preset}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows = []
    has_raw = "policy" in torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    for kw in PRESETS[args.preset]:
        if kw.get("use_ema") is False and not has_raw:
            # EMA snapshots (ema_epoch*.pt) hold only the averaged weights; the
            # EMA ablation needs a full checkpoint (latest.pt) with both.
            print(f"skip {describe(kw)}: {args.checkpoint} has no raw (non-EMA) weights", flush=True)
            continue
        s, _, out = evaluate(args.checkpoint, episodes=args.episodes, device=args.device,
                             videos=args.videos, **kw)
        row = {"setting": describe(kw), "ema": s["ema"], "out_dir": out,
               **{k: s[k] for k in FIELDS if k in s}}
        rows.append(row)
        print(f"{row['setting']:<16} max_cov {s['mean_max_coverage']:.3f}  success {s['success_rate']:.2f}"
              f"  reward {s['mean_max_reward']:.3f}  latency {s['latency_ms_per_chunk_mean']:.1f} ms",
              flush=True)
        with open(out_csv, "w", newline="") as f:          # rewrite after every setting
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print(f"saved {out_csv}")


if __name__ == "__main__":
    main()
