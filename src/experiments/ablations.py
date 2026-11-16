"""Ablation studies from the project proposal.

All three ablations are evaluated on a trained checkpoint, with the same 50
fixed environment seeds for every setting:

  A. Denoising steps     DDPM 100 steps, DDIM 20 steps, DDIM 10 steps
  B. Action horizon T_a  1, 4, 8, 15  (DDIM 10)
       With T_p = 16 and T_o = 2 the predicted window holds 1 past action and
       15 actions that start at the current step, so T_a = 15 is the largest
       valid value. "T_a = 16" would execute an action from before the current
       observation (an off-by-one that tests/test_evaluate.py shows diverges).
  C. EMA                 EMA weights vs the raw training weights (DDIM 10)
       The EMA is a running average maintained next to training and never
       feeds back into the gradients, so "training with EMA" and "training
       without EMA" are the same run evaluated with either weight set.
       Requires a checkpoint holding both (snapshots written by train.py
       store both since the 3-seed runs; latest.pt always does).

Several training seeds: run the preset on each seed's checkpoint, then
aggregate the per-seed CSVs into mean +- std:

  python src/experiments/ablations.py outputs/state_seed0/checkpoints/ema_epoch4500.pt --preset proposal
  python src/experiments/ablations.py --aggregate outputs/state_seed*/eval/ablations_proposal.csv \
      --out outputs/ablations_3seeds

Other presets: "full" (also DDIM 5 / 50), "final_ddpm", "final_both", "ema".
"""

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluate import evaluate  # noqa: E402

# (ablation group, evaluate() keyword arguments)
PROPOSAL = [
    ("A_denoising_steps", dict(inference_steps=None)),                    # DDPM-100
    ("A_denoising_steps", dict(inference_steps=20)),
    ("A_denoising_steps", dict(inference_steps=10)),
    ("B_action_horizon", dict(inference_steps=10, n_action_steps=1)),
    ("B_action_horizon", dict(inference_steps=10, n_action_steps=4)),
    ("B_action_horizon", dict(inference_steps=10, n_action_steps=8)),
    ("B_action_horizon", dict(inference_steps=10, n_action_steps=15)),    # max for T_p = 16
    ("C_ema", dict(inference_steps=10, use_ema=True)),
    ("C_ema", dict(inference_steps=10, use_ema=False)),
]

PRESETS = {
    "proposal": PROPOSAL,
    "full": (
        [("A_denoising_steps", dict(inference_steps=s)) for s in (5, 10, 20, 50)]
        + [("A_denoising_steps", dict(inference_steps=None))]
        + [("B_action_horizon", dict(inference_steps=10, n_action_steps=ta)) for ta in (1, 4, 15)]
        + [("C_ema", dict(inference_steps=10, use_ema=False))]
    ),
    "final_ddpm": [("final", dict(inference_steps=None))],
    "final_both": [("final", dict(inference_steps=None)), ("final", dict(inference_steps=10))],
    "ema": [("C_ema", dict(inference_steps=10)), ("C_ema", dict(inference_steps=10, use_ema=False))],
}

FIELDS = ["ablation", "setting", "sampler", "n_action_steps", "ema", "mean_max_coverage",
          "mean_mean_coverage", "success_rate", "mean_max_reward", "latency_ms_per_chunk_mean",
          "latency_ms_per_chunk_p95", "nfe_per_chunk", "out_dir"]
METRICS = ["success_rate", "mean_max_coverage", "mean_max_reward", "latency_ms_per_chunk_mean",
           "nfe_per_chunk"]


def describe(kw):
    parts = ["ddpm100" if kw.get("inference_steps") is None else f"ddim{kw['inference_steps']}"]
    if kw.get("n_action_steps"):
        parts.append(f"ta{kw['n_action_steps']}")
    if kw.get("use_ema") is False:
        parts.append("noema")
    elif kw.get("use_ema") is True:
        parts.append("ema")
    return "_".join(parts)


def run(args):
    while args.wait and not os.path.exists(args.checkpoint):
        time.sleep(60)
    time.sleep(5)  # let a just-written file settle

    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.checkpoint)))
    out_csv = os.path.join(run_dir, "eval", f"ablations_{args.preset}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    has_raw = "policy" in torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    rows, cache = [], {}
    for group, kw in PRESETS[args.preset]:
        if kw.get("use_ema") is False and not has_raw:
            print(f"skip {describe(kw)}: {args.checkpoint} has no raw (non-EMA) weights", flush=True)
            continue
        # Evaluation is deterministic per seed, so settings that coincide (DDIM-10,
        # T_a = 8, EMA appear in all three ablations) are evaluated once.
        key = (kw.get("inference_steps"), kw.get("n_action_steps") or 8, kw.get("use_ema", True))
        if key not in cache:
            cache[key] = evaluate(args.checkpoint, episodes=args.episodes, device=args.device,
                                  videos=args.videos, **kw)
        s, _, out = cache[key]
        row = {"ablation": group, "setting": describe(kw), "ema": s["ema"], "out_dir": out,
               **{k: s[k] for k in FIELDS if k in s}}
        rows.append(row)
        print(f"{group:<18} {row['setting']:<16} success {s['success_rate']:.2f}  "
              f"max_cov {s['mean_max_coverage']:.3f}  reward {s['mean_max_reward']:.3f}  "
              f"latency {s['latency_ms_per_chunk_mean']:.1f} ms", flush=True)
        with open(out_csv, "w", newline="") as f:          # rewrite after every setting
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print(f"saved {out_csv}")


def aggregate(paths, out_prefix):
    """Mean +- std over seeds (one CSV per seed) for every (ablation, setting)."""
    per_setting = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                per_setting.setdefault((r["ablation"], r["setting"]), []).append(r)
    rows = []
    for (group, setting), rs in per_setting.items():
        row = {"ablation": group, "setting": setting, "n_seeds": len(rs)}
        for m in METRICS:
            v = np.array([float(r[m]) for r in rs])
            row[f"{m}_mean"] = float(v.mean())
            row[f"{m}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    with open(out_prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [f"Mean ± std over {max(r['n_seeds'] for r in rows)} training seeds, "
             f"50 evaluation episodes each.\n",
             "| Ablation | Setting | Success | Max coverage | Reward | Latency / chunk (ms) | NFE |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        def ms(m, scale=1.0, fmt="{:.3f}"):
            return f"{fmt.format(r[m + '_mean'] * scale)} ± {fmt.format(r[m + '_std'] * scale)}"
        lines.append(f"| {r['ablation']} | {r['setting']} | {ms('success_rate', 100, '{:.0f}')}% | "
                     f"{ms('mean_max_coverage')} | {ms('mean_max_reward')} | "
                     f"{ms('latency_ms_per_chunk_mean', 1, '{:.1f}')} | {r['nfe_per_chunk_mean']:.0f} |")
    with open(out_prefix + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved {out_prefix}.csv and {out_prefix}.md")


def main():
    p = argparse.ArgumentParser(description="Ablation studies (proposal: denoising steps, T_a, EMA)")
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--preset", default="proposal", choices=PRESETS)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--videos", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wait", action="store_true", help="wait until the checkpoint exists")
    p.add_argument("--aggregate", nargs="+", metavar="CSV",
                   help="per-seed ablation CSVs (globs allowed) to combine into mean +- std")
    p.add_argument("--out", default="outputs/ablations_seeds", help="output prefix for --aggregate")
    args = p.parse_args()

    if args.aggregate:
        paths = sorted({f for pattern in args.aggregate for f in glob.glob(pattern)})
        if not paths:
            p.error("no CSV matched --aggregate")
        aggregate(paths, args.out)
    elif args.checkpoint:
        run(args)
    else:
        p.error("give a checkpoint or --aggregate")


if __name__ == "__main__":
    main()
