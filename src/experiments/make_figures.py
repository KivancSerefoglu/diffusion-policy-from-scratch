"""Report figures from the evaluation results in outputs/.

Writes PNGs to docs/figures/:
  learning_curves.png     reward vs epoch: state (3 seeds), image, MLP baseline
  ema_vs_raw.png          reward and success vs epoch for EMA and raw weights (3 seeds)
  ablation_steps.png      denoising steps: success and latency (3 seeds)
  ablation_horizon.png    action horizon T_a: success and reward (3 seeds)
  diffusion_vs_mlp.png    success, reward and action jerk: diffusion vs MLP
  multimodal_examples.png copied from outputs/comparison/state_e500_vs_mlp_e1000
  rollout_strip.png       frames of one state-policy rollout

Run from the repo root:  python src/experiments/make_figures.py
"""

import csv
import glob
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "outputs"
FIG = os.path.join("docs", "figures")

# Validated categorical palette (fixed order) and chart ink.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "axes.axisbelow": True,
})


def summary(path):
    with open(path) as f:
        return json.load(f)


def curve(run, tag, metric="mean_max_reward"):
    """{epoch: value} from <run>/eval/ema_epochNNNN_<tag>/summary.json."""
    out = {}
    for p in glob.glob(os.path.join(OUT, run, "eval", f"ema_epoch*_{tag}", "summary.json")):
        epoch = int(os.path.basename(os.path.dirname(p))[len("ema_epoch"):][:4])
        out[epoch] = summary(p)[metric]
    return dict(sorted(out.items()))


def seeds_curve(tag, metric="mean_max_reward"):
    cs = [curve(f"state_seed{s}", tag, metric) for s in range(3)]
    epochs = sorted(set.intersection(*(set(c) for c in cs)))
    vals = np.array([[c[e] for e in epochs] for c in cs])
    return np.array(epochs), vals.mean(0), vals.min(0), vals.max(0)


def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=INK2)


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def bars(ax, labels, means, stds, colors, ylabel, fmt):
    x = np.arange(len(labels))
    ax.bar(x, means, color=colors, width=0.6)
    has = [i for i, s in enumerate(stds) if s]          # error bars only where a spread was measured
    if has:
        ax.errorbar(x[has], np.asarray(means)[has], yerr=np.asarray(stds)[has], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=3)
    for xi, mv, sv in zip(x, means, stds):
        ax.annotate(fmt.format(mv), (xi, mv + (sv or 0)), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------------------

def learning_curves():
    fig, ax = plt.subplots(figsize=(7.5, 4))
    e, m, lo, hi = seeds_curve("ddim10")
    ax.fill_between(e, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(e, m, "-o", color=BLUE, label="State diffusion (3 seeds, mean and range)")
    img = curve("image_unet_e1000", "ddim10")
    ax.plot(list(img), list(img.values()), "-s", color=ORANGE, label="Image diffusion (1 seed, 1000 epochs)")
    mlp = curve("mlp_state", "direct")
    ax.plot(list(mlp), list(mlp.values()), "-^", color=AQUA, label="MLP baseline (state, 1 seed)")
    ax.axhline(0.947, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate("human demonstrations (0.947)", (2000, 0.947), xytext=(0, -12), textcoords="offset points",
                ha="center", fontsize=8, color=MUTED)
    end_label(ax, e[-1], m[-1], f"{m[-1]:.3f}")
    end_label(ax, list(img)[-1], list(img.values())[-1], f"{list(img.values())[-1]:.3f}")
    end_label(ax, list(mlp)[-1], list(mlp.values())[-1], f"{list(mlp.values())[-1]:.3f}")
    ax.set(xlabel="Training epoch", ylabel="Mean max reward (50 seeds, DDIM-10)",
           ylim=(0.5, 1.0), xlim=(0, 4950))
    ax.set_title("Closed-loop performance during training", loc="left")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "learning_curves.png")


def ema_vs_raw():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric, label in ((axes[0], "mean_max_reward", "Mean max reward"),
                              (axes[1], "success_rate", "Success rate (coverage ≥ 0.95)")):
        for tag, color, marker, name in (("ddim10", BLUE, "o", "EMA weights"),
                                         ("ddim10_noema", ORANGE, "s", "Raw weights")):
            e, m, lo, hi = seeds_curve(tag, metric)
            ax.fill_between(e, lo, hi, color=color, alpha=0.13, linewidth=0)
            ax.plot(e, m, "-" + marker, color=color, label=name)
        ax.set(xlabel="Training epoch", ylabel=label)
    axes[0].set_title("EMA vs raw weights (3 seeds, mean and range)", loc="left")
    axes[0].legend(loc="lower right", fontsize=8)
    save(fig, "ema_vs_raw.png")


def read_aggregate():
    with open(os.path.join(OUT, "ablations_3seeds.csv")) as f:
        return {r["setting"]: r for r in csv.DictReader(f)}


def ablation_steps(agg):
    keys = [("ddpm100", "DDPM-100"), ("ddim20", "DDIM-20"), ("ddim10", "DDIM-10")]
    labels = [k[1] for k in keys]
    get = lambda s, m: float(agg[s][m])  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    bars(axes[0], labels, [100 * get(k, "success_rate_mean") for k, _ in keys],
         [100 * get(k, "success_rate_std") for k, _ in keys], BLUE, "Success rate (%)", "{:.0f}%")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Success (3 seeds, mean ± std)", loc="left")
    bars(axes[1], labels, [get(k, "latency_ms_per_chunk_mean_mean") for k, _ in keys],
         [get(k, "latency_ms_per_chunk_mean_std") for k, _ in keys], MUTED,
         "Latency per action chunk (ms)", "{:.0f} ms")
    axes[1].set_title("Inference latency (A100)", loc="left")
    save(fig, "ablation_steps.png")


def ablation_horizon(agg):
    keys = [("ddim10_ta1", 1), ("ddim10_ta4", 4), ("ddim10_ta8", 8), ("ddim10_ta15", 15)]
    labels = [f"T_a = {t}" for _, t in keys]
    get = lambda s, m: float(agg[s][m])  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    bars(axes[0], labels, [100 * get(k, "success_rate_mean") for k, _ in keys],
         [100 * get(k, "success_rate_std") for k, _ in keys], BLUE, "Success rate (%)", "{:.0f}%")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Action execution horizon (3 seeds)", loc="left")
    bars(axes[1], labels, [get(k, "mean_max_reward_mean") for k, _ in keys],
         [get(k, "mean_max_reward_std") for k, _ in keys], BLUE, "Mean max reward", "{:.3f}")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Reward", loc="left")
    save(fig, "ablation_horizon.png")


def diffusion_vs_mlp():
    finals = [summary(os.path.join(OUT, f"state_seed{s}", "eval", "ema_epoch4500_ddim10", "summary.json"))
              for s in range(3)]
    mlp_best = summary(os.path.join(OUT, "mlp_state", "eval", "ema_epoch1000_direct", "summary.json"))
    mlp_final = summary(os.path.join(OUT, "mlp_state", "eval", "ema_epoch4500_direct", "summary.json"))
    c_best = summary(os.path.join(OUT, "comparison", "state_e3000_vs_mlp_e1000", "comparison.json"))
    c_final = summary(os.path.join(OUT, "comparison", "state_e3000_vs_mlp_e4500", "comparison.json"))
    colors = [BLUE, AQUA, AQUA, MUTED]

    labels = ["Diffusion\nfinal, 3 seeds", "MLP\nbest (e1000)", "MLP\nfinal (e4500)", "Human\ndemos"]
    succ = [100 * np.mean([f["success_rate"] for f in finals]), 100 * mlp_best["success_rate"],
            100 * mlp_final["success_rate"], 3.0]
    succ_std = [100 * np.std([f["success_rate"] for f in finals], ddof=1), 0, 0, 0]
    rew = [np.mean([f["mean_max_reward"] for f in finals]), mlp_best["mean_max_reward"],
           mlp_final["mean_max_reward"], 0.947]
    rew_std = [np.std([f["mean_max_reward"] for f in finals], ddof=1), 0, 0, 0]
    jerk_labels = ["Diffusion\n(e3000 run)", "MLP\nbest (e1000)", "MLP\nfinal (e4500)", "Human\ndemos"]
    jerk = [c_best["diffusion"]["temporal"]["jerk_px"], c_best["mlp"]["temporal"]["jerk_px"],
            c_final["mlp"]["temporal"]["jerk_px"], c_best["demonstrations"]["temporal"]["jerk_px"]]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    bars(axes[0], labels, succ, succ_std, colors, "Success rate (%)", "{:.0f}%")
    axes[0].set_title("Task success", loc="left")
    bars(axes[1], labels, rew, rew_std, colors, "Mean max reward", "{:.3f}")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Target-coverage reward", loc="left")
    bars(axes[2], jerk_labels, jerk, [0] * 4, colors, "Mean jerk of executed actions (px)", "{:.1f}")
    axes[2].set_title("Smoothness (lower is better)", loc="left")
    save(fig, "diffusion_vs_mlp.png")


def rollout_strip(n=6):
    import cv2
    videos = sorted(glob.glob(os.path.join(OUT, "state_seed*", "eval", "ema_epoch4500_ddim10", "videos", "*.mp4")))
    if not videos:
        print("no rollout video found; skipping rollout_strip.png")
        return
    best, best_len = None, 10 ** 9
    for v in videos:                       # shortest episode = it reached the goal and ended early
        cap = cv2.VideoCapture(v)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if 0 < length < best_len:
            best, best_len = v, length
    cap = cv2.VideoCapture(best)
    frames = []
    ok, f = cap.read()
    while ok:
        frames.append(f)
        ok, f = cap.read()
    cap.release()
    picks = np.linspace(0, len(frames) - 1, n).astype(int)
    strip = np.hstack([cv2.resize(frames[i], (340, 340)) for i in picks])
    cv2.imwrite(os.path.join(FIG, "rollout_strip.png"), strip)
    print("saved", os.path.join(FIG, "rollout_strip.png"), "from", best)


def main():
    os.makedirs(FIG, exist_ok=True)
    learning_curves()
    ema_vs_raw()
    agg = read_aggregate()
    ablation_steps(agg)
    ablation_horizon(agg)
    diffusion_vs_mlp()
    src = os.path.join(OUT, "comparison", "state_e500_vs_mlp_e1000", "multimodal_examples.png")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(FIG, "multimodal_examples.png"))
        print("saved", os.path.join(FIG, "multimodal_examples.png"))
    rollout_strip()


if __name__ == "__main__":
    main()
