# Diffusion Policy from Scratch on Push-T

CS512 Computer Vision, final project (Option 1). A from-scratch PyTorch implementation of
Diffusion Policy-C (Chi et al., IJRR 2024 / RSS 2023): a DDPM/DDIM action generator with a
FiLM-conditioned 1D temporal U-Net, trained on the Push-T demonstrations and evaluated in closed loop
in the gym-pusht simulator, with state and image observations, an MLP baseline and ablations.

No code from the authors' implementation, Hugging Face Diffusers or LeRobot models is used.

## Main results (50 evaluation seeds)

| Policy | Reward | Success |
|---|---|---|
| State diffusion, 3 seeds, DDIM-10 | 0.951 ± 0.014 | 78 ± 5% |
| Image diffusion, 1000 epochs, DDPM-100 | 0.914 | 42% |
| MLP baseline (best checkpoint) | 0.760 | 20% |
| Paper, state / image (best / avg) | 0.95 / 0.91, 0.91 / 0.84 | — |

Full results, ablations and hardware: `docs/RESULTS.md` and `report/report.pdf`.

## What is in the submission

| Path | Contents |
|---|---|
| `report/report.pdf` | Project report (LaTeX source `report/report.tex`) |
| `Diffusion Policy from Scratch.pdf` | Presentation slides |
| `notebooks/diffusion_policy_pusht.ipynb` | Executed notebook reproducing the key results on CPU |
| `src/` | All code (see layout below) |
| `data.txt` | Dataset description and download link |
| `model.txt` | Trained checkpoints and download link |
| `requirements.txt` | Python packages |
| `papers/` | Papers used |

## Setup

```bash
pip install -r requirements.txt
# download Push-T to data/pusht/pusht_cchi_v7_replay.zarr (see data.txt), then:
python src/check_dataset.py data/pusht/pusht_cchi_v7_replay.zarr
```

To use the trained models without retraining, download the folder linked in `model.txt` and put
its run folders under `outputs/` (e.g. `outputs/state_seed0/checkpoints/ema_epoch4500.pt`).

## Usage (from the repository root)

- **Notebook:** open `notebooks/diffusion_policy_pusht.ipynb` and run all cells (CPU is enough;
  needs the checkpoints from `model.txt`).
- **Train:** `python src/train.py` (state policy, paper settings);
  `--mode image --batch_size 64` for the image policy; `--policy mlp` for the baseline.
  Every field of `src/config.py` is a flag (`--epochs`, `--seed`, `--down_dims`, ...);
  `--resume` continues from a checkpoint.
- **Evaluate:** `python src/evaluate.py <checkpoint> --inference_steps 10` runs the 50 seeds and
  writes per-episode metrics, a summary and rollout videos; `--n_action_steps` changes T_a,
  `--no_ema` uses the raw weights, `--device cpu` works without a GPU.
- **Experiments:** `src/experiments/ablations.py` (ablations, seed aggregation),
  `src/experiments/compare_policies.py` (diffusion vs MLP, multimodality),
  `src/experiments/make_figures.py` (report figures), `src/benchmark_latency.py` (latency).
- **Tests:** `pytest` (126 unit tests).

## Code layout

```
src/diffusion/   ddpm.py (noise schedule, training noise, DDPM sampler), ddim.py (DDIM sampler)
src/models/      timestep_embedding.py, film.py, unet1d.py (conditional 1D U-Net),
                 observation_encoder.py (ResNet-18 + GroupNorm + spatial softmax),
                 diffusion_policy.py, mlp_baseline.py
src/utils/       ema.py
src/             config.py, dataset.py, train.py, evaluate.py, eval_snapshots.py,
                 benchmark_latency.py, check_dataset.py
src/tests/       unit tests
```
