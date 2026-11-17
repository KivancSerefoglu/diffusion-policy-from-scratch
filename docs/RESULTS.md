# Diffusion Policy from Scratch on Push-T: Experiment Record

CS512 Computer Vision, Fall 2026, final project (Option 1). This file records
the setup, hardware, training runs and results of the from-scratch
reimplementation of Diffusion Policy-C (Chi et al., IJRR 2024) on Push-T.
All numbers come from files in `outputs/` (see the last section).

---

## 1. Summary

| Policy (50 fixed seeds) | Mean max reward | Mean max coverage | Success (cov ≥ 0.95) | Latency / action chunk |
|---|---|---|---|---|
| **State diffusion, 3 training seeds (A100), final, DDIM-10** | **0.951 ± 0.014** | **0.911 ± 0.013** | **78 ± 5%** | 58 ms |
| State diffusion, 3 training seeds (A100), final, DDPM-100 | 0.944 ± 0.019 | 0.905 ± 0.018 | 75 ± 8% | 576 ms |
| State diffusion, first run (V100), final (epoch 4500), DDPM-100 | 0.931 | 0.893 | 80% | 706 ms |
| State diffusion, first run (V100), final, DDIM-10 | 0.915 | 0.878 | 68% | 74 ms |
| Image diffusion, final (epoch 1000), DDPM-100 | 0.914 | 0.874 | 42% | 900 ms |
| Image diffusion, final (epoch 1000), DDIM-10 | 0.850 | 0.812 | 38% | 130 ms * |
| MLP baseline, best snapshot (epoch 1000) | 0.760 | 0.726 | 20% | 0.7 ms |
| MLP baseline, final (epoch 4500) | 0.618 | 0.588 | 6% | 0.7 ms |
| Human demonstrations (all 206) | 0.947 | 0.90 | 3% | – |
| Paper, Push-T state, CNN | 0.95 / 0.91 | | | |
| Paper, Push-T image, CNN | 0.91 / 0.84 | | | |

Reward = gym-pusht reward `clip(coverage / 0.95, 0, 1)`, maximized over the
episode and averaged over seeds. The paper values are reported as "best /
average over checkpoints". \* measured while another evaluation shared the GPU;
the image policy's undisturbed DDIM-10 latency is 75–78 ms.

Main findings:
1. The paper's Push-T results reproduce for both observation types. State: 0.951 ± 0.014 over 3 training seeds,
   against the paper's 0.91–0.95. Image: 0.91, against 0.84–0.91, with the image policy trained for only 1000
   of the paper's 3000 epochs.
2. The diffusion policy beats direct MSE regression (MLP) on every measure: 78% vs 6–20% success, and executed
   actions as smooth as the human demonstrations (jerk 5.3 px vs 5.6 px for demos; MLP 9.9–23.5 px).
3. DDIM with 10 steps matches DDPM with 100 steps (78 ± 5% vs 75 ± 8% success over 3 seeds) at 10x lower
   latency (58 vs 576 ms per action chunk on an A100).
4. The action execution horizon matters most: T_a = 8 reaches 78 ± 5% success. Replanning every step (T_a = 1)
   gives 29 ± 3%, T_a = 4 gives 42 ± 7%, and the longest possible horizon (T_a = 15) gives 63 ± 6%.
5. EMA helps while training is still moving: with EMA, success is 4–14 points higher at every snapshot up to
   epoch 2500, averaged over 3 seeds. Once the cosine learning rate has decayed, the EMA and raw weights
   perform the same.
6. Sample diversity, and with it multimodality, is high early in training (epoch 500) and collapses with long
   training (epoch 3000) as the model memorizes the demonstrations; rollout reward drops only slightly.

Figures for all of these are in `docs/figures/` (section 9).

---

## 2. Hardware and software

### Training and evaluation: Chameleon Cloud bare-metal node

| | |
|---|---|
| Provider | Chameleon Cloud (lease ended 2026-11-16 10:00 UTC) |
| GPUs | 4 x NVIDIA Tesla V100-PCIE-32GB (Volta, compute capability 7.0, 32 GB each) |
| NVIDIA driver | 580.178.04 (supports CUDA 13.0) |
| CPU | 80 logical cores (model not recorded) |
| RAM | 125 GiB |
| Disk | 419 GB system disk |
| OS | Ubuntu 22.04.5 LTS, kernel 5.15.0-203-generic |
| Python | 3.10.12 (virtual environment) |
| PyTorch | 2.14.1+cu126 (cu126 build: newer CUDA 12.8+/13 wheels dropped Volta, sm_70) |
| Other | numpy 2.2.6, zarr 2.18.3, opencv-python 4.14.0, gym-pusht, gymnasium |
| Rendering | headless, `SDL_VIDEODRIVER=dummy` |

GPU allocation (one experiment per GPU, no multi-GPU training):

| GPU | Jobs |
|---|---|
| 0 | state diffusion policy, 4500 epochs; then its final DDPM evaluation |
| 1 | snapshot evaluations, EMA ablations |
| 2 | image diffusion policy, 1000 epochs; then its final DDPM evaluation |
| 3 | MLP baseline; state ablations; diffusion vs MLP comparisons |

### Three-seed runs and ablations: Chameleon Cloud bare-metal node (second lease)

| | |
|---|---|
| Provider | Chameleon Cloud (lease ends 2026-11-18 04:35), image `CC-Ubuntu22.04-CUDA` |
| GPUs | 4 x NVIDIA A100 80GB PCIe (Ampere, compute capability 8.0, 80 GB each) |
| NVIDIA driver | 560.35.05 (supports CUDA 12.6) |
| CPU | 2 x Intel Xeon Platinum 8380 @ 2.30 GHz (160 logical cores) |
| RAM | 503 GiB |
| Disk | 1.7 TB NVMe |
| OS | Ubuntu 22.04.5 LTS, kernel 5.15.0-185-generic |
| Python / PyTorch | 3.10.12 / 2.14.1+cu126 (same software versions as the V100 node) |

GPU allocation: GPUs 0–2 trained the state policy with seeds 0, 1, 2 (one seed per GPU, about 5.5–6 h each,
4.6 s/epoch) and then ran that seed's ablations. GPU 3 evaluated every snapshot with EMA and raw weights.
Measured speed on the A100: state policy 4.5 s/epoch (vs 8.8 s on the V100), image policy 25 s/epoch (vs 31 s);
fp16 autocast again gave no speed-up.

### Development: local machine (code, unit tests, smoke runs)

| | |
|---|---|
| Machine | Apple MacBook Pro (MacBookPro18,2) |
| Chip | Apple M1 Max, 10 CPU cores (8 performance + 2 efficiency) |
| Memory | 64 GB unified |
| OS | macOS 26.3.1 |
| Python | 3.13 (virtual environment) |
| PyTorch | 2.15.0 (CPU and MPS backends; unit tests run on both) |
| Other | numpy 2.5.4, zarr 2.18.7 |

---

## 3. Data

- **Dataset:** official Push-T demonstrations, `pusht_cchi_v7_replay.zarr`. It has 206 human episodes and 25,650 frames at 10 Hz. Each frame has:
  - `state`: agent x, y, block x, y, angle
  - `keypoint`: 9 × 2 block keypoints
  - `action`: target agent position in pixels of the 512 × 512 workspace
  - `img`: 96 × 96 RGB
- **Split:** by episode, seed 0. 185 train and 21 validation episodes, giving 21,919 train and 2,289 validation windows.
- **Normalization:** min–max to [−1, 1], using statistics from the training split only.
- **Windows:** T_o = 2 observations, T_p = 16 predicted actions, T_a = 8 executed. The executed slice is indices [T_o − 1, T_o − 1 + T_a) = [1, 9). Episode starts are padded by repeating frame 0.
- **Demo quality:** max coverage per demo ranges 0.86–0.97, mean 0.90. Only 3% of demos reach 0.95, and the mean env reward over demos is 0.947. So "success = coverage ≥ 0.95" is stricter than the human demonstrators themselves. Reward is the primary metric here.
- **Simulator agreement:**
  - Replaying every recorded demo action in gym-pusht reproduces the recorded states with 0.00 px error.
  - Frames rendered by the simulator differ from the dataset images by 0.03–0.12 of 255 on average. The differences are on anti-aliased edges only.

---

## 4. Models and hyperparameters

### Diffusion Policy-C, implemented from the paper

**Noise schedule**
- DDPM with K = 100 steps and the squared-cosine schedule.
- The predicted clean sample is clipped to [−1, 1]. The reverse variance is fixed at β̃.

**DDIM sampler**
- "Trailing" spacing: steps 99, 89, …, 9 for 10 steps.
- η = 0, so sampling is deterministic.
- It reuses the trained ε-network unchanged.

**Noise-prediction network:** a conditional 1D temporal U-Net.
- Channels (256, 512, 1024), kernel size 5, GroupNorm with 8 groups, Mish activations.
- The time axis goes 16 → 8 → 4 → 8 → 16.
- There are 12 conditional residual blocks, each with one FiLM layer.
- FiLM is conditioned on [observation features ; diffusion-step embedding], the latter being a 256-d sinusoidal code passed through an MLP.

**Observations**
- **State:** 9 keypoints plus the agent position, 20 dimensions per step and 40 in total for the 2 steps.
- **Image:**
  - Encoder: ResNet-18 (torchvision, no pretrained weights) with BatchNorm replaced by GroupNorm (16 channels per group) and global average pooling replaced by spatial softmax (32 keypoints). The classifier head is removed.
  - It is followed by Linear(64 → 64).
  - The normalized agent position is appended, giving 66 dimensions per step and 132 in total.
  - Augmentation: random 84 × 84 crops in training, the center crop at evaluation.

**MLP baseline**
- The same observation features and windows.
- 4 hidden layers × 1024 units with Mish, outputting 16 × 2 actions directly, trained with MSE.

| | State diffusion | Image diffusion | MLP baseline |
|---|---|---|---|
| Parameters | 65.8 M | 78.3 M | 3.2 M |
| Epochs | 4500 (paper: 4500) | **1000** (paper: 3000) | 4500 |
| Batch size | 256 | 64 | 256 |
| Steps | 382,500 | 342,000 | 382,500 |
| Optimizer | AdamW, lr 1e-4, wd 1e-6, betas (0.95, 0.999) | same | same |
| LR schedule | linear warm-up 500 steps, then cosine to 0 | same | same |
| EMA | decay min(0.9999, (1+t)/(10+t)) | same | same |
| Precision | fp32 | fp32 | fp32 |
| Wall-clock | 11.0 h (8.8 s/epoch) | 8.6 h (31 s/epoch) | 0.9 h (0.7 s/epoch) |
| Final train loss | 0.00018 | 0.00141 | 0.00005 |
| Final val loss | 0.201 | 0.187 | 0.024 |

**Own choices and deviations from the paper**
- FiLM is applied once per residual block. The paper says "every convolution layer".
- γ = 1 + Δγ in FiLM, so each layer starts near the identity.
- The full-resolution skip connection is not concatenated in the U-Net's up path.
- AdamW betas, the EMA warm-up formula, and the 10% validation split are mine; the paper doesn't specify them.
- Crops are 84 px and shared between the two observation frames of a sample.
- **The image policy got 1000 epochs, not 3000.** At 31 s/epoch on a V100, 3000 epochs (about 26 h) did not fit the compute lease. A 2000-epoch run was started and stopped for the same reason.
- **T_a ablation:** the maximum is 15, because with T_p = 16 and T_o = 2 only 15 predicted actions start at the current step. The proposal's T_a = 16 is not possible.

**Speed notes**
- Profiled image training step on a V100:
  - forward + backward: 66 ms
  - optimizer: 8 ms
  - EMA: 6 ms
  - data loading: 4 ms
- fp16 autocast and `cudnn.benchmark` gave no speed-up, so the step is dominated by many small operations rather than arithmetic.

---

## 5. Evaluation protocol

- **Simulator:** gym-pusht `PushT-v0`, at most 300 steps, with termination at coverage > 0.95.
- **Seeds:** 50 fixed environment seeds, 100000–100049, the same for every policy and setting. The EMA weights are used unless stated otherwise.
- **Receding horizon:**
  1. Observe the last 2 steps.
  2. Sample 16 actions.
  3. Execute indices [1, 9) in pixels.
  4. Observe and replan.
- **Timing check:** replaying the demos through the evaluation code with a perfect "replay policy" reproduces the demos exactly (0.00 px). Shifting the executed chunk by ±1 step, which includes executing [0, 8), makes the replay diverge by 21–23 px.
- **Metrics:**
  - max and mean coverage, and success (max coverage ≥ 0.95)
  - max env reward
  - latency per action chunk, CUDA-synchronized
  - network evaluations (NFE) per chunk, counted with a forward hook
- **Statistical noise:** with 50 episodes, success rates have a standard error of about ±7 points, so differences under about 10 points are not meaningful.

---

## 6. Results

### 6.1 Learning curves (EMA snapshots, DDIM-10, 50 seeds)

| Epoch | State reward | State success | Image reward | Image success | MLP reward | MLP success |
|---|---|---|---|---|---|---|
| 100 | | | 0.856 | 38% | | |
| 200 | | | 0.875 | 30% | | |
| 300 | | | 0.916 | 44% | | |
| 400 | | | 0.914 | 32% | | |
| 500 | 0.950 | 64% | 0.929 | 40% | 0.718 | 8% |
| 600 | | | 0.863 | 32% | | |
| 700 | | | 0.897 | 48% | | |
| 800 | | | 0.863 | 32% | | |
| 900 | | | 0.895 | 28% | | |
| 1000 | 0.935 | 76% | 0.850 | 38% | 0.760 | 20% |
| 1500 | 0.946 | 68% | | | 0.659 | 14% |
| 2000 | 0.933 | 66% | | | 0.654 | 12% |
| 2500 | 0.917 | 74% | | | 0.657 | 6% |
| 3000 | 0.915 | 80% | | | 0.639 | 16% |
| 3500 | 0.909 | 74% | | | 0.581 | 4% |
| 4000 | 0.919 | 70% | | | 0.600 | 8% |
| 4500 | 0.915 | 68% | | | 0.618 | 6% |

Early checks:
- State policy at epoch 90: DDIM-10 reward 0.992 (60% success); DDPM-100 reward 0.959 (70% success).
- Image policy at epoch 40: reward 0.714 on 20 seeds.
- A stay-still policy reaches only 0.17 mean max coverage.

### 6.2 Ablations: proposal settings, 3 training seeds (main result)

The state policy was trained 3 times (seeds 0, 1, 2; identical settings and data split, A100). Each ablation
was evaluated on each seed's final checkpoint (epoch 4500) with the same 50 evaluation seeds, and the table
reports mean ± std over the 3 training seeds (`outputs/ablations_3seeds.md`, figures
`ablation_steps.png` and `ablation_horizon.png`).

| Ablation | Setting | Success | Max coverage | Reward | Latency / chunk | NFE |
|---|---|---|---|---|---|---|
| A. Denoising steps | DDPM-100 | 75 ± 8% | 0.905 ± 0.018 | 0.944 ± 0.019 | 576 ± 21 ms | 100 |
| | DDIM-20 | 75 ± 6% | 0.907 ± 0.017 | 0.946 ± 0.018 | 116 ± 4 ms | 20 |
| | DDIM-10 | 78 ± 5% | 0.911 ± 0.013 | 0.951 ± 0.014 | 58 ± 2 ms | 10 |
| B. Action horizon (DDIM-10) | T_a = 1 | 29 ± 3% | 0.784 ± 0.034 | 0.822 ± 0.035 | 58 ms | 10 |
| | T_a = 4 | 42 ± 7% | 0.862 ± 0.025 | 0.904 ± 0.027 | 58 ms | 10 |
| | T_a = 8 | 78 ± 5% | 0.911 ± 0.013 | 0.951 ± 0.014 | 58 ms | 10 |
| | T_a = 15 | 63 ± 6% | 0.868 ± 0.020 | 0.907 ± 0.021 | 58 ms | 10 |
| C. EMA (DDIM-10, final) | EMA weights | 78 ± 5% | 0.911 ± 0.013 | 0.951 ± 0.014 | 58 ms | 10 |
| | raw weights | 78 ± 5% | 0.912 ± 0.011 | 0.952 ± 0.012 | 58 ms | 10 |

- **T_a = 15 instead of 16.** The proposal listed T_a = 16, but with T_p = 16 and T_o = 2 only 15 predicted
  actions start at the current step. The 16th would replay an action from before the current observation.
- **"Training without EMA" uses the raw weights of the same run.** The EMA never feeds back into training,
  so this is exactly the without-EMA condition. Snapshots of the 3-seed runs store both weight sets.

**EMA over training**, mean over the 3 seeds (figure `ema_vs_raw.png`):

| Epoch | EMA reward | Raw reward | EMA success | Raw success |
|---|---|---|---|---|
| 500 | 0.969 | 0.945 | 79% | 65% |
| 1000 | 0.963 | 0.963 | 82% | 75% |
| 1500 | 0.961 | 0.955 | 77% | 72% |
| 2000 | 0.959 | 0.962 | 84% | 80% |
| 2500 | 0.958 | 0.951 | 78% | 73% |
| 3000 | 0.950 | 0.947 | 78% | 78% |
| 3500 | 0.945 | 0.950 | 78% | 77% |
| 4000 | 0.944 | 0.941 | 79% | 80% |
| 4500 | 0.951 | 0.952 | 78% | 78% |

With EMA, success is higher at every snapshot up to epoch 2500 (+4 to +14 points); afterwards the two are
equal. The reward gap is clear only at epoch 500. This matches how the EMA works: while the learning rate is
large, the averaged weights smooth out noisy updates; once the cosine schedule has decayed the raw weights
stop moving and the average equals them. Individual-snapshot differences are within the ±7-point noise of
50 episodes, but their consistent direction over 5 snapshots and 3 seeds is the evidence.

Per-seed final results (DDIM-10 / DDPM-100 reward): seed 0 0.935 / 0.925, seed 1 0.955 / 0.944,
seed 2 0.961 / 0.962. Final validation loss 0.198–0.202 for all seeds.

### 6.2b Earlier single-seed ablations (V100 run, epoch-3000 snapshot, 50 seeds)

Kept for reference; they agree with the 3-seed results and add DDIM-5 and DDIM-50.

| Setting | Reward | Coverage | Success | Latency / chunk | NFE / chunk |
|---|---|---|---|---|---|
| DDIM-5 | 0.912 | 0.875 | 62% | 37 ms | 5 |
| DDIM-10 | 0.915 | 0.879 | 80% | 73 ms | 10 |
| DDIM-20 | 0.910 | 0.872 | 72% | 144 ms | 20 |
| DDIM-50 | 0.930 | 0.891 | 76% | 358 ms | 50 |
| DDPM-100 | 0.929 | 0.890 | 74% | 721 ms | 100 |
| T_a = 1 (DDIM-10) | 0.799 | 0.762 | 38% | 73 ms | 10 |
| T_a = 4 | 0.882 | 0.842 | 46% | 73 ms | 10 |
| T_a = 8 (default) | 0.915 | 0.879 | 80% | 73 ms | 10 |
| T_a = 15 | 0.916 | 0.876 | 62% | 73 ms | 10 |

**EMA vs raw weights** (same full checkpoint, DDIM-10):

| Checkpoint | EMA reward / success | Raw reward / success |
|---|---|---|
| State, epoch 3370 | 0.911 / 72% | 0.920 / 74% |
| Image, epoch 1000 | 0.850 / 38% | 0.866 / 30% |

There's no measurable EMA effect at these late checkpoints, consistent with the 3-seed EMA-over-training table in 6.2.

### 6.3 Diffusion policy vs MLP baseline

Same 50 seeds; DDIM-10 for the diffusion policy.

| | Diffusion e500 | MLP e1000 | Diffusion e3000 | MLP e4500 | Human demos |
|---|---|---|---|---|---|
| Mean max reward | 0.950 | 0.760 | 0.915 | 0.618 | 0.947 |
| Success | 64% | 20% | 80% | 6% | 3% |
| Latency / chunk | 87 ms | 0.8 ms | 70 ms | 0.7 ms | – |
| NFE / chunk | 10 | 1 | 10 | 1 | – |
| Step ‖a(t+1) − a(t)‖ | 9.8 px | 13.8 px | 9.3 px | 21.6 px | 10.2 px |
| Jerk ‖a(t+1) − 2a(t) + a(t−1)‖ | 5.4 px | 9.9 px | 5.3 px | 23.5 px | 5.6 px |
| Step at chunk boundary ÷ within chunk | 1.46 | 1.38 | 1.37 | 1.60 | – |

**Multimodality** on 256 validation windows, with 32 diffusion samples per observation, on the executed 8 steps:

| | Diffusion e500 | Diffusion e3000 |
|---|---|---|
| Spread of samples around their mean | 7.2 px | 1.6 px |
| Closest of 32 samples to the demo | 23.1 px | 26.1 px |
| Average sample to the demo | 31.0 px | 28.0 px |
| MLP prediction to the demo | 34.2 px (e1000) | 34.2 / 36.9 px (e1000 / e4500) |
| Observations with a two-route split | 25% | 13% |

The two-route test is a 2-means separation compared with the 95th percentile of a single Gaussian with the same mean and covariance. Its false-positive rate on single-Gaussian samples is 13%.

**Interpretation**
- At epoch 500 the diffusion policy keeps several routes around the T. In `comparison/state_e500_vs_mlp_e1000/multimodal_examples.png`, the 32 samples go around different sides of the block, while the MLP's single plan cuts through it: the average of the two routes, which no demonstrator would do.
- With longer training the samples collapse onto almost one trajectory (1.6 px spread, two-route rate at chance level). Meanwhile the noise-prediction validation loss rose from 0.03 to 0.20, a sign of memorizing the training demonstrations. Rollout reward stayed high (0.95 → 0.92) but no longer improved after about epoch 500.

---

## 7. Caveats

- **Optimistic "best snapshot" numbers:** the best snapshots were picked using the same 50 evaluation seeds. Report the final-checkpoint numbers as the main result.
- **Training seeds:** the state policy was trained with 3 seeds (section 6.2); the image policy and the MLP baseline were trained once each.
- **Image policy length:** 1000 epochs, against the paper's 3000.
- **Shared-GPU latencies:** the image DDIM-10 latencies at epochs 900–1000 (99 and 130 ms) and the e500 comparison (87 ms) were measured while other jobs shared the GPU or CPU. Undisturbed values are 73–78 ms.
- **Success vs reward:** success (≥ 0.95) is a harsher bar than the demonstrators themselves met, so reward is the primary metric.

---

## 8. Files and reproduction

```
outputs/
├── state_seed0/ … state_seed2/  3-seed runs (A100): log.csv, eval/ (EMA and raw per snapshot, ablations_proposal.csv);
│                                only the final checkpoints/ema_epoch4500.pt is kept on the Mac
├── ablations_3seeds.md / .csv   3-seed ablation table (mean ± std)
├── state_unet/          config.json, log.csv, norm_stats.npz
│   ├── checkpoints/     ema_epoch0500 … ema_epoch4500.pt, full_epoch3370.pt, epoch0090.pt
│   └── eval/            ema_epoch*_ddim10/, ablations_full.csv, ablations_ema.csv,
│                        ablations_final_ddpm.csv (each eval: summary.json, episodes.csv, videos/)
├── image_unet_e1000/    same layout; ema_epoch0100 … ema_epoch1000.pt, full_epoch1000.pt
├── mlp_state/           same layout; ema_epoch0500 … ema_epoch4500.pt
└── comparison/          state_e500_vs_mlp_e1000/, state_e3000_vs_mlp_e1000/, state_e3000_vs_mlp_e4500/
                         (comparison.json, multimodal_examples.png)
```

```bash
# training (repo root)
python src/train.py --out_dir outputs/state_unet --snapshot_every 500
python src/train.py --mode image --batch_size 64 --epochs 1000 --snapshot_every 100 --out_dir outputs/image_unet_e1000
python src/train.py --policy mlp --snapshot_every 500 --out_dir outputs/mlp_state

# evaluation (50 seeds; add --inference_steps 10 for DDIM, --device cpu without a GPU)
python src/evaluate.py outputs/state_unet/checkpoints/ema_epoch4500.pt
python src/experiments/ablations.py outputs/state_unet/checkpoints/ema_epoch3000.pt --preset full
python src/experiments/compare_policies.py --diffusion outputs/state_unet/checkpoints/ema_epoch0500.pt \
    --mlp outputs/mlp_state/checkpoints/ema_epoch1000.pt --name state_e500_vs_mlp_e1000

# three training seeds, the proposal ablations on each, and the mean ± std table
for s in 0 1 2; do python src/train.py --seed $s --snapshot_every 500 --out_dir outputs/state_seed$s; done
for s in 0 1 2; do python src/experiments/ablations.py outputs/state_seed$s/checkpoints/ema_epoch4500.pt --preset proposal; done
python src/experiments/ablations.py --aggregate "outputs/state_seed*/eval/ablations_proposal.csv" --out outputs/ablations_3seeds

# report figures -> docs/figures/
python src/experiments/make_figures.py

# tests (126)
pytest
```

---

## 9. Figures (`docs/figures/`)

| File | Shows |
|---|---|
| `learning_curves.png` | Closed-loop reward vs training epoch: state diffusion (3 seeds, mean and range), image diffusion, MLP baseline, human-demo level |
| `ema_vs_raw.png` | Reward and success vs epoch for EMA and raw weights (3 seeds) |
| `ablation_steps.png` | DDPM-100 / DDIM-20 / DDIM-10: success (3 seeds) and latency per action chunk |
| `ablation_horizon.png` | T_a = 1, 4, 8, 15: success and reward (3 seeds) |
| `diffusion_vs_mlp.png` | Success, reward and action jerk: diffusion vs MLP vs human demos |
| `multimodal_examples.png` | 32 diffusion samples vs the MLP plan vs the demo at the most multimodal observations |
| `rollout_strip.png` | Six frames of a successful state-policy rollout (seed 1, final checkpoint) |
