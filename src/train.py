"""Train Diffusion Policy-C on Push-T.

Each step (paper Sec. 3.1, Eq. 5):
  1. sample a batch of (observation history, action sequence) windows
  2. sample k ~ U{0, K-1} and eps ~ N(0, I) per window
  3. corrupt the demo actions: A_k = sqrt(ab_k) A_0 + sqrt(1 - ab_k) eps
  4. predict eps with the conditional U-Net and take the MSE
  5. AdamW step (cosine LR with linear warm-up), then update the EMA weights

Validation (EMA weights) reports
  val_loss           the same noise-prediction MSE on held-out episodes, with
                     a fixed noise seed so epochs are comparable
  val_action_rmse_px RMSE in pixels between the executed actions (T_a steps)
                     sampled with DDIM and the demonstrated ones, on a fixed
                     subset of validation windows. Demonstrations are
                     multimodal, so this does not go to 0, but it should fall.

Run from the repo root:
  python src/train.py                                 # paper defaults, state-based
  python src/train.py --epochs 50 --out_dir outputs/smoke
  python src/train.py --resume outputs/state_unet/checkpoints/latest.pt
"""

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from config import TrainConfig, add_arguments, from_args
from dataset import executed_action_slice, make_datasets, save_stats
from models.diffusion_policy import LowdimObsEncoder, build_image_policy, build_lowdim_policy
from models.mlp_baseline import MLPPolicy
from models.observation_encoder import ImageObsEncoder
from utils.ema import EMA

LOG_FIELDS = ["epoch", "step", "lr", "train_loss", "val_loss", "val_action_rmse_px", "time_s"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def cosine_with_warmup(optimizer, warmup_steps, total_steps):
    """LR multiplier: linear 0 -> 1 over warm-up, then cosine 1 -> 0."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def build_policy(cfg, stats=None):
    if cfg.policy == "mlp":
        enc = (LowdimObsEncoder(20) if cfg.mode == "lowdim"
               else ImageObsEncoder(cfg.crop_size, cfg.num_keypoints, cfg.feature_dim))
        policy = MLPPolicy(enc, horizon=cfg.horizon, n_obs_steps=cfg.n_obs_steps,
                           n_action_steps=cfg.n_action_steps, hidden_dim=cfg.mlp_hidden_dim,
                           depth=cfg.mlp_depth)
        if stats is not None:
            policy.set_action_stats(stats["action"])
        return policy
    common = dict(horizon=cfg.horizon, n_obs_steps=cfg.n_obs_steps, n_action_steps=cfg.n_action_steps,
                  num_train_timesteps=cfg.num_train_timesteps, **cfg.unet_kwargs())
    if cfg.mode == "lowdim":
        policy = build_lowdim_policy(**common)
    elif cfg.mode == "image":
        policy = build_image_policy(crop_size=cfg.crop_size, num_keypoints=cfg.num_keypoints,
                                    feature_dim=cfg.feature_dim, **common)
    else:
        raise ValueError(f"unknown mode {cfg.mode}")
    if stats is not None:
        policy.set_action_stats(stats["action"])
    return policy


@torch.no_grad()
def validation_loss(policy, loader, device, seed=1234):
    policy.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    total, n = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        b = batch["action"].shape[0]
        total += policy.compute_loss(batch, generator=g).item() * b
        n += b
    return total / n


@torch.no_grad()
def sampled_action_rmse(policy, batch, inference_steps, device, seed=1234):
    """RMSE (pixels) of the executed actions sampled from noise vs the demo."""
    policy.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    out = policy.predict_action(batch, policy.make_sampler(inference_steps), generator=g)
    sl = executed_action_slice(policy.n_obs_steps, policy.n_action_steps)
    target = policy.unnormalize_action(batch["action"][:, sl])
    return (out["action"] - target).pow(2).sum(-1).mean().sqrt().item()


def save_checkpoint(path, **state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written file


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def load_policy(path, device="cpu", use_ema=True):
    """Policy from a checkpoint (EMA weights by default) for evaluation."""
    ckpt = load_checkpoint(path, device)
    cfg = TrainConfig(**ckpt["config"])
    policy = build_policy(cfg).to(device)
    policy.load_state_dict(ckpt["ema"]["model"] if use_ema and "ema" in ckpt else ckpt["policy"])
    return policy.eval(), cfg


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train(cfg):
    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(cfg.out_dir, "checkpoints")

    train_ds, val_ds = make_datasets(cfg.zarr_path, mode=cfg.mode, horizon=cfg.horizon,
                                     n_obs_steps=cfg.n_obs_steps, n_action_steps=cfg.n_action_steps,
                                     val_ratio=cfg.val_ratio)
    save_stats(train_ds.stats, os.path.join(cfg.out_dir, "norm_stats.npz"))
    loader_gen = torch.Generator().manual_seed(cfg.seed)
    loader_kw = dict(num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                     worker_init_fn=seed_worker, persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                              generator=loader_gen, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **loader_kw)
    # A fixed, evenly spaced subset of validation windows for the sampling metric.
    val_ids = np.linspace(0, len(val_ds) - 1, min(cfg.val_sample_size, len(val_ds))).astype(int)
    val_sample_batch = to_device(
        next(iter(DataLoader(Subset(val_ds, val_ids), batch_size=len(val_ids)))), device)

    policy = build_policy(cfg, train_ds.stats).to(device)
    ema = EMA(policy, cfg.ema_max_decay)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, betas=tuple(cfg.betas),
                                  weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    lr_sched = cosine_with_warmup(optimizer, cfg.warmup_steps, total_steps)
    # fp16 autocast for the forward pass; the loss is scaled to avoid
    # gradient underflow. Weights, optimizer state and EMA stay in fp32.
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, step = 0, 0
    if cfg.resume:
        ckpt = load_checkpoint(cfg.resume, device)
        policy.load_state_dict(ckpt["policy"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_sched.load_state_dict(ckpt["lr_scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        loader_gen.set_state(ckpt["loader_generator"])
        set_rng_state(ckpt["rng"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt["step"]
        print(f"resumed from {cfg.resume} at epoch {start_epoch}")

    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    log_path = os.path.join(cfg.out_dir, "log.csv")
    new_log = not (cfg.resume and os.path.exists(log_path))
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.DictWriter(log_file, LOG_FIELDS)
    if new_log:
        log.writeheader()

    n_params = sum(p.numel() for p in policy.parameters()) / 1e6
    print(f"device {device} | {n_params:.1f}M params | {len(train_ds)} train / {len(val_ds)} val windows"
          f" | {len(train_loader)} steps/epoch | {total_steps} total steps", flush=True)

    def checkpoint(epoch, path):
        save_checkpoint(path, policy=policy.state_dict(), ema=ema.state_dict(),
                        optimizer=optimizer.state_dict(), lr_scheduler=lr_sched.state_dict(),
                        scaler=scaler.state_dict(), loader_generator=loader_gen.get_state(), rng=rng_state(),
                        epoch=epoch, step=step, config=cfg.to_dict())

    t0 = time.time()
    history = []
    for epoch in range(start_epoch, cfg.epochs):
        policy.train()
        running, n = 0.0, 0
        for batch in train_loader:
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = policy.compute_loss(batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            lr_sched.step()
            ema.update(policy)
            step += 1
            running += loss.item()
            n += 1

        row = {"epoch": epoch, "step": step, "lr": f"{lr_sched.get_last_lr()[0]:.3e}",
               "train_loss": f"{running / n:.5f}", "val_loss": "", "val_action_rmse_px": "",
               "time_s": f"{time.time() - t0:.0f}"}
        last = epoch == cfg.epochs - 1
        if (epoch + 1) % cfg.val_every == 0 or last:
            row["val_loss"] = f"{validation_loss(ema.model, val_loader, device):.5f}"
            row["val_action_rmse_px"] = (
                f"{sampled_action_rmse(ema.model, val_sample_batch, cfg.val_inference_steps, device):.2f}")
        log.writerow(row)
        log_file.flush()
        history.append(row)
        print(" | ".join(f"{k} {v}" for k, v in row.items() if v != ""), flush=True)

        out_of_time = cfg.max_hours > 0 and time.time() - t0 > cfg.max_hours * 3600
        if (epoch + 1) % cfg.ckpt_every == 0 or last or out_of_time:
            checkpoint(epoch, os.path.join(ckpt_dir, "latest.pt"))
        if cfg.snapshot_every and (epoch + 1) % cfg.snapshot_every == 0:
            # Both weight sets, so EMA vs raw weights can be compared at every snapshot.
            save_checkpoint(os.path.join(ckpt_dir, f"ema_epoch{epoch + 1:04d}.pt"),
                            ema=ema.state_dict(), policy=policy.state_dict(),
                            epoch=epoch, step=step, config=cfg.to_dict())
        if out_of_time:
            print(f"time budget of {cfg.max_hours} h reached after epoch {epoch}", flush=True)
            break

    log_file.close()
    return policy, ema, history


def main():
    parser = add_arguments(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    train(from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
