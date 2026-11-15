"""Inference latency of DDPM (100 steps) vs DDIM (10 and 20 steps).

One action prediction costs S network calls plus S scheduler updates, so the
DDIM speed-up is close to K / S once the network dominates. This script times
both parts separately:

  scheduler only   eps_fn returns zeros: the cost of the update rule itself
  stand-in network a 1D conv denoiser until the real U-Net exists

After training, pass the trained policy's noise predictor as eps_fn to
`measure` to get the numbers for the report.

Run from the repo root:  python src/benchmark_latency.py [--device cuda]
"""

import argparse
import time

import torch
import torch.nn as nn

from diffusion.ddim import DDIMScheduler
from diffusion.ddpm import DDPMScheduler

TP, ACT = 16, 2


class StandInDenoiser(nn.Module):
    """Placeholder eps network of a similar shape to a 1D conv U-Net. Its
    timing is only indicative; replace with the trained model."""

    def __init__(self, width=512, depth=8):
        super().__init__()
        self.inp = nn.Conv1d(ACT, width, 5, padding=2)
        self.k_embed = nn.Embedding(100, width)
        blocks = []
        for _ in range(depth):
            blocks += [nn.GroupNorm(8, width), nn.Mish(), nn.Conv1d(width, width, 5, padding=2)]
        self.body = nn.Sequential(*blocks, nn.Conv1d(width, ACT, 1))

    def forward(self, x, k):
        h = self.inp(x.transpose(1, 2)) + self.k_embed(k)[..., None]
        return self.body(h).transpose(1, 2)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_sampler(sampler, eps_fn, batch_size, device, warmup=3, repeats=20):
    """Median wall-clock seconds for one call of sampler.sample."""
    shape = (batch_size, TP, ACT)
    for _ in range(warmup):
        sampler.sample(eps_fn, shape, device=device)
    sync(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sampler.sample(eps_fn, shape, device=device)
        sync(device)
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def measure(eps_fn, device, batch_size=1, repeats=20):
    ddpm = DDPMScheduler(100)
    samplers = {"DDPM-100": ddpm,
                "DDIM-20": DDIMScheduler(20, ddpm),
                "DDIM-10": DDIMScheduler(10, ddpm)}
    return {name: time_sampler(s, eps_fn, batch_size, device, repeats=repeats)
            for name, s in samplers.items()}


def print_table(title, results):
    base = results["DDPM-100"]
    print(f"\n{title}")
    print(f"  {'sampler':<10}{'latency (ms)':>14}{'speed-up':>10}")
    for name, t in results.items():
        print(f"  {name:<10}{t * 1e3:>14.2f}{base / t:>9.1f}x")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=1, help="1 = one closed-loop action query")
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    device = torch.device(args.device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    print(f"device: {name}, batch size {args.batch_size}, median of {args.repeats} runs")

    print_table("scheduler only (eps = 0)",
                measure(lambda x, k: torch.zeros_like(x), device, args.batch_size, args.repeats))

    with torch.no_grad():
        net = StandInDenoiser().to(device).eval()
        n_params = sum(p.numel() for p in net.parameters()) / 1e6
        print_table(f"stand-in conv denoiser ({n_params:.1f}M params; not the trained U-Net)",
                    measure(net, device, args.batch_size, args.repeats))


if __name__ == "__main__":
    main()
