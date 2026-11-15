"""Diffusion timestep embeddings.

The noise level k is an integer in [0, K). The network sees it through the
sinusoidal position encoding of Vaswani et al. (2017), used for diffusion
steps by Ho et al. (2020):

    freq_i     = exp(-ln(10000) * i / (d/2 - 1)),    i = 0, ..., d/2 - 1
    emb(k)     = [sin(k * freq_0), ..., sin(k * freq_{d/2-1}),
                  cos(k * freq_0), ..., cos(k * freq_{d/2-1})]

Low i are fast-oscillating (they separate neighbouring k), high i are slow
(they encode the coarse noise level). A small MLP then maps this fixed code to
a learned embedding, which is concatenated with the observation features to
form the FiLM conditioning vector (Chi et al. 2024, Sec. 3.4 / Fig. 2).
"""

import math

import torch
import torch.nn as nn


class SinusoidalTimestepEmbedding(nn.Module):
    """Fixed (non-learned) sinusoidal code of the diffusion step.

    Input:  k  [B] integer or float tensor
    Output:    [B, dim]
    """

    def __init__(self, dim, max_period=10000.0):
        super().__init__()
        if dim % 2 or dim < 4:
            raise ValueError(f"dim must be even and >= 4, got {dim}")
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / (half - 1))
        self.register_buffer("freqs", freqs, persistent=False)
        self.dim = dim

    def forward(self, k):
        if k.dim() == 0:
            k = k[None]
        angles = k.float()[:, None] * self.freqs[None, :]          # [B, dim/2]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)     # [B, dim]


class DiffusionStepEncoder(nn.Module):
    """Sinusoidal code followed by a learned MLP: k -> [B, dim]."""

    def __init__(self, dim, hidden_mult=4):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            SinusoidalTimestepEmbedding(dim),
            nn.Linear(dim, dim * hidden_mult),
            nn.Mish(),
            nn.Linear(dim * hidden_mult, dim),
        )

    def forward(self, k):
        return self.net(k)
