"""Conditional 1D temporal U-Net: the noise-prediction network eps_theta of
Diffusion Policy-C (Chi et al. 2024, Sec. 3.4 and Fig. 2).

The network convolves over the action horizon (time axis) with the action
dimensions as input channels. The observation is not part of the sequence;
it enters every residual block through FiLM, together with the diffusion
timestep:

    noisy actions [B, T_p, A] --transpose--> [B, A, T_p]
        down 0:  Res(A    -> d0)  Res(d0 -> d0)  Downsample     T     -> T/2
        down 1:  Res(d0   -> d1)  Res(d1 -> d1)  Downsample     T/2   -> T/4
        down 2:  Res(d1   -> d2)  Res(d2 -> d2)  (deepest)      T/4      -> skip s2
        mid:     Res(d2   -> d2)  Res(d2 -> d2)                 T/4
        up 0:    cat s2 -> Res(2*d2 -> d1)  Res(d1 -> d1)  Upsample   T/4 -> T/2
        up 1:    cat s1 -> Res(2*d1 -> d0)  Res(d0 -> d0)  Upsample   T/2 -> T
        head:    Conv1dBlock(d0 -> d0), Conv1d 1x1 (d0 -> A)
    --transpose--> predicted noise [B, T_p, A]

s_i is the output of down level i before its downsample. With the default
down_dims = (256, 512, 1024) and T_p = 16 the temporal sizes are
16 -> 8 -> 4 (bottleneck) -> 8 -> 16.

Conditional residual block (one FiLM per block):

    h = Mish(GroupNorm(Conv1d(x)))
    h = FiLM(h, c)                  c = [obs features ; timestep embedding]
    h = Mish(GroupNorm(Conv1d(h)))
    out = h + Conv1x1(x)            (identity when channel counts match)

Paper hyperparameters used as defaults: kernel size 5, GroupNorm with 8
groups, Mish, diffusion-step embedding of 256, down_dims (256, 512, 1024).

Documented choices and deviations:
  * FiLM is applied once per residual block, after its first convolution
    (the paper says observation features condition "every convolution layer"
    through FiLM; one modulation per block is the standard placement in the
    Diffuser-style residual block this U-Net follows).
  * gamma = 1 + delta_gamma inside FiLM (see models/film.py).
  * Each up level first concatenates the skip of the same resolution, then
    upsamples. The full-resolution skip s0 is therefore not concatenated;
    the head refines the upsampled features instead (Diffuser layout).
  * Downsampling is a stride-2 Conv1d (kernel 3), upsampling a stride-2
    ConvTranspose1d (kernel 4), both learned. T_p must be divisible by
    2 ** (len(down_dims) - 1).
  * The output projection is a plain 1x1 convolution with no normalization,
    so the predicted noise is unbounded, as a regression target N(0, I) needs.
"""

import torch
import torch.nn as nn

from models.film import FiLM, film_condition
from models.timestep_embedding import DiffusionStepEncoder


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish, length preserving."""

    def __init__(self, c_in, c_out, kernel_size=5, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, c_out),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """Two Conv1dBlocks with FiLM in between and a residual connection.

    forward(x [B, c_in, T], cond [B, cond_dim]) -> [B, c_out, T]
    """

    def __init__(self, c_in, c_out, cond_dim, kernel_size=5, n_groups=8):
        super().__init__()
        self.block1 = Conv1dBlock(c_in, c_out, kernel_size, n_groups)
        self.film = FiLM(cond_dim, c_out)
        self.block2 = Conv1dBlock(c_out, c_out, kernel_size, n_groups)
        self.residual = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        h = self.film(self.block1(x), cond)
        return self.block2(h) + self.residual(x)


class Downsample1d(nn.Module):
    """Halve the temporal length with a learned stride-2 convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    """Double the temporal length with a learned transposed convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class ConditionalUnet1D(nn.Module):
    """eps_theta(A_k, k, O): predicts the noise added to an action sequence.

    Args:
        action_dim:     A, size of one action (2 for Push-T).
        obs_cond_dim:   size of the flattened observation features
                        (T_o * D_o, e.g. 2 * 20 = 40 for state-based Push-T).
        step_embed_dim: size of the diffusion-step embedding.
        down_dims:      channels per U-Net level (at least 2 levels).
        kernel_size, n_groups: conv kernel size and GroupNorm groups.

    forward(noisy_actions [B, T_p, A], timesteps [B], obs_features [B, T_o, D_o]
            or [B, T_o * D_o]) -> predicted noise [B, T_p, A]
    """

    def __init__(self, action_dim, obs_cond_dim, step_embed_dim=256,
                 down_dims=(256, 512, 1024), kernel_size=5, n_groups=8):
        super().__init__()
        if len(down_dims) < 2:
            raise ValueError("need at least two U-Net levels")
        self.action_dim = action_dim
        self.obs_cond_dim = obs_cond_dim
        self.num_levels = len(down_dims)
        self.step_encoder = DiffusionStepEncoder(step_embed_dim)
        cond_dim = obs_cond_dim + step_embed_dim

        def res(c_in, c_out):
            return ConditionalResidualBlock1D(c_in, c_out, cond_dim, kernel_size, n_groups)

        dims = [action_dim, *down_dims]
        self.down = nn.ModuleList()
        for i, (c_in, c_out) in enumerate(zip(dims[:-1], dims[1:])):
            deepest = i == len(down_dims) - 1
            self.down.append(nn.ModuleList([
                res(c_in, c_out), res(c_out, c_out),
                nn.Identity() if deepest else Downsample1d(c_out),
            ]))

        mid = down_dims[-1]
        self.mid = nn.ModuleList([res(mid, mid), res(mid, mid)])

        # One up level per downsample: concat skip, two blocks, upsample.
        rev = list(reversed(down_dims))           # e.g. 1024, 512, 256
        self.up = nn.ModuleList()
        for c_deep, c_out in zip(rev[:-1], rev[1:]):
            self.up.append(nn.ModuleList([
                res(2 * c_deep, c_out), res(c_out, c_out), Upsample1d(c_out),
            ]))

        self.head = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
            nn.Conv1d(down_dims[0], action_dim, 1),
        )

    def forward(self, noisy_actions, timesteps, obs_features):
        B, T, A = noisy_actions.shape
        factor = 2 ** (self.num_levels - 1)
        if A != self.action_dim:
            raise ValueError(f"expected action_dim {self.action_dim}, got {A}")
        if T % factor:
            raise ValueError(f"horizon {T} must be divisible by {factor}")
        if timesteps.dim() == 0:
            timesteps = timesteps.expand(B)

        obs = obs_features.flatten(1)
        if obs.shape[1] != self.obs_cond_dim:
            raise ValueError(f"expected {self.obs_cond_dim} obs features, got {obs.shape[1]}")
        cond = film_condition(self.step_encoder(timesteps), obs)   # [B, cond_dim]

        x = noisy_actions.transpose(1, 2)                          # [B, A, T]
        skips = []
        for res1, res2, down in self.down:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = down(x)

        for block in self.mid:
            x = block(x, cond)

        for res1, res2, up in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = up(res2(res1(x, cond), cond))

        return self.head(x).transpose(1, 2)                        # [B, T, A]
