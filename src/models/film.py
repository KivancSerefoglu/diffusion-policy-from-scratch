"""Feature-wise Linear Modulation (Perez et al. 2018) for the temporal CNN.

Diffusion Policy conditions its 1D U-Net on the observation and the diffusion
step through FiLM in every residual block (Chi et al. 2024, Sec. 3.4):

    c          = [observation features ; timestep embedding]       [B, D_c]
    gamma, beta = split(W * mish(c) + b)                           [B, C] each
    y[b, ch, t] = gamma[b, ch] * x[b, ch, t] + beta[b, ch]

gamma and beta are per channel and shared by every time step, so the
modulation broadcasts across the action horizon. The conditioning MLP sees the
whole observation, while the convolutions only see the action sequence.

Parameterization: the layer predicts delta_gamma and uses gamma = 1 + delta_gamma.
This is the same function class as predicting gamma directly (it only shifts
the bias of the linear layer by 1), but with PyTorch's default near-zero
initialization the layer starts close to the identity, so stacking it in many
residual blocks does not shrink or flip the features at the start of training.
"""

import torch
import torch.nn as nn


def film_condition(timestep_emb, obs_features=None):
    """Conditioning vector c = [obs features (flattened) ; timestep embedding].

    timestep_emb: [B, D_k]
    obs_features: [B, T_o, D_o] or [B, D] or None (unconditional)
    """
    if obs_features is None:
        return timestep_emb
    return torch.cat([obs_features.flatten(1), timestep_emb], dim=-1)


class FiLM(nn.Module):
    """Channel-wise scale and shift predicted from a conditioning vector.

    Args:
        cond_dim: D_c, size of the conditioning vector.
        channels: C, number of feature channels to modulate.

    forward(x, cond): x [B, C, T] (or [B, C]), cond [B, D_c] -> same shape as x
    """

    def __init__(self, cond_dim, channels):
        super().__init__()
        self.channels = channels
        self.encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * channels))

    def scale_shift(self, cond):
        """gamma, beta: [B, C] each."""
        delta_gamma, beta = self.encoder(cond).chunk(2, dim=-1)
        return 1.0 + delta_gamma, beta

    def forward(self, x, cond):
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        gamma, beta = self.scale_shift(cond)
        extra = [1] * (x.dim() - 2)                       # broadcast over time
        return gamma.view(*gamma.shape, *extra) * x + beta.view(*beta.shape, *extra)
