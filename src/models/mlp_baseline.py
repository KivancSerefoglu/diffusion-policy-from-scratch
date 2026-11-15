"""Deterministic behavior-cloning baseline (project proposal).

Same observation features, horizons and action normalization as the
diffusion policy, but the action sequence is regressed directly:

    A_hat = MLP([obs features of the last T_o steps])        [B, T_p, A]
    L     = || A_hat - A_0 ||^2

This is the "explicit policy with an L2 loss" that Chi et al. (2024) argue
averages over the modes of multimodal demonstrations (e.g. pushing the T
from the left or the right), so it isolates the effect of the diffusion
action head. Inference is one network evaluation; the same slice
[T_o - 1, T_o - 1 + T_a) is executed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import executed_action_slice


class MLPPolicy(nn.Module):
    def __init__(self, obs_encoder, action_dim=2, horizon=16, n_obs_steps=2, n_action_steps=8,
                 hidden_dim=1024, depth=4):
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.obs_encoder = obs_encoder
        layers, d = [], n_obs_steps * obs_encoder.out_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden_dim), nn.Mish()]
            d = hidden_dim
        layers.append(nn.Linear(d, horizon * action_dim))
        self.net = nn.Sequential(*layers)
        self.register_buffer("action_min", torch.full((action_dim,), -1.0))
        self.register_buffer("action_max", torch.full((action_dim,), 1.0))

    def set_action_stats(self, stats):
        self.action_min.copy_(torch.as_tensor(stats["min"], dtype=torch.float32))
        self.action_max.copy_(torch.as_tensor(stats["max"], dtype=torch.float32))

    def unnormalize_action(self, a):
        return (a + 1.0) / 2.0 * (self.action_max - self.action_min) + self.action_min

    def forward(self, batch):
        cond = self.obs_encoder(batch)[:, :self.n_obs_steps].flatten(1)
        return self.net(cond).view(-1, self.horizon, self.action_dim)

    def compute_loss(self, batch, generator=None):
        return F.mse_loss(self(batch), batch["action"])

    def make_sampler(self, num_inference_steps=None):
        return None  # no iterative sampling

    @torch.no_grad()
    def predict_action(self, batch, sampler=None, generator=None):
        a = self(batch).clamp(-1.0, 1.0)
        a_px = self.unnormalize_action(a)
        return {"action_pred_norm": a, "action_pred": a_px,
                "action": a_px[:, executed_action_slice(self.n_obs_steps, self.n_action_steps)]}
