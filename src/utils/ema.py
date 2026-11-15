"""Exponential moving average of model weights.

Chi et al. (2024) evaluate an EMA copy of the network (an ablation in the
proposal). After every optimizer step:

    theta_ema <- d_t * theta_ema + (1 - d_t) * theta

with a warm-up on the decay so the average is not dominated by the random
initialization early in training (own choice; the paper does not give the
EMA schedule):

    d_t = min(max_decay, (1 + t) / (10 + t))

(t = number of updates so far; d_0 = 0.1, d_1000 ~ 0.991, capped at
max_decay = 0.9999, i.e. an averaging window of ~10k steps).
Buffers (e.g. normalization stats) are copied, not averaged.
"""

import copy

import torch


class EMA:
    def __init__(self, model, max_decay=0.9999):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.max_decay = max_decay
        self.num_updates = 0

    def decay(self):
        t = self.num_updates
        return min(self.max_decay, (1 + t) / (10 + t))

    @torch.no_grad()
    def update(self, model):
        d = self.decay()
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p.detach(), alpha=1 - d)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b)
        self.num_updates += 1

    def state_dict(self):
        return {"model": self.model.state_dict(), "num_updates": self.num_updates,
                "max_decay": self.max_decay}

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.num_updates = state["num_updates"]
        self.max_decay = state["max_decay"]
