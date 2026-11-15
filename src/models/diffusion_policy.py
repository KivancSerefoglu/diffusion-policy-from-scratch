"""Diffusion Policy-C (Chi et al. 2024): a conditional 1D U-Net that denoises
an action sequence given the observation history.

Training (paper Eq. 5): for a demonstration window (O_t, A^0_t),

    k  ~ Uniform{0, ..., K-1},   eps ~ N(0, I)
    A_k = sqrt(ab_k) A^0_t + sqrt(1 - ab_k) eps
    L   = || eps - eps_theta(O_t, A_k, k) ||^2          (mean over B, T_p, A)

Inference: start from A_K ~ N(0, I) and run the DDPM (K steps) or DDIM
(S steps) reverse process with eps_theta conditioned on O_t. The policy
predicts T_p = 16 actions; the T_a = 8 starting at the current step,
indices [T_o - 1, T_o - 1 + T_a), are executed.

Everything inside the network is in normalized [-1, 1] space. The action
min/max are stored as buffers, so a checkpoint is enough to turn predictions
back into Push-T pixel coordinates.

Observations: state-based Push-T uses obs [B, T_o, 20] (9 block keypoints and
the agent position, already normalized by the dataset) directly as features.
An image encoder can be plugged in via `obs_encoder` (next stage); it must map
the observation batch to [B, T_o, D] and expose `out_dim = D`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import executed_action_slice
from diffusion.ddim import DDIMScheduler
from diffusion.ddpm import DDPMScheduler, randn
from models.unet1d import ConditionalUnet1D


class LowdimObsEncoder(nn.Module):
    """Identity encoder: the normalized state vector is the feature."""

    def __init__(self, obs_dim):
        super().__init__()
        self.out_dim = obs_dim

    def forward(self, batch):
        return batch["obs"]


class DiffusionPolicy(nn.Module):
    """
    Args:
        obs_encoder:  module mapping a batch dict to [B, T_o, D] features
        action_dim, horizon (T_p), n_obs_steps (T_o), n_action_steps (T_a)
        num_train_timesteps: K
        unet_kwargs:  passed to ConditionalUnet1D (down_dims, step_embed_dim, ...)
    """

    def __init__(self, obs_encoder, action_dim=2, horizon=16, n_obs_steps=2, n_action_steps=8,
                 num_train_timesteps=100, **unet_kwargs):
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.obs_encoder = obs_encoder
        self.unet = ConditionalUnet1D(action_dim, n_obs_steps * obs_encoder.out_dim, **unet_kwargs)
        self.noise_scheduler = DDPMScheduler(num_train_timesteps)
        # Action normalization (filled by set_action_stats or a checkpoint).
        self.register_buffer("action_min", torch.full((action_dim,), -1.0))
        self.register_buffer("action_max", torch.full((action_dim,), 1.0))

    # ------------------------------------------------------------------

    def set_action_stats(self, stats):
        self.action_min.copy_(torch.as_tensor(stats["min"], dtype=torch.float32))
        self.action_max.copy_(torch.as_tensor(stats["max"], dtype=torch.float32))

    def unnormalize_action(self, a):
        return (a + 1.0) / 2.0 * (self.action_max - self.action_min) + self.action_min

    def encode_obs(self, batch):
        """[B, T_o * D] conditioning features from the first T_o observation steps."""
        return self.obs_encoder(batch)[:, :self.n_obs_steps].flatten(1)

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------

    def compute_loss(self, batch, generator=None):
        """Noise-prediction MSE for one batch of normalized windows."""
        actions = batch["action"]                                   # [B, T_p, A]
        cond = self.encode_obs(batch)
        k = self.noise_scheduler.sample_timesteps(actions.shape[0], device=actions.device,
                                                  generator=generator)
        noise = randn(actions.shape, generator, actions.device)
        noisy = self.noise_scheduler.add_noise(actions, noise, k)
        return F.mse_loss(self.unet(noisy, k, cond), noise)

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------

    def make_sampler(self, num_inference_steps=None):
        """DDPM over all K steps (None or K) or DDIM with fewer steps."""
        K = self.noise_scheduler.num_train_timesteps
        if num_inference_steps is None or num_inference_steps == K:
            return self.noise_scheduler
        return DDIMScheduler(num_inference_steps, self.noise_scheduler)

    @torch.no_grad()
    def predict_action(self, batch, sampler=None, generator=None):
        """Sample an action sequence for each observation in the batch.

        Returns a dict with
            action_pred_norm [B, T_p, A]  normalized, full horizon
            action_pred      [B, T_p, A]  in pixels
            action           [B, T_a, A]  in pixels, the steps to execute
        """
        sampler = sampler or self.noise_scheduler
        cond = self.encode_obs(batch)

        def eps_fn(x, k):
            return self.unet(x, k, cond)

        a = sampler.sample(eps_fn, (cond.shape[0], self.horizon, self.action_dim),
                           device=cond.device, generator=generator)
        a_px = self.unnormalize_action(a)
        return {"action_pred_norm": a,
                "action_pred": a_px,
                "action": a_px[:, executed_action_slice(self.n_obs_steps, self.n_action_steps)]}


def build_lowdim_policy(obs_dim=20, **kwargs):
    return DiffusionPolicy(LowdimObsEncoder(obs_dim), **kwargs)


def build_image_policy(crop_size=84, num_keypoints=32, feature_dim=64, **kwargs):
    """ResNet-18 image encoder + agent position, trained end to end with the U-Net."""
    from models.observation_encoder import ImageObsEncoder
    return DiffusionPolicy(ImageObsEncoder(crop_size, num_keypoints, feature_dim), **kwargs)
