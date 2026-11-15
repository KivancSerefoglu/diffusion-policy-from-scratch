"""DDPM noise scheduler for Diffusion Policy, written from the equations in
Ho et al. (2020), Nichol & Dhariwal (2021) and Chi et al. (2024).

Notation (paper uses k for the diffusion iteration, K = num_train_timesteps):

    beta_k        noise added at step k
    alpha_k       = 1 - beta_k
    alpha_bar_k   = prod_{i<=k} alpha_i   (cumulative signal retention)

Forward process (training, paper Eq. 5):

    A_k = sqrt(alpha_bar_k) * A_0 + sqrt(1 - alpha_bar_k) * eps,  eps ~ N(0, I)

Reverse process (sampling, paper Eq. 4). The network predicts eps; we turn it
into an estimate of the clean sample, clip it to the normalized action range
[-1, 1] (paper App. A.1), then take the mean of the Gaussian posterior
q(A_{k-1} | A_k, A_0):

    A0_hat  = (A_k - sqrt(1 - alpha_bar_k) * eps_hat) / sqrt(alpha_bar_k)
    mean    = c0_k * A0_hat + ck_k * A_k
        c0_k = sqrt(alpha_bar_{k-1}) * beta_k / (1 - alpha_bar_k)
        ck_k = sqrt(alpha_k) * (1 - alpha_bar_{k-1}) / (1 - alpha_bar_k)
    var     = beta_tilde_k = beta_k * (1 - alpha_bar_{k-1}) / (1 - alpha_bar_k)
    A_{k-1} = mean + sqrt(var) * z,   z ~ N(0, I), no noise at k = 0

Without clipping, this mean equals the familiar
(A_k - beta_k / sqrt(1 - alpha_bar_k) * eps_hat) / sqrt(alpha_k), i.e. the
alpha / gamma form of paper Eq. 1 with alpha = 1/sqrt(alpha_k) and
gamma = beta_k / sqrt(1 - alpha_bar_k).

Design choice: the variance is the fixed posterior variance beta_tilde
(Ho et al.). iDDPM's learned variance is not used; the paper only states that
the squared-cosine schedule from iDDPM worked best (Sec. 3.3).
"""

import math
import numbers

import torch


def randn(shape, generator=None, device=None, dtype=torch.float32):
    """Gaussian noise drawn on the generator's device, then moved.

    A seeded CPU generator therefore gives the same samples on CPU, CUDA and
    MPS (torch.randn refuses a CPU generator with device="mps").
    """
    gen_device = generator.device if generator is not None else device
    return torch.randn(shape, generator=generator, device=gen_device, dtype=dtype).to(device)


def squared_cosine_alpha_bars(num_steps, s=0.008):
    """alpha_bar(t) = cos^2(((t + s) / (1 + s)) * pi / 2), normalized to 1 at
    t = 0 (Nichol & Dhariwal 2021, Eq. 17). Returns num_steps + 1 values for
    t = 0, 1/K, ..., 1 in float64."""
    t = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return f / f[0]


class DDPMScheduler:
    """Squared-cosine DDPM scheduler over tensors of shape [B, ...].

    Args:
        num_train_timesteps: K, number of diffusion steps (paper: 100).
        s:                   small offset of the cosine schedule.
        max_beta:            upper clamp on beta, avoids a singular last step.
        clip_sample:         clip the predicted clean sample to [-1, 1].
    """

    def __init__(self, num_train_timesteps=100, s=0.008, max_beta=0.999, clip_sample=True):
        self.num_train_timesteps = num_train_timesteps
        self.clip_sample = clip_sample

        # Schedule is defined on cumulative alphas; convert to per-step betas.
        f = squared_cosine_alpha_bars(num_train_timesteps, s)
        betas = (1.0 - f[1:] / f[:-1]).clamp(max=max_beta)

        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bars[:-1]])

        # Everything is computed in float64, then stored in float32.
        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alpha_bars = alpha_bars.float()
        self.alpha_bars_prev = alpha_bars_prev.float()

        self.sqrt_alpha_bars = alpha_bars.sqrt().float()
        self.sqrt_one_minus_alpha_bars = (1.0 - alpha_bars).sqrt().float()

        # Posterior q(A_{k-1} | A_k, A_0).
        self.posterior_coef_x0 = (alpha_bars_prev.sqrt() * betas / (1.0 - alpha_bars)).float()
        self.posterior_coef_xk = (alphas.sqrt() * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)).float()
        self.posterior_variance = (betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)).float()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _gather(values, k, like):
        """values[k] reshaped to broadcast against `like` ([B, ...]).

        k may be an integer (python or numpy; same step for the whole batch)
        or a [B] tensor. For an integer k a python float is returned, so the
        sampling loop does no host-to-device copies.
        """
        if isinstance(k, numbers.Integral):
            return values[int(k)].item()
        values = values.to(like.device)
        k = k.to(like.device).long()
        return values[k].to(like.dtype).view(-1, *([1] * (like.dim() - 1)))

    @property
    def timesteps(self):
        """Reverse-process order: K-1, K-2, ..., 0."""
        return list(range(self.num_train_timesteps - 1, -1, -1))

    def sample_timesteps(self, batch_size, device=None, generator=None):
        """Uniform random k in [0, K) for training."""
        gen_device = generator.device if generator is not None else device
        return torch.randint(0, self.num_train_timesteps, (batch_size,),
                             device=gen_device, generator=generator).to(device)

    # ------------------------------------------------------------------
    # forward process
    # ------------------------------------------------------------------

    def add_noise(self, clean, noise, k):
        """A_k = sqrt(alpha_bar_k) A_0 + sqrt(1 - alpha_bar_k) eps.

        clean, noise: [B, ...] (e.g. [B, T_p, action_dim]); k: [B] or int.
        """
        a = self._gather(self.sqrt_alpha_bars, k, clean)
        b = self._gather(self.sqrt_one_minus_alpha_bars, k, clean)
        return a * clean + b * noise

    # ------------------------------------------------------------------
    # reverse process
    # ------------------------------------------------------------------

    def predict_clean(self, noisy, eps, k):
        """A0_hat from A_k and a noise prediction, before clipping."""
        a = self._gather(self.sqrt_alpha_bars, k, noisy)
        b = self._gather(self.sqrt_one_minus_alpha_bars, k, noisy)
        return (noisy - b * eps) / a

    def posterior_mean(self, clean, noisy, k):
        """Mean of q(A_{k-1} | A_k, A_0)."""
        c0 = self._gather(self.posterior_coef_x0, k, noisy)
        ck = self._gather(self.posterior_coef_xk, k, noisy)
        return c0 * clean + ck * noisy

    def step(self, eps, k, noisy, generator=None, return_clean=False):
        """One reverse step A_k -> A_{k-1}.

        eps:       predicted noise, same shape as noisy
        k:         int, current step (counts down from K-1 to 0)
        noisy:     A_k
        generator: optional torch.Generator for reproducible sampling
        """
        k = int(k)
        clean = self.predict_clean(noisy, eps, k)
        if self.clip_sample:
            clean = clean.clamp(-1.0, 1.0)

        mean = self.posterior_mean(clean, noisy, k)
        if k > 0:
            var = self._gather(self.posterior_variance, k, noisy)
            z = randn(noisy.shape, generator, noisy.device, noisy.dtype)
            prev = mean + var ** 0.5 * z
        else:
            prev = mean  # at k = 0 the posterior mean equals the clipped A0_hat

        return (prev, clean) if return_clean else prev

    @torch.no_grad()
    def sample(self, eps_fn, shape, device=None, generator=None, return_trajectory=False):
        """Run the full reverse process from A_K ~ N(0, I).

        eps_fn(noisy, k) -> predicted noise. k is passed as a [B] long tensor
        so the same function works for training and sampling. Observation
        conditioning is closed over by eps_fn.
        """
        x = randn(shape, generator, device)
        trajectory = [x] if return_trajectory else None
        for k in self.timesteps:
            k_batch = torch.full((shape[0],), k, device=x.device, dtype=torch.long)
            x = self.step(eps_fn(x, k_batch), k, x, generator=generator)
            if return_trajectory:
                trajectory.append(x)
        return (x, trajectory) if return_trajectory else x


if __name__ == "__main__":
    scheduler = DDPMScheduler(num_train_timesteps=100)
    ab = scheduler.alpha_bars
    print(f"K={scheduler.num_train_timesteps}  alpha_bar[0]={ab[0]:.5f}  "
          f"alpha_bar[49]={ab[49]:.4f}  alpha_bar[-1]={ab[-1]:.2e}")
    print(f"beta range [{scheduler.betas.min():.2e}, {scheduler.betas.max():.3f}]")
