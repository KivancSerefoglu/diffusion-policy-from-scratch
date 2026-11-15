"""DDIM sampler for Diffusion Policy (Song et al. 2021, "Denoising Diffusion
Implicit Models"), written from the equations in the paper.

DDIM reuses a network trained with the DDPM objective: the training loss only
depends on the marginals q(A_k | A_0), which DDIM shares with DDPM. So the same
noise predictions eps_theta(A_k, O, k) drive a shorter, by default
deterministic, reverse process over a subsequence of the K training steps.
Chi et al. use DDIM (100 training steps, 10 inference steps) for their
real-world experiments to reduce latency.

Indexing (same convention as diffusion/ddpm.py): a sample at training index k
(0 <= k < K) has signal level alpha_bar_k. Index -1 means the clean action,
alpha_bar = 1.

Inference timesteps ("trailing" spacing, Lin et al. 2024):

    tau_i = round(K - i * K / S) - 1,   i = 0, ..., S-1
    K=100, S=10 -> 99, 89, 79, ..., 9

The first step is always K-1, the step the sampler's input A_K ~ N(0, I) was
trained for. The usual "leading" spacing (90, 80, ..., 0) would instead start
at alpha_bar_90 (about 0.02), so pure Gaussian input would be fed to the
network at a noise level it was trained to see with some signal left. The
step after the last tau is -1 (alpha_bar = 1), so the sampler ends on a clean
action.

Update from tau to the previous index tau' (Song et al. Eq. 12):

    A0_hat  = (A_tau - sqrt(1 - ab_tau) * eps) / sqrt(ab_tau),   clipped to [-1, 1]
    eps     = (A_tau - sqrt(ab_tau) * A0_hat) / sqrt(1 - ab_tau)  (re-derived after clipping)
    sigma   = eta * sqrt((1 - ab_tau') / (1 - ab_tau)) * sqrt(1 - ab_tau / ab_tau')
    A_tau'  = sqrt(ab_tau') * A0_hat + sqrt(1 - ab_tau' - sigma^2) * eps + sigma * z

eta = 0 (default) is deterministic DDIM. eta = 1 with S = K gives exactly the
DDPM posterior variance and mean (tested in tests/test_ddim.py).
"""

import torch

from diffusion.ddpm import DDPMScheduler, randn


class DDIMScheduler:
    """Deterministic (eta = 0) or stochastic DDIM over the DDPM training schedule.

    Args:
        num_inference_steps: S, number of denoising steps (e.g. 10 or 20).
        train_scheduler:     the DDPMScheduler the model was trained with; its
                             alpha_bar schedule is reused. Built with default
                             arguments (K = 100, squared cosine) when None.
        eta:                 0 = deterministic DDIM, 1 = DDPM-like noise.
        clip_sample:         clip the predicted clean sample to [-1, 1].
    """

    def __init__(self, num_inference_steps=10, train_scheduler=None, eta=0.0, clip_sample=True):
        train_scheduler = train_scheduler or DDPMScheduler()
        K = train_scheduler.num_train_timesteps
        if not 1 <= num_inference_steps <= K:
            raise ValueError(f"num_inference_steps must be in [1, {K}], got {num_inference_steps}")

        self.num_train_timesteps = K
        self.num_inference_steps = num_inference_steps
        self.eta = eta
        self.clip_sample = clip_sample
        self.alpha_bars = train_scheduler.alpha_bars.double()

        steps = torch.round(K - torch.arange(num_inference_steps, dtype=torch.float64)
                            * (K / num_inference_steps)).long() - 1
        self._timesteps = steps.tolist()
        self._prev = dict(zip(self._timesteps, self._timesteps[1:] + [-1]))

    # ------------------------------------------------------------------

    @property
    def timesteps(self):
        """Reverse-process order, e.g. [99, 89, ..., 9] for K = 100, S = 10."""
        return list(self._timesteps)

    def prev_timestep(self, k):
        """Training index the step from k lands on (-1 = clean)."""
        return self._prev[int(k)]

    def _alpha_bar(self, k):
        return self.alpha_bars[k].item() if k >= 0 else 1.0

    def sigma(self, k, k_prev):
        ab, ab_prev = self._alpha_bar(k), self._alpha_bar(k_prev)
        return self.eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)) ** 0.5

    # ------------------------------------------------------------------

    def step(self, eps, k, noisy, generator=None, return_clean=False):
        """One DDIM step from training index k to the previous inference index.

        eps:   network's noise prediction at (noisy, k), same shape as noisy
        k:     current training index, must be one of self.timesteps
        noisy: A_k
        """
        k = int(k)
        k_prev = self.prev_timestep(k)
        ab, ab_prev = self._alpha_bar(k), self._alpha_bar(k_prev)

        clean = (noisy - (1 - ab) ** 0.5 * eps) / ab ** 0.5
        if self.clip_sample:
            clean = clean.clamp(-1.0, 1.0)
            # Keep (clean, eps) consistent with A_k after clipping.
            eps = (noisy - ab ** 0.5 * clean) / (1 - ab) ** 0.5

        sigma = self.sigma(k, k_prev)
        direction = max(1 - ab_prev - sigma ** 2, 0.0) ** 0.5
        prev = ab_prev ** 0.5 * clean + direction * eps
        if sigma > 0:
            prev = prev + sigma * randn(noisy.shape, generator, noisy.device, noisy.dtype)

        return (prev, clean) if return_clean else prev

    @torch.no_grad()
    def sample(self, eps_fn, shape, device=None, generator=None, return_trajectory=False):
        """Run S DDIM steps from A_K ~ N(0, I). Same interface as
        DDPMScheduler.sample: eps_fn(noisy, k) gets k as a [B] long tensor."""
        x = randn(shape, generator, device)
        trajectory = [x] if return_trajectory else None
        for k in self._timesteps:
            k_batch = torch.full((shape[0],), k, device=x.device, dtype=torch.long)
            x = self.step(eps_fn(x, k_batch), k, x, generator=generator)
            if return_trajectory:
                trajectory.append(x)
        return (x, trajectory) if return_trajectory else x


if __name__ == "__main__":
    for s in (10, 20):
        d = DDIMScheduler(s)
        ab = [d._alpha_bar(k) for k in d.timesteps]
        print(f"S={s}: steps {d.timesteps}\n      alpha_bar first={ab[0]:.2e} last={ab[-1]:.4f}")
