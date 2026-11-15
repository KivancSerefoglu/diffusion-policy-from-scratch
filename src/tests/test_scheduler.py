"""Unit tests for diffusion/ddpm.py.

Run from the repo root:  pytest src/tests/test_scheduler.py -v
"""

import pytest
import torch

from diffusion.ddpm import DDPMScheduler, squared_cosine_alpha_bars

K = 100
B, TP, ACT = 8, 16, 2


@pytest.fixture
def sched():
    return DDPMScheduler(num_train_timesteps=K)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------
# Noise schedule properties
# ---------------------------------------------------------------------------

def test_schedule_lengths(sched):
    for name in ("betas", "alphas", "alpha_bars", "alpha_bars_prev", "posterior_variance"):
        assert getattr(sched, name).shape == (K,), name


def test_betas_valid(sched):
    assert torch.all(sched.betas > 0)
    assert torch.all(sched.betas <= 0.999)
    assert torch.allclose(sched.alphas, 1 - sched.betas)


def test_alpha_bars_monotone_and_bounded(sched):
    ab = sched.alpha_bars
    assert torch.all(ab[1:] < ab[:-1]), "alpha_bar must strictly decrease"
    assert ab[0] > 0.999, "almost no noise at the first step"
    assert ab[-1] < 1e-3, "almost pure noise at the last step"
    assert torch.allclose(ab, torch.cumprod(sched.alphas, 0), rtol=1e-5)


def test_alpha_bars_follow_squared_cosine(sched):
    """Up to the beta clamp at the very end, alpha_bar_k = f(k+1) / f(0)."""
    f = squared_cosine_alpha_bars(K)
    assert torch.allclose(sched.alpha_bars[:-1].double(), f[1:-1], rtol=1e-4)


def test_posterior_variance_bounds(sched):
    pv = sched.posterior_variance
    assert pv[0] == 0, "no noise is added on the last reverse step"
    assert torch.all(pv[1:] > 0)
    assert torch.all(pv <= sched.betas + 1e-7), "beta_tilde <= beta"


# ---------------------------------------------------------------------------
# Forward process
# ---------------------------------------------------------------------------

def test_add_noise_shape_and_finite(sched):
    x0 = torch.rand(B, TP, ACT) * 2 - 1
    noise = torch.randn(B, TP, ACT)
    k = torch.randint(0, K, (B,))
    xk = sched.add_noise(x0, noise, k)
    assert xk.shape == x0.shape
    assert torch.isfinite(xk).all()


def test_add_noise_matches_formula_per_sample(sched):
    x0 = torch.rand(B, TP, ACT) * 2 - 1
    noise = torch.randn(B, TP, ACT)
    k = torch.tensor([0, 5, 20, 40, 60, 80, 95, 99])
    xk = sched.add_noise(x0, noise, k)
    for i in range(B):
        ab = sched.alpha_bars[k[i]]
        expected = ab.sqrt() * x0[i] + (1 - ab).sqrt() * noise[i]
        assert torch.allclose(xk[i], expected, atol=1e-6)


def test_add_noise_extremes(sched):
    """k=0 is almost clean; k=K-1 is almost pure N(0, I) noise."""
    x0 = torch.full((4096, TP, ACT), 0.7)
    noise = torch.randn(x0.shape, generator=gen())
    first = sched.add_noise(x0, noise, torch.zeros(4096, dtype=torch.long))
    last = sched.add_noise(x0, noise, torch.full((4096,), K - 1))
    # Noise std at k=0 is sqrt(1 - alpha_bar_0) ~= 0.025.
    assert abs((first - x0).std().item() - (1 - sched.alpha_bars[0]).sqrt().item()) < 2e-3
    assert abs(last.mean().item()) < 0.03
    assert abs(last.std().item() - 1.0) < 0.02


def test_int_and_tensor_timestep_agree(sched):
    x0, noise = torch.randn(B, TP, ACT), torch.randn(B, TP, ACT)
    a = sched.add_noise(x0, noise, 37)
    b = sched.add_noise(x0, noise, torch.full((B,), 37))
    assert torch.allclose(a, b)


# ---------------------------------------------------------------------------
# Reverse process
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 10, 50, 99])
def test_true_noise_recovers_clean(sched, k):
    x0 = torch.rand(B, TP, ACT) * 2 - 1
    noise = torch.randn(B, TP, ACT)
    xk = sched.add_noise(x0, noise, k)
    # x0_hat divides by sqrt(alpha_bar_k), which is ~5e-4 at k = 99, so float32
    # rounding error is amplified; tolerance scales with that factor.
    tol = 1e-5 / sched.sqrt_alpha_bars[k].item()
    assert torch.allclose(sched.predict_clean(xk, noise, k), x0, atol=tol)


def test_mean_matches_epsilon_form_without_clipping():
    """Posterior mean from (x0_hat, x_k) == (x_k - beta/sqrt(1-ab) eps)/sqrt(alpha)."""
    s = DDPMScheduler(K, clip_sample=False)
    xk, eps = torch.randn(B, TP, ACT), torch.randn(B, TP, ACT)
    for k in (1, 30, 99):
        mean = s.posterior_mean(s.predict_clean(xk, eps, k), xk, k)
        eps_form = (xk - s.betas[k] / (1 - s.alpha_bars[k]).sqrt() * eps) / s.alphas[k].sqrt()
        assert torch.allclose(mean, eps_form, atol=1e-4), k


def test_step_shape_finite_and_k0_deterministic(sched):
    x0 = torch.rand(B, TP, ACT) * 2 - 1
    noise = torch.randn(B, TP, ACT)
    x1 = sched.add_noise(x0, noise, 0)
    out_a = sched.step(noise, 0, x1, generator=gen(1))
    out_b = sched.step(noise, 0, x1, generator=gen(2))
    assert out_a.shape == x0.shape and torch.isfinite(out_a).all()
    assert torch.equal(out_a, out_b), "k = 0 adds no noise"
    assert torch.allclose(out_a, x0, atol=1e-4), "true noise at k = 0 gives back x0"


def test_step_noise_has_posterior_variance(sched):
    k = 40
    xk = torch.zeros(20000, 1, 1)
    eps = torch.zeros_like(xk)
    out = sched.step(eps, k, xk, generator=gen())
    mean = sched.posterior_mean(sched.predict_clean(xk, eps, k).clamp(-1, 1), xk, k)
    rel_err = abs((out - mean).var().item() / sched.posterior_variance[k].item() - 1)
    assert rel_err < 0.05


def test_clipping_keeps_x0_hat_in_range(sched):
    xk = torch.randn(B, TP, ACT) * 5
    eps = torch.randn(B, TP, ACT) * 5
    _, clean = sched.step(eps, 50, xk, generator=gen(), return_clean=True)
    assert clean.min() >= -1 and clean.max() <= 1
    final = sched.step(eps, 0, xk)
    assert final.min() >= -1 - 1e-6 and final.max() <= 1 + 1e-6


def test_step_is_reproducible_with_generator(sched):
    xk, eps = torch.randn(B, TP, ACT), torch.randn(B, TP, ACT)
    assert torch.equal(sched.step(eps, 10, xk, generator=gen(3)),
                       sched.step(eps, 10, xk, generator=gen(3)))


# ---------------------------------------------------------------------------
# Full sampling with an exact (analytic) denoiser
# ---------------------------------------------------------------------------

def oracle_eps(sched, modes):
    """Optimal noise predictor when the data is a mixture of point masses.

    p(x0) = mean_i delta(x0 - mu_i). Then
        p(mu_i | x_k) ~ exp(-|x_k - sqrt(ab) mu_i|^2 / (2 (1 - ab)))
        E[x0 | x_k]   = sum_i p(mu_i | x_k) mu_i
        eps*          = (x_k - sqrt(ab) E[x0 | x_k]) / sqrt(1 - ab)
    """
    modes = modes.flatten(1)  # [M, D]

    def eps_fn(x, k):
        ab = sched.alpha_bars[k[0]]
        flat = x.flatten(1)
        d2 = torch.cdist(flat, ab.sqrt() * modes) ** 2          # [B, M]
        w = torch.softmax(-d2 / (2 * (1 - ab)), dim=1)
        x0_hat = (w @ modes).view_as(x)
        return (x - ab.sqrt() * x0_hat) / (1 - ab).sqrt()

    return eps_fn


def test_sampling_single_mode_converges(sched):
    target = torch.linspace(-0.8, 0.8, TP * ACT).view(1, TP, ACT)
    out = sched.sample(oracle_eps(sched, target), (16, TP, ACT), generator=gen())
    assert torch.allclose(out, target.expand_as(out), atol=1e-3)


def test_sampling_two_modes_is_multimodal(sched):
    """Like the left/right Push-T approach (paper Fig. 3): samples must land on
    one of the two modes, not on their average, and both modes must appear."""
    left = torch.full((1, TP, ACT), -0.5)
    right = torch.full((1, TP, ACT), 0.5)
    out = sched.sample(oracle_eps(sched, torch.cat([left, right])), (400, TP, ACT), generator=gen())
    dist_left = (out - left).abs().amax(dim=(1, 2))
    dist_right = (out - right).abs().amax(dim=(1, 2))
    assert torch.all(torch.minimum(dist_left, dist_right) < 1e-2), "every sample commits to a mode"
    frac_right = (dist_right < dist_left).float().mean().item()
    assert 0.4 < frac_right < 0.6, f"modes should be balanced, got {frac_right:.2f}"


def test_sample_trajectory_length(sched):
    target = torch.zeros(1, TP, ACT)
    _, traj = sched.sample(oracle_eps(sched, target), (2, TP, ACT), generator=gen(),
                           return_trajectory=True)
    assert len(traj) == K + 1


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")


@pytest.mark.parametrize("device", DEVICES)
def test_device_compatibility(sched, device):
    x0 = torch.rand(B, TP, ACT, device=device) * 2 - 1
    noise = torch.randn(B, TP, ACT, device=device)
    k = torch.randint(0, K, (B,), device=device)
    xk = sched.add_noise(x0, noise, k)
    assert xk.device.type == device
    out = sched.step(noise, 25, xk)
    assert out.device.type == device and torch.isfinite(out).all()
    cpu = sched.add_noise(x0.cpu(), noise.cpu(), k.cpu())
    assert torch.allclose(xk.cpu(), cpu, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_seeded_sampling_matches_across_devices(sched, device):
    """A seeded CPU generator gives the same samples on every device, and numpy
    integer steps (e.g. from a DDIM timestep array) are accepted."""
    target = torch.linspace(-0.5, 0.5, TP * ACT).view(1, TP, ACT)
    eps_fn = oracle_eps(sched, target.to(device))
    out_dev = sched.sample(eps_fn, (4, TP, ACT), device=device, generator=gen(7))
    out_cpu = sched.sample(oracle_eps(sched, target), (4, TP, ACT), generator=gen(7))
    assert out_dev.device.type == device
    assert torch.allclose(out_dev.cpu(), out_cpu, atol=1e-4)
    k = sched.sample_timesteps(B, device=device, generator=gen())
    assert k.device.type == device and k.min() >= 0 and k.max() < K
    import numpy as np
    xk = torch.randn(B, TP, ACT, device=device)
    assert torch.equal(sched.step(xk, np.int64(0), xk), sched.step(xk, 0, xk))
