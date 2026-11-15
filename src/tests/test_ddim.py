"""Unit tests for diffusion/ddim.py.

Run from the repo root:  pytest src/tests/test_ddim.py -v
"""

import pytest
import torch

from diffusion.ddim import DDIMScheduler
from diffusion.ddpm import DDPMScheduler
from test_scheduler import DEVICES, oracle_eps

K = 100
B, TP, ACT = 8, 16, 2


@pytest.fixture(scope="module")
def ddpm():
    return DDPMScheduler(num_train_timesteps=K)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------
# Timesteps and indexing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("S", [1, 10, 20, 50, 100])
def test_timesteps_valid(ddpm, S):
    d = DDIMScheduler(S, ddpm)
    ts = d.timesteps
    assert len(ts) == S
    assert ts[0] == K - 1, "first step must match the A_K ~ N(0, I) input"
    assert all(a > b for a, b in zip(ts, ts[1:])), "strictly decreasing, no repeats"
    assert all(0 <= t < K for t in ts)
    # Each step lands on the next inference step; the last lands on clean (-1).
    assert [d.prev_timestep(t) for t in ts] == ts[1:] + [-1]


def test_timesteps_10_and_20(ddpm):
    assert DDIMScheduler(10, ddpm).timesteps == list(range(99, 0, -10))
    assert DDIMScheduler(20, ddpm).timesteps == list(range(99, 0, -5))


def test_full_steps_visit_every_training_index(ddpm):
    assert DDIMScheduler(K, ddpm).timesteps == ddpm.timesteps


def test_invalid_step_counts(ddpm):
    for S in (0, K + 1):
        with pytest.raises(ValueError):
            DDIMScheduler(S, ddpm)


def test_shares_training_schedule(ddpm):
    d = DDIMScheduler(10, ddpm)
    assert torch.allclose(d.alpha_bars.float(), ddpm.alpha_bars)


# ---------------------------------------------------------------------------
# The update rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("S", [10, 20])
def test_true_noise_moves_along_the_forward_marginal(ddpm, S):
    """Deterministic DDIM with the true eps maps add_noise(x0, eps, k) to
    add_noise(x0, eps, k_prev): it keeps the same noise and raises the signal."""
    d = DDIMScheduler(S, ddpm)
    x0 = torch.rand(B, TP, ACT) * 2 - 1
    eps = torch.randn(B, TP, ACT, generator=gen())
    for k in d.timesteps[1:]:  # at k = 99 x0 recovery is ill-conditioned in float32
        k_prev = d.prev_timestep(k)
        out = d.step(eps, k, ddpm.add_noise(x0, eps, k))
        expected = x0 if k_prev < 0 else ddpm.add_noise(x0, eps, k_prev)
        assert torch.allclose(out, expected, atol=1e-4), k


def test_deterministic_by_default(ddpm):
    d = DDIMScheduler(10, ddpm)
    assert d.eta == 0
    xk, eps = torch.randn(B, TP, ACT), torch.randn(B, TP, ACT)
    assert torch.equal(d.step(eps, 49, xk, generator=gen(1)), d.step(eps, 49, xk, generator=gen(2)))
    target = torch.zeros(1, TP, ACT)
    a = d.sample(oracle_eps(ddpm, target), (4, TP, ACT), generator=gen(5))
    b = d.sample(oracle_eps(ddpm, target), (4, TP, ACT), generator=gen(5))
    assert torch.equal(a, b)


def test_eta_one_full_steps_equals_ddpm(ddpm):
    """With S = K and eta = 1, sigma^2 is the DDPM posterior variance and the
    deterministic part is the DDPM posterior mean."""
    d = DDIMScheduler(K, ddpm, eta=1.0)
    for k in range(1, K):
        sigma2 = d.sigma(k, k - 1) ** 2
        assert abs(sigma2 - ddpm.posterior_variance[k].item()) < 1e-6 * max(1, sigma2), k

    d_mean = DDIMScheduler(K, ddpm, eta=1.0, clip_sample=False)
    ddpm_noclip = DDPMScheduler(K, clip_sample=False)
    xk, eps = torch.randn(B, TP, ACT), torch.randn(B, TP, ACT)
    for k in (1, 30, 70, 98):
        sigma = d_mean.sigma(k, k - 1)
        z = torch.randn(B, TP, ACT, generator=gen(k))
        ddim_mean = d_mean.step(eps, k, xk, generator=gen(k)) - sigma * z
        ddpm_mean = ddpm_noclip.posterior_mean(ddpm_noclip.predict_clean(xk, eps, k), xk, k)
        assert torch.allclose(ddim_mean, ddpm_mean, atol=1e-4), k


def test_stochastic_eta_adds_noise(ddpm):
    d = DDIMScheduler(10, ddpm, eta=1.0)
    xk, eps = torch.randn(B, TP, ACT), torch.randn(B, TP, ACT)
    assert not torch.equal(d.step(eps, 49, xk, generator=gen(1)), d.step(eps, 49, xk, generator=gen(2)))
    assert torch.equal(d.step(eps, 49, xk, generator=gen(3)), d.step(eps, 49, xk, generator=gen(3)))
    # The last step lands on clean actions: sigma = 0, no noise.
    assert d.sigma(9, -1) == 0


def test_clipping(ddpm):
    d = DDIMScheduler(10, ddpm)
    xk, eps = torch.randn(B, TP, ACT) * 5, torch.randn(B, TP, ACT) * 5
    _, clean = d.step(eps, 49, xk, return_clean=True)
    assert clean.min() >= -1 and clean.max() <= 1
    final = d.step(eps, 9, xk)
    assert final.min() >= -1 - 1e-6 and final.max() <= 1 + 1e-6


def test_rejects_step_not_in_schedule(ddpm):
    with pytest.raises(KeyError):
        DDIMScheduler(10, ddpm).step(torch.zeros(1, 2), 50, torch.zeros(1, 2))


# ---------------------------------------------------------------------------
# Full sampling with the analytic denoiser from test_scheduler.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("S", [10, 20])
def test_sampling_single_mode_converges(ddpm, S):
    target = torch.linspace(-0.8, 0.8, TP * ACT).view(1, TP, ACT)
    out = DDIMScheduler(S, ddpm).sample(oracle_eps(ddpm, target), (16, TP, ACT), generator=gen())
    assert torch.allclose(out, target.expand_as(out), atol=1e-3)


@pytest.mark.parametrize("S", [10, 20])
def test_sampling_two_modes_is_multimodal(ddpm, S):
    """Deterministic sampling is still multimodal: the random A_K decides the mode."""
    left, right = torch.full((1, TP, ACT), -0.5), torch.full((1, TP, ACT), 0.5)
    out = DDIMScheduler(S, ddpm).sample(oracle_eps(ddpm, torch.cat([left, right])),
                                        (400, TP, ACT), generator=gen())
    dist_left = (out - left).abs().amax(dim=(1, 2))
    dist_right = (out - right).abs().amax(dim=(1, 2))
    assert torch.all(torch.minimum(dist_left, dist_right) < 1e-2)
    frac_right = (dist_right < dist_left).float().mean().item()
    assert 0.4 < frac_right < 0.6, frac_right


def test_trajectory_and_eps_calls(ddpm):
    calls = []
    eps_fn = oracle_eps(ddpm, torch.zeros(1, TP, ACT))

    def counting(x, k):
        calls.append(int(k[0]))
        assert k.shape == (2,) and k.dtype == torch.long
        return eps_fn(x, k)

    d = DDIMScheduler(10, ddpm)
    _, traj = d.sample(counting, (2, TP, ACT), generator=gen(), return_trajectory=True)
    assert calls == d.timesteps, "one network call per inference step, at the right k"
    assert len(traj) == 11


@pytest.mark.parametrize("device", DEVICES)
def test_device_compatibility(ddpm, device):
    target = torch.linspace(-0.5, 0.5, TP * ACT).view(1, TP, ACT)
    d = DDIMScheduler(10, ddpm)
    out_dev = d.sample(oracle_eps(ddpm, target.to(device)), (4, TP, ACT), device=device, generator=gen(7))
    out_cpu = d.sample(oracle_eps(ddpm, target), (4, TP, ACT), generator=gen(7))
    assert out_dev.device.type == device
    assert torch.allclose(out_dev.cpu(), out_cpu, atol=1e-4)
