"""Unit tests for models/unet1d.py.

Run from the repo root:  pytest src/tests/test_unet.py -v
"""

import pytest
import torch

from diffusion.ddpm import DDPMScheduler
from models.unet1d import ConditionalResidualBlock1D, ConditionalUnet1D, Downsample1d, Upsample1d
from test_scheduler import DEVICES

B, TP, ACT, TO, OBS = 4, 16, 2, 2, 20
SMALL = dict(step_embed_dim=32, down_dims=(32, 64, 128))


def small_unet(seed=0, **kw):
    torch.manual_seed(seed)
    return ConditionalUnet1D(ACT, TO * OBS, **{**SMALL, **kw})


def inputs(batch=B, horizon=TP, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, horizon, ACT, generator=g),
            torch.randint(0, 100, (batch,), generator=g),
            torch.randn(batch, TO, OBS, generator=g))


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

def test_output_shape_matches_input():
    out = small_unet()(*inputs())
    assert out.shape == (B, TP, ACT) and torch.isfinite(out).all()


def test_paper_size_shape_and_parameter_count():
    """Default (paper) configuration for state-based Push-T."""
    net = ConditionalUnet1D(ACT, TO * OBS)
    n = sum(p.numel() for p in net.parameters())
    assert 50e6 < n < 80e6, f"{n / 1e6:.1f}M parameters"
    with torch.no_grad():
        assert net(*inputs(batch=2)).shape == (2, TP, ACT)


def test_flat_and_sequence_obs_agree():
    net = small_unet()
    a, k, obs = inputs()
    assert torch.equal(net(a, k, obs), net(a, k, obs.flatten(1)))


def test_temporal_dims_through_the_unet():
    """Record [C, T] at every level: 16 -> 8 -> 4 -> 8 -> 16."""
    net = small_unet()
    seen = []
    hooks = [m.register_forward_hook(lambda m, i, o, name=name: seen.append((name, tuple(o.shape[1:]))))
             for name, m in net.named_modules()
             if isinstance(m, (Downsample1d, Upsample1d)) or name in ("mid.1", "down.2.1")]
    net(*inputs())
    for h in hooks:
        h.remove()
    assert seen == [
        ("down.0.2", (32, 8)),     # level 0 features downsampled 16 -> 8
        ("down.1.2", (64, 4)),     # level 1 downsampled 8 -> 4
        ("down.2.1", (128, 4)),    # deepest level, no downsample
        ("mid.1", (128, 4)),       # bottleneck
        ("up.0.2", (64, 8)),       # upsampled 4 -> 8
        ("up.1.2", (32, 16)),      # upsampled 8 -> 16
    ]


@pytest.mark.parametrize("horizon", [8, 16, 32])
def test_other_horizons(horizon):
    assert small_unet()(*inputs(horizon=horizon)).shape == (B, horizon, ACT)


def test_rejects_bad_inputs():
    net = small_unet()
    a, k, obs = inputs()
    with pytest.raises(ValueError):
        net(*inputs(horizon=10))                    # not divisible by 4
    with pytest.raises(ValueError):
        net(a, k, obs[:, :, :10])                   # wrong obs size
    with pytest.raises(ValueError):
        net(torch.randn(B, TP, 3), k, obs)          # wrong action dim


def test_scalar_timestep_is_broadcast():
    net = small_unet()
    a, _, obs = inputs()
    assert torch.equal(net(a, torch.tensor(7), obs), net(a, torch.full((B,), 7), obs))


def test_residual_block_shapes():
    blk = ConditionalResidualBlock1D(2, 32, cond_dim=10)
    assert blk(torch.randn(B, 2, TP), torch.randn(B, 10)).shape == (B, 32, TP)
    same = ConditionalResidualBlock1D(32, 32, cond_dim=10)
    assert isinstance(same.residual, torch.nn.Identity)


# ---------------------------------------------------------------------------
# Conditioning and independence
# ---------------------------------------------------------------------------

def test_output_depends_on_obs_and_timestep():
    net = small_unet()
    a, k, obs = inputs()
    base = net(a, k, obs)
    assert not torch.allclose(base, net(a, k, obs + 0.5))
    assert not torch.allclose(base, net(a, (k + 37) % 100, obs))


def test_samples_are_independent():
    """GroupNorm normalizes per sample, so a batch is processed independently."""
    net = small_unet().eval()
    a, k, obs = inputs()
    full = net(a, k, obs)
    single = torch.cat([net(a[i:i + 1], k[i:i + 1], obs[i:i + 1]) for i in range(B)])
    assert torch.allclose(full, single, atol=1e-5)


# ---------------------------------------------------------------------------
# Backward pass
# ---------------------------------------------------------------------------

def test_backward_reaches_every_parameter_and_input():
    net = small_unet()
    a, k, obs = inputs()
    a.requires_grad_(True)
    obs.requires_grad_(True)
    net(a, k, obs).pow(2).mean().backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    assert a.grad.abs().sum() > 0 and obs.grad.abs().sum() > 0


def test_every_film_layer_gets_gradient():
    net = small_unet()
    net(*inputs()).pow(2).mean().backward()
    films = [(n, m) for n, m in net.named_modules() if n.endswith(".film")]
    assert len(films) == 2 * 3 + 2 + 2 * 2, "one FiLM per residual block"
    for name, film in films:
        g = film.encoder[1].weight.grad
        assert g is not None and g.abs().sum() > 0, name


def test_overfits_a_fixed_batch():
    """Training sanity: the noise-prediction loss on one batch must drop."""
    net = small_unet(step_embed_dim=16, down_dims=(16, 32, 64))
    sched = DDPMScheduler(100)
    a0, _, obs = inputs(batch=16)
    a0 = a0.clamp(-1, 1)
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(a0.shape, generator=g)
    k = sched.sample_timesteps(16, generator=g)
    noisy = sched.add_noise(a0, noise, k)

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    losses = []
    for _ in range(150):
        loss = torch.nn.functional.mse_loss(net(noisy, k, obs), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0], f"{losses[0]:.3f} -> {losses[-1]:.3f}"


@pytest.mark.parametrize("device", DEVICES)
def test_device(device):
    net = small_unet().to(device)
    a, k, obs = (t.to(device) for t in inputs())
    out = net(a, k, obs)
    out.mean().backward()
    assert out.device.type == device and torch.isfinite(out).all()
