"""Unit tests for models/timestep_embedding.py and models/film.py.

Run from the repo root:  pytest src/tests/test_film.py -v
"""

import math

import pytest
import torch
import torch.nn as nn

from models.film import FiLM, film_condition
from models.timestep_embedding import DiffusionStepEncoder, SinusoidalTimestepEmbedding
from test_scheduler import DEVICES

B, C, T = 4, 32, 16
TO, OBS_DIM, K_DIM = 2, 20, 64
COND_DIM = TO * OBS_DIM + K_DIM


# ---------------------------------------------------------------------------
# Sinusoidal timestep embedding
# ---------------------------------------------------------------------------

def test_embedding_shape_and_range():
    emb = SinusoidalTimestepEmbedding(K_DIM)(torch.arange(100))
    assert emb.shape == (100, K_DIM)
    assert emb.abs().max() <= 1.0


def test_embedding_matches_formula():
    dim, k = 8, torch.tensor([0, 7, 99])
    emb = SinusoidalTimestepEmbedding(dim)(k)
    for row, kk in zip(emb, k.tolist()):
        freqs = [math.exp(-math.log(10000) * i / (dim // 2 - 1)) for i in range(dim // 2)]
        expected = [math.sin(kk * f) for f in freqs] + [math.cos(kk * f) for f in freqs]
        assert torch.allclose(row, torch.tensor(expected), atol=1e-5)


def test_embedding_k0_and_unit_norm_pairs():
    emb = SinusoidalTimestepEmbedding(K_DIM)(torch.arange(100))
    half = K_DIM // 2
    assert torch.equal(emb[0, :half], torch.zeros(half)) and torch.equal(emb[0, half:], torch.ones(half))
    # sin^2 + cos^2 = 1 for every frequency, so every embedding has norm sqrt(dim/2).
    assert torch.allclose(emb.norm(dim=1), torch.full((100,), math.sqrt(half)), atol=1e-4)


def test_embedding_distinguishes_every_step():
    emb = SinusoidalTimestepEmbedding(K_DIM)(torch.arange(100))
    d = torch.cdist(emb, emb) + torch.eye(100) * 1e9
    assert d.min() > 0.1, "neighbouring steps must map to different codes"


def test_embedding_input_types():
    e = SinusoidalTimestepEmbedding(K_DIM)
    assert torch.allclose(e(torch.tensor([5, 9])), e(torch.tensor([5.0, 9.0])))
    assert e(torch.tensor(5)).shape == (1, K_DIM)


def test_embedding_rejects_bad_dim():
    for dim in (2, 63):
        with pytest.raises(ValueError):
            SinusoidalTimestepEmbedding(dim)


def test_embedding_has_no_parameters_and_moves_with_module():
    e = SinusoidalTimestepEmbedding(K_DIM)
    assert len(list(e.parameters())) == 0
    assert "freqs" not in e.state_dict(), "fixed buffer, not saved in checkpoints"


def test_step_encoder_shape_and_grad():
    enc = DiffusionStepEncoder(K_DIM)
    out = enc(torch.randint(0, 100, (B,)))
    assert out.shape == (B, K_DIM)
    out.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())


# ---------------------------------------------------------------------------
# FiLM
# ---------------------------------------------------------------------------

def make_film(seed=0):
    torch.manual_seed(seed)
    return FiLM(COND_DIM, C)


def test_film_condition_concatenates_obs_and_step():
    k_emb, obs = torch.randn(B, K_DIM), torch.randn(B, TO, OBS_DIM)
    c = film_condition(k_emb, obs)
    assert c.shape == (B, COND_DIM)
    assert torch.equal(c[:, :TO * OBS_DIM], obs.flatten(1)) and torch.equal(c[:, TO * OBS_DIM:], k_emb)
    assert film_condition(k_emb) is k_emb


def test_film_matches_formula_and_broadcasts_over_time():
    film = make_film()
    x, cond = torch.randn(B, C, T), torch.randn(B, COND_DIM)
    y = film(x, cond)
    gamma, beta = film.scale_shift(cond)
    assert y.shape == x.shape and gamma.shape == beta.shape == (B, C)
    for t in range(T):  # the same gamma, beta at every time step
        assert torch.allclose(y[:, :, t], gamma * x[:, :, t] + beta, atol=1e-6)


def test_film_is_channel_wise():
    """Output channel c depends only on input channel c (no channel mixing)."""
    film = make_film()
    x, cond = torch.randn(B, C, T, requires_grad=True), torch.randn(B, COND_DIM)
    film(x, cond)[:, 3].sum().backward()
    others = torch.ones(C, dtype=torch.bool)
    others[3] = False
    assert torch.all(x.grad[:, others] == 0) and torch.all(x.grad[:, 3] != 0)


def test_film_conditions_per_sample():
    """Each sample's output depends only on its own conditioning vector."""
    film = make_film()
    x, cond = torch.randn(B, C, T), torch.randn(B, COND_DIM)
    cond2 = cond.clone()
    cond2[1] += 1.0
    y, y2 = film(x, cond), film(x, cond2)
    assert torch.equal(y[[0, 2, 3]], y2[[0, 2, 3]]) and not torch.allclose(y[1], y2[1])


def test_film_identity_when_projection_is_zero():
    film = make_film()
    nn.init.zeros_(film.encoder[1].weight)
    nn.init.zeros_(film.encoder[1].bias)
    x = torch.randn(B, C, T)
    assert torch.equal(film(x, torch.randn(B, COND_DIM)), x)


def test_film_accepts_unbatched_time_and_checks_channels():
    film = make_film()
    assert film(torch.randn(B, C), torch.randn(B, COND_DIM)).shape == (B, C)
    with pytest.raises(ValueError):
        film(torch.randn(B, C + 1, T), torch.randn(B, COND_DIM))


def test_film_gradients_reach_input_condition_and_params():
    film = make_film()
    x = torch.randn(B, C, T, requires_grad=True)
    cond = torch.randn(B, COND_DIM, requires_grad=True)
    film(x, cond).pow(2).mean().backward()
    for name, g in (("x", x.grad), ("cond", cond.grad),
                    *((n, p.grad) for n, p in film.named_parameters())):
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


def test_film_gradcheck():
    """Analytic gradients match finite differences (float64)."""
    film = make_film().double()
    x = torch.randn(2, C, 5, dtype=torch.float64, requires_grad=True)
    cond = torch.randn(2, COND_DIM, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(film, (x, cond), eps=1e-6, atol=1e-5)


# ---------------------------------------------------------------------------
# Use inside a conditional convolutional residual block
# ---------------------------------------------------------------------------

class TinyConditionalResBlock(nn.Module):
    """conv -> GroupNorm -> Mish -> FiLM -> conv -> GroupNorm -> Mish, plus skip.
    Mirrors how the 1D U-Net (next stage) will use FiLM."""

    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(c_in, c_out, 5, padding=2), nn.GroupNorm(8, c_out), nn.Mish())
        self.film = FiLM(cond_dim, c_out)
        self.conv2 = nn.Sequential(nn.Conv1d(c_out, c_out, 5, padding=2), nn.GroupNorm(8, c_out), nn.Mish())
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        return self.conv2(self.film(self.conv1(x), cond)) + self.skip(x)


def test_residual_block_end_to_end():
    torch.manual_seed(0)
    step_enc = DiffusionStepEncoder(K_DIM)
    block = TinyConditionalResBlock(2, C, COND_DIM)
    actions = torch.randn(B, T, 2)              # [B, T_p, action_dim]
    obs = torch.randn(B, TO, OBS_DIM, requires_grad=True)
    k = torch.randint(0, 100, (B,))

    cond = film_condition(step_enc(k), obs)
    out = block(actions.transpose(1, 2), cond)  # conv over time: [B, C, T]
    assert out.shape == (B, C, T)
    out.pow(2).mean().backward()
    assert obs.grad.abs().sum() > 0, "observation gradients flow through FiLM"
    for mod in (step_enc, block):
        for n, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_residual_block_output_changes_with_timestep():
    torch.manual_seed(0)
    step_enc, block = DiffusionStepEncoder(K_DIM), TinyConditionalResBlock(2, C, COND_DIM)
    x, obs = torch.randn(1, 2, T), torch.randn(1, TO, OBS_DIM)
    y1 = block(x, film_condition(step_enc(torch.tensor([1])), obs))
    y2 = block(x, film_condition(step_enc(torch.tensor([90])), obs))
    assert not torch.allclose(y1, y2)


@pytest.mark.parametrize("device", DEVICES)
def test_device(device):
    torch.manual_seed(0)
    enc, film = DiffusionStepEncoder(K_DIM).to(device), FiLM(COND_DIM, C).to(device)
    k = torch.randint(0, 100, (B,), device=device)
    cond = film_condition(enc(k), torch.randn(B, TO, OBS_DIM, device=device))
    y = film(torch.randn(B, C, T, device=device), cond)
    assert y.device.type == device and torch.isfinite(y).all()
