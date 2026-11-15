"""Tests for models/diffusion_policy.py, utils/ema.py and the train.py helpers.

Run from the repo root:  pytest src/tests/test_policy.py -v
"""

import os

import pytest
import torch

from models.diffusion_policy import build_lowdim_policy
from train import cosine_with_warmup, load_checkpoint, save_checkpoint
from utils.ema import EMA

B, TO, TP, TA, OBS, ACT = 4, 2, 16, 8, 20, 2
SMALL = dict(step_embed_dim=32, down_dims=(32, 64, 128))
STATS = {"min": torch.tensor([10.0, 20.0]), "max": torch.tensor([500.0, 490.0])}


def make_policy(seed=0):
    torch.manual_seed(seed)
    p = build_lowdim_policy(horizon=TP, n_obs_steps=TO, n_action_steps=TA, **SMALL)
    p.set_action_stats(STATS)
    return p


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"obs": torch.rand(B, TO, OBS, generator=g) * 2 - 1,
            "action": torch.rand(B, TP, ACT, generator=g) * 2 - 1}


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

def test_loss_is_scalar_and_backprops():
    p = make_policy()
    loss = p.compute_loss(batch())
    assert loss.dim() == 0 and torch.isfinite(loss) and loss > 0
    loss.backward()
    assert all(q.grad is not None for q in p.parameters())


def test_loss_matches_manual_objective():
    """L = mean ||eps - eps_theta(O, A_k, k)||^2 with the same k and eps."""
    p = make_policy()
    b = batch()
    loss = p.compute_loss(b, generator=gen(3))
    g = gen(3)
    k = p.noise_scheduler.sample_timesteps(B, generator=g)
    eps = torch.randn(b["action"].shape, generator=g)
    noisy = p.noise_scheduler.add_noise(b["action"], eps, k)
    manual = ((eps - p.unet(noisy, k, b["obs"].flatten(1))) ** 2).mean()
    assert torch.allclose(loss, manual)


def test_obs_history_conditions_the_unet():
    p = make_policy()
    b = batch()
    b2 = {**b, "obs": b["obs"].clone()}
    b2["obs"][:, 0] += 0.5                              # change only the older step
    assert p.compute_loss(b, gen(1)) != p.compute_loss(b2, gen(1))


@pytest.mark.parametrize("steps", [None, 10])
def test_predict_action_shapes_and_units(steps):
    p = make_policy().eval()
    out = p.predict_action(batch(), p.make_sampler(steps), generator=gen())
    assert out["action_pred_norm"].shape == out["action_pred"].shape == (B, TP, ACT)
    assert out["action"].shape == (B, TA, ACT)
    assert out["action_pred_norm"].abs().max() <= 1 + 1e-5
    lo, hi = STATS["min"] - 1e-3, STATS["max"] + 1e-3
    assert torch.all((out["action_pred"] >= lo) & (out["action_pred"] <= hi)), "pixels"
    assert torch.equal(out["action"], out["action_pred"][:, TO - 1:TO - 1 + TA])


def test_predict_is_reproducible_with_seed():
    p = make_policy().eval()
    a = p.predict_action(batch(), generator=gen(5))["action"]
    b = p.predict_action(batch(), generator=gen(5))["action"]
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

def test_ema_decay_warmup():
    ema = EMA(torch.nn.Linear(2, 2), max_decay=0.9999)
    assert ema.decay() == pytest.approx(0.1)
    ema.num_updates = 1000
    assert ema.decay() == pytest.approx(1001 / 1010)
    ema.num_updates = 10 ** 7
    assert ema.decay() == 0.9999


def test_ema_update_formula_and_frozen_copy():
    model = torch.nn.Linear(2, 2)
    ema = EMA(model)
    assert all(not q.requires_grad for q in ema.model.parameters())
    old = ema.model.weight.clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    d = ema.decay()
    ema.update(model)
    assert torch.allclose(ema.model.weight, d * old + (1 - d) * model.weight)
    assert ema.num_updates == 1


def test_ema_copies_buffers():
    p = make_policy()
    ema = EMA(p)
    p.set_action_stats({"min": torch.zeros(2), "max": torch.ones(2)})
    ema.update(p)
    assert torch.equal(ema.model.action_max, torch.ones(2))


def test_ema_tracks_a_constant_model():
    model = torch.nn.Linear(2, 2)
    ema = EMA(model)
    with torch.no_grad():
        model.weight.fill_(3.0)
    for _ in range(2000):
        ema.update(model)
    assert torch.allclose(ema.model.weight, torch.full((2, 2), 3.0), atol=0.05)


# ---------------------------------------------------------------------------
# LR schedule and checkpoints
# ---------------------------------------------------------------------------

def test_cosine_with_warmup():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = cosine_with_warmup(opt, warmup_steps=10, total_steps=110)
    lrs = []
    for _ in range(110):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[60] == pytest.approx(0.5, abs=1e-6)
    assert lrs[-1] < 1e-3


def test_checkpoint_roundtrip(tmp_path):
    p = make_policy(seed=0)
    ema = EMA(p)
    ema.update(p)
    path = os.path.join(tmp_path, "ckpt", "latest.pt")
    save_checkpoint(path, policy=p.state_dict(), ema=ema.state_dict(), epoch=3)

    q = make_policy(seed=1)
    ckpt = load_checkpoint(path)
    q.load_state_dict(ckpt["policy"])
    assert ckpt["epoch"] == 3
    a = p.eval().predict_action(batch(), generator=gen(2))["action"]
    b = q.eval().predict_action(batch(), generator=gen(2))["action"]
    assert torch.equal(a, b), "same weights and stats give identical actions"
    ema2 = EMA(q)
    ema2.load_state_dict(ckpt["ema"])
    assert ema2.num_updates == 1
