"""Tests for models/observation_encoder.py and the image-based policy.

Run from the repo root:  pytest src/tests/test_encoder.py -v
"""

import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from models.diffusion_policy import build_image_policy
from models.observation_encoder import (ImageObsEncoder, ResNet18Features, SpatialSoftmax,
                                        center_crop, random_crop)

B, TO, TP, TA = 3, 2, 16, 8
ZARR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "pusht", "pusht_cchi_v7_replay.zarr")
SMALL = dict(step_embed_dim=32, down_dims=(32, 64, 128))


def image_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"image": torch.rand(B, TO, 3, 96, 96, generator=g),
            "agent_pos": torch.rand(B, TO, 2, generator=g) * 2 - 1,
            "action": torch.rand(B, TP, 2, generator=g) * 2 - 1}


# ---------------------------------------------------------------------------
# ResNet-18 modifications
# ---------------------------------------------------------------------------

def test_resnet_has_groupnorm_no_batchnorm_no_head():
    net = ResNet18Features()
    mods = list(net.modules())
    assert not any(isinstance(m, nn.BatchNorm2d) for m in mods)
    gns = [m for m in mods if isinstance(m, nn.GroupNorm)]
    assert len(gns) == 20, "ResNet-18 has 20 BatchNorm layers, all replaced"
    assert all(g.num_channels // g.num_groups == 16 for g in gns)
    assert not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.Linear)) for m in net.trunk.modules()), \
        "global average pooling and the fc head are removed"
    assert net.feature_map_shape == (512, 3, 3)


def test_spatial_softmax_finds_a_peak():
    """A single hot location gives the coordinates of that location."""
    ss = SpatialSoftmax(in_channels=1, height=5, width=7, num_keypoints=1)
    with torch.no_grad():
        ss.keypoints.weight.fill_(1.0)
        ss.keypoints.bias.zero_()
    x = torch.zeros(1, 1, 5, 7)
    x[0, 0, 4, 6] = 100.0                               # bottom-right corner
    assert torch.allclose(ss(x), torch.tensor([[1.0, 1.0]]), atol=1e-4)
    x = torch.zeros(1, 1, 5, 7)
    x[0, 0, 2, 3] = 100.0                               # center
    assert torch.allclose(ss(x), torch.tensor([[0.0, 0.0]]), atol=1e-4)


def test_spatial_softmax_output_range():
    ss = SpatialSoftmax(512, 3, 3, num_keypoints=32)
    out = ss(torch.randn(4, 512, 3, 3))
    assert out.shape == (4, 64) and out.abs().max() <= 1.0


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def test_random_crop_matches_slicing():
    imgs = torch.rand(6, 3, 96, 96)
    g = torch.Generator().manual_seed(0)
    out = random_crop(imgs, 84, g)
    g = torch.Generator().manual_seed(0)
    oy = torch.randint(0, 13, (6,), generator=g)
    ox = torch.randint(0, 13, (6,), generator=g)
    for i in range(6):
        assert torch.equal(out[i], imgs[i, :, oy[i]:oy[i] + 84, ox[i]:ox[i] + 84])


def test_train_crop_is_shared_across_observation_steps():
    """Both frames of a sample get the same crop (consistent motion cue)."""
    enc = ImageObsEncoder().train()
    frame = torch.rand(B, 1, 3, 96, 96)
    batch = {"image": frame.repeat(1, TO, 1, 1, 1), "agent_pos": torch.zeros(B, TO, 2)}
    out = enc(batch)
    assert torch.allclose(out[:, 0], out[:, 1], atol=1e-6)


def test_eval_uses_center_crop_and_is_deterministic():
    enc = ImageObsEncoder().eval()
    b = image_batch()
    assert torch.equal(enc(b), enc(b))
    assert center_crop(torch.rand(1, 3, 96, 96), 84).shape == (1, 3, 84, 84)


# ---------------------------------------------------------------------------
# Encoder output and the image policy
# ---------------------------------------------------------------------------

def test_encoder_shapes_and_agent_pos_passthrough():
    enc = ImageObsEncoder()
    b = image_batch()
    out = enc(b)
    assert enc.out_dim == 66 and out.shape == (B, TO, 66)
    assert torch.equal(out[..., 64:], b["agent_pos"])


def test_image_policy_trains_end_to_end():
    torch.manual_seed(0)
    policy = build_image_policy(horizon=TP, n_obs_steps=TO, n_action_steps=TA, **SMALL)
    assert policy.unet.obs_cond_dim == TO * 66
    loss = policy.compute_loss(image_batch())
    loss.backward()
    enc_grads = [p.grad for p in policy.obs_encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in enc_grads)
    assert policy.obs_encoder.backbone.trunk[0].weight.grad.abs().sum() > 0, \
        "the loss reaches the first ResNet conv: encoder and U-Net train jointly"


def test_image_policy_predicts_actions():
    torch.manual_seed(0)
    policy = build_image_policy(horizon=TP, n_obs_steps=TO, n_action_steps=TA, **SMALL).eval()
    out = policy.predict_action(image_batch(), policy.make_sampler(5),
                                generator=torch.Generator().manual_seed(0))
    assert out["action_pred"].shape == (B, TP, 2) and out["action"].shape == (B, TA, 2)


def test_image_features_depend_on_the_image():
    enc = ImageObsEncoder().eval()
    b = image_batch()
    b2 = {**b, "image": b["image"].flip(-1)}
    assert not torch.allclose(enc(b)[..., :64], enc(b2)[..., :64])


# ---------------------------------------------------------------------------
# Simulator observations match the training data
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.isdir(ZARR), reason="Push-T zarr not downloaded")
def test_env_image_obs_match_dataset_preprocessing():
    pytest.importorskip("gym_pusht")
    from dataset import PushTDataset, load_pusht_zarr
    from evaluate import ImageObsBuilder, make_env, reset_to_state

    raw = load_pusht_zarr(ZARR)
    ds = PushTDataset(ZARR, mode="image", split="all", raw=raw)
    env = make_env(obs_type="pixels_agent_pos")
    builder = ImageObsBuilder(ds.stats)
    i = 300                                       # window whose frames are 300, 301
    ids = ds._frame_ids(i)[:TO]
    assert np.all(np.diff(ids) == 1)
    history = []
    for f in ids:
        obs, _ = reset_to_state(env, raw["state"][f])
        history.append(obs)
    env.close()
    got = builder(history, "cpu")
    want = ds[i]
    assert got["image"].shape == (1, TO, 3, 96, 96)
    assert (got["image"][0] - want["image"]).abs().mean() < 2e-3          # < 0.5 / 255 on average
    assert torch.allclose(got["agent_pos"][0], want["agent_pos"], atol=1e-4)
