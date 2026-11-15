"""Visual observation encoder of Diffusion Policy (Chi et al. 2024, Sec. 3.3).

A ResNet-18 (torchvision, no pretrained weights) with the paper's two
modifications:
  1. BatchNorm -> GroupNorm, because BatchNorm statistics interact badly with
     the EMA weights used at inference;
  2. global average pooling -> spatial softmax, which keeps spatial
     information (Levine et al. 2016; Mandlekar et al. 2021).
The classification head is removed.

Per observation step:
    image [3, 96, 96] --crop 84x84--> ResNet-18 trunk (conv1 .. layer4) -> [512, 3, 3]
        -> spatial softmax (32 keypoints) -> [64] -> Linear -> [feature_dim]
    feature = [image feature ; agent_pos (2, normalized)]
The same encoder (shared weights) processes both observation steps; the two
step features are flattened into the FiLM conditioning vector by the policy.

Spatial softmax: a 1x1 conv maps the 512 channels to K keypoint maps; each map
is turned into a distribution over the H x W positions,
    p_k(i, j) = softmax_{i,j}(f_k(i, j) / temperature),
and the keypoint is its expected position in [-1, 1]^2:
    (x_k, y_k) = sum_{i,j} p_k(i, j) * (x_j, y_i).

Augmentation: random 84x84 crops while training, the center crop at
evaluation (the paper uses random crops for image policies; the crop size and
sharing one crop between the observation steps of a sample are own choices).
"""

import torch
import torch.nn as nn
import torchvision


def replace_batchnorm_with_groupnorm(module, channels_per_group=16):
    """Recursively swap every BatchNorm2d(C) for GroupNorm(C / 16, C)."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            setattr(module, name, nn.GroupNorm(max(1, c // channels_per_group), c))
        else:
            replace_batchnorm_with_groupnorm(child, channels_per_group)
    return module


class SpatialSoftmax(nn.Module):
    """[N, C, H, W] -> [N, 2K] expected keypoint coordinates in [-1, 1]."""

    def __init__(self, in_channels, height, width, num_keypoints=32):
        super().__init__()
        self.keypoints = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)
        self.num_keypoints = num_keypoints
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij")
        self.register_buffer("pos", torch.stack([xs.flatten(), ys.flatten()], dim=-1), persistent=False)
        self.log_temperature = nn.Parameter(torch.zeros(1))  # learned softmax temperature

    def forward(self, x):
        n = x.shape[0]
        logits = self.keypoints(x).flatten(2)                           # [N, K, H*W]
        attention = torch.softmax(logits / self.log_temperature.exp(), dim=-1)
        coords = attention @ self.pos.to(attention.dtype)                # [N, K, 2]
        return coords.reshape(n, 2 * self.num_keypoints)


def random_crop(images, size, generator=None):
    """Independent random crop per sample. images [N, C, H, W] -> [N, C, size, size]."""
    n, _, h, w = images.shape
    dev = images.device
    gen_dev = generator.device if generator is not None else dev
    oy = torch.randint(0, h - size + 1, (n,), generator=generator, device=gen_dev).to(dev)
    ox = torch.randint(0, w - size + 1, (n,), generator=generator, device=gen_dev).to(dev)
    ar = torch.arange(size, device=dev)
    rows = (oy[:, None] + ar)[:, :, None]                               # [N, size, 1]
    cols = (ox[:, None] + ar)[:, None, :]                               # [N, 1, size]
    idx = torch.arange(n, device=dev)[:, None, None]
    return images.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)


def center_crop(images, size):
    h, w = images.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return images[..., top:top + size, left:left + size]


class ResNet18Features(nn.Module):
    """ResNet-18 trunk with GroupNorm and spatial-softmax pooling, no head."""

    def __init__(self, crop_size=84, num_keypoints=32, feature_dim=64):
        super().__init__()
        resnet = replace_batchnorm_with_groupnorm(torchvision.models.resnet18(weights=None))
        # Keep conv1 ... layer4; drop resnet.avgpool and resnet.fc.
        self.trunk = nn.Sequential(*list(resnet.children())[:-2])
        with torch.no_grad():
            c, h, w = self.trunk(torch.zeros(1, 3, crop_size, crop_size)).shape[1:]
        self.pool = SpatialSoftmax(c, h, w, num_keypoints)
        self.proj = nn.Linear(2 * num_keypoints, feature_dim)
        self.feature_map_shape = (c, h, w)

    def forward(self, images):
        return self.proj(self.pool(self.trunk(images)))


class ImageObsEncoder(nn.Module):
    """{"image": [B, T_o, 3, 96, 96] in [0, 1], "agent_pos": [B, T_o, 2] in [-1, 1]}
    -> [B, T_o, feature_dim + 2]."""

    def __init__(self, crop_size=84, num_keypoints=32, feature_dim=64, agent_pos_dim=2):
        super().__init__()
        self.crop_size = crop_size
        self.backbone = ResNet18Features(crop_size, num_keypoints, feature_dim)
        self.out_dim = feature_dim + agent_pos_dim

    def forward(self, batch, generator=None):
        images, agent_pos = batch["image"], batch["agent_pos"]
        b, t = images.shape[:2]
        if self.training:
            # One crop per sample, shared by its T_o frames: stack the frames
            # on the channel axis, crop, and unstack.
            x = random_crop(images.flatten(1, 2), self.crop_size, generator)
            x = x.view(b, t, 3, self.crop_size, self.crop_size).flatten(0, 1)
        else:
            x = center_crop(images, self.crop_size).flatten(0, 1)
        feats = self.backbone(x).view(b, t, -1)                          # [B, T_o, F]
        return torch.cat([feats, agent_pos.to(feats.dtype)], dim=-1)
