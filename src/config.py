"""Training configuration for Push-T with the CNN backbone.

Image-based runs (paper: 3000 epochs, batch 64):
    python src/train.py --mode image --batch_size 64 --epochs 3000 --out_dir outputs/image_unet

Defaults below are for the state-based policy.

From the paper (Chi et al. 2024): T_o = 2, T_p = 16, T_a = 8, K = 100,
4500 epochs, lr 1e-4, weight decay 1e-6, batch 256, cosine LR with 500
warm-up steps, EMA weights, U-Net channels (256, 512, 1024), kernel 5.
Own choices (not stated in the paper): AdamW betas (0.95, 0.999), the EMA
decay warm-up in utils/ema.py, no gradient clipping, a 10% episode-level
validation split.
"""

from dataclasses import asdict, dataclass, fields


@dataclass
class TrainConfig:
    # data
    zarr_path: str = "data/pusht/pusht_cchi_v7_replay.zarr"
    mode: str = "lowdim"
    policy: str = "diffusion"    # "diffusion" or "mlp" (behavior-cloning baseline)
    mlp_hidden_dim: int = 1024
    mlp_depth: int = 4
    horizon: int = 16           # T_p
    n_obs_steps: int = 2        # T_o
    n_action_steps: int = 8     # T_a
    val_ratio: float = 0.1

    # model
    num_train_timesteps: int = 100
    down_dims: tuple = (256, 512, 1024)
    step_embed_dim: int = 256
    kernel_size: int = 5
    n_groups: int = 8

    # image encoder (mode = "image")
    crop_size: int = 84
    num_keypoints: int = 32
    feature_dim: int = 64

    # optimization
    epochs: int = 4500
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 1e-6
    betas: tuple = (0.95, 0.999)
    warmup_steps: int = 500
    ema_max_decay: float = 0.9999
    grad_clip: float = 0.0       # 0 = off
    amp: bool = False            # fp16 mixed precision (CUDA only)

    # evaluation / logging
    val_every: int = 10          # epochs
    val_sample_size: int = 256   # windows used for the sampled-action error
    val_inference_steps: int = 10  # DDIM steps for the sampled-action error
    ckpt_every: int = 10         # epochs, overwrites checkpoints/latest.pt
    snapshot_every: int = 0      # epochs, keeps an EMA-only copy (0 = off)
    max_hours: float = 0.0       # stop and save after this wall-clock time (0 = off)

    # system
    out_dir: str = "outputs/state_unet"
    device: str = "cuda"
    num_workers: int = 4
    seed: int = 0
    resume: str = ""             # path to a checkpoint to resume from

    def to_dict(self):
        return asdict(self)

    def unet_kwargs(self):
        return dict(down_dims=tuple(self.down_dims), step_embed_dim=self.step_embed_dim,
                    kernel_size=self.kernel_size, n_groups=self.n_groups)


def add_arguments(parser, defaults=None):
    """Expose every TrainConfig field as a --flag."""
    defaults = defaults or TrainConfig()
    for f in fields(TrainConfig):
        value = getattr(defaults, f.name)
        if isinstance(value, tuple):
            parser.add_argument(f"--{f.name}", type=type(value[0]), nargs="+", default=value)
        elif isinstance(value, bool):
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                                default=value)
        else:
            parser.add_argument(f"--{f.name}", type=type(value), default=value)
    return parser


def from_args(args):
    kw = {f.name: getattr(args, f.name) for f in fields(TrainConfig)}
    for k, v in kw.items():
        if isinstance(v, list):
            kw[k] = tuple(v)
    return TrainConfig(**kw)
