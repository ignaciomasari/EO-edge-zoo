"""Backbone registry, model building per weight init, and GPU-side input preprocessing."""
from dataclasses import dataclass

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Init, RunConfig
from .data import band_stats
from .tasks import Task, get_task


@dataclass(frozen=True)
class Backbone:
    arch: str                # timm architecture name
    imagenet_tag: str        # timm pretrained-weights tag
    s2_weights: str | None   # torchgeo weights as "Enum.MEMBER"; resolved lazily so torchgeo is only imported if used
    inits: tuple[Init, ...]  # weight inits this backbone supports

    @property
    def imagenet_name(self) -> str:
        return f"{self.arch}.{self.imagenet_tag}"

    def supports(self, init: str) -> bool:
        return init in self.inits


BACKBONES = {
    "resnet50": Backbone("resnet50", "a1_in1k", "ResNet50_Weights.SENTINEL2_ALL_MOCO",
                         (Init.IMAGENET_RGB, Init.S2_SSL)),
    "vit_s16": Backbone("vit_small_patch16_224", "augreg_in21k_ft_in1k", "ViTSmall16_Weights.SENTINEL2_ALL_MOCO",
                        (Init.IMAGENET_RGB, Init.S2_SSL)),
    "convnext_t": Backbone("convnext_tiny", "fb_in22k", None,  # torchgeo has no S2 SSL weights for it
                           (Init.IMAGENET_RGB, Init.IMAGENET_13CH)),
}
# State-dict keys allowed to be missing/unexpected when loading S2 SSL backbones:
# the classifier head and the ViT final norm.
S2_OK_KEYS = {"fc.weight", "fc.bias", "head.weight", "head.bias", "norm.weight", "norm.bias"}


def available(backbone: str, init: str) -> bool:
    """Whether `backbone` supports `init`. Unknown backbones raise, so a grid typo fails instead of being skipped."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone={backbone!r} not in {list(BACKBONES)}")
    return BACKBONES[backbone].supports(init)


@dataclass
class InputSpec:
    """How raw int16 DN become model input: select bands `idx`, divide by `scale`, optionally clip to [0,1],
    then normalise with (x - mean) / std."""
    idx: list[int]
    scale: float
    clip: bool
    mean: torch.Tensor
    std: torch.Tensor

    def __post_init__(self):
        self.mean = torch.as_tensor(self.mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.as_tensor(self.std, dtype=torch.float32).view(1, -1, 1, 1)

    def to(self, device: torch.device | str) -> "InputSpec":
        self.mean, self.std = self.mean.to(device), self.std.to(device)
        return self


def _s2_weights(name: str):
    import torchgeo.models as torchgeo_models
    enum_name, member_name = name.split(".")
    return getattr(getattr(torchgeo_models, enum_name), member_name)


def load_s2_weights(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load S2 SSL backbone weights; only head / final-norm keys may differ."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    mismatched = (set(missing) | set(unexpected)) - S2_OK_KEYS
    if mismatched:
        raise ValueError(f"S2 checkpoint key mismatch: {sorted(mismatched)[:5]}...")


def build(backbone: str, init: Init | str, num_classes: int | None = None, *, task: Task | str,
          device: torch.device | str = "cpu", band_mean: torch.Tensor | None = None,
          band_std: torch.Tensor | None = None, pretrained: bool = True, drop_rate: float = 0.0,
          drop_path_rate: float = 0.0) -> tuple[nn.Module, InputSpec]:
    """Return (model on device in channels_last, InputSpec).

    Input bands, DN scaling and (if num_classes is None) head size come from `task`.
    imagenet_13ch requires band_mean/band_std computed over all task bands.
    """
    init, task = Init(init), get_task(task) if isinstance(task, str) else task
    num_classes = task.num_classes if num_classes is None else num_classes
    input_band_idx = task.input_idx(init)
    if not available(backbone, init):
        raise ValueError(f"{init} not available for {backbone}")
    entry = BACKBONES[backbone]
    timm_kwargs = dict(num_classes=num_classes, drop_rate=drop_rate, drop_path_rate=drop_path_rate)
    if init is Init.IMAGENET_RGB:
        model = timm.create_model(entry.imagenet_name, pretrained=pretrained, **timm_kwargs)
        spec = InputSpec(input_band_idx, scale=task.rgb_dn_max, clip=True,
                         mean=model.pretrained_cfg["mean"], std=model.pretrained_cfg["std"])
    elif init is Init.IMAGENET_13CH:
        if band_mean is None or band_std is None:
            raise ValueError("imagenet_13ch needs band_mean/band_std")
        # timm adapt_input_conv tiles the RGB stem filters R,G,B,R,... over all bands and rescales by 3/C
        model = timm.create_model(entry.imagenet_name, pretrained=pretrained, in_chans=len(input_band_idx), **timm_kwargs)
        spec = InputSpec(input_band_idx, scale=1.0, clip=False, mean=band_mean, std=band_std)
    else:  # Init.S2_SSL
        model = timm.create_model(entry.arch, in_chans=len(input_band_idx), **timm_kwargs)
        if pretrained:
            load_s2_weights(model, _s2_weights(entry.s2_weights).get_state_dict(progress=True))
        spec = InputSpec(input_band_idx, scale=task.reflectance_scale, clip=False,
                         mean=torch.zeros(len(input_band_idx)), std=torch.ones(len(input_band_idx)))
    return model.to(device, memory_format=torch.channels_last), spec.to(device)


def build_from(cfg: RunConfig, train_x: torch.Tensor, *, num_classes: int | None = None,
               device: torch.device | str = "cpu") -> tuple[nn.Module, InputSpec]:
    """build() from a RunConfig. train_x (int16) is only used for imagenet_13ch band stats."""
    mean, std = band_stats(train_x) if cfg.init is Init.IMAGENET_13CH else (None, None)
    return build(cfg.backbone, cfg.init, cfg.num_classes if num_classes is None else num_classes, task=cfg.task,
                 device=device,
                 band_mean=mean, band_std=std, pretrained=cfg.pretrained,
                 drop_rate=cfg.drop_rate, drop_path_rate=cfg.drop_path_rate)


def preprocess(x_batch: torch.Tensor, spec: InputSpec, train: bool, img_size: int = 224) -> torch.Tensor:
    """Turn an int16 batch into a normalised float batch at img_size on spec's device.

    With train=True, applies random D4 augmentation (flips/rotations by 90 degrees).
    """
    device = spec.mean.device
    x = x_batch.to(device, non_blocking=True)[:, spec.idx].float() / spec.scale
    if spec.clip:
        x = x.clamp(0, 1)
    # Normalising is linear per channel, so it commutes with the flips and the bilinear resize below;
    # doing it at native size is cheaper.
    x = (x - spec.mean) / spec.std
    if train:  # random per-sample hflip, vflip and transpose together reach all 8 dihedral variants
        batch_size = x.size(0)
        for transform in (lambda img: img.flip(-1), lambda img: img.flip(-2), lambda img: img.transpose(-1, -2)):
            applies = torch.rand(batch_size, device=device) < 0.5
            x = torch.where(applies.view(batch_size, 1, 1, 1), transform(x), x)
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=img_size, mode="bilinear", align_corners=False)
    return x.contiguous(memory_format=torch.channels_last)
