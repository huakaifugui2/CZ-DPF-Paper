"""PyTorch reference for Differentiable Polyphase Filtering (SIGGRAPH 2026)."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PRESETS = json.loads((ROOT / "presets.json").read_text())
DIAGONALS = ((-1, -1), (-1, 1), (1, 1), (1, -1))
AXES = ((0, 2), (-2, 0), (0, -2), (2, 0))


def symmetric_taps(scale, weight, outer_scale=None):
    """Expand one reduced-parameter pass into (x, y, weight) taps."""
    if outer_scale is None:
        zero = torch.zeros_like(scale)
        taps = [(zero, zero, weight)]
        taps.extend((x * scale, y * scale, (1 - weight) / 4) for x, y in DIAGONALS)
    else:
        taps = [(x * scale, y * scale, weight / 4) for x, y in DIAGONALS]
        taps.extend((x * outer_scale, y * outer_scale, (1 - weight) / 4) for x, y in AXES)
    return torch.stack([torch.stack(tap, dim=-1) for tap in taps])


def sample_pass(image, taps, down):
    """Bilinear samples at target pixel centers. Offsets are in the finer grid's pixels."""
    h, w = image.shape[-2:]
    h, w = (h // 2, w // 2) if down else (2 * h, 2 * w)
    y = torch.linspace(-1 + 1 / h, 1 - 1 / h, h)
    x = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)
    grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1).to(image)
    if taps.ndim == 2:
        taps = taps[:, None, None, :]
    offsets = taps[..., :2] / image.new_tensor([w, h])
    if not down:
        offsets = offsets * 2
    values = F.grid_sample(image.expand(len(taps), -1, -1, -1), grid + offsets,
                           mode="bilinear", padding_mode="reflection", align_corners=False)
    return (values * taps[..., 2].unsqueeze(1)).sum(0, keepdim=True)


def pyramid(image, passes):
    levels = len(passes) // 2
    for i, taps in enumerate(passes):
        image = sample_pass(image, taps, down=i < levels)
    return image


def resize(image, size):
    return F.interpolate(image, size=size, mode="bilinear", align_corners=False)


def spatial_to_depth_filter(image, passes):
    """Sec. 4.3: filter four spatial phases per channel, then blend neighboring responses."""
    if image.ndim != 4 or image.shape[0] != 1 or image.dtype != torch.float32:
        raise ValueError("Expected float32 [1,C,H,W]")
    multiple = 2 ** (1 + len(passes) // 2)
    if any(n < multiple or n % multiple for n in image.shape[-2:]):
        raise ValueError(f"Height and width must be positive multiples of {multiple}")
    packed = F.pixel_unshuffle(image, 2)
    restored = F.pixel_shuffle(pyramid(packed, passes), 2)
    blend = image.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(blend, blend).expand(image.shape[1], 1, 3, 3)
    return F.conv2d(F.pad(restored, (1, 1, 1, 1), mode="replicate"), kernel, groups=image.shape[1])


def pack_rgb(image):
    # Y is split into even and odd columns. U and V share one sample per 2x2 block.
    matrix = image.new_tensor([[1/3, 1/3, 1/3], [-1/3, -1/3, 2/3], [2/3, -1/3, -1/3]])
    yuv = (image.movedim(1, -1) @ matrix.T).movedim(-1, 1)
    y = torch.cat([yuv[:, :1, :, ::2], yuv[:, :1, :, 1::2]], 1)
    size = (image.shape[-2] // 2, image.shape[-1] // 2)
    return torch.cat([resize(y, size), resize(yuv[:, 1:], size)], 1)


def unpack_rgb(samples, size):
    h, w = size
    even, odd = resize(samples[:, :2], (h, w // 2)).split(1, 1)
    y = torch.stack((even, odd), dim=-1).flatten(-2)
    mix = y.new_tensor([0.25, 0.5, 0.25]).view(1, 1, 1, 3)
    y = F.conv2d(F.pad(y, (1, 1, 0, 0), mode="replicate"), mix)
    yuv = torch.cat([y, resize(samples[:, 2:], size)], 1)
    matrix = y.new_tensor([[1, 0, 1], [1, -1, -1], [1, 1, 0]])
    return (yuv.movedim(1, -1) @ matrix.T).movedim(-1, 1)


def preset_passes(name, image):
    spec = PRESETS[name] if isinstance(name, str) else name
    if "passes" in spec:
        passes = []
        for raw in spec["passes"]:
            taps = image.new_tensor(raw)
            passes.append(torch.cat([taps[:, :2], taps[:, 2:] / taps[:, 2:].sum()], dim=1))
        return passes
    return grouped_passes(*(image.new_tensor(spec[key]) for key in ("factor", "weights")))


def grouped_passes(factor, weights):
    levels = len(weights) // 2
    down = [symmetric_taps(factor[i], weights[i]) for i in range(levels)]
    up = [symmetric_taps(factor[levels + 2*i], weights[levels + i], factor[levels + 2*i + 1])
          for i in range(levels)]
    return down + up


def filter_rgb(image, kernel="gaussian"):
    """Apply a preset name or a fitted parameter dictionary to float32 [1,3,H,W]."""
    if image.ndim != 4 or image.shape[:2] != (1, 3) or image.dtype != torch.float32:
        raise ValueError("Expected float32 RGB of shape [1, 3, H, W]")
    passes = preset_passes(kernel, image)
    multiple = 2 ** (1 + len(passes) // 2)
    if any(n == 0 or n % multiple for n in image.shape[-2:]):
        raise ValueError(f"Height and width must be positive multiples of {multiple}")
    return unpack_rgb(pyramid(pack_rgb(image), passes), image.shape[-2:])
