"""Layer-adaptive DPF for a per-pixel circle diameter (paper Sec. 4.5)."""
import json

import torch

from dpf import ROOT, resize, sample_pass, symmetric_taps

# Each crossover has two fitted entries, one for each neighboring layer count.
LEVEL_STARTS = (3, 15, 55)
LUT = json.loads((ROOT / "circle-lut.json").read_text())


def coefficients(diameter, level, down):
    """Interpolate adjacent odd diameters within the current depth regime."""
    start = LEVEL_STARTS[level]

    def row(key):
        entry = LUT[key]
        factors, weights = entry["factor"], entry["weights"]
        depth = len(weights) // 2
        if down:
            return [factors[level], weights[level]]
        i = depth - level - 1
        return [factors[depth + 2*i], weights[depth + i], factors[depth + 2*i + 1]]

    left, right = [], []
    for width in range(start, 110, 2):
        usual = str(width)
        deeper = f"{width}.1" if width in LEVEL_STARTS[1:] else usual
        left.append(row(deeper))
        right.append(row(deeper if width == start else usual))
    index = ((diameter.clamp_min(start) - start) / 2)
    lo, hi = index.floor().long(), index.ceil().long()
    a = diameter.new_tensor(left)[lo]
    b = diameter.new_tensor(right)[hi]
    fraction = (index - lo).unsqueeze(-1)
    # At an exact crossover use the shallower fit, except at this level's own start.
    values = torch.where((lo == hi).unsqueeze(-1), b, a * (1 - fraction) + b * fraction)
    return values.unbind(dim=-1)


def filter_circle(image, diameter):
    """Filter [1,C,H,W] float32 samples using a [1,1,H,W] diameter map in [1,109]."""
    if image.ndim != 4 or image.shape[0] != 1 or image.dtype != torch.float32:
        raise ValueError("Expected float32 [1,C,H,W]")
    h, w = image.shape[-2:]
    if min(h, w) < 8 or h % 8 or w % 8 or diameter.shape != (1, 1, h, w):
        raise ValueError("Image and diameter map must match and be divisible by eight")
    diameter = diameter.to(image)
    if not ((diameter >= 1) & (diameter <= 109)).all():
        raise ValueError("Circle diameters must lie in [1,109]")
    samples = image
    levels = []
    for level in range(len(LEVEL_STARTS)):
        h, w = h // 2, w // 2
        width = resize(diameter, (h, w))[0, 0]
        taps = symmetric_taps(*coefficients(width, level, down=True))
        samples = sample_pass(samples, taps, down=True)
        levels.append(samples)
    for level in reversed(range(len(LEVEL_STARTS))):
        h, w = h * 2, w * 2
        width = resize(diameter, (h, w))[0, 0]
        taps = symmetric_taps(*coefficients(width, level, down=False))
        if level + 1 < len(LEVEL_STARTS):
            both = sample_pass(torch.cat([samples, levels[level]], 1), taps, down=False)
            deep, shallow = both.chunk(2, 1)
            samples = torch.where(width > LEVEL_STARTS[level + 1], deep, shallow)
        else:
            samples = sample_pass(samples, taps, down=False)
    return torch.where(diameter >= LEVEL_STARTS[0], samples, image)
