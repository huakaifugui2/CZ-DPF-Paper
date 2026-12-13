"""Layer-adaptive DPF for a per-pixel aperture diameter (paper Sec. 4.5)."""
import json

import torch

from dpf import ROOT, resize, sample_pass, symmetric_taps

# Each crossover has two fitted entries, one for each neighboring layer count.
# Diameter thresholds in the working grid, from sv_bokeh_bloom.sv_bokeh_ours.
BOKEH_TABLES = {}
for name, middle in (("circle", 15), ("ring", 15), ("side4", 19), ("star4", 25)):
    BOKEH_TABLES[name] = {
        "starts": [3, middle, 55],
        "max_width": 109,
        "include_start": True,
        "entries": json.loads((ROOT / f"{name}-lut.json").read_text()),
    }
CIRCLE = BOKEH_TABLES["circle"]


def coefficients(diameter, level, down, table):
    """Interpolate adjacent odd diameters within the current depth regime."""
    starts = table["starts"]
    start = starts[level]

    def row(key):
        entry = table["entries"][key]
        factors, weights = entry["factor"], entry["weights"]
        depth = len(weights) // 2
        if down:
            return [factors[level], weights[level]]
        i = depth - level - 1
        return [factors[depth + 2*i], weights[depth + i], factors[depth + 2*i + 1]]

    left, right = [], []
    for width in range(start, table["max_width"] + 1, 2):
        usual = str(width)
        deeper = f"{width}.1" if width in starts[1:] else usual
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
    """Use the archived circular-aperture LUT with diameters in [1,109]."""
    return filter_sv(image, diameter, CIRCLE)


def filter_sv(image, diameter, table):
    """Filter float32 [1,C,H,W] using a named bokeh preset or a fitted LUT."""
    if isinstance(table, str):
        table = BOKEH_TABLES[table]
    if image.ndim != 4 or image.shape[0] != 1 or image.dtype != torch.float32:
        raise ValueError("Expected float32 [1,C,H,W]")
    h, w = image.shape[-2:]
    starts = table["starts"]
    if min(h, w) < 1 or diameter.shape != (1, 1, h, w):
        raise ValueError("Expected a matching diameter map of shape [1,1,H,W]")
    diameter = diameter.to(image)
    if not ((diameter >= 1) & (diameter <= table["max_width"])).all():
        raise ValueError("Diameter outside the fitted LUT range")
    if not starts:
        return image
    active = diameter >= starts[0] if table["include_start"] else diameter > starts[0]
    if not active.any():
        return image
    max_width = diameter.max().item()
    depth = 1 + sum(max_width > boundary for boundary in starts[1:])
    if h % (2**depth) or w % (2**depth):
        raise ValueError(f"Height and width must be divisible by {2**depth}")
    samples = image
    levels = []
    for level in range(depth):
        h, w = h // 2, w // 2
        width = resize(diameter, (h, w))[0, 0]
        taps = symmetric_taps(*coefficients(width, level, down=True, table=table))
        samples = sample_pass(samples, taps, down=True)
        levels.append(samples)
    for level in reversed(range(depth)):
        h, w = h * 2, w * 2
        width = resize(diameter, (h, w))[0, 0]
        taps = symmetric_taps(*coefficients(width, level, down=False, table=table))
        if level + 1 < depth:
            both = sample_pass(torch.cat([samples, levels[level]], 1), taps, down=False)
            deep, shallow = both.chunk(2, 1)
            samples = torch.where(width > starts[level + 1], deep, shallow)
        else:
            samples = sample_pass(samples, taps, down=False)
    return torch.where(active, samples, image)
