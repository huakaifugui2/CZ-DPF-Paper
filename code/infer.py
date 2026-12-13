"""Apply the pretrained Gaussian, rotational or radial DPF to an RGB image."""
import argparse
import json
from functools import lru_cache

import torch
import torch.nn.functional as F
from PIL import Image

from dpf import ROOT, pack_rgb, resize, symmetric_taps, unpack_rgb
from spatial import _adaptive_filter, _grouped_row, _interpolate, _parameter_map

KERNELS = ("gaussian", "rotational", "radial")
# First active sigma, then upper bounds of successively deeper intervals.
STARTS = {"gaussian": (1, 3, 7, 15), "directional": (1, 7)}
MAX_SIGMA = {"gaussian": 30, "directional": 15}


@lru_cache(maxsize=2)
def _bank(family):
    return json.loads((ROOT / "weights" / f"{family}-sv.json").read_text())


@lru_cache(maxsize=None)
def _pass_rows(family, level, down):
    entries = _bank(family)
    starts = STARTS[family]
    start = starts[level]

    def row(key):
        entry = entries[key]
        if family == "gaussian":
            return _grouped_row(entry, level, down)
        i = level if down else 2 * entry["down_pass_num"] - 1 - level
        return [value for tap in entry["passes"][i] for value in tap]

    left, right = [], []
    for i in range(start * 10, MAX_SIGMA[family] * 10 + 1):
        key = f"{i / 10:.1f}"
        # A second fit at the same sigma supplies the deeper side of each crossover.
        deeper = f"{i / 10 + .01:.2f}" if i / 10 in starts[1:] else key
        left.append(row(deeper))
        right.append(row(deeper if i == start * 10 else key))
    return left, right


def _direction(image, kernel):
    h, w = image.shape[-2:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    vx, vy = (-y * w, x * h) if kernel == "rotational" else (x * w, y * h)
    norm = torch.sqrt(vx.square() + vy.square() + 1e-8)
    # The learned directional kernel points along +y before rotation.
    return torch.stack((vy / norm, -vx / norm))[None].to(image)


def filter_sigma(image, sigma, kernel="gaussian", *, packed=True):
    """Filter [1,3,H,W] RGB using a [1,1,H,W] sigma map in input pixels.

    packed=False filters the supplied channels directly in working-grid units.
    """
    if kernel not in KERNELS:
        raise ValueError(f"Choose one of {KERNELS}")
    family = "gaussian" if kernel == "gaussian" else "directional"
    scale = 2 if packed else 1
    sigma = _parameter_map(image, sigma, 0, scale * MAX_SIGMA[family])
    if packed and image.shape[1] != 3:
        raise ValueError("Packed inference requires RGB input")
    direction = None if family == "gaussian" else _direction(image, kernel)
    h, w = image.shape[-2:]
    starts = STARTS[family]
    peak = sigma.max().item() / scale
    depth = int(peak >= starts[0]) + sum(peak > boundary for boundary in starts[1:])
    multiple = scale * 2**depth
    padding = (0, -w % multiple, 0, -h % multiple)
    if any(padding):
        image = F.pad(image, padding, mode="replicate")
        sigma = F.pad(sigma, padding, mode="replicate")
        if direction is not None:
            direction = F.pad(direction, padding, mode="replicate")
    samples = pack_rgb(image) if packed else image
    if packed:
        sigma = resize(sigma, samples.shape[-2:]) / 2

    def taps_at(width, level, down):
        start = starts[level] * 10
        index = (width * 10).clamp(start, MAX_SIGMA[family] * 10) - start
        values = _interpolate(index, *_pass_rows(family, level, down))
        if direction is None:
            return symmetric_taps(*values.unbind(-1))
        x, y, weights = values.reshape(*width.shape, -1, 3).movedim(2, 0).unbind(-1)
        cos, sin = resize(direction, width.shape)[0]
        return torch.stack((x * cos - y * sin, y * cos + x * sin,
                            weights / weights.sum(dim=0, keepdim=True)), dim=-1)

    result = _adaptive_filter(samples, sigma, starts, True, taps_at)
    if packed:
        result = unpack_rgb(result, image.shape[-2:])
    return result[..., :h, :w]


def _read_image(path, mode):
    with Image.open(path) as source:
        pixels = source.convert(mode)
        data = torch.frombuffer(bytearray(pixels.tobytes()), dtype=torch.uint8)
        return data.view(pixels.height, pixels.width, -1).permute(2, 0, 1)[None].float() / 255


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input")
    cli.add_argument("output")
    cli.add_argument("--kernel", choices=KERNELS, default="gaussian")
    cli.add_argument("--sigma", type=float, required=True, help="sigma in full-resolution pixels")
    cli.add_argument("--map", help="optional 8-bit grayscale image scaling sigma from black to white")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    image = _read_image(args.input, "RGB").to(args.device)
    strength = _read_image(args.map, "L").to(image) if args.map else torch.ones_like(image[:, :1])
    with torch.inference_mode():
        result = filter_sigma(image, strength * args.sigma, args.kernel)
    rgb = result[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().contiguous()
    Image.frombytes("RGB", (rgb.shape[1], rgb.shape[0]), rgb.numpy().tobytes()).save(args.output)


if __name__ == "__main__":
    main()
