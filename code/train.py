"""Fit a DPF kernel or an adaptive LUT using synthetic polyphase impulses."""
import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image

from dpf import PRESETS, ROOT, resize
from fit import build_lut, fit_grouped, fit_kernel
from spatial import BOKEH_TABLES


def aperture(name, width, device):
    if width == 1:
        return torch.ones(1, 1, device=device)
    filename = name + ("_219" if name in ("i_font", "magatama") else "") + ".png"
    with Image.open(ROOT / "kernels" / filename) as im:
        pixels = torch.frombuffer(bytearray(im.convert("L").tobytes()), dtype=torch.uint8)
        mask = pixels.reshape(1, 1, im.height, im.width).float().to(device)
    # conv2d in the archived dense reference computes cross-correlation.
    return resize(mask, (width, width))[0, 0].flip((0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=list(PRESETS), default="gaussian")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--levels", type=int, default=2, help="Pyramid depth, or maximum depth for SV")
    parser.add_argument("--sv-max-width", type=int, help="Fit a bokeh LUT at odd diameters up to this value")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.levels < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Choose positive steps, levels and learning rate")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    if args.sv_max_width is not None:
        end = args.sv_max_width
        if args.kernel not in BOKEH_TABLES or end < 3 or end % 2 != 1:
            parser.error("Select circle, ring, side4 or star4 and an odd --sv-max-width of at least 3")
        targets = {w: aperture(args.kernel, w, args.device) for w in range(1, end+1, 2)}
        result = build_lut(targets, args.levels, args.steps, args.lr)
        print("Fitted level boundaries:", result["starts"])
    elif args.kernel in ("i_font", "magatama"):
        if args.levels != 2:
            parser.error("The complex-aperture topology uses two levels")
        target = aperture(args.kernel, 109, args.device)
        initial = []
        for layer in PRESETS[args.kernel]["passes"]:
            n = len(layer)
            angle = torch.arange(n, device=args.device) * (2 * math.pi / n) + math.pi / 4
            initial.append(torch.stack((angle.cos(), angle.sin(), torch.ones_like(angle)), dim=1))
        taps = fit_kernel(target, initial, args.steps, args.lr)
        result = {"passes": [t.tolist() for t in taps]}
    else:
        if args.kernel == "gaussian":
            axis = torch.arange(-15, 16, device=args.device)
            target = torch.exp(-(axis[:, None].square() + axis.square()) / (2 * 5**2))
        else:
            target = aperture(args.kernel, 75, args.device)
        result, error = fit_grouped(target, args.levels, args.steps, args.lr)
        print(f"Mean squared L2 error per phase: {error:.6g}")
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
