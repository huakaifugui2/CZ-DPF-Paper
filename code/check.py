"""Run a synthetic impulse through each released kernel and its dense target."""
import argparse
import math

import torch
from PIL import Image

from dpf import PRESETS, ROOT, filter_rgb, spatial_to_depth_filter
from infer import filter_sigma
from spatial import filter_sv


# Measured with the archived CUDA implementation on this exact impulse fixture.
REFERENCE_DB = dict(gaussian=51.94685, circle=28.59246, ring=29.15007, star4=33.31021,
                    side4=38.80953, i_font=11.39091, magatama=22.59542)


def dense_response(name, impulse):
    if name == "gaussian":
        grid = torch.arange(-30, 31, device=impulse.device)
        mask = torch.exp(-(grid[:, None].square() + grid.square()) / (2 * 10**2))
    else:
        filename = name + ("_219" if name in ("i_font", "magatama") else "") + ".png"
        with Image.open(ROOT / "kernels" / filename) as image:
            pixels = bytearray(image.convert("RGB").getchannel("R").tobytes())
            mask = torch.frombuffer(pixels, dtype=torch.uint8).to(impulse).reshape(image.height, image.width)
    # The research dense filter uses conv2d (cross-correlation).
    mask = mask.flip((0, 1)) / mask.sum()
    h, w = mask.shape
    y, x = impulse.shape[-2] // 2 - h // 2, impulse.shape[-1] // 2 - w // 2
    result = torch.zeros_like(impulse)
    result[..., y:y+h, x:x+w] = mask
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    impulse = torch.zeros((1, 3, 256, 256), device=args.device)
    impulse[:, :, 128, 128] = 1
    print("Kernel       target-peak PSNR (dB)")
    with torch.no_grad():
        for name in PRESETS:
            result = filter_rgb(impulse, name)
            target = dense_response(name, impulse)
            mse = ((result - target) / target.max()).square().mean().item()
            score = -10 * math.log10(mse)
            print(f"{name:12} {score:8.3f}")
            if not math.isclose(score, REFERENCE_DB[name], abs_tol=0.01):
                raise ValueError(f"{name} differs from the archived impulse reference")
        # An identity pyramid leaves the four phases intact. Only the 3x3 blend remains.
        mixed = spatial_to_depth_filter(impulse, [])
        expected_mix = torch.zeros_like(impulse)
        blend = impulse.new_tensor([0.25, 0.5, 0.25])
        expected_mix[:, :, 127:130, 127:130] = torch.outer(blend, blend)
        torch.testing.assert_close(mixed, expected_mix)
        print("Spatial-to-depth shuffle and neighbor blending: OK")

        diameter = torch.linspace(1, 109, 256, device=args.device).expand_as(impulse[:, :1])
        # Sum, squared L2 norm and peak of each archived SV response to the same ramp.
        reference = {
            "circle": (3.5186815, 0.0027109380, 0.0013027630),
            "ring":   (3.3105240, 0.0018363921, 0.0011365453),
            "side4":  (3.0412521, 0.0031747967, 0.0038118998),
            "star4":  (2.4500828, 0.0022393516, 0.0024568278),
        }
        for name, expected in reference.items():
            spatial = filter_sv(impulse, diameter, name)
            moments = torch.stack([spatial.sum(), spatial.square().sum(), spatial.max()])
            torch.testing.assert_close(moments, spatial.new_tensor(expected), rtol=1e-4, atol=1e-8)
            print(f"Spatial {name} ramp: OK")

        # Off-center color impulses distinguish radial from tangential sampling.
        rgb = impulse.new_zeros((1, 3, 64, 96))
        rgb[0, 0, 25, 65] = rgb[0, 1, 43, 33] = rgb[0, 2, 14, 76] = 1
        sigma_cases = {
            "gaussian":   (60, (2.60564518, 0.0005981350, 0.0005814015)),
            "rotational": (30, (2.29824018, 0.0025315774, 0.0047888560)),
            "radial":     (30, (3.13569117, 0.0038924711, 0.0041667726)),
        }
        for name, (maximum, expected) in sigma_cases.items():
            sigma = torch.linspace(0, maximum, 96).expand_as(rgb[:, :1]).to(rgb)
            result = filter_sigma(rgb, sigma, name)
            moments = torch.stack([result.sum(), result.square().sum(), result.max()])
            torch.testing.assert_close(moments, rgb.new_tensor(expected), rtol=1e-4, atol=1e-8)
            print(f"Spatial {name} sigma ramp: OK")


if __name__ == "__main__":
    main()
