# Differentiable Polyphase Filtering

This PyTorch reference implements the learned downsampling and upsampling passes, RGB intensity packing, and layer-adaptive lookup described in the [paper](https://huakaifugui2.github.io/CZ-DPF-Paper/static/pdfs/dpf-paper.pdf). The fixed-kernel presets contain the authors' learned offsets and weights.

## Quick check

Open a terminal in the downloaded `method` directory. With Python 3.10+ run:

```sh
python -m pip install torch pillow
python check.py
```

The check runs on CPU by default. Pass `--device cuda` to run it on a GPU. It filters a centered white impulse on a 256 × 256 black image with all seven presets. For each preset it compares the output with dense filtering and checks the resulting PSNR against the original implementation to within 0.01 dB. The final check varies the circle diameter from 1 to 109 pixels across the image. These are synthetic regression fixtures. Scene quality and hardware timings are reported separately in the [supplement](https://huakaifugui2.github.io/CZ-DPF-Paper/static/pdfs/supplemental_material.pdf).

## Use on an image

From `method/`, pass one float32 RGB tensor of shape `[1, 3, H, W]` on CPU or CUDA. All seven presets support dimensions divisible by eight. Pad and crop other sizes before and after filtering.

```python
import torch
from dpf import filter_rgb
from spatial import filter_circle

rgb = torch.rand(1, 3, 256, 384)
blurred = filter_rgb(rgb, "ring")
diameter = torch.linspace(1, 109, 384).expand(1, 1, 256, 384)
varying = filter_circle(rgb, diameter)
```

| Preset | Dense target used for the check |
| --- | --- |
| `gaussian` | Gaussian with σ = 10 pixels, truncated at 3σ |
| `circle`, `ring`, `star4`, `side4` | 109 × 109 aperture masks |
| `i_font`, `magatama` | 219 × 219 aperture masks |

## Method map

| Paper section | Entry point | What to inspect |
| --- | --- | --- |
| §4.2 · Polyphase optimization | [fit_kernel](fit.py) | An impulse at each sampling phase, a shifted target per phase, and one loss over all phases. Pass an odd-sized target impulse response in the pyramid's working resolution and initial taps for each pass. |
| §4.2 · Sparse filtering | [pyramid](dpf.py) | Bilinear sampling with reflection padding. The tensor for each pass has one row per tap, containing its horizontal offset, vertical offset and weight. |
| §§4.3–4.4 · Channel packing and intensity decoupling | [pack_rgb / unpack_rgb](dpf.py) | Split the intensity into even and odd columns, pack chroma at half resolution, then reconstruct RGB. |
| §4.5 · Layer-adaptive filtering | [filter_circle](spatial.py) | A working circular-aperture LUT, interpolation between neighboring diameters, and selection of one, two or three pyramid levels. |

[MIT license for the method](LICENSE) · [Paper citation](https://huakaifugui2.github.io/CZ-DPF-Paper/#bibtex)
