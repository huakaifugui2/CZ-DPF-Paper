# Differentiable Polyphase Filtering

DPF learns sparse filters on a pyramid of image resolutions. Supervision over every sampling phase fits the dense target kernel, while a diameter map selects the filtering depth for spatially varying blur.

[Project page and paper](https://huakaifugui2.github.io/CZ-DPF-Paper/)

## Run the reference kernels

Use Python 3.10+ and run these commands from `code/`. Add `--device cuda` to the check or training commands to use a GPU.

```sh
python -m pip install torch pillow numpy
python check.py
```

The check compares seven fixed filters with dense targets on a 256 × 256 RGB impulse. It checks the PSNR against the archived implementation to within 0.01 dB, checks the shuffle and blending of an impulse, and checks all four spatially varying apertures on a diameter ramp. Three additional sigma ramps check Gaussian, rotational and radial blur against the archived RGB responses. The paper reports scene metrics and GPU timings separately.

| Preset | Dense target in the check |
| --- | --- |
| `gaussian` | Gaussian with σ = 10 pixels, truncated at 3σ |
| `circle`, `ring`, `star4`, `side4` | 109 × 109 aperture masks |
| `i_font`, `magatama` | 219 × 219 aperture masks |

The [pretrained weight index](weights/) includes the full Gaussian and directional parameter tables and both archived fixed-bokeh fits. You can use a saved fit directly or train a new one below.

## Train and apply a filter

```sh
python train.py --kernel gaussian --steps 200 --output gaussian.json
```

```python
import json
from pathlib import Path
import torch
from dpf import filter_rgb

image = torch.rand(1, 3, 256, 384)
trained = json.loads(Path("gaussian.json").read_text())
blurred = filter_rgb(image, trained)
ring = filter_rgb(image, "ring")
```

Use float32 RGB with shape `[1,3,H,W]`. Each dimension must be divisible by `2**(L+1)` for a packed filter with `L` levels. All shipped fixed presets accept multiples of eight. The presets preserve the archived coefficients. The training command starts a fresh fit, and its result depends on the initialization, learning rate and step count.

## How the paper maps to code

| Section | Implementation |
| --- | --- |
| §4.2 · Polyphase training | [fit.py](fit.py) places impulses at all `(2**L)²` phases and minimizes the error against shifted target responses with Adam. Symmetric kernels learn shared group dilations and weights. The letter and magatama learn independent taps. Targets live at the working resolution of the pyramid. |
| §4.2 · Inference | [pyramid](dpf.py) applies `L` bilinear sparse downsampling passes and `L` upsampling passes with the fitted offsets and weights. |
| §4.3 · Spatial-to-depth | [spatial_to_depth_filter](dpf.py) packs each 2 × 2 neighborhood into four channels per input channel, filters at half resolution, shuffles back and blends neighbors with separable weights `[¼, ½, ¼]`. |
| §4.4 · Intensity-decoupled sampling | [filter_rgb](dpf.py) packs the even and odd columns of intensity and two downsampled chroma planes into four channels. The archived implementation orders chroma as `B−Y, R−Y`; unpacking uses the matching inverse. |
| §4.5 · Layer-adaptive filtering | [build_lut](fit.py) fits neighboring depths and assigns diameter intervals. [filter_sv](spatial.py) interpolates taps within each interval and selects the shallow or deep response at each pixel. [filter_sigma](infer.py) applies the Gaussian and directional sigma tables through the same adaptive pyramid. |

## Spatially varying inference and fitting

From `code/`, run a pretrained filter on an RGB image.

```sh
python infer.py input.png output.png --kernel rotational --sigma 20
```

Choose `gaussian`, `rotational` or `radial`. Add `--map strength.png` for a per-pixel sigma. The map must match the image size. Black gives σ = 0 and white gives the requested σ, in full-resolution pixels. Gaussian accepts 0–60 and the two directional filters accept 0–30. With no map, sigma is constant. Rotational and radial sampling follow the tangent and radius around the image center.

```python
from infer import filter_sigma

sigma = torch.linspace(0, 30, image.shape[-1]).expand_as(image[:, :1])
result = filter_sigma(image, sigma, "radial")
```

The RGB path packs the image and halves sigma before lookup. With `packed=False`, the function filters the supplied channels on their current grid, with sigma in working pixels. At working σ < 1, the pyramid passes through its input. RGB packing and unpacking still apply. The function extends the right and bottom edges when needed to fit the pyramid and crops back to the input size.

The four aperture filters take a diameter map.

```python
from spatial import filter_sv

diameter = torch.linspace(1, 109, 384).expand(1, 1, 256, 384)
varying = filter_sv(image, diameter, "star4")
```

The archived implementation selects a separate LUT for each aperture. The diameter `d` is measured in working-grid pixels. When using the archived packed RGB convention, resize the full-resolution diameter map to the packed grid and halve its values before lookup.

| Aperture and coefficients | Identity | 1 level | 2 levels | 3 levels |
| --- | --- | --- | --- | --- |
| [Circle](circle-lut.json) | 1 ≤ d < 3 | 3 ≤ d ≤ 15 | 15 < d ≤ 55 | 55 < d ≤ 109 |
| [Ring](ring-lut.json) | 1 ≤ d < 3 | 3 ≤ d ≤ 15 | 15 < d ≤ 55 | 55 < d ≤ 109 |
| [Side4](side4-lut.json) | 1 ≤ d < 3 | 3 ≤ d ≤ 19 | 19 < d ≤ 55 | 55 < d ≤ 109 |
| [Star4](star4-lut.json) | 1 ≤ d < 3 | 3 ≤ d ≤ 25 | 25 < d ≤ 55 | 55 < d ≤ 109 |

The thresholds come from `sv_bokeh_bloom.py::sv_bokeh_ours`; the coefficients come from its four `results/parameters/sv_*_ours.py` imports. At a crossover both fits are stored. For example, the Side4 entries `19` and `19.1` hold the one- and two-level fits at the same diameter of 19. The exact boundary uses the shallower fit. During upsampling each pixel selects between the saved downsampling response and the deeper reconstruction.

To fit a new table, run the small circle example below. For each sampled odd diameter, the builder compares the optimized polyphase errors of adjacent depths. Following Algorithm 1, it assigns the first strict crossover to the current interval and advances the depth for larger diameters. The table records the fitted boundaries and parameters together.

```sh
python train.py --kernel circle --sv-max-width 15 --levels 2 --steps 80 --output circle.json
```

```python
from spatial import filter_sv

table = json.loads(Path("circle.json").read_text())
result = filter_sv(image, diameter.clamp(max=15), table)
```

[Supplementary algorithm](https://huakaifugui2.github.io/CZ-DPF-Paper/static/pdfs/supplemental_material.pdf) · [MIT license](LICENSE) · [Citation](https://huakaifugui2.github.io/CZ-DPF-Paper/#bibtex)
