# Pretrained DPF weights

These files contain the learned sampling offsets, weights and lookup tables used by the DPF reference filters. The weights-only ZIP preserves their paths under `code/` and includes the [MIT license](../LICENSE). The full code ZIP includes the same files and the PyTorch implementation.

| Filters | Coefficients | Parameter keys |
| --- | --- | --- |
| Seven default fixed kernels | [presets.json](../presets.json) | Gaussian, circle, ring, Side4, Star4, letter i, magatama |
| Fixed bokeh, both archived fits | [bokeh-fixed.json](bokeh-fixed.json) | Aperture name, then archived size `75` or `149` (two or three pyramid levels) |
| Fixed Gaussian family | [gaussian-fixed.json](gaussian-fixed.json) | Working σ = 1.0–20.0 in 0.1 steps, plus 30.0 and three crossover entries |
| Spatially varying bokeh | [Circle](../circle-lut.json) · [Ring](../ring-lut.json) · [Side4](../side4-lut.json) · [Star4](../star4-lut.json) | Odd diameter 1–109 in working-grid pixels, with both fits at each layer crossover |
| Spatially varying Gaussian | [gaussian-sv.json](gaussian-sv.json) | Working σ = 0.1–30.0 in 0.1 steps; crossover entries at 3.01, 7.01 and 15.01 |
| Rotational and radial blur | [directional-sv.json](directional-sv.json) | Shared oriented-kernel fits for σ = 1.0–15.1 in 0.1 steps, with 7.01 storing the deeper fit at σ = 7 |

To apply a saved fixed Gaussian, run this in the full package's `code/` directory. RGB packing halves the working resolution, so a working σ of 5 gives a full-resolution target σ of 10.

```python
import json
from pathlib import Path
import torch
from dpf import filter_rgb

fits = json.loads(Path("weights/gaussian-fixed.json").read_text())
image = torch.rand(1, 3, 256, 384)
filtered = filter_rgb(image, fits["5.0"])
```

**Reading the coefficients.** Grouped fits store learned dilations in `factor` and mixing weights in `weights`. Explicit fits store one `[dx, dy, weight]` row per tap in each pass. Passes are ordered from the first downsampling pass through the final upsampling pass. The reference normalizes explicit tap weights within each pass.

**Using the sigma tables.** The archived Gaussian SV runtime starts filtering at σ = 1 and switches to deeper levels above 3, 7 and 15. Its directional counterpart runs over σ = 1–15 and switches above 7. The extra hundredth in a crossover key identifies the deeper fit at that same boundary. Within a depth interval, interpolate raw coefficients at adjacent tenths. For a directional field, rotate each interpolated offset by the local angle and normalize the interpolated weights per pass. Call `filter_sigma(image, sigma, kernel)` with `kernel` set to `"gaussian"`, `"rotational"` or `"radial"` in the full package. The RGB entry takes sigma in full-resolution pixels. See the [runnable example](https://github.com/huakaifugui2/CZ-DPF-Paper/tree/master/code#spatially-varying-inference-and-fitting).

**Archive sources.** Fixed Gaussian uses `opti_graduation01.py`, SV Gaussian uses `opti.py`, and directional filtering uses `rotate_ours.py`. The bokeh sets are from the corresponding `*_ours.py` and `sv_*_ours.py` modules. Complex-aperture presets preserve the DPF entries in `complex_data.py`.
