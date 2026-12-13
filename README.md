# DPF: Differentiable Polyphase Filtering for Large-Kernel Approximation

DPF approximates a large image filter with a sequence of learned sparse filters at different resolutions. It fits the filters across all sampling phases and adapts the pyramid depth when the kernel size varies across an image. Published at SIGGRAPH 2026.

[Project page](https://huakaifugui2.github.io/CZ-DPF-Paper/)

## Code

[Browse the implementation and training guide](code/). Run the checks from the extracted `code` directory. They cover seven fixed kernels, four spatially varying apertures and the Gaussian, rotational and radial blur tables.

```sh
python -m pip install torch pillow numpy
python check.py
```

For inference on your own image, see the [pretrained filter example](code/#spatially-varying-inference-and-fitting).

## Downloads

| Item | Download |
| --- | --- |
| PyTorch code, pretrained weights and checks | [ZIP · 220 KB](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/downloads/dpf-code.zip) |
| Pretrained weights only | [ZIP · 189 KB](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/downloads/dpf-weights.zip) · [Parameter index](code/weights/) |
| Paper | [Full-resolution PDF · 45.3 MB](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/download/paper-v1/DPF.Differentiable.Polyphase.Filtering.for.Large-Kernel.Approximation.pdf) · [Compact PDF · 3.3 MB](https://huakaifugui2.github.io/CZ-DPF-Paper/static/pdfs/dpf-paper-web.pdf) |
| Supplementary material | [PDF · 3.6 MB](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/download/paper-v1/supplemental_material.pdf) |
| Video | [MP4 · 249 MB](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/download/paper-v1/video.mp4) |
| Current repository, including code and project site | [ZIP](https://github.com/huakaifugui2/CZ-DPF-Paper/archive/refs/heads/master.zip) · [tar.gz](https://github.com/huakaifugui2/CZ-DPF-Paper/archive/refs/heads/master.tar.gz) |
| Project site at the original paper release (`paper-v1`) | [Release page](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/tag/paper-v1) · [ZIP](https://github.com/huakaifugui2/CZ-DPF-Paper/archive/refs/tags/paper-v1.zip) · [tar.gz](https://github.com/huakaifugui2/CZ-DPF-Paper/archive/refs/tags/paper-v1.tar.gz) |

<details>
<summary>Individual figures from the project page (PNG)</summary>

- [Fig. 1 · Teaser](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig1-teaser.png)
- [Fig. 2 · Filtering pipeline](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig2-pipeline.png)
- [Fig. 7 · Bloom](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig7-bloom.png)
- [Fig. 8 · Bokeh](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig8-bokeh.png)
- [Fig. 10 · Spatially varying bokeh](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig10-sv-bokeh.png)
- [Fig. 11 · Rotational blur](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig11-rotational-blur.png)
- [Fig. 12 · Radial blur](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig12-radial-blur.png)
- [Fig. 13 · Spatially varying Gaussian blur](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/static/images/figures/fig13-sv-gaussian.png)

</details>
