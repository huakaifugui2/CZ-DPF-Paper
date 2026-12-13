# DPF: Differentiable Polyphase Filtering for Large-Kernel Approximation

DPF approximates a large image filter with a sequence of learned sparse filters at different resolutions. It fits the filters across all sampling phases and adapts the pyramid depth when the kernel size varies across an image. Published at SIGGRAPH 2026.

[Project page, paper and video](https://huakaifugui2.github.io/CZ-DPF-Paper/)

## Code

[Download the standalone code ZIP](https://raw.githubusercontent.com/huakaifugui2/CZ-DPF-Paper/master/downloads/dpf-code.zip) · [Training and inference guide](code/)

From the extracted `code` directory, install the dependencies and check the seven reference kernels:

```sh
python -m pip install torch pillow
python check.py
```

[Paper PDF](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/download/paper-v1/DPF.Differentiable.Polyphase.Filtering.for.Large-Kernel.Approximation.pdf) · [Supplement](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/download/paper-v1/supplemental_material.pdf) · [Video](https://github.com/huakaifugui2/CZ-DPF-Paper/releases/download/paper-v1/video.mp4)
