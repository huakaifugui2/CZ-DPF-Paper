"""Polyphase fitting (Sec. 4.2) and adjacent-depth selection (supplement, Alg. 1)."""
import math

import torch

from dpf import grouped_passes, pyramid


def phase_targets(target, levels):
    """Supervise one shifted impulse per (x mod 2**L, y mod 2**L) phase."""
    if target.ndim != 2 or min(target.shape) < 1 or any(n % 2 == 0 for n in target.shape):
        raise ValueError("Expected an odd-sized 2-D impulse response")
    if not torch.isfinite(target).all() or target.sum().abs() == 0:
        raise ValueError("Target weights must be finite with a nonzero sum")
    target = target.float() / target.sum()
    stride = 2 ** levels
    side = ((2 * max(target.shape) + 3 * stride - 1) // stride) * stride
    center = side // 2
    impulses = target.new_zeros(1, stride**2, side, side)
    reference = torch.zeros_like(impulses)
    h, w = target.shape
    for phase in range(stride**2):
        dy, dx = divmod(phase, stride)
        y, x = center + dy, center + dx
        impulses[0, phase, y, x] = 1
        top, left = y - h // 2, x - w // 2
        reference[0, phase, top:top+h, left:left+w] = target
    return impulses, reference


def _fit(target, levels, parameters, passes, steps, lr):
    if steps < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Use a positive step count and learning rate")
    impulses, truth = phase_targets(target, levels)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        error = pyramid(impulses, passes()) - truth
        error.square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        error = pyramid(impulses, passes()) - truth
        # Compare distortion per phase without scaling it by the padded canvas area.
        score = error.square().sum(dim=(-1, -2)).mean().item()
    if not math.isfinite(score):
        raise ValueError("Fit diverged. Reduce the learning rate.")
    return score


def fit_kernel(target, initial_passes, steps=200, lr=0.02):
    """Fit independently positioned taps for asymmetric kernels."""
    if not initial_passes or len(initial_passes) % 2:
        raise ValueError("Supply L downsampling passes followed by L upsampling passes")
    raw = [torch.nn.Parameter(t.to(device=target.device, dtype=torch.float32).detach().clone())
           for t in initial_passes]

    def normalized():
        return [torch.cat((p[:, :2], p[:, 2:] / p[:, 2:].sum()), dim=1) for p in raw]

    _fit(target, len(raw) // 2, raw, normalized, steps, lr)
    return [p.detach() for p in normalized()]


def fit_grouped(target, levels=2, steps=200, lr=0.05):
    """Fit shared offsets and weights from the Dual Kawase initialization."""
    if levels < 1:
        raise ValueError("Use at least one pyramid level")
    factor = torch.nn.Parameter(torch.ones(3 * levels, device=target.device))
    weights = torch.nn.Parameter(factor.new_tensor([0.5] * levels + [0.67] * levels))
    score = _fit(target, levels, [factor, weights], lambda: grouped_passes(factor, weights),
                 steps, lr)
    return {"factor": factor.tolist(), "weights": weights.tolist()}, score


def build_lut(targets, max_levels=3, steps=200, lr=0.05):
    """Fit grouped kernels on diameters 1,3,... and retain fits on both sides of a crossover."""
    widths = sorted(targets)
    if not widths or widths != list(range(1, widths[-1] + 1, 2)) or max_levels < 1:
        raise ValueError("Use consecutive odd widths starting at one and a positive max_levels")
    fits = {}
    for width in widths:
        impulses, truth = phase_targets(targets[width], 0)
        fits[width, 0] = ({}, (impulses - truth).square().sum().item())
    starts, entries = [], {}
    first = 0
    for level in range(max_levels):
        for width in widths[first:]:
            fits[width, level+1] = fit_grouped(targets[width], level+1, steps, lr)
        cross = next((i for i in range(first, len(widths))
                      if fits[widths[i], level][1] > fits[widths[i], level+1][1]), len(widths)-1)
        if level:
            for width in widths[first:cross+1]:
                entries[str(width)] = fits[width, level][0]
        if cross == len(widths)-1:
            break
        boundary = widths[cross]
        starts.append(boundary)
        key = str(boundary) if level == 0 else f"{boundary}.1"
        entries[key] = fits[boundary, level+1][0]
        first = cross + 1
    else:
        for width in widths[first:]:
            entries[str(width)] = fits[width, max_levels][0]
    return {"starts": starts, "max_width": widths[-1], "include_start": False, "entries": entries}
