"""Polyphase supervision in the sparse pyramid's working resolution (Sec. 4.2)."""
import torch

from dpf import pyramid


def fit_kernel(target, initial_passes, steps=200, lr=0.02):
    """Fit a centered 2-D impulse response. Each initial pass has rows (dx, dy, weight)."""
    if target.ndim != 2 or any(n % 2 == 0 for n in target.shape):
        raise ValueError("Expected an odd-sized 2-D target impulse response")
    if not initial_passes or len(initial_passes) % 2:
        raise ValueError("Supply L downsampling passes followed by L upsampling passes")
    if not torch.isfinite(target).all() or target.sum().abs() == 0:
        raise ValueError("Target weights must be finite with a nonzero sum")
    target = target.float() / target.sum()
    stride = 2 ** (len(initial_passes) // 2)
    # Leave a border around all phase-shifted copies of the target.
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

    passes = [torch.nn.Parameter(t.to(target).detach().clone()) for t in initial_passes]
    optimizer = torch.optim.Adam(passes, lr=lr)

    def normalized():
        return [torch.cat((p[:, :2], p[:, 2:] / p[:, 2:].sum()), dim=1) for p in passes]

    for _ in range(steps):
        optimizer.zero_grad()
        loss = (pyramid(impulses, normalized()) - reference).square().mean()
        loss.backward()
        optimizer.step()
    return [p.detach() for p in normalized()]
