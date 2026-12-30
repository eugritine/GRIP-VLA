"""Apply the fitted spectral weights to five estimates of one action chunk."""

import torch
from torch import nn


class Readout(nn.Module):
    def __init__(self, weights):
        super().__init__()
        w = torch.tensor(weights, dtype=torch.float64)
        if w.shape != (5, 10, 7) or not (w.min() >= 0 and (w.sum(0) - 1).abs().max() < 1e-10):
            raise ValueError("Invalid spectral fusion weights")
        t = torch.arange(10, dtype=torch.float64)
        q = torch.cos(torch.pi / 10 * t[:, None] * (t + 0.5)) / 5**0.5
        q[0] /= 2**0.5
        self.register_buffer("q", q)
        self.register_buffer("w", w[:, None])

    def forward(self, tape):
        if tape.ndim != 4 or tape.shape[0] != 5 or tape.shape[2:] != (10, 7):
            raise ValueError("Expected DDIM estimates of shape [5, batch, 10, 7]")
        return (self.q.T @ ((self.q @ tape.double()) * self.w).sum(0)).to(tape.dtype)


def sample_ddim(*args, **kwargs):
    """Load the MoDE sampler only when generating a new trajectory."""
    from mode.models.edm_diffusion.gc_sampling import sample_ddim as sample

    return sample(*args, **kwargs)
