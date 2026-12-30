"""Shift the mean arm command for chunks that contain a gripper transition."""

import torch

from wave_read.runtime import Readout


class MeanReadout(Readout):
    def __init__(self, wave, local):
        super().__init__(wave)
        w = torch.tensor(local, dtype=torch.float64)
        if w.shape != (5, 20, 6) or not (w.min() >= 0 and (w.sum(0) - 1).abs().max() < 1e-10):
            raise ValueError("Invalid local fusion weights")
        self.register_buffer("free", w[:, 0, None, None, :])
        self.register_buffer("held", w[:, 10, None, None, :])

    def forward(self, tape):
        wave = super().forward(tape)
        sign = wave[..., 6:] > 0
        changed = (sign != sign[:, :1]).any(dim=1, keepdim=True)
        weights = torch.where(sign[None], self.held, self.free)
        target = (weights * tape[..., :6].double()).sum(0).mean(1, keepdim=True)
        arm = wave[..., :6]
        delta = (target - arm.double().mean(1, keepdim=True)).to(arm.dtype)
        return torch.cat([torch.where(changed, arm + delta, arm), wave[..., 6:]], -1)
