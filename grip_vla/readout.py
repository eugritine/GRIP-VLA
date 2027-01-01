"""Use the same five denoising steps on either side of a first-frame decision."""

import torch

from grasp_basis.runtime import MeanReadout
from wave_read.runtime import Readout, sample_ddim

from .checkpoint import read_heads
from .projection import PhaseSpan


class SceneRead:
    def __init__(self, seed, phase):
        # Use the centroids learned by this checkpoint for both the prior and projection.
        store = {
            "goals": phase.goals.detach().cpu(),
            "views": phase.views.detach().cpu(),
            "count": phase.log_prior.detach().cpu().exp().round().long(),
        }
        device = phase.goals.device
        self.span = PhaseSpan(store).eval().to(device)
        self.layer = MeanReadout(*read_heads(seed)).eval().to(device)
        self.mode = "csar"

    def combine(self, tape, raw, mask):
        """Apply the selected estimator only to matching commands in shared scenes."""
        if self.mode == "last":
            return raw, raw, raw
        if self.mode == "dct":
            segment = Readout.forward(self.layer, tape)
        elif self.mode == "csar":
            segment = self.layer(tape)
        else:
            raise ValueError(f"Unknown readout: {self.mode}")
        return torch.where(mask, segment, raw), raw, segment

    def sample(self, net, features, g, z, sigmas, mask):
        assert mask.shape == (len(z), 1, 1) and mask.dtype == torch.bool
        tape = []

        def record(r):
            assert len(tape) == r["i"]
            tape.append(r["denoised"].clone())

        raw = sample_ddim(
            net, {"state_images": features}, z * 80, g, sigmas, disable=True, callback=record
        )
        assert len(tape) == 5
        return self.combine(torch.stack(tape), raw, mask)
