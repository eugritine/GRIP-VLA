"""Use the same five denoising steps on either side of a first-frame decision."""

import json
from pathlib import Path

import torch

from grasp_basis.runtime import MeanReadout
from phase.model import bank
from wave_read.runtime import sample_ddim

from .projection import PhaseSpan


def load(path):
    return json.loads(Path(path).read_text())


class SceneRead:
    def __init__(self, seed, device):
        self.span = PhaseSpan(bank()).eval().to(device)
        self.layer = (
            MeanReadout(
                load(f"runs/wave_read/head_{seed}.json")["weights"],
                load(f"runs/grasp_basis/head_{seed}.json")["weights"],
            )
            .eval()
            .to(device)
        )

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
        segmented = self.layer(torch.stack(tape))
        return torch.where(mask, segmented, raw), raw, segmented
