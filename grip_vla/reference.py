"""A single Phase checkpoint with a shared, episode-local grounding decision."""

import torch

from phase.model import PhasePolicy

from .readout import SceneRead


def resolve(support, words, nearest):
    """Select a token match when the camera intersection identifies that goal."""
    count = support.long().sum(1)
    corroborated = (count == 1) & support.gather(1, words[:, None]).squeeze(1)
    key = torch.where(corroborated, words, nearest)
    allow = support.gather(1, key[:, None]).squeeze(1)
    return key, allow, allow & (count > 1)


class GroundedPhase:
    def __init__(self, net, seed=242, batch=1):
        phase = net.inner_model
        if (
            net.training
            or not isinstance(phase, PhasePolicy)
            or not phase.use_memory
            or "retrieve" in vars(phase)
            or batch < 1
        ):
            raise ValueError("Expected a freshly loaded Phase checkpoint before specialization")
        self.readout = SceneRead(seed, phase.goals.device)
        self.span = self.readout.span
        assert torch.equal(phase.keys, self.span.keys)
        assert torch.equal(phase.goals, self.span.goals[:, 0]) and phase.goals.shape == (10, 512)
        self.original = phase.retrieve
        self.capacity = batch
        self.size = batch
        # Update the persistent route buffers once per episode.
        self.support = torch.zeros(batch, 10, dtype=torch.bool, device=phase.goals.device)
        self.words = torch.zeros(batch, dtype=torch.long, device=phase.goals.device)
        phase.retrieve = self.retrieve

    def set_scene(self, support, words):
        n = len(support)
        if (
            support.ndim != 2
            or not 0 < n <= self.capacity
            or support.shape != (n, 10)
            or support.dtype != torch.bool
            or words.shape != (n,)
            or words.dtype != torch.long
            or words.min() < 0
            or words.max() >= 10
        ):
            raise ValueError(
                "Expected the original camera intersection and one text proposal per episode"
            )
        self.size = n
        self.support[:n].copy_(support)
        self.words[:n].copy_(words)

    def keys(self, g):
        assert g.shape == (self.size, 1, 512)
        return resolve(self.support[: self.size], self.words[: self.size], self.original(g))

    def retrieve(self, g):
        return self.keys(g)[0]

    def condition(self, g):
        key, allowed, _ = self.keys(g)
        return torch.where(allowed[:, None, None], self.span.goals[key], g)

    def project(self, raw, alternate, g):
        key, allowed, _ = self.keys(g)
        _, residual = self.span.split(raw, alternate, key)
        return torch.where(allowed[:, None, None], raw + residual, raw)
