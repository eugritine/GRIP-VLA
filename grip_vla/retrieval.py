"""Match instruction tokens and intersect the two camera votes."""

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .bank import descriptor


class CrossView(nn.Module):
    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        support = bridge.support.unflatten(-1, (2, -1)).permute(2, 0, 1, 3)
        self.register_buffer("examples", F.normalize(support.flatten(1, 2), dim=-1))

    def votes(self, obs, exclude=None):
        scores = torch.einsum("bcf,ckf->bck", F.normalize(obs, dim=-1), self.examples)
        if exclude is not None:
            scores[torch.arange(len(obs), device=obs.device), :, exclude] = -torch.inf
        return scores.argmax(-1) // self.bridge.support.shape[1]


BANK = Path("data/consensus.pt")


class Gate:
    """Count goals compatible with both independent nearest-view votes."""

    def __init__(self):
        data = torch.load(BANK, map_location="cpu", weights_only=True)
        self.mean = data["mean"]
        self.links = data["links"]
        support = data["support"]
        if (
            self.mean.shape != (2, 147)
            or support.shape != (10, 45, 294)
            or self.links.shape != (10, 10)
            or self.links.dtype != torch.bool
        ):
            raise ValueError("Unexpected training camera dimensions")
        self.views = CrossView(SimpleNamespace(support=support)).eval()

    @staticmethod
    def _image(image):
        if not isinstance(image, torch.Tensor) or image.dtype != torch.uint8:
            raise TypeError("Expected a uint8 camera tensor")
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.shape != (1, 224, 224, 3):
            raise ValueError("Expected a single 224 x 224 RGB image, channels last")
        # The live resolver receives device tensors. Score on CPU with the same
        # single-pair numerical path used to verify the reference camera votes.
        return image.detach().cpu().contiguous()

    @torch.inference_mode()
    def __call__(self, x, w):
        with torch.autocast(device_type="cpu", enabled=False):
            obs = descriptor(self._image(x), self._image(w)) - self.mean
            external, wrist = self.views.votes(obs)[0].tolist()
            count = int((self.links[external] & self.links[wrist]).sum())
        return {"external": external, "wrist": wrist, "count": count, "active": count > 1}


def common(gate, vote):
    """Return the full training-graph intersection, before any text filtering."""
    links = gate.links
    if links.shape != (10, 10) or links.dtype != torch.bool or links.device.type != "cpu":
        raise ValueError("Expected a CPU boolean 10 by 10 training graph")
    x, w = vote["external"], vote["wrist"]
    if any(type(i) is not int or not 0 <= i < 10 for i in (x, w)):
        raise ValueError("Invalid camera vote")
    support = links[x] & links[w]
    if type(vote["count"]) is not int or int(support.sum()) != vote["count"]:
        raise ValueError("Camera vote count disagrees with training graph")
    return support


@torch.inference_mode()
def encode(clip, text):
    from mode.models.networks.clip import tokenize

    tokens = tokenize([text]).to(clip.positional_embedding.device)
    hidden = []
    hook = clip.ln_final.register_forward_hook(lambda module, inputs, out: hidden.append(out))
    try:
        goal = clip.encode_text(tokens).float()[:, None]
    finally:
        hook.remove()
    assert len(hidden) == 1 and tokens.shape == (1, 77)
    end = int(tokens[0].argmax())
    words = hidden[0][0, 1:end].float()
    assert len(words) > 0
    return goal, F.normalize(words, dim=-1)


class WordBank(nn.Module):
    def __init__(self, entries):
        super().__init__()
        lengths = torch.tensor([x.shape[0] for x in entries], device=entries[0].device)
        words = nn.utils.rnn.pad_sequence(entries, batch_first=True)
        self.register_buffer("words", words)
        self.register_buffer(
            "valid", torch.arange(words.shape[1], device=words.device)[None] < lengths[:, None]
        )

    def forward(self, tokens):
        # Symmetric, length-normalized maximum cosine matching. Exclude SOT, EOT and padding.
        sim = self.words @ tokens.T
        query = sim.masked_fill(~self.valid[:, :, None], -torch.inf).amax(1).mean(1)
        key = sim.amax(2).masked_fill(~self.valid, 0.0).sum(1) / self.valid.sum(1)
        return (query + key) * 0.5
