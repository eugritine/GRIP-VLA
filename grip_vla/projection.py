"""Separate language-induced camera changes along and across demonstration phases."""

import torch
from torch import nn
from torch.nn import functional as F


class PhaseSpan(nn.Module):
    """Joint external/wrist directions from successive training phase centroids."""

    def __init__(self, store):
        super().__init__()
        goals = store["goals"].flatten(1).float()
        self.register_buffer("goals", goals[:, None])
        self.register_buffer("keys", F.normalize(goals, dim=-1))
        frames = []
        for centers, counts in zip(store["views"], store["count"]):
            valid = centers[counts > 0].double().flatten(1)
            directions = valid.diff(dim=0)
            # Keep the full row space of the centroid differences.
            rank = int(torch.linalg.matrix_rank(directions))
            q = torch.linalg.svd(directions, full_matrices=False).Vh[:rank]
            torch.testing.assert_close((directions @ q.T) @ q, directions, atol=1e-9, rtol=1e-8)
            frames.append(q.float())
        self.register_buffer("basis", nn.utils.rnn.pad_sequence(frames, batch_first=True))
        self.ranks = [len(q) for q in frames]

    def retrieve(self, g):
        return (F.normalize(g.float().flatten(1), dim=-1) @ self.keys.T).argmax(-1)

    def split(self, raw, anchor, index):
        assert raw.shape == anchor.shape and raw.shape[1:] == (2, 2048)
        basis = self.basis[index]
        delta = (anchor - raw).float().flatten(1)
        phase = (basis.transpose(1, 2) @ (basis @ delta.unsqueeze(-1))).squeeze(-1)
        return phase.reshape_as(raw), (delta - phase).reshape_as(raw)
