"""Construct a scene compatibility graph from the two demonstration views."""

import torch
from torch.nn import functional as F


def descriptor(x, w):
    # One patch per stage-4 ResNet cell. Raw images avoid circular text conditioning.
    return torch.stack(
        [F.adaptive_avg_pool2d(a.permute(0, 3, 1, 2).float(), (7, 7)).flatten(1) for a in (x, w)], 1
    )


def build(views, goals):
    n, d, c, f = views.shape
    assert n == len(goals) and d > 1 and c == 2 and f == 147
    mean = views.mean((0, 1))
    support = F.normalize(views - mean, dim=-1).flatten(2) / c**0.5
    flat = support.flatten(0, 1)
    sim = (flat @ flat.T).fill_diagonal_(-torch.inf)
    best, idx = sim.max(-1)
    src = torch.arange(n).repeat_interleave(d)
    links = torch.eye(n, dtype=torch.bool)
    links[src, idx // d] = True
    # Bidirectional confusion indicates identical or perceptually ambiguous scenes.
    links = links & links.T
    for j in range(n):
        links = links | (links[:, j, None] & links[None, j, :])
    bound = best.reshape(n, d).amin(1)
    return {"mean": mean, "support": support, "goals": goals, "links": links, "bound": bound}
