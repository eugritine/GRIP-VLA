"""Fit the local weights used for gripper-conditioned arm correction."""

import numpy as np

from grasp_basis.model import project
from wave_read.model import simplex


def train(x, y, prior):
    """Fit both gripper states. The runtime uses the DC rows at indices 0 and 10."""
    q, groups = project(x, prior[:, 0, 6])
    u = q @ x[..., :6]
    v = q @ y[..., :6]
    # Retain the spectral prior at any frequency absent from the training windows.
    w = np.tile(prior[:, :, :6], (1, 2, 1))
    for k in np.unique(groups):
        idx = groups == k
        a, b = u[:, idx], v[idx]
        for j in range(6):
            w[:, k, j] = simplex(a[..., j], b[..., j])
    return w
