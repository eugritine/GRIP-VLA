"""Fit convex combinations of the five clean DDIM estimates in the DCT basis."""

import numpy as np


def basis():
    """Orthonormal DCT-II matrix for a ten-action chunk."""
    q = np.cos(np.pi / 10 * np.outer(np.arange(10), np.arange(10) + 0.5)) / np.sqrt(5.0)
    q[0] /= np.sqrt(2.0)
    np.testing.assert_allclose(q @ q.T, np.eye(10), atol=1e-14)
    return q


def simplex(x, y):
    """Solve least squares on all nonempty faces of the five-weight simplex."""
    e = x.reshape(5, -1).astype(float) - y.reshape(1, -1)
    gram = e @ e.T / e.shape[1]
    best = None
    for mask in range(1, 32):
        i = np.flatnonzero((mask >> np.arange(5)) & 1)
        # The last row and column impose a unit sum on this face.
        a = np.ones((len(i) + 1, len(i) + 1))
        a[:-1, :-1] = gram[np.ix_(i, i)]
        a[-1, -1] = 0
        w = np.zeros(5)
        w[i] = np.linalg.lstsq(a, np.eye(len(i) + 1)[-1], rcond=None)[0][:-1]
        if w.min() < -1e-10:
            continue
        w = w.clip(0)
        w /= w.sum()
        cost = w @ gram @ w
        if best is None or cost < best[0]:
            best = cost, w
    if best is None:
        raise ArithmeticError("No feasible fusion weights")
    cost, w = best
    if not (gram @ w >= cost - 1e-10).all():
        raise ArithmeticError("Fusion weights failed the simplex optimality check")
    return w


def fit(tape, target, shared=False):
    """Fit one vector per arm coordinate and frequency, and one for the gripper."""
    q = basis()
    x = q @ tape.astype(float)
    y = q @ target.astype(float)
    out = np.zeros((5, 10, 7))
    for j in range(7):
        if shared or j == 6:
            out[:, :, j] = simplex(x[..., j], y[..., j])[:, None]
        else:
            for k in range(10):
                out[:, k, j] = simplex(x[:, :, k, j], y[:, k, j])
    return out


def apply(tape, w):
    q = basis()
    u = (w[:, None] * (q @ tape.astype(float))).sum(0)
    return (q.T @ u).astype("f")
