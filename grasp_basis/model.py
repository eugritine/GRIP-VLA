"""Local temporal bases for runs of constant predicted gripper state."""

import itertools
from functools import lru_cache

import numpy as np


@lru_cache(1024)
def transform(bits):
    """Return the block-diagonal DCT and corresponding global frequency indices."""
    s = np.asarray(bits)
    if s.shape != (10,):
        raise ValueError("Expected ten predicted gripper signs")
    edges = np.r_[0, 1 + np.flatnonzero(s[1:] != s[:-1]), 10]
    q = np.zeros((10, 10))
    freq = np.zeros(10, int)
    for a, b in itertools.pairwise(edges):
        n = b - a
        m = np.cos(np.pi / n * np.outer(np.arange(n), np.arange(n) + 0.5)) * np.sqrt(2.0 / n)
        m[0] /= np.sqrt(2.0)
        q[a:b, a:b] = m
        freq[a:b] = np.rint(np.arange(n) * 10 / n).astype(int)
    return q, freq


def project(tape, grip):
    """Use the predicted signs to distinguish local coefficients for the two states."""
    sign = (tape[..., 6] * grip[:, None, None]).sum(0) > 0
    q, k = map(np.stack, zip(*(transform(tuple(v)) for v in sign)))
    return q, k + 10 * sign
