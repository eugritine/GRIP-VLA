"""Reconstruct the arm commands and paired replay errors in Table 6 with NumPy."""

import json
from pathlib import Path

import numpy as np


def transitions(commands):
    return np.diff(commands[..., 6] > 0, axis=1).any(axis=1)


def estimates(tape, spectral, gripper, shared):
    """Apply identical coefficients and clipping order to each recorded DDIM trajectory."""
    for matrix, shape in (
        (spectral, (5, 10, 7)),
        (shared, (5, 10, 7)),
        (gripper, (5, 20, 6)),
    ):
        if (
            matrix.shape != shape
            or np.any(matrix < 0)
            or not np.allclose(matrix.sum(axis=0), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("Invalid readout weights")
    if tape.ndim != 4 or tape.shape[0] != 5 or tape.shape[2:] != (10, 7):
        raise ValueError("Expected five estimates of ten seven-dimensional actions")

    time = np.arange(10)
    q = np.cos(np.pi / 10 * np.outer(time, time + 0.5)) / np.sqrt(5)
    q[0] /= np.sqrt(2)
    coefficients = q @ tape

    def fuse(w):
        return (q.T @ (w[:, None] * coefficients).sum(axis=0)).astype(tape.dtype)

    dct = fuse(spectral)
    held = dct[None, :, :, 6:] > 0
    local = np.where(held, gripper[:, 10, None, None], gripper[:, 0, None, None])
    target = (local * tape[..., :6]).sum(axis=0).mean(axis=1, keepdims=True)
    arm = dct[..., :6]
    shift = (target - arm.astype(float).mean(axis=1, keepdims=True)).astype(tape.dtype)
    corrected = dct.copy()
    changed = transitions(dct)
    corrected[changed, :, :6] += shift[changed]
    return {
        "last": tape[-1],
        "uniform": tape.mean(axis=0),
        "shared": fuse(shared),
        "dct": dct,
        "csar": corrected,
    }


def arm_errors(archive, weights):
    """Use all eligible windows of every sampled demonstration for each paired MSE ratio."""
    with np.load(archive, allow_pickle=False) as data:
        tape, truth, labels = data["tape"], data["truth"], data["labels"]
        shared, draws = data["shared"], data["draws"]

    if truth.shape != tape.shape[1:] or labels.shape != (len(truth), 2):
        raise ValueError("Action estimates and demonstration labels must match the targets")
    if not np.isfinite(truth).all() or not np.isfinite(tape).all():
        raise ValueError("Nonfinite replay commands")
    demos, ids = np.unique(labels, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    if (
        draws.ndim != 2
        or draws.shape[1] != len(demos)
        or not np.issubdtype(draws.dtype, np.integer)
        or draws.min() < 0
        or draws.max() >= len(demos)
        or not (demos[draws, 0] == demos[:, 0]).all()
    ):
        raise ValueError("Draws must resample demonstrations within each task")

    def load(name):
        contents = (Path(weights) / f"{name}.json").read_text(encoding="utf-8")
        return np.array(json.loads(contents)["weights"], dtype=float)

    commands = estimates(tape, load("spectral"), load("gripper"), shared)
    predicted, recorded = transitions(commands["dct"]), transitions(truth)
    target = np.clip(truth[..., :6].astype(float), -1, 1)
    errors = {
        name: np.square(np.clip(a[..., :6].astype(float), -1, 1) - target).mean(axis=(1, 2))
        for name, a in commands.items()
    }

    def summarize(mask):
        sums = {
            name: np.bincount(ids[mask], weights=e[mask], minlength=len(demos))
            for name, e in errors.items()
        }
        reductions = {}
        candidate = sums["csar"]
        numerator = candidate[draws].sum(1)
        for name, baseline in sums.items():
            if name == "csar":
                continue
            denominator = baseline[draws].sum(1)
            if not (denominator > 0).all():
                raise ValueError("Relative errors require positive baseline MSE in each draw")
            gains = 100 * (1 - numerator / denominator)
            reductions[name] = {
                "delta_pct": 100 * (1 - candidate.sum() / baseline.sum()),
                "ci95_pct": np.quantile(gains, [0.025, 0.975]).tolist(),
                "demos_improved": int(np.count_nonzero(candidate < baseline)),
            }
        return {
            "windows": int(mask.sum()),
            "arm_mse_x1000": {k: 1000 * e[mask].mean() for k, e in errors.items()},
            "csar_reduction_vs": reductions,
        }

    return {
        "all": summarize(np.ones(len(truth), dtype=bool)),
        "predicted": summarize(predicted),
        "recorded": summarize(recorded),
        "overlap": int(np.count_nonzero(predicted & recorded)),
    }
