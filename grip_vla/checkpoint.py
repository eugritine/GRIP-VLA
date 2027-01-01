"""Load the GRIP-VLA reference action network and its paired spectral readout."""

import hashlib
import json
from pathlib import Path

import torch

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
ACTION_SHA256 = "0e0de438edd3f1012a0b6c666bcf727ced12ab37cea188f6b5a537a5e3b608c7"
HEAD_SHA256 = {
    "spectral": "3b5dc8af1ffe938fbf94761279714559f99bfbcfefaddabc6d30661768fda0f1",
    "gripper": "220903a6d424a908c0dfc1753bc6087555bb570cd08e17fe4760c165739cd2f8",
}


def verify_file(path, expected):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected}.")


def read_heads(seed=None):
    """Use the reference coefficients or both fitted heads from one local run."""
    if seed is None:
        paths = [WEIGHTS / f"{name}.json" for name in HEAD_SHA256]
        for path in paths:
            verify_file(path, HEAD_SHA256[path.stem])
    else:
        paths = [Path("runs") / tag / f"head_{seed}.json" for tag in ("wave_read", "grasp_basis")]
    wave, local = [json.loads(path.read_text()) for path in paths]
    for key in ("windows", "tape_sha256", "targets_sha256"):
        if wave[key] != local[key]:
            raise ValueError(f"Readout training inputs disagree on {key}")
    if seed is not None and any(head["seed"] != seed for head in (wave, local)):
        raise ValueError("Readout and training run disagree")
    if wave["windows"] != 2250:
        raise ValueError("Expected five windows from each of 450 demonstrations")
    spectral = torch.tensor(wave["weights"], dtype=torch.float64)
    gripper = torch.tensor(local["weights"], dtype=torch.float64)
    for w, shape in [(spectral, (5, 10, 7)), (gripper, (5, 20, 6))]:
        if w.shape != shape or not w.isfinite().all() or (w < 0).any():
            raise ValueError(f"Invalid readout coefficients, expected {shape}")
        if (w.sum(0) - 1).abs().max() > 1e-10:
            raise ValueError("Weights must sum to one over the five DDIM steps")
    if not torch.equal(spectral[:, 0, 6], torch.tensor(local["grip"], dtype=torch.float64)):
        raise ValueError("Gripper weights disagree")
    if not (spectral[:, :, 6] == spectral[:, :1, 6]).all():
        raise ValueError("Gripper weights must be shared across frequencies")
    return wave["weights"], local["weights"]


def phase_store(state):
    """Recover demonstration support from the stored log counts, including empty slots."""
    getters = {
        "goals": (10, 512),
        "views": (10, 9, 2, 2048),
        "motions": (10, 9, 73),
        "log_prior": (10, 9),
    }
    store = {}
    for name, shape in getters.items():
        t = state[f"inner_model.{name}"]
        if t.shape != shape or not t.isfinite().all():
            raise ValueError(f"Invalid phase memory tensor: {name}")
        store[name] = t
    store["motion"] = store.pop("motions")
    store["count"] = store.pop("log_prior").exp().round().long()
    if not (store["count"][:, 0] == 45).all() or (store["count"] > 45).any():
        raise ValueError("Invalid phase support")
    return store


def load_reference(path):
    """Check the local file before deserialization. The checkpoint contains tensors only."""
    verify_file(path, ACTION_SHA256)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return state, phase_store(state)
