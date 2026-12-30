"""Fit both CSAR heads from a phase checkpoint or its saved training estimates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from grasp_basis.fit import train as fit_local
from wave_read.fit import TAPE_SHAPE, TARGET_SHAPE, replay
from wave_read.fit import train as fit_spectral


def read_array(path, shape):
    """Read a row-major, little-endian float32 array without a header."""
    if path.stat().st_size != 4 * np.prod(shape):
        raise ValueError(f"Expected {shape} float32 values in {path}")
    return np.fromfile(path, dtype="<f4").reshape(shape)


def check(weights, shape):
    if weights.shape != shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"Expected finite, nonnegative weights with shape {shape}")
    np.testing.assert_allclose(weights.sum(0), 1.0, rtol=0, atol=1e-10)


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(242, 243, 244))
    parser.add_argument("--device", default="cpu", help="PyTorch replay device (default: cpu)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--tape", type=Path, help="Optional raw float32 estimates [5, 2250, 10, 7]")
    parser.add_argument("--targets", type=Path, help="Matching raw float32 labels [2250, 10, 7]")
    args = parser.parse_args()
    if bool(args.tape) != bool(args.targets):
        parser.error("Supply --tape and --targets together")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    if args.tape:
        tape = read_array(args.tape, TAPE_SHAPE)
        targets = read_array(args.targets, TARGET_SHAPE)
    else:
        tape, targets = replay(args.seed, args.device, args.batch_size)

    spectral = fit_spectral(tape, targets)
    check(spectral, (5, 10, 7))
    if not np.array_equal(spectral[:, :, 6], np.broadcast_to(spectral[:, :1, 6], (5, 10))):
        raise ValueError("Gripper weights must be constant across frequencies")
    local = fit_local(tape, targets, spectral)
    check(local, (5, 20, 6))

    metadata = {
        "seed": args.seed,
        "windows": len(targets),
        "tape_sha256": hashlib.sha256(tape.tobytes()).hexdigest(),
        "targets_sha256": hashlib.sha256(targets.tobytes()).hexdigest(),
    }
    name = f"head_{args.seed}.json"
    save(args.output_dir / "wave_read" / name, dict(metadata, weights=spectral.tolist()))
    save(
        args.output_dir / "grasp_basis" / name,
        dict(metadata, weights=local.tolist(), grip=spectral[:, 0, 6].tolist()),
    )


if __name__ == "__main__":
    main()
