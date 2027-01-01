"""Prepare the pinned MoDE and LIBERO sources and the LIBERO-10 evaluation states."""

import argparse
import ast
import hashlib
import io
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / "deps"
DATA = ROOT / "data"
CFG = ROOT / "cfg"
LIBERO = DEPS / "LIBERO/libero/libero"
SOURCES = {
    "MoDE": (
        "https://github.com/intuitive-robots/MoDE_Diffusion_Policy.git",
        "72cf8a25eafa54316f0c6c961b620e4b6c9c3e6b",
    ),
    "LIBERO": (
        "https://github.com/Lifelong-Robot-Learning/LIBERO.git",
        "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c",
    ),
}
MODEL_SHA = "4710aba29cd9a45f177668f201768a792d82b0cbddcd7274ccd900498b71fcd0"
# SHA-256 of the concatenated hex digests in LIBERO-10 task order.
STATE_SHA = "aa133df0f5481f06140fd3f5a1ce356571497bbfdc98d265dc390338dcdcd036"


def git(path, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(path), *args], text=True
    ).strip()


def checkout(name, url, revision, check_only):
    target = DEPS / name
    if not target.exists() and not check_only:
        DEPS.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEPS) as scratch:
            clone = Path(scratch) / name
            clone.mkdir()
            git(clone, "init", "--quiet")
            git(clone, "remote", "add", "origin", url)
            git(clone, "fetch", "--depth=1", "--no-tags", "origin", revision)
            git(clone, "checkout", "--quiet", "--detach", revision)
            clone.rename(target)
    if not (target / ".git").exists() or git(target, "rev-parse", "HEAD") != revision:
        raise ValueError(f"Expected {target} at {revision}")
    if git(
        target,
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--ignore-submodules=all",
    ):
        raise ValueError(f"Tracked files differ from {revision} in {target}")
    print(name, revision)


def task_names():
    names = [row["name"] for row in json.loads((ROOT / "confirmation/tasks.json").read_text())]
    source = LIBERO / "benchmark/libero_suite_task_map.py"
    suites = ast.literal_eval(ast.parse(source.read_text()).body[0].value)
    if len(names) != 10 or names != suites["libero_10"]:
        raise ValueError("LIBERO-10 task order differs from the evaluation manifest")
    for name in names:
        if not (LIBERO / "bddl_files/libero_10" / f"{name}.bddl").is_file():
            raise FileNotFoundError(f"Missing task definition for {name}")
    return names


def initial_states(names, check_only):
    """Convert the pinned NumPy checkpoints to float64 tensors for torch.load."""
    source = LIBERO / "init_files/libero_10"
    files = {name: (source / f"{name}.pruned_init").read_bytes() for name in names}
    digests = "".join(hashlib.sha256(blob).hexdigest() for blob in files.values())
    if hashlib.sha256(digests.encode()).hexdigest() != STATE_SHA:
        raise ValueError("LIBERO-10 initial state digest mismatch")

    import numpy as np
    import torch

    output = CFG / "init_files/libero_10"
    if not check_only:
        output.mkdir(parents=True, exist_ok=True)
    core = np._core if hasattr(np, "_core") else np.core
    reconstruct = core.multiarray._reconstruct
    if reconstruct.__module__ != "numpy.core.multiarray":
        reconstruct = (reconstruct, "numpy.core.multiarray._reconstruct")
    allowed = [reconstruct, np.ndarray, np.dtype, type(np.dtype("float64"))]
    for name, blob in files.items():
        with torch.serialization.safe_globals(allowed):
            array = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        if (
            array.dtype != np.float64
            or array.ndim != 2
            or len(array) != 50
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid initial states for {name}")
        path = output / f"{name}.pruned_init"
        if not check_only:
            tmp = path.with_suffix(".tmp")
            torch.save(torch.from_numpy(array), tmp)
            tmp.replace(path)
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if (
            tensor.dtype != torch.float64
            or tensor.shape != array.shape
            or tensor.numpy().tobytes() != array.tobytes()
        ):
            raise ValueError(f"Initial state mismatch for {name}")
    print("Verified 50 initial states for each of 10 tasks")


def configure(check_only):
    import yaml

    paths = {
        "benchmark_root": str(LIBERO),
        "bddl_files": str(LIBERO / "bddl_files"),
        "init_states": str(CFG / "init_files"),
        "datasets": str(DATA),
        "assets": str(LIBERO / "assets"),
    }
    config = CFG / "config.yaml"
    if check_only:
        if yaml.safe_load(config.read_text()) != paths:
            raise ValueError(f"Run scripts/prepare.py to refresh paths in {config}")
    else:
        DATA.mkdir(exist_ok=True)
        CFG.mkdir(exist_ok=True)
        config.write_text(yaml.safe_dump(paths, sort_keys=False))
    for path in paths.values():
        if not Path(path).is_dir():
            raise FileNotFoundError(path)


def artifact(repo, kind, filename, digest, size, check_only):
    path = DATA / filename
    if not path.is_file() and not check_only:
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=repo, filename=filename, repo_type=kind, local_dir=DATA)
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Size mismatch for {path}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    print("Verified", filename)


def data_files(names, check_only, model_only=False):
    rows = json.loads((ROOT / "libero10.json").read_text())
    expected = {f"libero_10/{name}_demo.hdf5" for name in names}
    if len(rows) != len(names) or {r["path"] for r in rows} != expected:
        raise ValueError("Demo manifest does not match LIBERO-10")
    artifact(
        "mbreuss/MoDE_LIBERO_10",
        "model",
        "model_cleaned.safetensors",
        MODEL_SHA,
        None,
        check_only,
    )
    if model_only:
        return
    for row in rows:
        artifact(
            "yifengzhu-hf/LIBERO-datasets",
            "dataset",
            row["path"],
            row["lfs"]["oid"],
            row["size"],
            check_only,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files offline without writing to disk",
    )
    downloads = parser.add_mutually_exclusive_group()
    downloads.add_argument(
        "--model-only", action="store_true", help="Include only the public MoDE checkpoint"
    )
    downloads.add_argument(
        "--data",
        action="store_true",
        help="Include the public MoDE checkpoint and ten LIBERO-10 HDF5 files",
    )
    args = parser.parse_args()
    for name, (url, revision) in SOURCES.items():
        checkout(name, url, revision, args.check_only)
    names = task_names()
    initial_states(names, args.check_only)
    configure(args.check_only)
    if args.data or args.model_only:
        data_files(names, args.check_only, args.model_only)
    print("export LIBERO_CONFIG_PATH=" + shlex.quote(str(CFG)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
