"""Encode LIBERO-10 demonstrations with the frozen public MoDE encoders."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def tasks():
    """Pair each training instruction with its demonstrations in benchmark order."""
    rows = json.loads(Path("confirmation/tasks.json").read_text())
    return [(f"libero_10/{r['name']}_demo.hdf5", r["canonical"]) for r in rows]


def sources(root, verify_sha256=False):
    manifest = Path("libero10.json")
    files = {row["path"]: row for row in json.loads(manifest.read_text())}
    ordered = tasks()
    if len(ordered) != 10 or len(files) != 10 or set(files) != {p for p, _ in ordered}:
        raise ValueError("Expected the ten LIBERO-10 demonstration files in benchmark order.")
    for name, text in ordered:
        path = root / name
        if path.stat().st_size != files[name]["size"]:
            raise ValueError(f"Size mismatch for {path}")
        if verify_sha256:
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    sha.update(block)
            if sha.hexdigest() != files[name]["lfs"]["oid"]:
                raise ValueError(f"SHA-256 mismatch for {path}")
    return [(root / name, text) for name, text in ordered]


def validate(cache, text):
    x, a, g, ids = (cache[k] for k in ("features", "actions", "goal", "episode"))
    if (
        cache["text"] != text
        or g.shape != (1, 1, 512)
        or x.shape != (len(ids), 2, 2048)
        or a.shape != (len(ids), 10, 7)
        or ids.ndim != 1
        or torch.unique_consecutive(ids).tolist() != list(range(50))
    ):
        raise ValueError(f"Invalid cached demonstration shapes or order for {text}")
    if not all(torch.isfinite(t).all() for t in (x, a, g)):
        raise ValueError(f"Non-finite cached features or actions for {text}")


@torch.no_grad()
def encode_task(policy, demos, text, batch_size):
    if len(demos) != 50:
        raise ValueError(f"Expected 50 demonstrations for {text}")
    goal = policy.text([text])
    features, targets, episodes = [], [], []
    for episode, key in enumerate(sorted(demos, key=lambda k: int(k.split("_")[-1]))):
        d = demos[key]
        a = torch.from_numpy(d["actions"][:]).float()
        n = len(a) - 9
        if n <= 0 or a.ndim != 2 or a.shape[1] != 7 or not torch.isfinite(a).all():
            raise ValueError(f"Invalid action sequence in {key}")
        targets.append(a.unfold(0, 10, 1).transpose(1, 2).contiguous())
        episodes.append(torch.full((n,), episode, dtype=torch.int16))
        x, w = [torch.from_numpy(d["obs"][k][:n]) for k in ("agentview_rgb", "eye_in_hand_rgb")]
        if len(x) != n or len(w) != n:
            raise ValueError(f"Missing camera frames in {key}")
        for b in range(0, n, batch_size):
            xx = x[b : b + batch_size]
            ww = w[b : b + batch_size]
            features.append(policy.encode(xx, ww, goal.expand(len(xx), -1, -1)).cpu())
    cache = {
        "features": torch.cat(features),
        "actions": torch.cat(targets),
        "episode": torch.cat(episodes),
        "goal": goal.cpu(),
        "text": text,
    }
    validate(cache, text)
    return cache


def build(policy, files, shard=0, shards=1, batch_size=192):
    import h5py

    outdir = Path("data/features")
    outdir.mkdir(parents=True, exist_ok=True)
    for task in range(shard, len(files), shards):
        h5, text = files[task]
        out = outdir / f"{task:02}.pt"
        if out.is_file():
            validate(torch.load(out, map_location="cpu", weights_only=True, mmap=True), text)
            print("Verified existing cache", out)
            continue
        print("Encoding", task, text, flush=True)
        with h5py.File(h5, "r") as f:
            result = encode_task(policy, f["data"], text, batch_size)
        tmp = out.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(out)
        print("Cached", out, tuple(result["features"].shape), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data"), help="Directory containing libero_10/*.hdf5"
    )
    parser.add_argument("--verify-sha256", action="store_true", help="Also check the LFS digests")
    parser.add_argument(
        "--check-only", action="store_true", help="Validate files without loading the GPU policy"
    )
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0, help="Zero-based cache shard")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 10 or args.batch_size < 1:
        parser.error("Expected 0 <= shard < shards <= 10 and a positive batch size.")
    files = sources(args.data_root, args.verify_sha256)
    print("Verified", len(files), "LIBERO-10 demonstration files")
    if args.check_only:
        return
    from scripts.policy import Policy

    torch.backends.cudnn.allow_tf32 = True
    build(Policy(), files, args.shard, args.shards, args.batch_size)


if __name__ == "__main__":
    main()
