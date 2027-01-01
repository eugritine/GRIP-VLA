"""Build the camera bank from the initial observations of demonstrations 0–44."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import torch

from grip_vla.bank import build, descriptor
from scripts.cache import tasks


def assemble(store=None):
    views = []
    goals = []
    for t, (name, text) in enumerate(tasks()):
        path = Path("data") / name
        if store is None:
            cache = torch.load(
                f"data/features/{t:02}.pt", mmap=True, map_location="cpu", weights_only=True
            )
            assert cache["text"] == text
            goals.append(cache["goal"].clone())
        else:
            goals.append(store["goals"][t].view(1, 1, -1))
        rows = []
        with h5py.File(path, "r") as f:
            for j in range(45):
                obs = f[f"data/demo_{j}/obs"]
                frames = [
                    torch.from_numpy(obs[k][:1]) for k in ["agentview_rgb", "eye_in_hand_rgb"]
                ]
                assert all(v.shape == (1, 128, 128, 3) for v in frames)
                rows.append(descriptor(*frames))
        views.append(torch.cat(rows))
    return build(torch.stack(views), torch.cat(goals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Read canonical embeddings from a verified local checkpoint"
    )
    args = parser.parse_args()
    store = None
    if args.checkpoint is not None:
        from grip_vla.checkpoint import load_reference

        _, store = load_reference(args.checkpoint)
    bank = assemble(store)
    out = Path("data/consensus.pt")
    assert not out.exists()
    torch.save(bank, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    meta = {
        "demos": 450,
        "digest": hashlib.sha256(out.read_bytes()).hexdigest(),
        "links": bank["links"].int().tolist(),
        "bound": bank["bound"].tolist(),
    }
    print(json.dumps(meta))
    Path("runs/grounding").mkdir(exist_ok=True, parents=True)
    Path("runs/grounding/bank.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
