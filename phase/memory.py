"""Build phase memory from the first 45 demonstrations of each LIBERO-10 task."""

import hashlib
import itertools
from pathlib import Path

import torch

BANK = Path("data/phase_train.pt")
CHECKSUM = BANK.with_suffix(".pt.sha256")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def segments(data):
    """Average each gripper phase within a demonstration, then across demonstrations."""
    ids = data["episode"]
    take = ids < 45
    ids = ids[take]
    images = data["features"][take].float()
    actions = data["actions"][take].float()
    if (
        ids.unique().tolist() != list(range(45))
        or images.shape[1:] != (2, 2048)
        or actions.shape[1:] != (10, 7)
    ):
        raise ValueError("Invalid training demonstrations")
    by_index = {}
    for j in range(45):
        x = images[ids == j]
        a = actions[ids == j]
        closed = a[:, 0, -1] > 0
        changes = (1 + (closed[1:] != closed[:-1]).nonzero().flatten()).tolist()
        cuts = [0, *changes, len(x)]
        for k, (start, end) in enumerate(itertools.pairwise(cuts)):
            meta = torch.tensor([start / len(x), end / len(x), float(closed[start])])
            descriptor = torch.cat((a[start:end].mean(0).flatten(), meta))
            by_index.setdefault(k, []).append((x[start:end].mean(0), descriptor))

    slots = []
    for rows in by_index.values():
        views, motion = zip(*rows)
        slots.append((torch.stack(views).mean(0), torch.stack(motion).mean(0), len(rows)))
    return slots, len(ids)


def build():
    rows, goals, sizes = [], [], []
    for task in range(10):
        path = Path(f"data/features/{task:02}.pt")
        data = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        phases, n = segments(data)
        rows.append(phases)
        goals.append(data["goal"].flatten())
        sizes.append(n)
    if sum(sizes) != 120379:
        raise ValueError(f"Expected 120379 training windows, got {sum(sizes)}")
    k = max(map(len, rows))
    views = torch.zeros(len(rows), k, 2, 2048)
    motion = torch.zeros(len(rows), k, 73)
    count = torch.zeros(len(rows), k, dtype=torch.long)
    for task, row in enumerate(rows):
        for j, (v, m, c) in enumerate(row):
            views[task, j] = v
            motion[task, j] = m
            count[task, j] = c
    bank = {"views": views, "motion": motion, "count": count, "goals": torch.stack(goals).float()}
    if (
        not (count[:, 0] == 45).all()
        or bank["goals"].shape != (10, 512)
        or not all(torch.isfinite(x).all() for x in bank.values())
    ):
        raise ValueError("Invalid phase memory")
    print("Training windows", sizes, "phase coverage", count.tolist())
    if BANK.exists():
        saved = torch.load(BANK, weights_only=True, map_location="cpu")
        if saved.keys() != bank.keys() or not all(torch.equal(bank[k], saved[k]) for k in bank):
            raise ValueError(f"{BANK} does not match the cached training demonstrations.")
    else:
        tmp = BANK.with_suffix(".tmp")
        torch.save(bank, tmp)
        tmp.replace(BANK)
    checksum = digest(BANK)
    tmp = CHECKSUM.with_suffix(".sha256.tmp")
    tmp.write_text(checksum + "\n")
    tmp.replace(CHECKSUM)
    print("Phase memory SHA-256", checksum)


if __name__ == "__main__":
    build()
