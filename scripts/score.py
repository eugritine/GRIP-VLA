"""Summarize success on identical simulator starts and instruction variants."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.evaluate import requests


def scores(records):
    by_kind = defaultdict(list)
    for row in records:
        by_kind[row["kind"]].append(row["success"])
    if "pro" in by_kind:
        paired = {(r["task"], r["state"], r["kind"]): r["success"] for r in records}
        by_kind["both_wordings"] = [
            v * paired[t, state, "pro"] for (t, state, kind), v in paired.items() if kind == "clean"
        ]
        shared = defaultdict(dict)
        for r in records:
            if r.get("source") == 0:
                shared[r["state"]][r["kind"]] = r["success"]
        if "swap_pro" in by_kind:
            kinds = ("clean", "pro", "swap_clean", "swap_pro")
            by_kind["all_four"] = [int(all(group[k] for k in kinds)) for group in shared.values()]
    else:
        by_kind["overall"] = [r["success"] for r in records]
    return {k: (sum(v), len(v)) for k, v in by_kind.items()}


def read(root, rows):
    for row in rows:
        r = json.loads((root / (row["key"] + ".json")).read_text())
        if any(r[k] != v for k, v in row.items()) or r["success"] not in (0, 1):
            raise ValueError(f"Invalid outcome for {row['key']}")
        yield r


def compare(first, second):
    for a, b in zip(first, second, strict=True):
        if any(a[k] != b[k] for k in ("key", "physical", "first_views", "noise_seed")):
            raise ValueError(f"Unmatched reset or noise for {a['key']}")
    left, right = scores(first), scores(second)
    for kind, (a, n) in left.items():
        b, m = right[kind]
        yield f"{kind:16} {a:3}/{n} ({100 * a / n:6.2f}%)   {b:3}/{m} ({100 * b / m:6.2f}%)   {100 * (a - b) / n:+.2f} pp"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("heldout", "development"), default="heldout")
    parser.add_argument("policy", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    rows = requests(args.split)
    print("Outcome          Policy              Baseline            Difference")
    for line in compare(list(read(args.policy, rows)), list(read(args.baseline, rows))):
        print(line)
