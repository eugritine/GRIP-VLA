"""Freeze the released LIBERO-Plus task list. Only the instruction varies."""

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

REV = "4976dc30028e805ff8094b55501d532c48fec182"


def make(repo=Path("deps/LIBERO-plus")):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    assert git("rev-parse", "HEAD") == REV
    root = repo / "libero/libero"
    src = root / "benchmark/libero_suite_task_map.py"
    paths = git("ls-tree", "-r", REV, "libero/libero").splitlines()
    blobs = {p.split("\t")[1]: p.split()[2] for p in paths}

    def read(p):
        b = p.read_bytes()
        sha = hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
        assert sha == blobs[str(p.relative_to(repo))]
        return b.decode()

    tasks = ast.literal_eval(ast.parse(read(src)).body[0].value)["libero_10"]
    grouped = {}
    for entry in tasks:
        if "_language_" not in entry:
            continue
        name, part = entry.split("_language_")
        no, suffix = part.split("_view_")
        assert suffix == "0_0_100_0_0_initstate_0"
        path = root / "bddl_files/libero_10" / (entry.split("_view_")[0] + ".bddl")
        (txt,) = re.findall(r"\(:language\s+([^()]+)\)", read(path))
        grouped.setdefault(name, []).append(
            {"number": int(no), "text": " ".join(txt.lower().split())}
        )
    assert len(grouped) == 10 and sum(map(len, grouped.values())) == 383
    for name, items in grouped.items():
        items.sort(key=lambda i: i["number"])
        assert len({i["number"] for i in items}) == len(items)
        # Rotate the rewrites over the twenty development states.
        for j, p in enumerate(items):
            p["state"] = 12 + j % 20
    return {"revision": REV, "tasks": grouped}


if __name__ == "__main__":
    data = make()
    print([(k, len(v)) for k, v in data["tasks"].items()])
    print(len({r["text"] for v in data["tasks"].values() for r in v}))
    Path("language/plus.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
