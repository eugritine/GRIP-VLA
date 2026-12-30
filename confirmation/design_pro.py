"""Fixed test-only initial states and public wordings. Separate from the development suite."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIGEST = "a014745eee306c3aef613f929711321af45b655718b869624b194ffc42ce5f8f"
TASKS = "c29705db7294050a4856ec8d6322dc2a1d924c886bc9905aa793322f54be14a9"


def load(name, checksum):
    raw = (ROOT / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == checksum
    return json.loads(raw)


def plan_all():
    meta = load("pro.json", DIGEST)
    tasks = load("tasks.json", TASKS)
    assert meta["states"] == list(range(32, 50))
    assert set(meta["items"]) == {x["name"] for x in tasks} and len(tasks) == 10
    rows = {}
    for t, info in enumerate(tasks):
        options = meta["items"][info["name"]]
        assert len(options) == 3 and not any(v["prior_overlap"] for v in options)
        for state in meta["states"]:
            choice = (state - 32) % 3
            for source in [1, 0] if t == 1 else [t]:
                for changed in (False, True):
                    mode = "pro" if changed else "clean"
                    if source != t:
                        mode = "swap_" + mode
                    key = f"t{t:02}_{mode}_{state:02}"
                    rows[key] = {
                        "key": key,
                        "task": t,
                        "source": source,
                        "state": state,
                        "seed": 100000 + source * 100 + state,
                        "kind": mode,
                        "text": options[choice]["text"] if changed else info["canonical"],
                        "variant": choice if changed else None,
                    }
    assert len(rows) == 396
    return rows
