import hashlib
import json
from pathlib import Path

DIGEST = "02ab9611532be795cca8139a9321c0e480078fa6a991c0ac12c0c5afc184ddfb"


def load():
    raw = Path(__file__).with_name("plus.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    return json.loads(raw)["tasks"]


def plan(name, t, canonical):
    rows = load()[name]
    assert {r["state"] for r in rows} == set(range(12, 32))
    for i in range(12, 32):
        seed = 100000 + 100 * t + i
        yield {
            "key": f"t{t:02}_s{i:02}",
            "kind": "clean",
            "task": t,
            "source": t,
            "state": i,
            "seed": seed,
            "text": canonical,
        }
        for r in rows:
            if r["state"] == i:
                yield {
                    "key": f"t{t:02}_p{r['number']:02}",
                    "kind": "plus",
                    "task": t,
                    "source": t,
                    "state": i,
                    "seed": seed,
                    "text": r["text"],
                }
        if t == 1:
            # The two basket goals have identical geometry and different requested objects.
            yield {
                "key": f"switch_s{i:02}",
                "kind": "switch",
                "task": 1,
                "source": 0,
                "state": i,
                "seed": 100000 + i,
                "text": canonical,
            }
