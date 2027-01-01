"""Compute GRIP-VLA Tables 1–7 from paired outcomes and recorded actions on CPU."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

if __package__:
    from .fusion import arm_errors
else:
    from fusion import arm_errors

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WEIGHTS = ROOT.parent / "weights"
DRAWS = 10_000
BOOTSTRAP_SEED = 242  # Cluster resampling only.
COMPARATORS = ("flower", "moira", "dp", "mtil", "r2", "clare")
READOUTS = ("last", "dct", "mean")
REPLAY = ("uniform", "support_only", "vision_only", "full", "last_two", "last_only")
PATHS = ("raw_both", "raw_camera", "raw_value", "full")


def read_csv(folder, name, columns, seed=None, seed_field="training_seed"):
    required = columns.split()
    if seed is not None:
        required.append(seed_field)
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required) <= set(fields):
            raise ValueError(f"{name}: expected unique columns including {required}")
        for row in reader:
            if None in row or any(row[k] is None for k in required):
                raise ValueError(f"{name}: malformed row {reader.line_num}")
            if seed is None or row[seed_field] == str(seed):
                yield {k: row[k] for k in required}


def bit(value):
    if value not in ("0", "1"):
        raise ValueError("Success indicators must be 0 or 1")
    return int(value)


def insert(mapping, key, value):
    if key in mapping:
        raise ValueError(f"Duplicate observation for {key}")
    mapping[key] = value


def rate(wins, n):
    return {"successes": wins, "requests": n, "pct": 100 * wins / n}


def task_interval(task_differences):
    """Resample whole tasks with all starts and both wordings together."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(task_differences)
    draw = rng.integers(0, n, (DRAWS, n))
    means = np.asarray(task_differences)[draw].mean(1)
    return np.quantile(100 * means, [0.025, 0.975]).tolist()


def paired_counts(rows, treatment, control):
    return {
        "retained": sum(r[control] * r[treatment] for r in rows),
        "recovered": sum(r[treatment] > r[control] for r in rows),
        "lost": sum(r[treatment] < r[control] for r in rows),
    }


def paired_effect(records, weights):
    """Stratify by source task and resample physical starts with all requests."""
    starts = defaultdict(list)
    sources = {}
    for row in records:
        key = row["physical"]
        task = int(row["source"])
        if not key or sources.setdefault(key, task) != task:
            raise ValueError("Each physical start must identify one source task")
        starts[key].append(sum(w * row[k] for k, w in weights.items()))
    if not starts:
        raise ValueError(f"No paired observations for {list(weights)}")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    numerator = np.zeros(DRAWS)
    denominator = np.zeros(DRAWS)
    for task in sorted(set(sources.values())):
        keys = sorted(k for k in starts if sources[k] == task)
        totals = np.array([sum(starts[k]) for k in keys])
        counts = np.array([len(starts[k]) for k in keys])
        draw = rng.choice(len(keys), size=(DRAWS, len(keys)))
        numerator += totals[draw].sum(axis=1)
        denominator += counts[draw].sum(axis=1)
    return {
        "requests": len(records),
        "starts": len(starts),
        "delta_pp": 100 * sum(map(sum, starts.values())) / len(records),
        "ci95_pp": np.quantile(100 * numerator / denominator, [0.025, 0.975]).tolist(),
    }


def confirmation(folder, seed):
    """Table 1 pairs both wordings at each start, then compares by task."""
    policies = ("flower", "base", "goal_segment")
    panel = defaultdict(dict)
    swaps = defaultdict(dict)
    swap_targets = {}
    anchors = {}
    columns = "policy task physical kind first_views noise_seed success"
    if seed is not None:
        columns += " training_seed"
    for r in read_csv(folder, "confirmation", columns):
        policy, kind = r["policy"], r["kind"]
        if policy not in policies:
            continue
        if seed is not None and r["training_seed"] != ("" if policy == "flower" else str(seed)):
            continue
        task, key = int(r["task"]), r["physical"]
        anchor = (r["first_views"], r["noise_seed"])
        if not key or anchors.setdefault(key, anchor) != anchor:
            raise ValueError("Confirmation inputs differ within a physical start")
        if kind in ("clean", "pro"):
            insert(panel[task, key], (policy, kind), bit(r["success"]))
        elif kind in ("swap_clean", "swap_pro"):
            if swap_targets.setdefault(key, task) != task:
                raise ValueError("Inconsistent second-goal target")
            insert(swaps[key], (policy, kind), bit(r["success"]))
        else:
            raise ValueError(f"Unknown held-out request type {kind}")

    tasks = sorted({task for task, _ in panel})
    sizes = [sum(t == task for t, _ in panel) for task in tasks]
    if not panel or len(set(sizes)) != 1 or any(len(row) != 6 for row in panel.values()):
        raise ValueError("Confirmation needs balanced tasks and all policy/wording pairs")

    primary = {key: row for (_, key), row in panel.items()}
    if len(primary) != len(panel) or not swaps.keys() <= primary.keys():
        raise ValueError("Each physical start needs one primary task")
    if any((task, key) in panel for key, task in swap_targets.items()):
        raise ValueError("A goal switch must change the target task")
    if any(len(r) != 6 for r in swaps.values()):
        raise ValueError("Incomplete second-goal policy/wording pairs")

    table = {policy: {} for policy in policies}
    effects = {}
    for label, kinds in [
        ("paraphrase", ("pro",)),
        ("original", ("clean",)),
        ("both", ("pro", "clean")),
    ]:
        totals = {}
        for p in policies:
            per_task = defaultdict(int)
            for (task, _), row in panel.items():
                per_task[task] += all(row[p, kind] for kind in kinds)
            totals[p] = per_task
            table[p][label] = rate(sum(per_task.values()), len(panel))
        net = [(totals["goal_segment"][t] - totals["base"][t]) / sizes[0] for t in tasks]
        paired = [
            {p: int(all(row[p, k] for k in kinds)) for p in policies} for row in panel.values()
        ]
        effects[label] = {
            "delta_pp": 100 * mean(net),
            "ci95_pp": task_interval(net),
            **paired_counts(paired, "goal_segment", "base"),
        }
    for p in policies:
        table[p]["disagreement"] = rate(
            sum(row[p, "pro"] != row[p, "clean"] for row in panel.values()), len(panel)
        )
        if swaps:
            all_four = sum(
                primary[key][p, "pro"]
                * primary[key][p, "clean"]
                * row[p, "swap_pro"]
                * row[p, "swap_clean"]
                for key, row in swaps.items()
            )
            table[p]["all_four"] = rate(all_four, len(swaps))
    table["gain_over_continuation"] = effects
    return table


def comparison(folder, seed):
    """Table 2 uses the original development panel. Empty CLARE cells are untested."""
    baseline = {}
    fields = "key source physical kind base phase word_base word_phase goal_segment"
    for r in read_csv(folder, "historical", fields, seed):
        if r["kind"] not in ("clean", "plus", "switch"):
            raise ValueError("Unknown development request type")
        for k in ("base", "phase", "word_base", "word_phase", "goal_segment"):
            r[k] = bit(r[k])
        insert(baseline, r["key"], r)

    controls = {}
    for r in read_csv(folder, "comparators", "key " + " ".join(COMPARATORS)):
        insert(controls, r["key"], r)
    if not baseline or baseline.keys() != controls.keys():
        raise ValueError("Comparator and development keys must match exactly")
    for key, r in baseline.items():
        for k in COMPARATORS:
            value = controls[key][k]
            if k != "clare" or value != "":
                r[k] = bit(value)

    rows = list(baseline.values())
    table = {}
    for method in ("base", *COMPARATORS, "goal_segment"):
        tested = [r for r in rows if method in r]
        if not tested:
            raise ValueError(f"No evaluated requests for {method}")
        table[method] = {
            kind: rate(sum(group), len(group))
            for kind in ("clean", "plus", "switch")
            if (group := [r[method] for r in tested if r["kind"] == kind])
        }
        table[method]["all"] = rate(sum(r[method] for r in tested), len(tested))
        if method != "goal_segment":
            table[method]["paired_vs_grip"] = {
                kind: paired_counts(subset, "goal_segment", method)
                for kind in ("all", "plus")
                if (subset := [r for r in tested if kind == "all" or r["kind"] == kind])
            }
        if method == "clare":
            table[method]["matched_grip"] = rate(
                sum(r["goal_segment"] for r in tested), len(tested)
            )

    effects = {}
    for treatment, control in (
        ("phase", "base"),
        ("word_phase", "word_base"),
        ("goal_segment", "base"),
    ):
        effects[f"{treatment}-{control}"] = {
            **paired_effect(rows, {treatment: 1, control: -1}),
            **paired_counts(rows, treatment, control),
            "treatment": sum(r[treatment] for r in rows),
            "control": sum(r[control] for r in rows),
        }
    return table, effects


def interventions(folder, seed):
    """Tables 3–4 use the intervention reruns and their own matched controls."""
    groups = {}
    anchors = {}
    columns = "key policy task source physical first_views noise_seed success"
    for r in read_csv(folder, "development", columns, seed):
        key, policy = r["key"], r["policy"]
        if policy not in (*PATHS, "no_memory", "no_projection"):
            continue
        anchor = tuple(r[k] for k in ("source", "task", "physical", "first_views", "noise_seed"))
        if anchors.setdefault(key, anchor) != anchor:
            raise ValueError("Intervention inputs differ within a paired request")
        group = groups.setdefault(key, {k: r[k] for k in ("source", "physical", "task")})
        insert(group, policy, bit(r["success"]))

    path_rows, projection_rows = [], []
    for r in groups.values():
        if "full" not in r or "no_memory" not in r:
            raise ValueError("Missing full or memory-off run")
        if any(k in r for k in PATHS[:-1]):
            if not set(PATHS) <= r.keys() or "no_projection" in r:
                raise ValueError("Expected four single-goal conditions on each paired request")
            path_rows.append(r)
        if "no_projection" in r:
            projection_rows.append(r)

    paths = {}
    for k in PATHS:
        n = len(path_rows)
        if not n:
            raise ValueError("No single-goal comparisons")
        hits = sum(r[k] for r in path_rows)
        paths[k] = {**rate(hits, n), "failures": n - hits}

    projection = {}
    for task in sorted({int(r["task"]) for r in projection_rows}) + [None]:
        subset = [r for r in projection_rows if task is None or int(r["task"]) == task]
        projection["all" if task is None else str(task)] = {
            "off": sum(r["no_projection"] for r in subset),
            "on": sum(r["full"] for r in subset),
            **paired_counts(subset, "full", "no_projection"),
            **paired_effect(subset, {"full": 1, "no_projection": -1}),
        }
    rows = list(groups.values())
    effects = {
        "memory": {
            **paired_effect(rows, {"full": 1, "no_memory": -1}),
            **paired_counts(rows, "full", "no_memory"),
            "full": sum(r["full"] for r in rows),
            "no_memory": sum(r["no_memory"] for r in rows),
        },
        "memory_by_task": {
            task: paired_counts([r for r in rows if r["task"] == task], "full", "no_memory")
            for task in sorted({row["task"] for row in rows}, key=int)
        },
        "vision_vs_language": {
            **paired_effect(path_rows, {"raw_value": 1, "raw_camera": -1}),
            **paired_counts(path_rows, "raw_value", "raw_camera"),
        },
    }
    for name, coeff in {
        "vision": (-0.5, -0.5, 0.5, 0.5),
        "language": (-0.5, 0.5, -0.5, 0.5),
        "interaction": (1, -1, -1, 1),
    }.items():
        effects[name] = paired_effect(path_rows, dict(zip(PATHS, coeff)))
    return paths, projection, effects


def readout(folder, seed):
    """Table 5 pairs switched goals with their original command by physical start."""
    rows = []
    paired = {"clean": {}, "switch": {}}
    fields = "physical source kind last dct mean"
    for r in read_csv(folder, "readout", fields, seed, "train_seed"):
        if r["kind"] not in paired:
            raise ValueError("Readouts require clean or switch requests")
        for k in READOUTS:
            r[k] = bit(r[k])
        insert(paired[r["kind"]], r["physical"], r)
        rows.append(r)
    clean, switches = paired["clean"], paired["switch"]
    if not switches or not switches.keys() <= clean.keys():
        raise ValueError("Switched goals require matched original commands")
    if any(r["source"] != clean[key]["source"] for key, r in switches.items()):
        raise ValueError("A pair of commands must share a source task")

    table = {}
    for k in READOUTS:
        table[k] = {
            "original": rate(sum(r[k] for r in clean.values()), len(clean)),
            "switched": rate(sum(r[k] for r in switches.values()), len(switches)),
            "all": rate(sum(r[k] for r in rows), len(rows)),
            "both_goals": rate(
                sum(clean[key][k] * r[k] for key, r in switches.items()), len(switches)
            ),
        }
    table["gain_over_last"] = {
        **paired_effect(rows, {"mean": 1, "last": -1}),
        **paired_counts(rows, "mean", "last"),
    }
    return table


def replay(folder, seed):
    """Table 7 averages demonstrations equally and pools reversal windows."""
    groups = defaultdict(dict)
    windows = {}
    fields = "wording condition task demo windows mse n_exact n_reversal n_reversal_exact"
    for row in read_csv(folder, "offline", fields, seed, "seed"):
        name, wording = row["condition"], row["wording"]
        if name not in REPLAY or wording not in ("canonical", "rewrite"):
            raise ValueError("Unknown replay condition or wording")
        key = (row["task"], row["demo"])
        n, exact, count, correct = (
            int(row[k]) for k in ("windows", "n_exact", "n_reversal", "n_reversal_exact")
        )
        mse = float(row["mse"])
        if not (
            n > 0
            and 0 <= exact <= n
            and 0 <= correct <= count <= n
            and correct <= exact <= n - count + correct
            and math.isfinite(mse)
            and mse >= 0
        ):
            raise ValueError("Invalid replay counts or MSE")
        if windows.setdefault(key, (n, count)) != (n, count):
            raise ValueError("Replay windows differ between conditions")
        insert(groups[name, wording], key, (mse, 100 * exact / n, count, correct))

    result = {}
    for name in REPLAY:
        result[name] = {}
        for wording in ("canonical", "rewrite"):
            group = groups[name, wording]
            if not group or group.keys() != windows.keys():
                raise ValueError("Replay requires the same demonstrations for every condition")
            error, grip, count, correct = zip(*group.values())
            result[name][wording] = {
                "arm_mse_x1000": 1000 * mean(error),
                "exact_grip_pct": mean(grip),
                "reversal_pct": 100 * sum(correct) / sum(count) if sum(count) else None,
            }
    return result


def recompute(folder=DATA, seed=None, weights=WEIGHTS):
    folder = Path(folder)
    comparisons, backbone = comparison(folder, seed)
    paths, projection, conditioning = interventions(folder, seed)
    result = {
        "table1": confirmation(folder, seed),
        "table2": comparisons,
        "table3": paths,
        "table4": projection,
        "table5": readout(folder, seed),
        "table6": arm_errors(folder / "readout.npz", weights)
        if (folder / "readout.npz").exists()
        else None,
        "table7": replay(folder, seed),
        "paired_effects": {**backbone, **conditioning},
    }
    if seed is not None:
        result["training_seed"] = seed
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=DATA, help="Evaluation data directory"
    )
    parser.add_argument(
        "--weights", type=Path, default=WEIGHTS, help="Readout coefficient directory"
    )
    parser.add_argument("--seed", type=int, help="Filter a custom multi-run CSV collection")
    args = parser.parse_args()
    print(json.dumps(recompute(args.folder, args.seed, args.weights), indent=2, allow_nan=False))
