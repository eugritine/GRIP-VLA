"""End-to-end smoke tests using generated toy outcomes."""

import csv
import tempfile
import unittest
from pathlib import Path

from recompute import REPLAY, confirmation, recompute


def save(root, name, columns, records):
    with (root / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(records)


def synthetic_panel(root):
    rows = []
    for p, seed in (("base", 7), ("goal_segment", 7), ("flower", "")):
        for task in range(2):
            for kind in ("clean", "pro"):
                passed = int(p == "goal_segment" or kind == "clean")
                rows.append((p, seed, task, f"s{task}", kind, "views", task, passed))
    save(
        root,
        "confirmation",
        "policy training_seed task physical kind first_views noise_seed success",
        rows,
    )
    save(
        root,
        "historical",
        "key training_seed source physical kind base phase word_base word_phase goal_segment",
        [
            ("a", 7, 0, "x", "clean", 0, 1, 0, 1, 1),
            ("b", 7, 0, "x", "switch", 1, 0, 1, 1, 0),
            ("c", 7, 1, "y", "plus", 0, 1, 0, 1, 1),
        ],
    )
    save(
        root,
        "comparators",
        "key flower moira dp mtil r2 clare",
        [("b", 1, 1, 0, 0, 0, ""), ("c", 1, 0, 1, 1, 0, 0), ("a", 0, 1, 1, 0, 0, "")],
    )

    rows = []
    for key, task, policies in [
        ("p", 0, {"full": 1, "no_memory": 1, "no_projection": 0}),
        ("q", 1, {"full": 1, "no_memory": 0, "raw_both": 0, "raw_camera": 0, "raw_value": 1}),
    ]:
        for policy, success in policies.items():
            rows.append((7, key, policy, task, task, key, "views", 4, success))
    save(
        root,
        "development",
        "training_seed key policy task source physical first_views noise_seed success",
        rows,
    )
    save(
        root,
        "readout",
        "train_seed physical source kind last dct mean",
        [
            (7, "x", 0, "clean", 1, 1, 1),
            (7, "x", 0, "switch", 0, 0, 1),
            (7, "y", 1, "clean", 0, 1, 1),
        ],
    )

    rows = []
    for name in REPLAY:
        for wording in ("canonical", "rewrite"):
            rows.extend(
                [
                    (7, wording, name, 0, "a", 2, 0.02, 0, 1, 0),
                    (7, wording, name, 0, "b", 6, 0.04, 6, 3, 3),
                ]
            )
    save(
        root,
        "offline",
        "seed wording condition task demo windows mse n_exact n_reversal n_reversal_exact",
        rows,
    )


class PanelTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        synthetic_panel(self.root)

    def test_tables(self):
        data = recompute(self.root, 7)
        gain = data["table1"]["gain_over_continuation"]
        self.assertEqual(gain["both"]["ci95_pp"], [100.0, 100.0])
        self.assertEqual(gain["original"]["delta_pp"], 0)
        self.assertEqual(data["table2"]["clare"]["all"]["requests"], 1)
        self.assertEqual(data["table2"]["clare"]["matched_grip"]["successes"], 1)
        self.assertEqual(data["table3"]["raw_both"]["failures"], 1)
        self.assertEqual(data["paired_effects"]["vision"]["delta_pp"], 100)
        self.assertEqual(data["paired_effects"]["language"]["delta_pp"], 0)
        self.assertEqual(data["table4"]["all"]["delta_pp"], 100)
        self.assertEqual(data["table5"]["mean"]["both_goals"]["pct"], 100)
        self.assertEqual(data["table5"]["last"]["both_goals"]["pct"], 0)
        replay = data["table6"]["full"]["rewrite"]
        self.assertAlmostEqual(replay["arm_mse_x1000"], 30)
        self.assertEqual(replay["exact_grip_pct"], 50)
        self.assertEqual(replay["reversal_pct"], 75)

    def test_incomplete_wording_pair(self):
        path = self.root / "confirmation.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "policy/wording"):
            confirmation(self.root, 7)

    def test_duplicate_observation(self):
        path = self.root / "confirmation.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines + [lines[-1]]) + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            confirmation(self.root, 7)


if __name__ == "__main__":
    unittest.main()
