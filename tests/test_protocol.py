"""Pairing and scoring checks on the frozen command lists."""

import unittest
from collections import Counter
from pathlib import Path

from scripts.evaluate import requests
from scripts.score import compare, scores


class PairedEvaluation(unittest.TestCase):
    def test_heldout(self):
        rows = requests("heldout")
        self.assertEqual(len({r["key"] for r in rows}), 396)
        self.assertEqual(
            Counter(r["kind"] for r in rows),
            {"clean": 180, "pro": 180, "swap_clean": 18, "swap_pro": 18},
        )
        for state in range(32, 50):
            shared = [r for r in rows if r["state"] == state and r["source"] == 0]
            self.assertEqual(len(shared), 4)
            self.assertEqual(len({r["seed"] for r in shared}), 1)
            self.assertEqual({r["task"] for r in shared}, {0, 1})

    @unittest.skipUnless(Path("language/plus.json").is_file(), "Requires the LIBERO-Plus manifest")
    def test_development(self):
        rows = requests("development")
        self.assertEqual(
            Counter(r["kind"] for r in rows), {"clean": 200, "plus": 383, "switch": 20}
        )
        self.assertEqual(len({r["text"] for r in rows if r["kind"] == "plus"}), 374)
        self.assertEqual({r["state"] for r in rows}, set(range(12, 32)))

    def test_joint_success(self):
        rows = requests("heldout")[:4]
        for row, success in zip(rows, [1, 0, 0, 1], strict=True):
            row.update(
                success=success,
                physical=row["state"],
                first_views=row["state"],
                noise_seed=row["seed"],
            )
        self.assertEqual(scores(rows), {"clean": (1, 2), "pro": (1, 2), "both_wordings": (0, 2)})
        wrong = [dict(r) for r in rows]
        wrong[0]["noise_seed"] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            list(compare(rows, wrong))

    def test_shared_starts(self):
        rows = requests("heldout")
        for row in rows:
            row["success"] = int(row["kind"] != "swap_pro" or row["state"] != 32)
        result = scores(rows)
        self.assertEqual(result["all_four"], (17, 18))
        self.assertEqual(result["both_wordings"], (180, 180))
