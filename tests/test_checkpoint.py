"""Public readout data, shared-scene routing and local checkpoint verification."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from grasp_basis.runtime import MeanReadout
from grip_vla.checkpoint import load_reference, read_heads, verify_file
from grip_vla.readout import SceneRead
from wave_read.runtime import Readout


class CheckpointTests(unittest.TestCase):
    def test_checksum_precedes_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            path.write_bytes(b"other checkpoint")
            with patch("torch.load") as loader, self.assertRaisesRegex(ValueError, "SHA-256"):
                load_reference(path)
            loader.assert_not_called()

    def test_changed_head_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spectral.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_file(path, "0" * 64)

    def test_readout_controls_are_gated(self):
        spectral, local = read_heads()
        layer = MeanReadout(spectral, local)
        tape = torch.randn(5, 2, 10, 7, generator=torch.Generator().manual_seed(7))
        raw = tape[-1]
        mask = torch.tensor([True, False]).reshape(2, 1, 1)
        for mode, expected in (
            ("last", raw),
            ("dct", Readout(spectral)(tape)),
            ("csar", layer(tape)),
        ):
            with self.subTest(mode=mode):
                readout = SceneRead.__new__(SceneRead)
                readout.mode, readout.layer = mode, layer
                chosen, original, _ = readout.combine(tape, raw, mask)
                self.assertTrue(torch.equal(original, raw))
                self.assertTrue(torch.equal(chosen[0], expected[0]))
                self.assertTrue(torch.equal(chosen[1], raw[1]))
