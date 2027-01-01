"""Compare the CPU table calculation with policy inference on the same replay windows."""

import json
import unittest

import numpy as np
import torch

from analysis.fusion import estimates, transitions
from analysis.recompute import DATA, WEIGHTS
from grasp_basis.runtime import MeanReadout
from wave_read.runtime import Readout


class ReadoutReplayTest(unittest.TestCase):
    def test_readout_matches_policy(self):
        def load(name):
            path = WEIGHTS / f"{name}.json"
            return np.asarray(json.loads(path.read_text(encoding="utf-8"))["weights"])

        spectral, gripper = load("spectral"), load("gripper")
        with np.load(DATA / "readout.npz", allow_pickle=False) as archive:
            tape, shared = archive["tape"], archive["shared"]
        actual = estimates(tape, spectral, gripper, shared)
        with torch.inference_mode():
            tensor = torch.from_numpy(tape)
            expected_dct = Readout(spectral)(tensor).numpy()
            expected_csar = MeanReadout(spectral, gripper)(tensor).numpy()
        np.testing.assert_allclose(actual["dct"], expected_dct, atol=2e-7, rtol=1e-6)
        np.testing.assert_allclose(actual["csar"], expected_csar, atol=2e-7, rtol=1e-6)
        unchanged = ~transitions(expected_dct)
        np.testing.assert_array_equal(actual["dct"][unchanged], actual["csar"][unchanged])
        np.testing.assert_array_equal(actual["dct"][..., 6], actual["csar"][..., 6])
        np.testing.assert_allclose(
            np.diff(actual["dct"][..., :6], axis=1),
            np.diff(actual["csar"][..., :6], axis=1),
            atol=2e-7,
        )
