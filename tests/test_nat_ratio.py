"""Unit test: the NatFilter Option-B ratio override is monotone and default-off.

Run from the repo root:

    python -m unittest discover tests

Pure numpy -- no models, no data, no GPU, runs in milliseconds.

The two properties below are what every "would relaxing the filter un-select my sequence?"
argument rests on, so they are asserted rather than reasoned about:

  1. DEFAULT-OFF. threshold of 0 / None returns base_pred untouched, so every caller that
     does not pass --nat-threshold behaves byte-identically to the shipped runs.
  2. MONOTONE. The override can only move bindcraft -> metagenomic, so "looks natural"
     (pred != BC_IDX) can only flip False -> True. Nothing that passes naturalness under the
     plain rule can stop passing under the relaxed one.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "ToxNatFilterPipeline" / "bindcraft_rescue_pipeline"))
from rescue_lib import (  # noqa: E402
    BC_IDX, META_IDX, NAT_RATIO_DEFAULT, apply_nat_ratio, nat_out_suffix,
)


class NatRatioOverrideTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.proba = rng.dirichlet([1.0, 1.0, 1.0], size=20_000)
        # an INDEPENDENT base, so monotonicity is not an artifact of base == proba.argmax
        self.base = rng.integers(0, 3, size=20_000)

    def test_disabled_by_default(self):
        for off in (0, 0.0, None, False):
            out = apply_nat_ratio(self.proba, self.base, off)
            np.testing.assert_array_equal(out, self.base)
        self.assertEqual(nat_out_suffix(0), "")
        self.assertEqual(nat_out_suffix(None), "")

    def test_monotone_natural_pass(self):
        """Relaxed natural-pass is a strict SUPERSET of the base natural-pass."""
        out = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT)
        base_nat, relaxed_nat = self.base != BC_IDX, out != BC_IDX
        self.assertTrue(np.all(base_nat <= relaxed_nat))
        self.assertGreaterEqual(relaxed_nat.sum(), base_nat.sum())

    def test_only_bindcraft_rows_move_and_only_to_meta(self):
        out = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT)
        moved = out != self.base
        self.assertTrue(np.all(self.base[moved] == BC_IDX))
        self.assertTrue(np.all(out[moved] == META_IDX))
        # non-bindcraft calls are never touched
        keep = self.base != BC_IDX
        np.testing.assert_array_equal(out[keep], self.base[keep])

    def test_fires_exactly_on_the_ratio(self):
        thr = NAT_RATIO_DEFAULT
        out = apply_nat_ratio(self.proba, self.base, thr)
        ratio = self.proba[:, META_IDX] / (self.proba[:, META_IDX] + self.proba[:, BC_IDX])
        expected = (self.base == BC_IDX) & (ratio >= thr)
        np.testing.assert_array_equal(out != self.base, expected)

    def test_suffix_marks_relaxed_runs(self):
        """The directory/file suffix is the ONLY marker of which rule produced an output."""
        self.assertEqual(nat_out_suffix(0.2), "_natrelaxed")


if __name__ == "__main__":
    unittest.main()
