"""Unit test: the NatFilter relaxed NatFilter is monotone and default-off.

Run from the repo root:

    python -m unittest discover tests

Pure numpy -- no models, no data, no GPU, runs in milliseconds.

The two properties below are what every "would relaxing the filter un-select my sequence?"
argument rests on, so they are asserted rather than reasoned about:

  1. DISABLEABLE. threshold of 0 / None returns base_pred untouched, so --nat-threshold 0
     recovers the plain per-seed argmax exactly. (Note: the relaxed rule is now the DEFAULT
     of every caller, so omitting the flag gives the relaxed behaviour, not the base rule.)
  2. MONOTONE. The override can only move bindcraft -> natural, so "looks natural"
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
    BC_IDX, META_IDX, NAT_RATIO_DEFAULT, UNIREF_IDX, apply_nat_ratio, nat_out_suffix,
)

ARMS = ("natural", "meta")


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
        """Relaxed natural-pass is a strict SUPERSET of the base natural-pass, both arms."""
        for arm in ARMS:
            out = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm=arm)
            base_nat, relaxed_nat = self.base != BC_IDX, out != BC_IDX
            self.assertTrue(np.all(base_nat <= relaxed_nat), arm)
            self.assertGreaterEqual(relaxed_nat.sum(), base_nat.sum(), arm)

    def test_only_bindcraft_rows_move_and_only_to_a_natural_class(self):
        """Used to assert `== META_IDX`, which pinned the 2026-10-14 bug in place: the
        natural arm may now land an override on uniref. What must hold is that only
        bindcraft rows move, and only ever to a NATURAL class -- never the reverse, and
        never between the two natural classes. Per-arm labelling is asserted separately in
        test_legacy_meta_arm_still_labels_everything_metagenomic and
        test_canonical_arm_can_label_uniref.
        """
        for arm in ARMS:
            out = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm=arm)
            moved = out != self.base
            self.assertTrue(np.all(self.base[moved] == BC_IDX), arm)
            self.assertTrue(np.all(np.isin(out[moved], [META_IDX, UNIREF_IDX])), arm)
            keep = self.base != BC_IDX          # non-bindcraft calls are never touched
            np.testing.assert_array_equal(out[keep], self.base[keep])

    def test_fires_exactly_on_the_ratio(self):
        thr = NAT_RATIO_DEFAULT
        p, bc = self.proba, BC_IDX
        for arm, num in (("natural", p[:, META_IDX] + p[:, UNIREF_IDX]),
                         ("meta", p[:, META_IDX])):
            out = apply_nat_ratio(p, self.base, thr, arm=arm)
            expected = (self.base == bc) & (num / (num + p[:, bc]) >= thr)
            np.testing.assert_array_equal(out != self.base, expected, err_msg=arm)

    def test_canonical_arm_is_natural_and_is_a_superset_of_meta(self):
        """The default arm counts BOTH natural classes, so it flips >= what meta-only flips."""
        default = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT)
        nat = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm="natural")
        meta = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm="meta")
        np.testing.assert_array_equal(default, nat)       # canonical default
        self.assertTrue(np.all((meta != BC_IDX) <= (nat != BC_IDX)))
        self.assertGreater((nat != BC_IDX).sum(), (meta != BC_IDX).sum())

    def test_natural_arm_reduces_to_a_p_bindcraft_cutoff(self):
        """proba rows sum to 1, so the natural arm is exactly P(bc) <= 1 - threshold."""
        thr = NAT_RATIO_DEFAULT
        out = apply_nat_ratio(self.proba, self.base, thr, arm="natural")
        expected = (self.base == BC_IDX) & (self.proba[:, BC_IDX] <= 1 - thr + 1e-12)
        np.testing.assert_array_equal(out != self.base, expected)

    def test_bad_arm_raises(self):
        with self.assertRaises(ValueError):
            apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm="uniref")

    def test_bad_dest_raises(self):
        with self.assertRaises(ValueError):
            apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, dest="metagenomic")

    def test_dest_never_changes_which_rows_are_overridden(self):
        """`dest` is a LABEL choice. Every gate reads pred != BC_IDX, which must not move."""
        thr = NAT_RATIO_DEFAULT
        for arm in ("natural", "meta"):
            a = apply_nat_ratio(self.proba, self.base, thr, arm=arm, dest="meta")
            b = apply_nat_ratio(self.proba, self.base, thr, arm=arm, dest="argmax")
            np.testing.assert_array_equal(a != BC_IDX, b != BC_IDX)

    def test_legacy_meta_arm_still_labels_everything_metagenomic(self):
        """outputs_03_thresh_p75 must stay reproducible byte-for-byte, so arm='meta' pins
        dest='meta' under the default 'auto'."""
        out = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm="meta")
        moved = out != self.base
        self.assertTrue(moved.any(), "fixture produced no overrides; test is vacuous")
        np.testing.assert_array_equal(out[moved], META_IDX)

    def test_canonical_arm_can_label_uniref(self):
        """The bug this guards: booking every canonical override as metagenomic froze the
        UniRef50 column of Fig 3d and Fig 4b at its base-rule value under every threshold."""
        out = apply_nat_ratio(self.proba, self.base, NAT_RATIO_DEFAULT, arm="natural")
        self.assertGreater((out == UNIREF_IDX).sum(), 0)
        moved = out != self.base
        # Each override goes to whichever natural class the model actually preferred.
        pref = np.where(self.proba[:, UNIREF_IDX] > self.proba[:, META_IDX],
                        UNIREF_IDX, META_IDX)
        np.testing.assert_array_equal(out[moved], pref[moved])

    def test_suffix_marks_relaxed_runs(self):
        """The directory/file suffix is the ONLY marker of which rule produced an output."""
        self.assertEqual(nat_out_suffix(0.2), "_natrelaxed")


if __name__ == "__main__":
    unittest.main()
