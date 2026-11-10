"""The temperature key stage 06 groups on.

A wrong answer here is silent: the funnel table looks complete while reporting generation
counts and AF2 counts on separate rows for the same parent and temperature.
"""
import importlib.util
import unittest
from pathlib import Path

import pandas as pd

import data_paths

_RESCUE = Path(data_paths.REPO) / "ToxSynFilterPipeline" / "bindcraft_rescue_pipeline"
_STAGE_06 = _RESCUE / "06_summarize_rescue_funnel.py"
_STAGE_03B = _RESCUE / "03b_extract_variant_slice.py"
_STAGE_10 = _RESCUE / "10_compare_to_published_funnel.py"


def _load_by_path(name, path):
    """Import a stage by path: the filenames start with a digit, so they are not importable."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_stage_06():
    return _load_by_path("stage_06", _STAGE_06)


class TestTemperatureKey(unittest.TestCase):
    """Stage 03/04 write temperature as a string, stages 05/05b as a float."""

    GROUP = ["parent_identifier", "temperature"]

    class Args:
        id_col = "seq_id"
        parent_col = "parent_identifier"

    def setUp(self):
        self.stage = _load_stage_06()
        self.mpnn = pd.DataFrame({
            "seq_id": ["a", "b", "c"],
            "parent_identifier": ["P", "P", "P"],
            "temperature": ["10.0", "10.0", "control"],   # as stage 03 writes it
            "duplicate": [False, False, False]})
        self.pred = self.mpnn.assign(toxfilter_pass=True, naturalness_pass=True,
                                     doublefilter_pass=True)
        self.af2 = pd.DataFrame({
            "seq_id": ["a", "b"],
            "parent_identifier": ["P", "P"],
            "temperature": [10.0, 10.0],                  # as the AF2 table carries it
            "pass_af2_filters": [True, False]})

    def _funnel(self, normalise):
        frames = (self.mpnn, self.pred, self.af2, None)
        if normalise:
            frames = tuple(self.stage.norm_temperature(f) for f in frames)
        return self.stage.funnel_table(*frames, self.GROUP, self.Args)

    def test_mixed_dtypes_split_the_group_without_normalising(self):
        rows = self._funnel(normalise=False)
        at_10 = rows[rows["temperature"].astype(str).str.startswith("10")]
        self.assertEqual(len(at_10), 2, "the dtype split should produce two rows")
        self.assertEqual(at_10["n_generated"].min(), 0)
        self.assertEqual(at_10["n_af2_submitted"].min(), 0)

    def test_normalising_merges_the_group_and_keeps_both_counts(self):
        rows = self._funnel(normalise=True)
        at_10 = rows[rows["temperature"].astype(str).str.startswith("10")]
        self.assertEqual(len(at_10), 1)
        row = at_10.iloc[0]
        self.assertEqual(row["n_generated"], 2)
        self.assertEqual(row["n_af2_submitted"], 2)
        self.assertEqual(row["n_af2_pass"], 1)

    def test_control_rows_survive_normalising(self):
        """Stage 03 writes temperature="control" for the parent sequence."""
        rows = self._funnel(normalise=True)
        self.assertEqual((rows["temperature"] == "control").sum(), 1)

    def test_counts_every_row_when_a_predicate_column_is_absent(self):
        """A hand-built metadata CSV has no "duplicate" column; that is not a crash."""
        counts = self.stage._grouped_counts(
            self.mpnn.drop(columns="duplicate"), self.GROUP, "seq_id",
            lambda d: ~d["duplicate"] if "duplicate" in d.columns else None)
        self.assertEqual(sum(counts.values()), 3)


class TestVariantSliceColumns(unittest.TestCase):
    """Stage 03b stands in for stage 03, so its column set has to match what 04 and 05b read."""

    def test_slice_carries_the_columns_05b_reads_back(self):
        """mpnn_overall_confidence and mpnn_seq_rec feed 05b's head fields."""
        cols = _load_by_path("stage_03b", _STAGE_03B).META_COLS
        for required in ("seq_id", "sequence", "parent_identifier", "temperature",
                         "mpnn_overall_confidence", "mpnn_seq_rec", "fixed_residues"):
            self.assertIn(required, cols)


class TestFunnelComparison(unittest.TestCase):
    """Stage 10's verdict: what can fail the run, and when the AF2 columns compare as counts."""

    # One parent of the published T=0.7 row, which stage 10 joins your funnel against.
    PUBLISHED = {"n_doublefilter_pass": 508, "n_af2_submitted": 508, "n_af2_pass": 388,
                 "n_tier2_scored": 388, "n_tier2_allfilters_pass": 37}

    def setUp(self):
        self.stage = _load_by_path("stage_10", _STAGE_10)

    def test_control_rows_drop_out_of_the_temperature_join(self):
        """Stage 06 writes temperature as a string and includes a "control" row per parent."""
        self.assertEqual(list(self.stage.norm_temp(["0.7", 0.7, "control"]).isna()),
                         [False, False, True])
        self.assertEqual(self.stage.norm_temp(["0.70"])[0], 0.7)

    def test_one_survivor_of_drift_passes_at_the_default_tolerance(self):
        rows, ok = self.stage.compare_row({"n_doublefilter_pass": 509}, self.PUBLISHED,
                                          ["n_doublefilter_pass"], 5)
        self.assertTrue(ok)
        self.assertEqual(rows[0][3], 1.0)

    def test_one_survivor_of_drift_fails_at_tolerance_zero(self):
        _, ok = self.stage.compare_row({"n_doublefilter_pass": 509}, self.PUBLISHED,
                                       ["n_doublefilter_pass"], 0)
        self.assertFalse(ok)

    def test_partial_budget_compares_as_rates(self):
        yours = pd.Series({"n_doublefilter_pass": 509, "n_af2_submitted": 30, "n_af2_pass": 24,
                           "n_tier2_scored": 24, "n_tier2_allfilters_pass": 3})
        rows, note = self.stage.compare_gpu(yours, pd.Series(self.PUBLISHED), 5)
        labels = {r[0]: r[1] for r in rows}
        self.assertAlmostEqual(labels["af2_pass_rate_%"], 80.0)
        self.assertIn("n_af2_submitted", labels)
        self.assertIn("rates", note)

    def test_full_budget_compares_as_counts_when_your_survivor_count_drifts(self):
        """509 of your own 509 survivors is a full run, though the published total is 508.

        Keying "full" on equality with the published total would report a complete run as
        rates, which is the one case the README warns drifts by a sequence.
        """
        yours = pd.Series({"n_doublefilter_pass": 509, "n_af2_submitted": 509, "n_af2_pass": 389,
                           "n_tier2_scored": 389, "n_tier2_allfilters_pass": 37})
        rows, note = self.stage.compare_gpu(yours, pd.Series(self.PUBLISHED), 5)
        self.assertEqual([r[0] for r in rows], self.stage.GPU_COLS)
        self.assertIn("counts", note)
        self.assertTrue(all(r[4] == "OK" for r in rows), rows)

    def test_no_af2_rows_yet_explains_the_zero(self):
        rows, note = self.stage.compare_gpu(pd.Series({"n_af2_submitted": 0}),
                                            pd.Series(self.PUBLISHED), 5)
        self.assertEqual(rows, [])
        self.assertIn("run stage 05", note)


if __name__ == "__main__":
    unittest.main()
