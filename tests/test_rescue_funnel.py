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


if __name__ == "__main__":
    unittest.main()
