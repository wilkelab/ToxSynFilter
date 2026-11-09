"""The temperature key stage 06 groups on, and the rescue write sink's override.

Both are places where a wrong answer is silent: a split temperature key produces a funnel
table that looks complete but reports generation and AF2 counts on separate rows, and a
write sink that ignores its override writes run output into the unpacked release bundle.
"""
import importlib.util
import os
import unittest
from pathlib import Path

import pandas as pd

import data_paths

_STAGE_06 = (Path(data_paths.REPO) / "ToxSynFilterPipeline" / "bindcraft_rescue_pipeline"
             / "06_summarize_rescue_funnel.py")


def _load_stage_06():
    """Import the stage by path: its filename starts with a digit, so it is not importable."""
    spec = importlib.util.spec_from_file_location("stage_06", _STAGE_06)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


class TestRescueWriteSink(unittest.TestCase):
    """RESCUE_OUT is where every rescue stage default writes."""

    ENV = "TOXFILTER_RESCUE_OUT"

    def tearDown(self):
        os.environ.pop(self.ENV, None)

    def test_override_is_honoured(self):
        os.environ[self.ENV] = "/explicit/rescue_run"
        importlib.reload(data_paths)
        self.assertEqual(str(data_paths.RESCUE_OUT), "/explicit/rescue_run")

    def test_default_hangs_off_the_data_root(self):
        os.environ.pop(self.ENV, None)
        importlib.reload(data_paths)
        self.assertEqual(data_paths.RESCUE_OUT,
                         data_paths.DATA_ROOT / "bindcraft_rescue_mfix")


if __name__ == "__main__":
    unittest.main()
