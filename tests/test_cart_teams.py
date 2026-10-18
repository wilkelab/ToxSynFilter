"""Unit test: the Fig 5e team join must not re-merge a team column that is already present.

Run from the repo root:

    python -m unittest discover tests

The failure this guards is SILENT. Merging `team` when the predictions table already carries
it collides into team_x/team_y, leaving no plain `team`; every sequence then becomes its own
singleton cluster and the bootstrap CI shrinks ~13x (+/-0.180 -> +/-0.014 on Fig 5e) while
the plotted recovery rate is unchanged. The panel still renders, and it renders *more*
confident than the truth. It shipped that way for one commit on 2026-10-18.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.cart_teams import resolve_teams  # noqa: E402


class ResolveTeamsTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"global_id": ["a", "b", "c"], "label": [0, 1, 0]})
        self.tmp = Path(__file__).with_name("_teams_fixture.csv")
        pd.DataFrame({"global_id": ["a", "b", "c"],
                      "team": ["T1", "T1", "T2"]}).to_csv(self.tmp, index=False)

    def tearDown(self):
        self.tmp.unlink(missing_ok=True)

    def test_merges_when_absent(self):
        out, col, clustered = resolve_teams(self.df.copy(), self.tmp, "global_id")
        self.assertEqual((col, clustered), ("team", True))
        self.assertEqual(list(out["team"]), ["T1", "T1", "T2"])

    def test_does_not_remerge_when_present(self):
        """The regression: an in-file team column must be used as-is."""
        d = self.df.assign(team=["X1", "X1", "X2"])
        out, col, clustered = resolve_teams(d, self.tmp, "global_id")
        self.assertEqual((col, clustered), ("team", True))
        self.assertNotIn("team_x", out.columns)
        self.assertNotIn("team_y", out.columns)
        self.assertEqual(list(out["team"]), ["X1", "X1", "X2"],
                         "in-file team was overwritten by the external join")

    def test_cluster_count_is_preserved(self):
        """What actually drives the CI: 2 clusters, not 3 singletons."""
        d = self.df.assign(team=["X1", "X1", "X2"])
        out, col, _ = resolve_teams(d, self.tmp, "global_id")
        self.assertEqual(out[col].nunique(), 2)

    def test_missing_teams_become_singletons(self):
        d = self.df.assign(team=["X1", None, "X1"])
        out, col, clustered = resolve_teams(d, self.tmp, "global_id")
        self.assertTrue(clustered)
        self.assertEqual(out[col].isna().sum(), 0)
        self.assertEqual(out[col].nunique(), 2)      # X1 plus one _solo_

    def test_degrades_loudly_without_any_team_source(self):
        out, col, clustered = resolve_teams(self.df.copy(), Path("/nonexistent.csv"),
                                            "global_id")
        self.assertFalse(clustered, "caller must be told a clustered CI is unavailable")
        self.assertEqual(col, "_seq")
        self.assertEqual(out[col].nunique(), len(out))


if __name__ == "__main__":
    unittest.main()
