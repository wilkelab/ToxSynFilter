"""Unit test: the embedding cache reuses a stored vector only for an unchanged sequence.

Run from the repo root:

    python -m unittest discover tests

The cache is keyed on ID, so without the sequence check an edited sequence under a reused ID
would silently inherit the previous run's embedding. That is the failure this asserts against:

  1. UNCHANGED ID+SEQUENCE is served from cache.
  2. CHANGED SEQUENCE under the same ID is refused, so the caller re-embeds it.
  3. DUPLICATE ID inside one cache file resolves to the first row, not the last.

Skipped when `esm` is absent, since embed_sequences imports ESMC at module load.
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "ToxNatFilterPipeline" / "data_prep"))

try:
    import embed_sequences as ES
except ImportError as exc:  # esm / torch not installed in this environment
    ES = None
    _IMPORT_ERR = str(exc)


def write_cache_csv(path, rows):
    """Write a cache CSV with an id column, a sequence column and column_0..column_959."""
    cols = ["ID", "sequence"] + [f"column_{i}" for i in range(960)]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for sid, seq, fill in rows:
            w.writerow([sid, seq] + [fill] * 960)


@unittest.skipIf(ES is None, "embed_sequences not importable (esm missing)")
class TestLoadCacheDir(unittest.TestCase):

    def test_matching_sequence_is_served_from_cache(self):
        with tempfile.TemporaryDirectory() as d:
            write_cache_csv(Path(d) / "a.csv", [("s1", "MKV", 0.5)])
            got = ES.load_cache_dir(d, ["s1"], {"s1": "MKV"})
            self.assertIn("s1", got)
            self.assertEqual(got["s1"][0], 0.5)

    def test_changed_sequence_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_cache_csv(Path(d) / "a.csv", [("s1", "MKV", 0.5)])
            # Same ID, edited sequence: the stale vector must not be handed back.
            got = ES.load_cache_dir(d, ["s1"], {"s1": "MKVAA"})
            self.assertNotIn("s1", got)

    def test_unverified_load_still_works_without_want_seqs(self):
        with tempfile.TemporaryDirectory() as d:
            write_cache_csv(Path(d) / "a.csv", [("s1", "MKV", 0.5)])
            got = ES.load_cache_dir(d, ["s1"])
            self.assertIn("s1", got)

    def test_duplicate_id_takes_first_row(self):
        with tempfile.TemporaryDirectory() as d:
            write_cache_csv(Path(d) / "a.csv", [("s1", "MKV", 0.25), ("s1", "MKV", 0.75)])
            got = ES.load_cache_dir(d, ["s1"], {"s1": "MKV"})
            self.assertEqual(got["s1"][0], 0.25)


if __name__ == "__main__":
    unittest.main()
