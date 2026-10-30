"""Smoke tests for predict.py: the full encode-and-score path, then an exact replay.

Run from the repo root:

    python -m unittest discover tests

test_embeds_and_scores_fasta runs everything, ESM-C included, on
inference/input/example_seqs.fasta. The first run downloads the esmc_300m weights (1.33 GB)
from the public EvolutionaryScale/esmc-300m-2024-12 HuggingFace repo, which needs no account
and no token. It compares probabilities only, never the vote columns: the stored embeddings
came from a GPU with bf16-rounded weights and a CPU re-embed lands ~3e-3 relative L2 away,
which is enough to push one of these 12 sequences across a seed's toxicity threshold and
change its toxic, n_seeds_toxic, tox_confidence and passes_double_filter.

test_matches_stored_predictions holds the embedding fixed by reading example_embeddings.csv,
so it can demand an exact match. expected_predictions.csv came from the command below under
scikit-learn 1.9.0; regenerate it deliberately, and say so in the commit, if the models or
the decision rule change:

    python predict.py --embeddings-csv tests/example_embeddings.csv \
        --out tests/expected_predictions.csv --force
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
EXPECTED = TESTS / "expected_predictions.csv"
FASTA = REPO / "inference" / "input" / "example_seqs.fasta"
N_EMBED_DIMS = 960

# Generous enough for the CPU-vs-GPU embedding drift, which moves these probabilities by a
# few thousandths; tight enough that a swapped model or encoder still fails. A changed
# decision rule moves the vote columns instead, and test_matches_stored_predictions sees it.
PROB_TOL = 0.02

try:
    import esm  # noqa: F401
except ImportError:
    esm = None


def run_predict(out, *args):
    """Run predict.py and return the prediction table, reporting stderr on failure."""
    done = subprocess.run(
        [sys.executable, str(REPO / "predict.py"), "--out", str(out), *args],
        cwd=REPO, capture_output=True, text=True,
    )
    if done.returncode:
        raise AssertionError(f"predict.py exited {done.returncode}:\n{done.stderr[-2000:]}")
    return pd.read_csv(out)


def by_seq_id(df):
    """Align on seq_id, because predict.py sorts rows by toxic-vote count."""
    return df.set_index("seq_id").sort_index()


class PredictSmokeTest(unittest.TestCase):

    @unittest.skipIf(esm is None, "esm not installed, so the encode step cannot run")
    def test_embeds_and_scores_fasta(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb = Path(tmp) / "fresh_embeddings.csv"
            got = run_predict(Path(tmp) / "predictions.csv",
                              "--fasta", str(FASTA), "--embeddings-csv", str(emb))
            fresh = pd.read_csv(emb)

        expected = pd.read_csv(EXPECTED)
        self.assertEqual(len(fresh), len(expected), "one embedding row per input sequence")
        self.assertEqual(sum(c.startswith("column_") for c in fresh.columns), N_EMBED_DIMS)

        got, expected = by_seq_id(got), by_seq_id(expected)
        self.assertEqual(list(got.index), list(expected.index))
        self.assertEqual(list(got["sequence"]), list(expected["sequence"]))
        prob_cols = [c for c in expected.columns if "_prob" in c]
        pd.testing.assert_frame_equal(got[prob_cols], expected[prob_cols],
                                      check_exact=False, atol=PROB_TOL)

    def test_matches_stored_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = run_predict(Path(tmp) / "predictions.csv",
                              "--embeddings-csv", str(TESTS / "example_embeddings.csv"))
        expected = pd.read_csv(EXPECTED)
        pd.testing.assert_frame_equal(got, expected, check_exact=False, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
