"""Smoke test: predict.py reproduces a stored prediction table from stored embeddings.

Run from the repo root:

    python -m unittest discover tests

Uses precomputed ESM-C embeddings, so it needs no model weights, no GPU and no data
bundle -- only the classifiers in models/mfix0611/.

example_embeddings.csv holds the 12 sequences of inference/input/example_seqs.fasta,
embedded once so the encoder stays off the test path. expected_predictions.csv came from
the command below under scikit-learn 1.9.0; regenerate it deliberately, and say so in the
commit, if the models or the decision rule change:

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


class PredictSmokeTest(unittest.TestCase):
    def test_matches_stored_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "predictions.csv"
            subprocess.run(
                [sys.executable, str(REPO / "predict.py"),
                 "--embeddings-csv", str(TESTS / "example_embeddings.csv"),
                 "--out", str(out)],
                cwd=REPO, check=True, capture_output=True,
            )
            got = pd.read_csv(out)
        expected = pd.read_csv(TESTS / "expected_predictions.csv")
        pd.testing.assert_frame_equal(got, expected, check_exact=False, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
