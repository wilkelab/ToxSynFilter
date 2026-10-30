"""Smoke tests for predict.py: the full encode-and-score path, then a fixed-embedding replay.

Run from the repo root:

    python -m unittest discover tests

The eight sequences in inference/input/Example_sequences.csv cover all three NatFilter
classes, and two are newer BindCraft designs in no dataset here -- one called natural by all
five seeds, one at a 3-of-5 toxic consensus, both near an edge a real model change would
move. Six of the eight are in the toxicity head's training data, so this fixture tests
determinism, never accuracy.

test_embeds_and_scores_csv encodes with ESM-C (first run downloads esmc_300m, 1.33 GB,
public, no token) and gates the fresh embeddings on relative L2 before reading any
probability: wrong weight precision moves an embedding ~3e-3 but a probability only ~0.01.
test_matches_stored_predictions skips encoding, so only the stored CSV's decimal round-trip
separates the two sides, hence its tighter tolerance.

Regenerate both fixtures deliberately, and say so in the commit, if the models, the decision
rule, or the embedding precision change:

    python ToxNatFilterPipeline/data_prep/embed_sequences.py \
        --input inference/input/Example_sequences.csv --output tests/example_embeddings.csv \
        --input-type csv --id ID --seq Sequence --prepend-m m_conditional --device cpu
    python predict.py --embeddings-csv tests/example_embeddings.csv --seq Sequence \
        --out tests/expected_predictions.csv --force
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
EXPECTED = TESTS / "expected_predictions.csv"
STORED_EMB = TESTS / "example_embeddings.csv"
INPUT = REPO / "inference" / "input" / "Example_sequences.csv"
SEQ_COL = "Sequence"
N_EMBED_DIMS = 960

# Relative L2, never cosine: cosine reads ~1.0 even when the vectors differ enough to change
# a call. Full float32 weights land ~3e-3 away, while re-encoding at the same precision stays
# under 2e-6 whether the host embeds on CPU or GPU.
EMB_REL_L2_TOL = 1e-4

# Absolute, and only on the encode path. Weights at the wrong precision shift a probability
# by about 0.01, so this catches them; a tolerance of 0.02 lets them through.
PROB_TOL = 1e-3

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


def embedding_matrix(df):
    """Return the 960 embedding columns as float64, ordered by sequence id."""
    cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]
    return df.set_index("ID").sort_index()[cols].to_numpy(dtype=np.float64)


class PredictSmokeTest(unittest.TestCase):

    @unittest.skipIf(esm is None, "esm not installed, so the encode step cannot run")
    def test_embeds_and_scores_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb = Path(tmp) / "fresh_embeddings.csv"
            got = run_predict(Path(tmp) / "predictions.csv",
                              "--csv", str(INPUT), "--seq", SEQ_COL,
                              "--embeddings-csv", str(emb))
            fresh = pd.read_csv(emb)

        expected = pd.read_csv(EXPECTED)
        self.assertEqual(len(fresh), len(expected), "one embedding row per input sequence")
        self.assertEqual(sum(c.startswith("column_") for c in fresh.columns), N_EMBED_DIMS)

        a, b = embedding_matrix(fresh), embedding_matrix(pd.read_csv(STORED_EMB))
        rel_l2 = np.linalg.norm(a - b) / np.linalg.norm(b)
        self.assertLess(rel_l2, EMB_REL_L2_TOL,
                        f"fresh embeddings sit {rel_l2:.2e} from the stored ones, so the "
                        f"weight precision or the esm version has moved")

        got, expected = by_seq_id(got), by_seq_id(expected)
        self.assertEqual(list(got.index), list(expected.index))
        self.assertEqual(list(got["sequence"]), list(expected["sequence"]))
        prob_cols = [c for c in expected.columns if "_prob" in c]
        pd.testing.assert_frame_equal(got[prob_cols], expected[prob_cols],
                                      check_exact=False, atol=PROB_TOL)

    def test_matches_stored_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = run_predict(Path(tmp) / "predictions.csv",
                              "--embeddings-csv", str(STORED_EMB), "--seq", SEQ_COL)
        expected = pd.read_csv(EXPECTED)
        # A failure in a vote column on untested hardware is more likely numerical than
        # broken: read the embedding check in the other case before suspecting the install.
        pd.testing.assert_frame_equal(got, expected, check_exact=False, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
