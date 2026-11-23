"""Sensitivity of the CAR-T transfer result to how sequence recovery is defined.

The published rule calls a design recovered when it has more than 25 NGS reads in all six
post-assay samples: three CD20-positive cocultures and three CD20-negative controls.
Abundance in the CD20-positive arm can also reflect antigen-driven proliferation, so this
re-scores ToxFilter against a CD20-negative-only rule, which isolates antigen-independent
persistence, and writes the two-row comparison table.

Run from the repo root:
    python paper/tools/cart_recovery_rule_sensitivity.py
"""
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)

from data_paths import LEAH_RESULTS, REPO

# The leah_12k_detected column implements a strict threshold, so a sample whose count is
# exactly 25 fails. The assertion in load_recovery() holds this convention in place.
READ_CUTOFF = 25
N6 = [f"leah_12k_N6_{i}" for i in (1, 2, 3)]  # CD20-negative control cultures
R6 = [f"leah_12k_R6_{i}" for i in (1, 2, 3)]  # CD20-positive target-cell cocultures

MPNN_PREDS = REPO / "paper/data/figure_inputs/figure_tables/leah_canonical/predictions.csv"
NO_MPNN_PREDS = (REPO / "paper/data/figure_inputs/model_training_0611/seed_5132030"
                 / "04_LEAH_no_mpnn/predictions.csv")
OUT_CSV = REPO / "paper/data/cart_recovery_rule_sensitivity.csv"


def load_recovery():
    """Per-design recovery flags under each rule, for the whole 12k library."""
    src = pd.read_csv(LEAH_RESULTS, usecols=["global_id", "leah_12k_detected",
                                             "twist_dna_read_percentile"] + N6 + R6)
    src["rec_all6"] = (src[N6 + R6] > READ_CUTOFF).all(axis=1)
    src["rec_n6"] = (src[N6] > READ_CUTOFF).all(axis=1)
    src["rec_r6"] = (src[R6] > READ_CUTOFF).all(axis=1)
    assert (src["leah_12k_detected"].astype(bool) == src["rec_all6"]).all(), \
        "reconstructed all-six rule does not reproduce the published leah_12k_detected flag"
    return src


def load_arm(path, src):
    """Join a stage-04 predictions table to the recovery flags."""
    pred = pd.read_csv(path, usecols=lambda c: c in ("global_id", "label",
                                                     "bc_tox_score", "score_toxic_BC",
                                                     "pred_tox_bcmodel", "pred_BC"))
    pred = pred.rename(columns={"score_toxic_BC": "bc_tox_score",
                                "pred_BC": "pred_tox_bcmodel"})
    d = pred.merge(src, on="global_id", how="inner")
    assert (d["label"] == (~d["rec_all6"]).astype(int)).all(), \
        "stored label does not match the all-six recovery rule"
    return d


def score(d, recovered, yhat=None):
    """Metrics for ToxFilter against one recovery rule. Non-recovered is the positive class."""
    y = (~recovered).astype(int)
    row = {"n_designs": len(d), "n_non_recovered": int(y.sum()),
           "pct_non_recovered": round(100 * y.mean(), 1),
           "auroc": round(roc_auc_score(y, d["bc_tox_score"]), 3),
           "average_precision": round(average_precision_score(y, d["bc_tox_score"]), 3)}
    if yhat is not None:
        row.update({"n_predicted_toxic": int(yhat.sum()),
                    "n_true_positive": int(((yhat == 1) & (y == 1)).sum()),
                    "precision": round(precision_score(y, yhat), 3),
                    "recall": round(recall_score(y, yhat), 3)})
    return row


def main():
    src = load_recovery()

    conflated = src["rec_n6"] & ~src["rec_all6"]
    print(f"Library: {len(src):,} designs. Non-recovered under the all-six rule "
          f"{(~src['rec_all6']).sum():,}, of which {conflated.sum():,} "
          f"({100 * conflated.sum() / (~src['rec_all6']).sum():.1f}%) clear the cutoff in "
          f"every CD20-negative replicate and fail only on a CD20-positive sample.")

    mpnn = load_arm(MPNN_PREDS, src)
    yhat = mpnn["pred_tox_bcmodel"].astype(int)
    rows = [{"recovery_rule": name, **score(mpnn, rec, yhat)} for name, rec in
            (("All six samples (published)", mpnn["rec_all6"]),
             ("CD20-negative cultures only", mpnn["rec_n6"]))]
    table = pd.DataFrame(rows)[["recovery_rule", "n_designs", "n_non_recovered",
                                "pct_non_recovered", "n_predicted_toxic", "n_true_positive",
                                "precision", "recall", "auroc", "average_precision"]]
    table.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}\n{table.to_string(index=False)}")

    print("\nChecks not in the table:")
    print(f"  CD20-positive only  {score(mpnn, mpnn['rec_r6'], yhat)}")
    # Designs scarce in the synthesis pool can drop out for reasons unrelated to burden,
    # so confirm the comparison survives excluding the lowest-abundance decile.
    keep = mpnn["twist_dna_read_percentile"] >= mpnn["twist_dna_read_percentile"].quantile(0.10)
    for name, rec in (("all six", "rec_all6"), ("CD20-neg only", "rec_n6")):
        s = mpnn[keep]
        print(f"  Twist pool >= p10, {name}  {score(s, s[rec])}")
    no_mpnn = load_arm(NO_MPNN_PREDS, src)
    for name, rec in (("all six", "rec_all6"), ("CD20-neg only", "rec_n6")):
        print(f"  non-MPNN arm, {name}  {score(no_mpnn, no_mpnn[rec])}")


if __name__ == "__main__":
    main()
