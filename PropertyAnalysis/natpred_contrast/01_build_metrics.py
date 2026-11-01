"""Label each untested design natural or non-natural by NatFilter, then score its sequence.

Reads the stored per-seed NatFilter calls for the three generated cohorts, assigns a
5-seed consensus group under two decision rules, and attaches the physicochemical
metrics that 02_compare_groups.py ranks.

    python 01_build_metrics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _find_repo_root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError("repo root not found: no parent holds both data_paths.py and colors.py")


_REPO = _find_repo_root()
sys.path.insert(0, str(_REPO))
from PropertyAnalysis._metrics_lib import compute_metrics  # noqa: E402

SEEDS = ["5132026", "5132027", "5132028", "5132029", "5132030"]

# P(bindcraft) at or below this counts as natural even when the argmax says bindcraft.
# Equivalent to apply_nat_ratio's 0.2 ratio, because the three class probabilities sum to 1.
BC_PROB_CEILING = 0.80

PRED_ROOT = _REPO / "ToxSynFilterPipeline" / "outputs"
META_ROOT = Path("/stor/home/dhc837/ToxFilter_data/joint_untested_csvs_BC_BG_RF3")

# cohort -> (per-seed prediction dir, metadata table carrying the design's target)
COHORTS = {
    "bindcraft":    ("untested_BindCraft",    "bindcraft_joint.csv"),
    "boltzgen":     ("untested_BoltzGen",     "boltzgen_joint.csv"),
    "rfdiffusion3": ("untested_RFdiffusion3", "rfdiffusion3_joint.csv"),
}

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs_natpred_contrast"


def consensus(flags):
    """Collapse the five per-seed natural flags into one group label.

    Only unanimous designs are compared; anything the seeds disagree on is set aside so a
    borderline call cannot land in either group.
    """
    votes = flags.sum(axis=1)
    return np.where(votes == len(SEEDS), "natural",
                    np.where(votes == 0, "nonnatural", "ambiguous"))


def load_cohort(name):
    pred_dir, meta_file = COHORTS[name]
    df = pd.read_csv(PRED_ROOT / pred_dir / "predictions_per_seed.csv")

    # pred_nat__<seed> is the estimator's own predict(); the stored runs applied no override.
    argmax_natural = pd.DataFrame(
        {s: df[f"pred_nat__{s}"].ne("bindcraft") for s in SEEDS}, index=df.index)
    relaxed_natural = pd.DataFrame(
        {s: argmax_natural[s] | df[f"bc_nat_prob__{s}"].le(BC_PROB_CEILING) for s in SEEDS},
        index=df.index)

    out = df[["design_id", "sequence"]].copy()
    out["cohort"] = name
    out["group_stringent"] = consensus(argmax_natural)
    out["group_canonical"] = consensus(relaxed_natural)
    out["n_seeds_natural_stringent"] = argmax_natural.sum(axis=1)
    out["n_seeds_natural_canonical"] = relaxed_natural.sum(axis=1)
    out["bc_prob_mean"] = df[[f"bc_nat_prob__{s}" for s in SEEDS]].mean(axis=1)

    # Designs sharing a target are near-identical relatives, so the target is the
    # resampling unit that keeps 02's intervals from treating them as independent.
    meta = pd.read_csv(META_ROOT / meta_file, usecols=["design_id", "target_tag"])
    out = out.merge(meta, on="design_id", how="left", validate="one_to_one")
    assert out["target_tag"].notna().all(), f"{name}: designs without a target_tag"
    return out


def main():
    df = pd.concat([load_cohort(name) for name in COHORTS], ignore_index=True)

    missing = df["sequence"].isna().sum()
    assert missing == 0, f"{missing} rows have no sequence; compute_metrics would raise"

    # compute_metrics silently deletes anything outside the 20 standard residues, which
    # would shorten seq_length and splice apart residues it reports as a stretch.
    nonstandard = df.loc[df["sequence"].str.contains(r"[^ACDEFGHIKLMNPQRSTVWY]"), "design_id"]
    assert nonstandard.empty, f"{len(nonstandard)} sequences hold non-standard residues"

    # Relaxing the rule may only add designs to the natural group, never remove one.
    promoted = df["group_stringent"].eq("natural") & df["group_canonical"].ne("natural")
    assert not promoted.any(), f"{promoted.sum()} designs lost their natural call when relaxed"

    for rule in ("group_stringent", "group_canonical"):
        print(f"{rule:17s} {dict(df[rule].value_counts())}")
    print(df.groupby(["cohort", "group_canonical"]).size().to_string())

    metrics = compute_metrics(df[["design_id", "sequence"]].copy(), seq_col="sequence")
    out = df.merge(metrics.drop(columns=["sequence"]), on="design_id", validate="one_to_one")
    assert len(out) == len(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / "natpred_metrics.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest}  ({len(out)} rows, {out.shape[1]} columns)")


if __name__ == "__main__":
    main()
