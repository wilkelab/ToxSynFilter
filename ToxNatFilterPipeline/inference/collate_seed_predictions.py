"""
collate_seed_predictions.py

Pool the per-seed OOF predictions from 03_combined_inference (the
test_combined_all_predictions.csv files) into one table keyed by *sequence*,
so groups can be compared and high-confidence candidates downsampled for
wetlab testing.

Why key on `sequence` (not `ID`): `ID` is a source-specific accession, so the
same protein can carry two IDs. Source collisions are resolved by priority
bindcraft > metagenomic > uniref (a designed seq that leaked into the 30k
metagenomic library is treated as bindcraft; a natural seq in both a
metagenomic DB and UniRef stays metagenomic / keeps its label).

The 5 seeds are *independent random holdouts*, so each sequence was only scored
by the seeds that held it out. Decisions are averaged across the seeds that saw
it, and `n_seeds` (coverage, out of 5) is kept alongside.

Usage:
    python collate_seed_predictions.py
    python collate_seed_predictions.py --consensus-frac 1.0 --min-seeds 3
"""
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_REPO = _find_repo_root()

import argparse
import os

import polars as pl

SEEDS = ["5132026", "5132027", "5132028", "5132029", "5132030"]
BASE = (str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_{seed}/outputs_03_thresh_p75/test_combined_all_predictions.csv"))
OUT_DIR = (str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/collated"))

ID_COLS = ["ID", "sequence", "label", "source_class", "Name", "cluster_rep",
           "compound_label"]
PRED_COLS = ["bc_tox_score", "pred_tox_bcmodel",
             "natfilter_pass_strict", "natfilter_pass_lenient"]
SRC_RANK = {"bindcraft": 0, "metagenomic": 1, "uniref": 2}

parser = argparse.ArgumentParser()
parser.add_argument("--out-dir", default=OUT_DIR)
parser.add_argument("--consensus-frac", type=float, default=1.0,
                    help="Fraction of scoring seeds that must agree to call a "
                         "consensus (1.0 = unanimous among seeds that saw it).")
parser.add_argument("--min-seeds", type=int, default=1,
                    help="Minimum distinct seeds that scored a sequence for it "
                         "to be eligible for a consensus group.")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

# ---- 1. pool raw rows (non-embedding cols only) ----
frames = []
for s in SEEDS:
    df = pl.read_csv(BASE.format(seed=s), columns=ID_COLS + PRED_COLS)
    frames.append(df.with_columns(pl.lit(s).alias("seed")))
raw = pl.concat(frames).with_columns(
    pl.col("source_class").replace_strict(SRC_RANK, default=9).alias("src_rank")
)
print(f"Pooled {raw.height:,} prediction rows from {len(SEEDS)} seeds.")

# ---- 2. reduce within-seed duplicates -> one row per (sequence, seed) ----
# (same sequence -> identical embedding -> identical score within a seed, so
#  first()/mean() are equivalent; this is what makes n_seeds a clean 0-5 count)
per_seed = raw.group_by(["sequence", "seed"]).agg([
    pl.col("bc_tox_score").mean().alias("bc_tox_score"),
    pl.col("pred_tox_bcmodel").first().alias("pred_tox_bcmodel"),
    pl.col("natfilter_pass_strict").first().alias("natfilter_pass_strict"),
    pl.col("natfilter_pass_lenient").first().alias("natfilter_pass_lenient"),
])

# ---- 3a. seed-vote aggregation per sequence (averaged decisions + n) ----
votes = per_seed.group_by("sequence").agg([
    pl.len().alias("n_seeds"),
    pl.col("seed").sort().str.join(",").alias("seeds"),
    pl.col("bc_tox_score").mean().alias("mean_bc_tox_score"),
    pl.col("bc_tox_score").min().alias("min_bc_tox_score"),
    pl.col("bc_tox_score").max().alias("max_bc_tox_score"),
    (pl.col("pred_tox_bcmodel") == 0).sum().alias("n_nontox"),
    (pl.col("pred_tox_bcmodel") == 1).sum().alias("n_tox"),
    pl.col("natfilter_pass_strict").sum().alias("n_natpass_strict"),
    pl.col("natfilter_pass_lenient").sum().alias("n_natpass_lenient"),
]).with_columns([
    (pl.col("n_nontox") / pl.col("n_seeds")).alias("frac_nontox"),
    (pl.col("n_natpass_strict") / pl.col("n_seeds")).alias("frac_natpass_strict"),
    (pl.col("n_natpass_lenient") / pl.col("n_seeds")).alias("frac_natpass_lenient"),
])

# ---- 3b. identity per sequence (source priority, label) ----
identity = raw.sort("src_rank").group_by("sequence").agg([
    pl.col("source_class").first().alias("source_class"),   # min src_rank wins
    pl.col("ID").first().alias("ID"),
    pl.col("Name").first().alias("Name"),
    pl.col("cluster_rep").first().alias("cluster_rep"),
    pl.col("compound_label").first().alias("compound_label"),
    pl.col("label").drop_nulls().first().alias("label"),
    pl.col("label").drop_nulls().n_unique().alias("n_distinct_labels"),
])

bad = identity.filter(pl.col("n_distinct_labels") > 1)
if bad.height:
    print(f"WARNING: {bad.height} sequences have conflicting labels across rows.")

collated = votes.join(identity, on="sequence", how="left")

# ---- 4. consensus group flags ----
cf, ms = args.consensus_frac, args.min_seeds
elig = pl.col("n_seeds") >= ms
is_nontox = (pl.col("frac_nontox") >= cf) & elig
is_tox = ((1 - pl.col("frac_nontox")) >= cf) & elig
is_nat = (pl.col("frac_natpass_strict") >= cf) & elig

collated = collated.with_columns([
    (is_nontox & is_nat).alias("group_double_pass"),
    (is_nontox & ~is_nat).alias("group_toxfilter_only"),
    is_tox.alias("group_pred_toxic"),
]).with_columns(
    pl.when(pl.col("group_double_pass")).then(pl.lit("double_pass"))
    .when(pl.col("group_toxfilter_only")).then(pl.lit("toxfilter_only"))
    .when(pl.col("group_pred_toxic")).then(pl.lit("pred_toxic"))
    .otherwise(pl.lit("none")).alias("wetlab_group")
)

# confidence: most votes first, then most extreme score for the group's call
collated = collated.with_columns(
    pl.when(pl.col("wetlab_group") == "pred_toxic")
    .then(-pl.col("mean_bc_tox_score"))
    .otherwise(pl.col("mean_bc_tox_score")).alias("_rank_score")
).sort(["wetlab_group", "n_seeds", "_rank_score"],
       descending=[False, True, False])
collated = collated.with_columns(
    (pl.col("sequence").cum_count().over("wetlab_group") + 1).alias("confidence_rank")
).drop("_rank_score")

col_order = ["sequence", "ID", "source_class", "Name", "cluster_rep",
             "compound_label", "label", "n_seeds", "seeds",
             "n_nontox", "n_tox", "frac_nontox",
             "mean_bc_tox_score", "min_bc_tox_score", "max_bc_tox_score",
             "n_natpass_strict", "frac_natpass_strict",
             "n_natpass_lenient", "frac_natpass_lenient", "n_distinct_labels",
             "group_double_pass", "group_toxfilter_only", "group_pred_toxic",
             "wetlab_group", "confidence_rank"]
collated = collated.select(col_order)

# ---- 5. write + summarize ----
collated.write_csv(os.path.join(args.out_dir, "collated_seed_predictions_all.csv"))
labeled = collated.filter(pl.col("label").is_not_null())
labeled.write_csv(os.path.join(args.out_dir, "collated_seed_predictions_labeled.csv"))

print(f"\nUnique sequences: {collated.height:,}  (labeled: {labeled.height:,})")
print(f"Consensus rule: frac>={cf}, min_seeds>={ms}\n")

group_counts = (labeled.group_by("wetlab_group")
                .agg([pl.len().alias("n_seqs"),
                      (pl.col("source_class") == "bindcraft").sum().alias("bindcraft"),
                      (pl.col("source_class") == "metagenomic").sum().alias("metagenomic")])
                .sort("wetlab_group"))
group_counts.write_csv(os.path.join(args.out_dir, "group_counts.csv"))
print("Group counts (labeled rows):")
print(group_counts)

# group x actual toxicity label (the retrospective version of the comparison)
crosstab = (labeled.group_by(["wetlab_group", "source_class"]).agg([
    (pl.col("label") == 0).sum().alias("actual_nontoxic"),
    (pl.col("label") == 1).sum().alias("actual_toxic"),
]).with_columns(
    (pl.col("actual_toxic") /
     (pl.col("actual_nontoxic") + pl.col("actual_toxic"))).alias("toxic_rate")
).sort(["wetlab_group", "source_class"]))
crosstab.write_csv(os.path.join(args.out_dir, "group_label_crosstab.csv"))
print("\nGroup x actual toxicity (labeled rows):")
print(crosstab)
print(f"\nOutputs -> {args.out_dir}")
