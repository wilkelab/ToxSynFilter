"""
ToxNatFilterPipeline/inference/06_filter_unanimous_toxic_bindcraft.py

Filter the full GSAF BindCraft library (train + test) down to the set of designs
that are confidently AND ground-truth toxic AND look synthetic, using the 5 seed
BC ToxFilters @ P0.75 plus the per-seed NatFilters.

A bindcraft sequence is REMOVED only if ALL THREE conditions hold:
  1. unanimous_toxic         — all 5 seed BC ToxFilters predict toxic (score >= P0.75 threshold)
  2. actually_toxic          — ground-truth label == 1 (true positive)
  3. unanimous_nat_bindcraft — all 5 seed NatFilters predict class "bindcraft"

Outputs (to --output-dir):
  - removed_unanimous_toxic.csv      (the removed true-positive toxic designs)
  - remaining_bindcraft.csv          (the complement / ELSE set)
  - predictions_all_bindcraft.csv    (every bindcraft row, lossless)
  - summary.csv                      (tidy metric,value counts)
  - run_args.json

CPU-only: reads precomputed embeddings from the split CSVs, loads pickled sklearn
bundles, calls predict. No GPU, no joblib parallelism, no ESMC re-embedding.

Bundle/threshold/seed helpers are copied verbatim from
05_predict_general_DF_inference_multiseed.py (same convention 05 used from 04b).

Usage:
    python 06_filter_unanimous_toxic_bindcraft.py --output-dir path/to/out/
    python 06_filter_unanimous_toxic_bindcraft.py --output-dir ... --bc-precision-target 0.7
    python 06_filter_unanimous_toxic_bindcraft.py --output-dir ... --seeds 05132026 5132027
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
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(_REPO))
from data_paths import splits_dir  # noqa: E402

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _find_repo_root()
MODELS_ROOT_DEFAULT = Path(str(_REPO / "models/mfix0611"))

N_EMBED_DIMS = 960
NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
BC_IDX = 0  # NatFilter index for "looks like bindcraft"
BC_PRECISION_TARGET_DEFAULT = 0.75

SPLITS_DIR_DEFAULT = splits_dir(5132026)
TRAIN_BC_DEFAULT = SPLITS_DIR_DEFAULT / "Train_bindcraft.csv"
TEST_BC_DEFAULT = SPLITS_DIR_DEFAULT / "Test_bindcraft.csv"
DESEQ_DEFAULT = REPO_ROOT / "data" / "T2_M1_vs_M2_DESeq2_shrunken_7k.csv"
DESEQ_COLS = ["ID", "baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj"]

# Seed registry: maps seed label -> (bc_dir_relative, nat_dir_relative)
# Paths are relative to --models-root.
# BC dir is resolved at runtime: prefers AP-based_BC_platt/ when a Platt
# bundle exists there, falls back to AP-based_BC/ otherwise.
SEED_DIRS = {
    "5132026": ("seed_5132026/AP-based_BC", "seed_5132026"),
    "5132027": ("seed_5132027/AP-based_BC", "seed_5132027"),
    "5132028": ("seed_5132028/AP-based_BC", "seed_5132028"),
    "5132029": ("seed_5132029/AP-based_BC", "seed_5132029"),
    "5132030": ("seed_5132030/AP-based_BC", "seed_5132030"),
}
ALL_SEEDS = list(SEED_DIRS.keys())
# =======================================================


# ---------- bundle helpers (copied verbatim from 05) ----------

def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _positive_scores(raw_scores):
    raw_scores = np.asarray(raw_scores)
    if raw_scores.ndim == 2:
        return raw_scores[:, 1]
    return raw_scores


def _legacy_estimator(bundle):
    clf = bundle["clf"]
    pca = bundle.get("pca")

    def transform(X):
        return pca.transform(X) if pca is not None else X

    return clf, transform


def predict_class(bundle, X):
    if "pipeline" in bundle:
        return bundle["pipeline"].predict(X)
    if "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        return clf.predict(transform(X))
    if hasattr(bundle, "predict"):
        return bundle.predict(X)
    raise TypeError("Unsupported bundle format")


def predict_scores(bundle, X):
    if "pipeline" in bundle:
        est = bundle["pipeline"]
        if hasattr(est, "predict_proba"):
            return est.predict_proba(X)[:, 1]
        if hasattr(est, "decision_function"):
            return _positive_scores(est.decision_function(X))
    elif "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        Xt = transform(X)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(Xt)[:, 1]
        if hasattr(clf, "decision_function"):
            return _positive_scores(clf.decision_function(Xt))
    raise TypeError("Unsupported bundle format for scoring")


def threshold_from_bundle(bundle, precision_target):
    thresholds = bundle.get("thresholds", {})
    for key in [precision_target, round(precision_target, 2), str(precision_target),
                f"{precision_target:.1f}", f"{precision_target:.2f}"]:
        if key in thresholds and thresholds[key] is not None and np.isfinite(thresholds[key]):
            return float(thresholds[key])
    if "threshold" in bundle and bundle["threshold"] is not None and np.isfinite(bundle["threshold"]):
        return float(bundle["threshold"])
    raise KeyError(f"No valid threshold for precision target {precision_target}")


def _glob_single(directory, pattern, seed):
    """Return the single .pkl file matching pattern in directory, or exit loudly."""
    matches = list(Path(directory).glob(pattern))
    if len(matches) == 0:
        sys.exit(f"ERROR: No file matching '{pattern}' found in {directory} (seed={seed})")
    if len(matches) > 1:
        sys.exit(
            f"ERROR: Multiple files matching '{pattern}' in {directory} (seed={seed}): "
            + ", ".join(str(m) for m in matches)
        )
    return matches[0]


def resolve_seed_paths(seed, models_root):
    """Return (bc_path, nat_path) for a seed, discovering filenames by glob.

    BC bundle: prefers the Platt-recalibrated bundle in AP-based_BC_platt/
    when one exists, falls back to the original AP-based_BC/ bundle.
    """
    bc_dir_rel, nat_dir_rel = SEED_DIRS[seed]
    bc_dir_orig = models_root / bc_dir_rel
    bc_dir_platt = models_root / bc_dir_rel.replace("AP-based_BC", "AP-based_BC_platt")
    nat_dir = models_root / nat_dir_rel

    platt_matches = list(bc_dir_platt.glob("toxfilter_bc_pca*_oof.pkl"))
    if len(platt_matches) == 1:
        bc_path = platt_matches[0]
        print(f"  [Platt] using calibrated BC bundle: {bc_path.name}")
    elif len(platt_matches) > 1:
        sys.exit(f"ERROR: Multiple Platt bundles in {bc_dir_platt} (seed={seed}): "
                 + ", ".join(str(m) for m in platt_matches))
    else:
        bc_path = _glob_single(bc_dir_orig, "toxfilter_bc_pca*_oof.pkl", seed)

    nat_path = _glob_single(nat_dir, "natfilter_pca*.pkl", seed)
    return bc_path, nat_path

# -----------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Filter unanimous-toxic BindCraft sequences (5-seed BC ToxFilter + NatFilter)"
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--bc-precision-target", type=float, default=BC_PRECISION_TARGET_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=ALL_SEEDS,
                   help="Seeds to run (default: all). Options: " + " ".join(ALL_SEEDS))
    p.add_argument("--models-root", type=Path, default=MODELS_ROOT_DEFAULT)
    p.add_argument("--train-bindcraft", type=Path, default=TRAIN_BC_DEFAULT)
    p.add_argument("--test-bindcraft", type=Path, default=TEST_BC_DEFAULT)
    p.add_argument("--deseq-csv", type=Path, default=DESEQ_DEFAULT)
    p.add_argument("--id-col", default="ID")
    return p.parse_args()


def load_bindcraft_inputs(train_csv, test_csv, feature_cols, id_col):
    """Read + concat the train/test bindcraft split CSVs into one frame.

    Validates required columns and embedding finiteness; exits loudly on problems.
    """
    frames = []
    for path, tag in [(train_csv, "train"), (test_csv, "test")]:
        print(f"Loading {tag} bindcraft: {path}")
        sub = pd.read_csv(path, low_memory=False)
        print(f"  {len(sub):,} rows, {len(sub.columns)} columns")

        missing_embed = [c for c in feature_cols if c not in sub.columns]
        if missing_embed:
            sys.exit(f"ERROR: {path}: missing embedding columns, first: {missing_embed[0]}")
        for col in (id_col, "label", "split"):
            if col not in sub.columns:
                sys.exit(f"ERROR: {path}: required column '{col}' not found. "
                         f"Available (first 10): {list(sub.columns[:10])}")

        sub["gsaf_split"] = tag
        # Integrity check: the existing `split` column should agree with the file origin.
        mismatch = (sub["split"].astype(str).str.lower() != tag).sum()
        if mismatch:
            print(f"  WARNING: {mismatch:,} rows in {path} have split != '{tag}' "
                  f"(existing split column disagrees with file origin)")
        frames.append(sub)

    df = pd.concat(frames, ignore_index=True)

    if df[id_col].duplicated().any():
        n_dup = int(df[id_col].duplicated().sum())
        sys.exit(f"ERROR: {n_dup:,} duplicate {id_col} values after concatenating train+test")

    X = df[feature_cols].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        n_bad = int((~np.isfinite(X)).any(axis=1).sum())
        sys.exit(f"ERROR: {n_bad:,} rows have non-finite embedding values (NaN/inf)")

    print(f"Combined bindcraft: {len(df):,} rows "
          f"(toxic label==1: {int((df['label'] == 1).sum()):,})")
    return df, X


def run_seeds(df, X, seeds, models_root, precision_target):
    """Run BC ToxFilter + NatFilter per seed; attach per-seed prediction columns.

    Returns (df_meta, summary_rows). df_meta drops embedding columns and carries
    bc_score__/pred_tox__/pred_nat__/nat_is_bindcraft__ for each seed.
    """
    feature_set = {f"column_{i}" for i in range(N_EMBED_DIMS)}
    meta_cols = [c for c in df.columns if c not in feature_set]
    df_meta = df[meta_cols].copy()
    summary_rows = []

    print(f"\nRunning {len(seeds)} seed(s) with BC precision target = {precision_target}")
    for seed in seeds:
        bc_path, nat_path = resolve_seed_paths(seed, models_root)
        print(f"\n[Seed {seed}]")
        print(f"  BC : {bc_path}")
        print(f"  NAT: {nat_path}")

        bc_bundle = load_bundle(bc_path)
        nat_bundle = load_bundle(nat_path)

        nat_classes = list(nat_bundle["clf"].classes_)
        if nat_classes != [0, 1, 2]:
            sys.exit(
                f"ERROR: NatFilter bundle for seed {seed} has clf.classes_={nat_classes}, "
                f"expected [0, 1, 2] (bindcraft, metagenomic, uniref). Routing/labels would be wrong."
            )

        bc_threshold = threshold_from_bundle(bc_bundle, precision_target)
        n_pca_bc = bc_bundle.get("n_pca", "?")
        model_name = bc_bundle.get("model_name", "?")
        print(f"  model={model_name}  n_pca={n_pca_bc}  "
              f"threshold@P{int(precision_target * 100)}={bc_threshold:.6f}")

        bc_scores = predict_scores(bc_bundle, X)
        pred_tox = (bc_scores >= bc_threshold).astype(int)
        pred_nat_idx = predict_class(nat_bundle, X)
        nat_str_map = {i: c for i, c in enumerate(NAT_CLASSES)}
        pred_nat_str = np.array([nat_str_map.get(p, str(p)) for p in pred_nat_idx])
        nat_is_bindcraft = (pred_nat_idx == BC_IDX)

        n_tox = int((pred_tox == 1).sum())
        n_bc = int(nat_is_bindcraft.sum())
        print(f"  predicted toxic={n_tox:,}  predicted bindcraft(nat)={n_bc:,}")

        df_meta[f"bc_score__{seed}"] = bc_scores
        df_meta[f"pred_tox__{seed}"] = pred_tox
        df_meta[f"pred_nat__{seed}"] = pred_nat_str
        df_meta[f"nat_is_bindcraft__{seed}"] = nat_is_bindcraft

        summary_rows.append({
            "seed": seed,
            "threshold": bc_threshold,
            "n_pca": n_pca_bc,
            "n_toxic": n_tox,
            "n_bindcraft": n_bc,
        })

    return df_meta, summary_rows


def compute_conditions(df_meta, seeds):
    """Add the three condition booleans + removed flag. Explicit comparisons so an
    encoding change can't silently break the logic."""
    tox_cols = [f"pred_tox__{s}" for s in seeds]
    nat_cols = [f"nat_is_bindcraft__{s}" for s in seeds]

    unanimous_toxic = (df_meta[tox_cols] == 1).all(axis=1)
    unanimous_nat_bindcraft = (df_meta[nat_cols] == True).all(axis=1)  # noqa: E712
    actually_toxic = (df_meta["label"] == 1)
    removed = unanimous_toxic & actually_toxic & unanimous_nat_bindcraft

    df_meta["unanimous_toxic"] = unanimous_toxic
    df_meta["actually_toxic"] = actually_toxic
    df_meta["unanimous_nat_bindcraft"] = unanimous_nat_bindcraft
    df_meta["removed_unanimous_toxic"] = removed
    return df_meta


def merge_deseq(df_meta, deseq_csv, id_col):
    """Left-merge ground-truth DESeq2 stats onto every bindcraft row (reference only).

    log2FoldChange is NOT the label (per CLAUDE.md); these columns are informational.
    Returns (merged, n_matched).
    """
    print(f"\nMerging DESeq2 stats: {deseq_csv}")
    deseq = pd.read_csv(deseq_csv)
    missing = [c for c in DESEQ_COLS if c not in deseq.columns]
    if missing:
        sys.exit(f"ERROR: DESeq CSV missing columns: {missing}")
    deseq = deseq[DESEQ_COLS].drop_duplicates(subset="ID")

    merged = df_meta.merge(deseq, left_on=id_col, right_on="ID", how="left",
                           suffixes=("", "_deseq"))
    # If id_col differs from "ID", the merge adds a redundant "ID" column; drop it.
    if id_col != "ID" and "ID" in merged.columns:
        merged = merged.drop(columns=["ID"])

    n_matched = int(merged["log2FoldChange"].notna().sum())
    print(f"  matched {n_matched:,} / {len(merged):,} bindcraft rows to DESeq2")
    if n_matched < len(merged):
        print(f"  WARNING: {len(merged) - n_matched:,} bindcraft rows have no DESeq2 stats "
              f"(left as NaN)")
    return merged, n_matched


def write_outputs(df_meta, summary_rows, n_matched, args):
    os.makedirs(args.output_dir, exist_ok=True)

    removed = df_meta[df_meta["removed_unanimous_toxic"]].copy()
    remaining = df_meta[~df_meta["removed_unanimous_toxic"]].copy()
    assert len(removed) + len(remaining) == len(df_meta), "removed + remaining != total"

    removed_path = os.path.join(args.output_dir, "removed_unanimous_toxic.csv")
    removed.to_csv(removed_path, index=False)
    print(f"\nSaved: {removed_path}  ({len(removed):,} rows)")

    remaining_path = os.path.join(args.output_dir, "remaining_bindcraft.csv")
    remaining.to_csv(remaining_path, index=False)
    print(f"Saved: {remaining_path}  ({len(remaining):,} rows)")

    all_path = os.path.join(args.output_dir, "predictions_all_bindcraft.csv")
    df_meta.to_csv(all_path, index=False)
    print(f"Saved: {all_path}  ({len(df_meta):,} rows)")

    # Tidy metric,value summary (avoids a fixed column count when --seeds is a subset)
    n_total = len(df_meta)
    n_train = int((df_meta["gsaf_split"] == "train").sum())
    n_test = int((df_meta["gsaf_split"] == "test").sum())
    rows = [
        ("total_bindcraft", n_total),
        ("n_train", n_train),
        ("n_test", n_test),
        ("n_unanimous_toxic", int(df_meta["unanimous_toxic"].sum())),
        ("n_actually_toxic", int(df_meta["actually_toxic"].sum())),
        ("n_unanimous_nat_bindcraft", int(df_meta["unanimous_nat_bindcraft"].sum())),
        ("n_removed_all_three", int(df_meta["removed_unanimous_toxic"].sum())),
        ("n_deseq_matched", n_matched),
        ("bc_precision_target", args.bc_precision_target),
        ("n_seeds", len(args.seeds)),
    ]
    for r in summary_rows:
        rows.append((f"toxic__{r['seed']}", r["n_toxic"]))
        rows.append((f"bindcraft__{r['seed']}", r["n_bindcraft"]))
        rows.append((f"threshold__{r['seed']}", r["threshold"]))
    summary_path = os.path.join(args.output_dir, "summary.csv")
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    args_path = os.path.join(args.output_dir, "run_args.json")
    with open(args_path, "w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  f, indent=2)
    print(f"Saved: {args_path}")


def main():
    args = parse_args()

    unknown = [s for s in args.seeds if s not in SEED_DIRS]
    if unknown:
        sys.exit(f"ERROR: Unknown seeds: {unknown}. Known: {ALL_SEEDS}")

    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

    df, X = load_bindcraft_inputs(args.train_bindcraft, args.test_bindcraft,
                                  feature_cols, args.id_col)
    df_meta, summary_rows = run_seeds(df, X, args.seeds, args.models_root,
                                      args.bc_precision_target)
    df_meta = compute_conditions(df_meta, args.seeds)
    df_meta, n_matched = merge_deseq(df_meta, args.deseq_csv, args.id_col)

    n_removed = int(df_meta["removed_unanimous_toxic"].sum())
    print(f"\nRemoved (unanimous toxic AND label==1 AND unanimous nat-bindcraft): "
          f"{n_removed:,} / {len(df_meta):,}")

    write_outputs(df_meta, summary_rows, n_matched, args)
    print(f"\nDone. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
