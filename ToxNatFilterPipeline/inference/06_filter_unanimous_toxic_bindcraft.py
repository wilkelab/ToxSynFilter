"""Partition labeled BindCraft designs using five-seed toxicity and naturalness votes.

A design enters removed_unanimous_toxic.csv only when its label is toxic, all
ToxFilters call toxic at their P0.75 thresholds, and all NatFilters call BindCraft.
Writes the complement, all predictions, summary counts, and run arguments to
--output-dir. Uses precomputed train/test embeddings and CPU inference.
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(_REPO))
from data_paths import splits_dir  # noqa: E402

# Reuse the shared bundle-loading and prediction helpers.
sys.path.insert(0, str(_REPO / "ToxNatFilterPipeline" / "bindcraft_rescue_pipeline"))
from rescue_lib import (  # noqa: E402
    ALL_SEEDS, NAT_RATIO_DEFAULT, SEED_DIRS, _glob_single, apply_nat_ratio, load_bundle,
    nat_out_suffix,
    predict_class, predict_proba_class, predict_scores, threshold_from_bundle,
)

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _REPO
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
# SEED_DIRS / ALL_SEEDS come from rescue_lib: seed label -> (bc_dir_rel, nat_dir_rel),
# relative to --models-root.
# =======================================================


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
    p.add_argument("--nat-threshold", type=float, default=NAT_RATIO_DEFAULT,
                   help="Option-B ratio override for NatFilter. 0.2 (default) = **relaxed**, the rule every shipped figure uses: a bindcraft call flips to natural when P(bindcraft) <= 0.8. Pass 0 for the plain per-seed argmax rule. Any value > 0 gives the output dir a `_natrelaxed` suffix so the two can never overwrite each other. "
                        "NOTE: this is the repo's only EXCLUSION-polarity use of naturalness, "
                        "so relaxing can only SHRINK removed_unanimous_toxic.csv. Measured "
                        "2026-10-19 on the current inputs it changes nothing: 83 rows and "
                        "6,668 remaining under both rules, both rescue parents retained. An "
                        "earlier help string here claimed 6,697 -> 6,641; that does not "
                        "reproduce and matched neither file.")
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


def run_seeds(df, X, seeds, models_root, precision_target, nat_threshold):
    # nat_threshold is a PARAMETER, not the module-level `args`. It referenced
    # `args.nat_threshold` here from outside main()'s scope, so every call raised
    # NameError -- the flag was added after the shipped output was produced and the
    # script was never re-run, so nothing caught it.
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
        # Base call from predict() (OvO voting), NOT proba.argmax -- see rescue_lib.apply_nat_ratio.
        pred_nat_idx = predict_class(nat_bundle, X)
        if nat_threshold:
            pred_nat_idx = apply_nat_ratio(predict_proba_class(nat_bundle, X), pred_nat_idx,
                                           nat_threshold)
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
    # Nothing in the output records which rule produced it except the directory name.
    if args.nat_threshold:
        args.output_dir = str(args.output_dir).rstrip("/") + nat_out_suffix(args.nat_threshold)
        print(f"NatFilter: Option-B ratio override ENABLED at {args.nat_threshold} "
              f"-> {args.output_dir}")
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
                                      args.bc_precision_target, args.nat_threshold)
    df_meta = compute_conditions(df_meta, args.seeds)
    df_meta, n_matched = merge_deseq(df_meta, args.deseq_csv, args.id_col)

    n_removed = int(df_meta["removed_unanimous_toxic"].sum())
    print(f"\nRemoved (unanimous toxic AND label==1 AND unanimous nat-bindcraft): "
          f"{n_removed:,} / {len(df_meta):,}")

    write_outputs(df_meta, summary_rows, n_matched, args)
    print(f"\nDone. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
