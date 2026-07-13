"""
ToxNatFilterPipeline/05_predict_general_DF_inference_multiseed.py

Label-free double-filter inference across multiple seed models.
Applies BC ToxFilter + NatFilter for each seed and emits:
  - predictions_per_seed.csv  (all input metadata + per-seed prediction columns + final_verdict)
  - summary_per_seed.csv      (counts per seed)
  - upset_double_pass.png / upset_toxic.png / upset_nontoxic.png
  - bundle_summary.csv

Usage:
    python 05_predict_general_DF_inference_multiseed.py --embeddings path/to/embeddings.csv --output-dir path/to/out/
    python 05_predict_general_DF_inference_multiseed.py --embeddings ... --output-dir ... --seeds 5132026 5132027
    python 05_predict_general_DF_inference_multiseed.py --embeddings ... --output-dir ... --bc-precision-target 0.5
    # Drive the whole run from a JSON (e.g. a prior run_args.json); CLI flags still override:
    python 05_predict_general_DF_inference_multiseed.py --config my_run_args.json
    python 05_predict_general_DF_inference_multiseed.py --config my_run_args.json --bc-precision-target 0.5
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]

import argparse
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MODELS_ROOT_DEFAULT = Path(str(_REPO / "models/mfix0611"))

N_EMBED_DIMS = 960
NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
META_IDX = 1
UNIREF_IDX = 2
BC_PRECISION_TARGET_DEFAULT = 0.75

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


# ---------- bundle helpers (copied from 04b, kept standalone) ----------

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


def predict_proba_class(bundle, X):
    """Return the full per-class probability matrix (n_samples, n_classes).

    Used for the NatFilter to read off P(bindcraft) = column for class 0.
    """
    if "pipeline" in bundle:
        est = bundle["pipeline"]
        if hasattr(est, "predict_proba"):
            return est.predict_proba(X)
    elif "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(transform(X))
    raise TypeError("Unsupported bundle format for class probabilities")


def threshold_from_bundle(bundle, precision_target):
    thresholds = bundle.get("thresholds", {})
    for key in [precision_target, round(precision_target, 2), str(precision_target),
                f"{precision_target:.1f}", f"{precision_target:.2f}"]:
        if key in thresholds and thresholds[key] is not None and np.isfinite(thresholds[key]):
            return float(thresholds[key])
    if "threshold" in bundle and bundle["threshold"] is not None and np.isfinite(bundle["threshold"]):
        return float(bundle["threshold"])
    raise KeyError(f"No valid threshold for precision target {precision_target}")

# -----------------------------------------------------------------------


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


def parse_args():
    p = argparse.ArgumentParser(description="Label-free multi-seed double-filter inference")
    p.add_argument("--config", type=Path, default=None,
                   help="JSON file of arguments (e.g. a prior run_args.json). Keys must match "
                        "dest names: embeddings, output_dir, id_col, bc_precision_target, seeds, "
                        "models_root. Explicit CLI flags override JSON values.")
    # Not argparse-required: --config may supply them. Validated after the merge below.
    p.add_argument("--embeddings", help="CSV with column_0..column_959 and an ID column")
    p.add_argument("--output-dir")
    p.add_argument("--id-col", default="ID")
    p.add_argument("--bc-precision-target", type=float, default=BC_PRECISION_TARGET_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=ALL_SEEDS,
                   help="Seeds to run (default: all). Options: " + " ".join(ALL_SEEDS))
    p.add_argument("--models-root", type=Path, default=MODELS_ROOT_DEFAULT)

    args = p.parse_args()

    # Layer a --config JSON underneath the CLI: load it as argparse defaults, then
    # re-parse so any flag explicitly typed on the command line overrides the JSON.
    if args.config is not None:
        if not args.config.is_file():
            p.error(f"--config file not found: {args.config}")
        with open(args.config) as f:
            cfg = json.load(f)
        cfg.pop("config", None)  # ignore a self-reference if a written run_args.json is reused
        valid_dests = {a.dest for a in p._actions}
        unknown = [k for k in cfg if k not in valid_dests]
        if unknown:
            p.error(f"--config has unknown keys: {unknown}. Valid keys: "
                    + ", ".join(sorted(valid_dests - {'help', 'config'})))
        p.set_defaults(**cfg)
        args = p.parse_args()

    # embeddings/output_dir are required, but may come from --config rather than the CLI.
    missing = [name for name in ("embeddings", "output_dir") if getattr(args, name) is None]
    if missing:
        p.error("missing required argument(s): "
                + ", ".join("--" + m.replace("_", "-") for m in missing)
                + " (provide on the CLI or via --config)")

    # JSON supplies models_root as a plain string; restore Path semantics for the joins below.
    args.models_root = Path(args.models_root)
    return args


def make_upset(membership_dict, title, outpath):
    """
    membership_dict: {seed_label: boolean np.array of length n_sequences}
    Saves an intersection-count bar chart (UpSet-style) to outpath.
    Uses plain matplotlib to avoid upsetplot v0.9.0 / pandas CoW incompatibility.
    """
    seeds = list(membership_dict.keys())
    bool_df = pd.DataFrame({s: membership_dict[s].astype(bool) for s in seeds})
    counts = bool_df.groupby(seeds).size().reset_index(name="count")

    # Build a readable label for each combination, skip the all-False row
    rows = []
    for _, row in counts.iterrows():
        members = [s for s in seeds if row[s]]
        if not members:
            continue  # skip "none" intersection — uninteresting in this context
        rows.append({"label": " & ".join(members), "count": int(row["count"])})

    if not rows:
        # Nothing passes — write a blank placeholder so downstream doesn't crash
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No sequences in this category", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray")
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        plt.tight_layout()
        plt.savefig(outpath, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved (empty): {outpath}")
        return

    rows.sort(key=lambda r: r["count"], reverse=True)
    labels = [r["label"] for r in rows]
    values = [r["count"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(7, len(rows) * 1.2), 4))
    bars = ax.bar(range(len(labels)), values, color="#4C72B0", edgecolor="white")
    ax.bar_label(bars, fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outpath}")


def main():
    args = parse_args()

    # Validate seeds
    unknown = [s for s in args.seeds if s not in SEED_DIRS]
    if unknown:
        sys.exit(f"ERROR: Unknown seeds: {unknown}. Known: {ALL_SEEDS}")

    os.makedirs(args.output_dir, exist_ok=True)
    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

    # Load embeddings
    print(f"Loading embeddings: {args.embeddings}")
    df = pd.read_csv(args.embeddings, low_memory=False)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

    missing_embed = [c for c in feature_cols if c not in df.columns]
    if missing_embed:
        sys.exit(f"ERROR: Missing embedding columns, first missing: {missing_embed[0]}")
    if args.id_col not in df.columns:
        sys.exit(f"ERROR: ID column '{args.id_col}' not found. Available: {list(df.columns[:10])}")

    # Strip embedding columns to keep metadata-only frame for output
    meta_cols = [c for c in df.columns if c not in set(feature_cols)]
    df_meta = df[meta_cols].copy()
    X = df[feature_cols].to_numpy()
    n_total = len(df)

    # Per-seed storage
    per_seed_membership = {"double_pass": {}, "toxic": {}, "nontoxic": {}}
    summary_rows = []
    bundle_rows = []

    print(f"\nRunning {len(args.seeds)} seed(s) with BC precision target = {args.bc_precision_target}")

    for seed in args.seeds:
        bc_path, nat_path = resolve_seed_paths(seed, args.models_root)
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

        bc_threshold = threshold_from_bundle(bc_bundle, args.bc_precision_target)
        n_pca_bc = bc_bundle.get("n_pca", "?")
        model_name = bc_bundle.get("model_name", "?")
        print(f"  model={model_name}  n_pca={n_pca_bc}  threshold@P{int(args.bc_precision_target*100)}={bc_threshold:.6f}")

        bc_scores = predict_scores(bc_bundle, X)
        pred_tox = (bc_scores >= bc_threshold).astype(int)
        pred_nat_idx = predict_class(nat_bundle, X)
        # P(bindcraft): class 0 column (classes_ asserted == [0,1,2] above)
        bc_nat_prob = predict_proba_class(nat_bundle, X)[:, 0]
        nat_str_map = {i: c for i, c in enumerate(NAT_CLASSES)}
        pred_nat_str = np.array([nat_str_map.get(p, str(p)) for p in pred_nat_idx])
        natfilter_pass = (pred_nat_idx == META_IDX) | (pred_nat_idx == UNIREF_IDX)
        double_pass = (pred_tox == 0) & natfilter_pass

        n_nontox = int((pred_tox == 0).sum())
        n_nat = int(natfilter_pass.sum())
        n_dp = int(double_pass.sum())
        print(f"  nontoxic={n_nontox:,}  nat_pass(meta|uniref)={n_nat:,}  double_pass={n_dp:,}")

        # Attach per-seed columns to df_meta
        s = seed
        df_meta[f"bc_score__{s}"] = bc_scores
        df_meta[f"pred_tox__{s}"] = pred_tox
        df_meta[f"pred_nat__{s}"] = pred_nat_str
        df_meta[f"bc_nat_prob__{s}"] = bc_nat_prob
        df_meta[f"double_pass__{s}"] = double_pass

        # Stash for upset
        per_seed_membership["double_pass"][seed] = double_pass
        per_seed_membership["toxic"][seed] = pred_tox == 1
        per_seed_membership["nontoxic"][seed] = pred_tox == 0

        summary_rows.append({
            "seed": seed,
            "n_total": n_total,
            "n_nontoxic": n_nontox,
            "n_metagenomic": n_nat,
            "n_double_pass": n_dp,
            "bc_threshold": bc_threshold,
            "bc_n_pca": n_pca_bc,
        })

        nat_n_pca = nat_bundle["pca"].n_components_ if "pca" in nat_bundle else "?"
        bundle_rows.append({
            "seed": seed,
            "role": "BC ToxFilter",
            "path": str(bc_path),
            "model_name": model_name,
            "n_pca": n_pca_bc,
            "precision_target": args.bc_precision_target,
            "threshold": bc_threshold,
        })
        bundle_rows.append({
            "seed": seed,
            "role": "NatFilter",
            "path": str(nat_path),
            "model_name": "SVM (legacy)",
            "n_pca": nat_n_pca,
            "precision_target": None,
            "threshold": nat_bundle.get("threshold"),
        })

    # Final verdict columns — strict majority (> n/2), not ceil(n/2)
    n_seeds = len(args.seeds)
    threshold_pass = n_seeds // 2 + 1
    dp_cols = [f"double_pass__{s}" for s in args.seeds]
    df_meta["n_seeds_pass"] = df_meta[dp_cols].sum(axis=1).astype(int)
    df_meta["final_verdict"] = (df_meta["n_seeds_pass"] >= threshold_pass).map(
        {True: "pass", False: "fail"}
    )

    n_verdict_pass = int((df_meta["final_verdict"] == "pass").sum())
    print(f"\nFinal verdict (majority >= {threshold_pass}/{n_seeds} seeds): "
          f"{n_verdict_pass:,} pass / {n_total - n_verdict_pass:,} fail")

    # Average BC toxicity score across seeds (per sequence)
    score_cols = [f"bc_score__{s}" for s in args.seeds]
    df_meta["avg_bc_score"] = df_meta[score_cols].mean(axis=1)

    # Average P(bindcraft) naturalness score across seeds (per sequence)
    nat_prob_cols = [f"bc_nat_prob__{s}" for s in args.seeds]
    df_meta["avg_bc_nat_prob"] = df_meta[nat_prob_cols].mean(axis=1)

    # Write predictions CSV
    pred_path = os.path.join(args.output_dir, "predictions_per_seed.csv")
    df_meta.to_csv(pred_path, index=False)
    print(f"\nSaved: {pred_path}")

    # Write summary CSV
    summary_path = os.path.join(args.output_dir, "summary_per_seed.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # Write bundle summary
    bundle_path = os.path.join(args.output_dir, "bundle_summary.csv")
    pd.DataFrame(bundle_rows).to_csv(bundle_path, index=False)
    print(f"Saved: {bundle_path}")

    # UpSet plots
    print("\nGenerating UpSet plots...")
    make_upset(
        per_seed_membership["double_pass"],
        title=f"Double-filter pass by seed (BC P{int(args.bc_precision_target*100)} + NatFilter meta|uniref)",
        outpath=os.path.join(args.output_dir, "upset_double_pass.png"),
    )
    make_upset(
        per_seed_membership["toxic"],
        title=f"Toxic calls by seed (BC ToxFilter @ P{int(args.bc_precision_target*100)})",
        outpath=os.path.join(args.output_dir, "upset_toxic.png"),
    )
    make_upset(
        per_seed_membership["nontoxic"],
        title=f"Nontoxic calls by seed (BC ToxFilter @ P{int(args.bc_precision_target*100)})",
        outpath=os.path.join(args.output_dir, "upset_nontoxic.png"),
    )

    # Unanimous subsets — explicit comparisons so encoding changes can't silently break this
    dp_cols = [f"double_pass__{s}" for s in args.seeds]
    tox_cols = [f"pred_tox__{s}" for s in args.seeds]

    unanimous_pass = df_meta[(df_meta[dp_cols] == True).all(axis=1)]
    unanimous_toxic = df_meta[(df_meta[tox_cols] == 1).all(axis=1)]

    upass_path = os.path.join(args.output_dir, "unanimous_pass.csv")
    unanimous_pass.to_csv(upass_path, index=False)
    print(f"Saved: {upass_path}  ({len(unanimous_pass):,} rows)")

    utox_path = os.path.join(args.output_dir, "unanimous_toxic.csv")
    unanimous_toxic.to_csv(utox_path, index=False)
    print(f"Saved: {utox_path}  ({len(unanimous_toxic):,} rows)")

    args_path = os.path.join(args.output_dir, "run_args.json")
    with open(args_path, "w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)
    print(f"Saved: {args_path}")

    print(f"\nDone. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
