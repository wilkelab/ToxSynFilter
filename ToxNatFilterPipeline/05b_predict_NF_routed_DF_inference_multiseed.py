"""
ToxNatFilterPipeline/05b_predict_NF_routed_DF_inference_multiseed.py

Label-free NatFilter-routed double-filter inference across multiple seed models.

For each seed:
  1. NatFilter predicts class (bindcraft / metagenomic / uniref).
  2. Routing: bindcraft -> BC ToxFilter, (meta|uniref) -> META ToxFilter.
  3. Pass criterion is just "routed ToxFilter says nontoxic". Naturalness is
     used only for routing here, NOT as an additional gate.

Final verdict is majority across seeds: pass iff at least ceil(N/2) seeds
call the sequence nontoxic under their routed head (3 of 5 by default).

META threshold per seed is read from one of two pre-existing artifacts:
  - Platt seeds: AP-based_META_platt/OOF_CV/thresholds_summary_meta.csv
                 (max-OOF-MCC row, same as 04_predict_leah.py).
  - Non-Platt seeds: AP-based_META/OOF_CV_mcc_scan/mcc_summary_meta.json
                 (best_oof_threshold, from aux_scan_mcc_threshold_meta.py).

Usage:
    python 05b_predict_NF_routed_DF_inference_multiseed.py \
        --embeddings path/to/embeddings.csv --output-dir path/to/out/
    python 05b_predict_NF_routed_DF_inference_multiseed.py \
        --embeddings ... --output-dir ... --seeds 05132026 5132029
    python 05b_predict_NF_routed_DF_inference_multiseed.py \
        --embeddings ... --output-dir ... --bc-precision-target 0.75
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MODELS_ROOT_DEFAULT = REPO_ROOT / "models" / "0513_run"

N_EMBED_DIMS = 960
NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
BC_IDX = 0
META_IDX = 1
UNIREF_IDX = 2
BC_PRECISION_TARGET_DEFAULT = 0.70

SEED_DIRS = {
    "05132026": ("seed_5132026/AP-based_BC", "seed_5132026/AP-based_META", "seed_5132026"),
    "5132027":  ("seed_5132027/AP-based_BC", "seed_5132027/AP-based_META", "seed_5132027"),
    "5132028":  ("seed_5132028/AP-based_BC", "seed_5132028/AP-based_META", "seed_5132028"),
    "5132029":  ("seed_5132029/AP-based_BC", "seed_5132029/AP-based_META", "seed_5132029"),
    "5132030":  ("seed_5132030/AP-based_BC", "seed_5132030/AP-based_META", "seed_5132030"),
}
ALL_SEEDS = list(SEED_DIRS.keys())
# =======================================================


# ---------- bundle helpers (copied from 05) ----------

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

# -----------------------------------------------------------------------


def _glob_single(directory, pattern, seed):
    matches = list(Path(directory).glob(pattern))
    if len(matches) == 0:
        sys.exit(f"ERROR: No file matching '{pattern}' found in {directory} (seed={seed})")
    if len(matches) > 1:
        sys.exit(
            f"ERROR: Multiple files matching '{pattern}' in {directory} (seed={seed}): "
            + ", ".join(str(m) for m in matches)
        )
    return matches[0]


def resolve_bc_path(bc_dir_rel, models_root, seed):
    """BC bundle: prefer Platt, fall back to original."""
    bc_dir_orig = models_root / bc_dir_rel
    bc_dir_platt = models_root / bc_dir_rel.replace("AP-based_BC", "AP-based_BC_platt")

    platt_matches = list(bc_dir_platt.glob("toxfilter_bc_pca*_oof.pkl"))
    if len(platt_matches) == 1:
        print(f"  [Platt] using calibrated BC bundle: {platt_matches[0].name}")
        return platt_matches[0]
    if len(platt_matches) > 1:
        sys.exit(f"ERROR: Multiple Platt BC bundles in {bc_dir_platt} (seed={seed}): "
                 + ", ".join(str(m) for m in platt_matches))
    return _glob_single(bc_dir_orig, "toxfilter_bc_pca*_oof.pkl", seed)


def resolve_meta_path(meta_dir_rel, models_root, seed):
    """META bundle: prefer Platt, fall back to original. Returns (bundle_path, used_platt)."""
    meta_dir_orig = models_root / meta_dir_rel
    meta_dir_platt = models_root / meta_dir_rel.replace("AP-based_META", "AP-based_META_platt")

    platt_matches = list(meta_dir_platt.glob("toxfilter_meta_pca*_oof.pkl"))
    if len(platt_matches) == 1:
        print(f"  [Platt] using calibrated META bundle: {platt_matches[0].name}")
        return platt_matches[0], True
    if len(platt_matches) > 1:
        sys.exit(f"ERROR: Multiple Platt META bundles in {meta_dir_platt} (seed={seed}): "
                 + ", ".join(str(m) for m in platt_matches))
    return _glob_single(meta_dir_orig, "toxfilter_meta_pca*_oof.pkl", seed), False


def load_meta_threshold(meta_bundle_path, used_platt, seed):
    """Locate and load the MCC-optimal META threshold.

    Platt bundle: <meta_dir_platt>/OOF_CV/thresholds_summary_meta.csv (max oof_mcc row).
    Non-Platt bundle: <meta_dir>/OOF_CV_mcc_scan/mcc_summary_meta.json (best_oof_threshold).

    The artifact format is tied to which bundle was selected. A stray
    thresholds_summary_meta.csv under a non-Platt parent must NOT be picked up
    (it would have been produced against an uncalibrated SVM and is not
    compatible with the bundle's scores).

    Returns (threshold: float, source_path: Path, source_kind: str).
    """
    bundle_parent = meta_bundle_path.parent

    if used_platt:
        csv_path = bundle_parent / "OOF_CV" / "thresholds_summary_meta.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            reachable = df[~df["unreachable"].astype(bool)]
            if reachable.empty:
                sys.exit(f"ERROR: No reachable rows in {csv_path} (seed={seed})")
            best = reachable.loc[reachable["oof_mcc"].idxmax()]
            threshold = float(best["t_p"])
            print(f"  META threshold from thresholds_summary_meta.csv: "
                  f"target_p={float(best['target_p']):.2f}  oof_mcc={float(best['oof_mcc']):.3f}  "
                  f"threshold={threshold:.6g}")
            return threshold, csv_path, "thresholds_summary_meta.csv"
    else:
        json_path = bundle_parent / "OOF_CV_mcc_scan" / "mcc_summary_meta.json"
        if json_path.exists():
            with open(json_path) as f:
                data = json.load(f)
            threshold = float(data["best_oof_threshold"])
            print(f"  META threshold from mcc_summary_meta.json: "
                  f"best_oof_mcc={data['best_oof_mcc']:.3f}  threshold={threshold:.6g}")
            return threshold, json_path, "mcc_summary_meta.json"

    expected = (
        bundle_parent / "OOF_CV" / "thresholds_summary_meta.csv"
        if used_platt
        else bundle_parent / "OOF_CV_mcc_scan" / "mcc_summary_meta.json"
    )
    sys.exit(
        f"ERROR: No META threshold artifact for seed={seed} (used_platt={used_platt}).\n"
        f"  Expected: {expected}\n"
        f"Run aux_scan_mcc_threshold_meta.py for this seed (or 01p_platt_recalibrate.py "
        f"if its META head is SVM)."
    )


def resolve_seed_paths(seed, models_root):
    """Return (bc_path, meta_path, nat_path, used_platt_meta)."""
    bc_dir_rel, meta_dir_rel, nat_dir_rel = SEED_DIRS[seed]
    bc_path = resolve_bc_path(bc_dir_rel, models_root, seed)
    meta_path, used_platt_meta = resolve_meta_path(meta_dir_rel, models_root, seed)
    nat_path = _glob_single(models_root / nat_dir_rel, "natfilter_pca*.pkl", seed)
    return bc_path, meta_path, nat_path, used_platt_meta


def parse_args():
    p = argparse.ArgumentParser(description="Label-free multi-seed NF-routed double-filter inference")
    p.add_argument("--embeddings", required=True, help="CSV with column_0..column_959 and an ID column")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--id-col", default="ID")
    p.add_argument("--bc-precision-target", type=float, default=BC_PRECISION_TARGET_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=ALL_SEEDS,
                   help="Seeds to run (default: all). Options: " + " ".join(ALL_SEEDS))
    p.add_argument("--models-root", type=Path, default=MODELS_ROOT_DEFAULT)
    return p.parse_args()


def make_upset(membership_dict, title, outpath):
    """Plain matplotlib UpSet-style intersection bar chart. Copied from 05."""
    seeds = list(membership_dict.keys())
    bool_df = pd.DataFrame({s: membership_dict[s].astype(bool) for s in seeds})
    counts = bool_df.groupby(seeds).size().reset_index(name="count")

    rows = []
    for _, row in counts.iterrows():
        members = [s for s in seeds if row[s]]
        if not members:
            continue
        rows.append({"label": " & ".join(members), "count": int(row["count"])})

    if not rows:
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

    unknown = [s for s in args.seeds if s not in SEED_DIRS]
    if unknown:
        sys.exit(f"ERROR: Unknown seeds: {unknown}. Known: {ALL_SEEDS}")

    os.makedirs(args.output_dir, exist_ok=True)
    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

    print(f"Loading embeddings: {args.embeddings}")
    df = pd.read_csv(args.embeddings, low_memory=False)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

    missing_embed = [c for c in feature_cols if c not in df.columns]
    if missing_embed:
        sys.exit(f"ERROR: Missing embedding columns, first missing: {missing_embed[0]}")
    if args.id_col not in df.columns:
        sys.exit(f"ERROR: ID column '{args.id_col}' not found. Available: {list(df.columns[:10])}")

    meta_cols = [c for c in df.columns if c not in set(feature_cols)]
    df_meta = df[meta_cols].copy()
    X = df[feature_cols].to_numpy()
    n_total = len(df)

    per_seed_membership = {"nontoxic": {}, "toxic": {}, "routed_bc": {}}
    summary_rows = []
    bundle_rows = []

    print(f"\nRunning {len(args.seeds)} seed(s) with BC precision target = {args.bc_precision_target}")

    for seed in args.seeds:
        bc_path, meta_path, nat_path, used_platt_meta = resolve_seed_paths(seed, args.models_root)
        print(f"\n[Seed {seed}]")
        print(f"  BC  : {bc_path}")
        print(f"  META: {meta_path}")
        print(f"  NAT : {nat_path}")

        bc_bundle = load_bundle(bc_path)
        meta_bundle = load_bundle(meta_path)
        nat_bundle = load_bundle(nat_path)

        nat_classes = list(nat_bundle["clf"].classes_)
        if nat_classes != [0, 1, 2]:
            sys.exit(
                f"ERROR: NatFilter bundle for seed {seed} has clf.classes_={nat_classes}, "
                f"expected [0, 1, 2] (bindcraft, metagenomic, uniref). Routing would be wrong."
            )

        bc_threshold = threshold_from_bundle(bc_bundle, args.bc_precision_target)
        meta_threshold, meta_thr_src_path, meta_thr_src_kind = load_meta_threshold(
            meta_path, used_platt_meta, seed
        )

        n_pca_bc = bc_bundle.get("n_pca", "?")
        n_pca_meta = meta_bundle.get("n_pca", "?")
        bc_model_name = bc_bundle.get("model_name", "?")
        meta_model_name = meta_bundle.get("model_name", "?")
        print(f"  BC   model={bc_model_name}  n_pca={n_pca_bc}  "
              f"threshold@P{int(args.bc_precision_target*100)}={bc_threshold:.6f}")
        print(f"  META model={meta_model_name}  n_pca={n_pca_meta}  "
              f"threshold(MCC)={meta_threshold:.6f}")

        pred_nat_idx = predict_class(nat_bundle, X)
        nat_str_map = {i: c for i, c in enumerate(NAT_CLASSES)}
        pred_nat_str = np.array([nat_str_map.get(p, str(p)) for p in pred_nat_idx])
        route_to_bc = (pred_nat_idx == BC_IDX)

        bc_scores = predict_scores(bc_bundle, X)
        meta_scores = predict_scores(meta_bundle, X)

        routed_score = np.where(route_to_bc, bc_scores, meta_scores)
        routed_threshold = np.where(route_to_bc, bc_threshold, meta_threshold)
        routed_to = np.where(route_to_bc, "BC", "META")
        pred_tox = (routed_score >= routed_threshold).astype(int)

        n_routed_bc = int(route_to_bc.sum())
        n_routed_meta = n_total - n_routed_bc
        n_bc_nontox = int(((pred_tox == 0) & route_to_bc).sum())
        n_meta_nontox = int(((pred_tox == 0) & ~route_to_bc).sum())
        n_nontox = n_bc_nontox + n_meta_nontox
        print(f"  routed: BC={n_routed_bc:,}  META={n_routed_meta:,}")
        print(f"  nontoxic (routed): total={n_nontox:,}  "
              f"(BC-routed={n_bc_nontox:,}, META-routed={n_meta_nontox:,})")

        s = seed
        df_meta[f"pred_nat__{s}"] = pred_nat_str
        df_meta[f"routed_to__{s}"] = routed_to
        df_meta[f"bc_score__{s}"] = bc_scores
        df_meta[f"meta_score__{s}"] = meta_scores
        df_meta[f"routed_score__{s}"] = routed_score
        df_meta[f"routed_threshold__{s}"] = routed_threshold
        df_meta[f"pred_tox__{s}"] = pred_tox

        per_seed_membership["nontoxic"][seed] = pred_tox == 0
        per_seed_membership["toxic"][seed] = pred_tox == 1
        per_seed_membership["routed_bc"][seed] = route_to_bc

        summary_rows.append({
            "seed": seed,
            "n_total": n_total,
            "n_routed_bc": n_routed_bc,
            "n_routed_meta": n_routed_meta,
            "n_bc_nontoxic": n_bc_nontox,
            "n_meta_nontoxic": n_meta_nontox,
            "n_nontoxic_total": n_nontox,
            "bc_threshold": bc_threshold,
            "meta_threshold": meta_threshold,
            "bc_n_pca": n_pca_bc,
            "meta_n_pca": n_pca_meta,
            "meta_threshold_source": meta_thr_src_kind,
        })

        nat_n_pca = nat_bundle["pca"].n_components_ if "pca" in nat_bundle else "?"
        bundle_rows.append({
            "seed": seed, "role": "BC ToxFilter", "path": str(bc_path),
            "model_name": bc_model_name, "n_pca": n_pca_bc,
            "precision_target": args.bc_precision_target, "threshold": bc_threshold,
            "threshold_source": "bundle.thresholds",
        })
        bundle_rows.append({
            "seed": seed, "role": "META ToxFilter", "path": str(meta_path),
            "model_name": meta_model_name, "n_pca": n_pca_meta,
            "precision_target": None, "threshold": meta_threshold,
            "threshold_source": str(meta_thr_src_path),
        })
        bundle_rows.append({
            "seed": seed, "role": "NatFilter", "path": str(nat_path),
            "model_name": "SVM (legacy)", "n_pca": nat_n_pca,
            "precision_target": None, "threshold": nat_bundle.get("threshold"),
            "threshold_source": None,
        })

    # Strict majority (> n/2), not ceil(n/2) — matters for even seed counts
    n_seeds = len(args.seeds)
    threshold_pass = n_seeds // 2 + 1
    nontox_cols = [f"pred_tox__{s}" for s in args.seeds]
    df_meta["n_seeds_nontoxic"] = (df_meta[nontox_cols] == 0).sum(axis=1).astype(int)
    df_meta["final_verdict"] = (df_meta["n_seeds_nontoxic"] >= threshold_pass).map(
        {True: "pass", False: "fail"}
    )

    n_verdict_pass = int((df_meta["final_verdict"] == "pass").sum())
    print(f"\nFinal verdict (>= {threshold_pass}/{n_seeds} seeds say nontoxic): "
          f"{n_verdict_pass:,} pass / {n_total - n_verdict_pass:,} fail")

    pred_path = os.path.join(args.output_dir, "predictions_per_seed.csv")
    df_meta.to_csv(pred_path, index=False)
    print(f"\nSaved: {pred_path}")

    summary_path = os.path.join(args.output_dir, "summary_per_seed.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    bundle_path = os.path.join(args.output_dir, "bundle_summary.csv")
    pd.DataFrame(bundle_rows).to_csv(bundle_path, index=False)
    print(f"Saved: {bundle_path}")

    print("\nGenerating UpSet plots...")
    make_upset(
        per_seed_membership["nontoxic"],
        title=f"Nontoxic (routed) by seed — BC@P{int(args.bc_precision_target*100)} + META@MCC",
        outpath=os.path.join(args.output_dir, "upset_nontoxic.png"),
    )
    make_upset(
        per_seed_membership["toxic"],
        title=f"Toxic (routed) by seed — BC@P{int(args.bc_precision_target*100)} + META@MCC",
        outpath=os.path.join(args.output_dir, "upset_toxic.png"),
    )
    make_upset(
        per_seed_membership["routed_bc"],
        title="Routed to BC head by seed (NatFilter says bindcraft)",
        outpath=os.path.join(args.output_dir, "upset_routed_bc.png"),
    )

    tox_cols = [f"pred_tox__{s}" for s in args.seeds]
    unanimous_pass = df_meta[(df_meta[tox_cols] == 0).all(axis=1)]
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
