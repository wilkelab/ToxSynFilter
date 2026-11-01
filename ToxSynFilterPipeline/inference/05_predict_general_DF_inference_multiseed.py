"""Score precomputed embeddings with the BindCraft-trained ToxFilter and the NatFilter.

Runs one model pair per seed. A sequence is a double-filter pass when it is predicted
nontoxic AND predicted natural (metagenomic or uniref); the final verdict takes the
majority of seeds. Writes per-seed predictions, the per-seed and per-bundle summaries,
the unanimous pass/toxic subsets and run_args.json into --output-dir.
--config accepts a saved JSON configuration; explicit CLI options take precedence.

    python 05_predict_general_DF_inference_multiseed.py --embeddings input.csv --output-dir out/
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
from toxsynfilter import (  # noqa: E402
    ALL_SEEDS, BC_PRECISION_TARGET_DEFAULT, META_IDX, MODELS_ROOT_DEFAULT, NAT_CLASSES,
    NAT_RATIO_DEFAULT, N_EMBED_DIMS, SEED_DIRS, UNIREF_IDX, apply_nat_ratio, load_bundle,
    nat_out_suffix, predict_class, predict_proba_class, predict_scores, resolve_seed_paths,
    threshold_from_bundle,
)

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _REPO
# =======================================================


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
    p.add_argument("--nat-threshold", type=float, default=NAT_RATIO_DEFAULT,
                   help="Relaxed NatFilter ratio threshold. 0.2 (default): a bindcraft call becomes natural when P(bindcraft) <= 0.8. Pass 0 to skip the override and keep each seed's own predict() call (one-vs-one voting, not proba.argmax). Any value > 0 suffixes the output dir with `_natrelaxed`. ")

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


def main():
    args = parse_args()

    # Validate seeds
    unknown = [s for s in args.seeds if s not in SEED_DIRS]
    if unknown:
        sys.exit(f"ERROR: Unknown seeds: {unknown}. Known: {ALL_SEEDS}")

    # A relaxed run and a plain-argmax run write identical column names. The directory
    # suffix and run_args.json both record which rule was used -- never merge the two.
    if args.nat_threshold:
        args.output_dir = str(args.output_dir).rstrip("/") + nat_out_suffix(args.nat_threshold)
        print(f"NatFilter: relaxed at {args.nat_threshold} "
              f"-> {args.output_dir}")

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
        # Start from the estimator's own 3-class prediction, then relax it: by default
        # (--nat-threshold 0.2) a bindcraft call flips to natural when P(bindcraft) <= 0.8.
        pred_nat_idx = predict_class(nat_bundle, X)
        nat_proba = predict_proba_class(nat_bundle, X)
        pred_nat_idx = apply_nat_ratio(nat_proba, pred_nat_idx, args.nat_threshold)
        # Column 0 of nat_proba is P(bindcraft); the class order is checked above.
        bc_nat_prob = nat_proba[:, 0]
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

    # Overall verdict: a sequence passes when MORE than half the seeds pass it.
    # With an even number of seeds a tie therefore fails.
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

    # Mean BindCraft-head ToxFilter score per sequence across seeds; higher means more likely toxic.
    score_cols = [f"bc_score__{s}" for s in args.seeds]
    df_meta["avg_bc_score"] = df_meta[score_cols].mean(axis=1)

    # Mean P(bindcraft) per sequence across seeds: HIGHER means more design-like,
    # not more natural. Naturalness is 1 - this value.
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

    # Rows every seed agreed on. Compare to the expected value (True / 1) rather than
    # relying on truthiness: a column stored as strings would otherwise match every row.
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
