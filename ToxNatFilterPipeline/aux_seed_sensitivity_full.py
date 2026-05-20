"""
ToxNatFilterPipeline/aux_seed_sensitivity_full.py

Full-pipeline seed-sensitivity orchestrator. For each seed S, runs:
    00_cluster_and_split.py
    aux_matched_hyperparam_comparison.py
    01_train_toxfilter.py --head bc
    01_train_toxfilter.py --head meta
    01p_platt_recalibrate.py
    aux_scan_mcc_threshold_meta.py       (sets META operating threshold)
    01b_crosscheck_toxfilter.py
    02_train_natfilter.py
    03_combined_inference.py
    04_predict_leah.py
    04b_predict_leah_double_filter.py
    aux_natfilter_bc_vs_meta_auroc.py

with all outputs aggregated under ToxNatFilterPipeline/outputs_0513/seed_<S>/
and per-seed model bundles under models/0513_run/seed_<S>/.

Existing seed_5132026 reference run is NOT migrated — it stays at the
original `outputs_0513/<existing_layout>/` paths. Orchestrator defaults to
running only seeds 27–30.

Each subprocess's stdout/stderr is tee'd to a per-step log file. On non-zero
exit, the orchestrator prints the log path and aborts (no cascading failures).

RESUME POLICY: each step declares one or more "sentinel" files that are
written at or near the end of the step. A step is skipped only if ALL its
sentinels already exist (and --force is not set). This avoids the
"half-written failed run skipped" trap.

FORCE POLICY: --force forwards --force to 00_cluster_and_split.py AND clears
per-step model output dirs (AP-based_BC, AP-based_META) before re-running
their producing step, so glob_one() can't pick up stale .pkl filenames from
a previous run with a different PCA winner.

ENV REQUIREMENT: this script needs a Python env with polars, sklearn,
plotnine, matplotlib_venn installed. Activate .venv first or use a conda env
with those packages. Orchestrator does a quick import check at startup and
warns if anything is missing.

Usage:
    # Dry-run: print commands without executing
    python aux_seed_sensitivity_full.py --dry-run

    # Single new seed:
    python aux_seed_sensitivity_full.py --seeds 5132027

    # All 4 new seeds:
    python aux_seed_sensitivity_full.py --seeds 5132027 5132028 5132029 5132030

    # Force re-run everything for a seed (overwrite + clear stale models):
    python aux_seed_sensitivity_full.py --seeds 5132027 --force
"""

from __future__ import annotations

import argparse
import glob
import importlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_SEEDS = [5132027, 5132028, 5132029, 5132030]
SPLITS_ROOT   = Path("/stor/home/dhc837/ToxFilter_data")
MODELS_ROOT   = Path("/home/dhc837/ToxicityFilter/models/0513_run")
OUTPUTS_ROOT  = Path("/home/dhc837/ToxicityFilter/ToxNatFilterPipeline/outputs_0513")
SCRIPT_DIR    = Path(__file__).resolve().parent
N_JOBS_01     = 64

REQUIRED_MODULES = ["polars", "sklearn", "plotnine", "matplotlib_venn", "pandas", "numpy"]

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
_parser.add_argument("--n-jobs", type=int, default=N_JOBS_01,
                     help="n_jobs passed to 01_train_toxfilter.py (default: 64). "
                          "Each fit uses ~2 GB cache; 64 × 2 = 128 GB peak.")
_parser.add_argument("--dry-run", action="store_true",
                     help="Print commands without executing them.")
_parser.add_argument("--force", action="store_true",
                     help="Re-run every step. Forwards --force to 00 (re-cluster) "
                          "and clears stale model dirs before re-training.")
_parser.add_argument("--force-downstream", action="store_true",
                     help="Re-run only the post-training steps that consume the META threshold: "
                          "aux_scan_mcc_threshold_meta, 01b_crosscheck, 04_predict_leah, "
                          "04b_predict_leah_double_filter, aux_natfilter_bc_vs_meta_auroc. "
                          "Leaves expensive training steps (00, 01, 01p, 02, 03) untouched.")
_parser.add_argument("--skip-step", nargs="+", default=[],
                     help="Step names to skip (e.g. 04 04b). Useful for partial reruns.")
_parser.add_argument("--skip-env-check", action="store_true",
                     help="Skip the startup import-check for required modules.")
ARGS = _parser.parse_args()


def banner(msg: str) -> None:
    print(f"\n{'='*72}\n  {msg}\n{'='*72}", flush=True)


def check_env() -> None:
    """Verify required modules are importable in the current python env."""
    missing = []
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"WARNING: missing modules in {sys.executable}: {missing}", flush=True)
        print(f"  Activate the right env (e.g. .venv) before launching the sweep, "
              f"or use --skip-env-check to suppress this warning.", flush=True)
        if not ARGS.dry_run:
            sys.exit(2)


def all_exist(sentinels: list) -> bool:
    """True iff every sentinel exists. Glob patterns (containing '*') must match >=1."""
    for s in sentinels:
        s_str = str(s)
        if "*" in s_str:
            if not glob.glob(s_str):
                return False
        else:
            if not Path(s_str).exists():
                return False
    return True


# Steps that --force-downstream forces to re-run (everything after 01p).
_DOWNSTREAM_STEPS = {
    "aux_scan_mcc_threshold_meta",
    "01b_crosscheck",
    "02_train_natfilter",
    "03_combined_inference",
    "04_predict_leah",
    "04b_predict_leah_double_filter",
    "aux_natfilter_bc_vs_meta_auroc",
}


def already_done(sentinels: list, step_name: str = "") -> bool:
    if ARGS.force:
        return False
    if ARGS.force_downstream and step_name in _DOWNSTREAM_STEPS:
        return False
    return all_exist(sentinels)


def glob_one(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if len(matches) == 0:
        raise FileNotFoundError(f"No file matches pattern: {pattern}")
    if len(matches) > 1:
        raise RuntimeError(f"Expected exactly 1 match for {pattern}, got {len(matches)}: {matches}")
    return Path(matches[0])


def resolve_platt_or_original(platt_dir: Path, platt_glob: str,
                              skipped_marker: str, original_path: Path,
                              label: str) -> Path:
    """For a 01p head output: pick the Platt-recalibrated .pkl if produced,
    else fall back to the original bundle if 01p wrote a SKIPPED marker,
    else raise (real failure)."""
    platt_matches = sorted(glob.glob(str(platt_dir / platt_glob)))
    if len(platt_matches) == 1:
        print(f"  [{label}] using Platt bundle: {platt_matches[0]}", flush=True)
        return Path(platt_matches[0])
    if len(platt_matches) > 1:
        raise RuntimeError(f"[{label}] expected 1 Platt .pkl in {platt_dir}, got {platt_matches}")
    marker = platt_dir / skipped_marker
    if marker.exists():
        print(f"  [{label}] non-SVM head — using ORIGINAL bundle: {original_path}", flush=True)
        return Path(original_path)
    raise FileNotFoundError(
        f"[{label}] 01p produced neither a Platt .pkl ({platt_dir}/{platt_glob}) "
        f"nor a skip marker ({marker}). 01p did not run successfully for this head."
    )


def read_meta_threshold_from_scan(scan_dir: Path) -> float:
    """Read best_oof_threshold from aux_scan_mcc_threshold_meta's summary JSON."""
    import json
    summary_path = scan_dir / "mcc_summary_meta.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"MCC scan summary not found: {summary_path}")
    with open(summary_path) as f:
        summary = json.load(f)
    thr = summary.get("best_oof_threshold")
    if thr is None:
        raise KeyError(f"'best_oof_threshold' missing from {summary_path}")
    return float(thr)


def clear_dir(path: Path, label: str) -> None:
    """Remove a directory tree if it exists. Used only under --force."""
    if path.exists():
        print(f"  [clear] {label}: removing {path}", flush=True)
        if not ARGS.dry_run:
            shutil.rmtree(path)


def run(step_name: str, script: str, args: list, log_path: Path, sentinels: list) -> None:
    """Run a pipeline step. Tees output to log file. Sentinels gate the skip-check."""
    if step_name in ARGS.skip_step:
        print(f"  [skip] {step_name} (requested via --skip-step)", flush=True)
        return
    if already_done(sentinels, step_name):
        print(f"  [skip] {step_name} — sentinels present (use --force or --force-downstream to override)", flush=True)
        return

    cmd = [sys.executable, str(SCRIPT_DIR / script), *[str(a) for a in args]]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n  → {step_name}: {script}", flush=True)
    print(f"    log: {log_path}", flush=True)
    if ARGS.dry_run:
        print("    " + " ".join(cmd), flush=True)
        return

    t0 = time.time()
    with open(log_path, "w") as log_f:
        log_f.write("CMD: " + " ".join(cmd) + "\n\n")
        log_f.flush()
        rc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if rc != 0:
        print(f"  ✗ {step_name} FAILED (exit {rc}) after {dt:.1f}s — see log: {log_path}", flush=True)
        sys.exit(1)
    # Post-run sentinel check: did the step actually produce its expected outputs?
    if not all_exist(sentinels):
        missing = [s for s in sentinels if not (glob.glob(str(s)) if "*" in str(s) else Path(str(s)).exists())]
        print(f"  ✗ {step_name} appeared to succeed (exit 0, {dt:.1f}s) BUT missing sentinels: {missing}", flush=True)
        print(f"    log: {log_path}", flush=True)
        sys.exit(1)
    print(f"  ✓ {step_name} done in {dt:.1f}s", flush=True)


def run_seed(seed: int) -> None:
    banner(f"SEED {seed}")
    splits_dir  = SPLITS_ROOT / f"holdoutDoubleFilter_splits_revamped_OOF_0513_seed{seed}"
    models_dir  = MODELS_ROOT / f"seed_{seed}"
    out_root    = OUTPUTS_ROOT / f"seed_{seed}"
    log_dir     = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    bc_models   = models_dir / "AP-based_BC"
    meta_models = models_dir / "AP-based_META"

    # Step 00 — cluster + split (Test_combined.csv is the final write)
    step_00_force_arg = ["--force"] if ARGS.force else []
    run("00_cluster_and_split", "00_cluster_and_split.py",
        ["--seed", seed, "--output-dir", splits_dir, *step_00_force_arg],
        log_dir / "00_cluster_and_split.log",
        sentinels=[
            splits_dir / "Test_combined.csv",
            splits_dir / "Train_bindcraft.csv",
            splits_dir / "Train_metagenomic.csv",
            splits_dir / "Train_uniref.csv",
        ])

    # aux_matched_hyperparam — dataset ablation QC (run_manifest.json is final)
    qc_dir = out_root / "outputs_dataset_ablation_QC"
    run("aux_matched_hyperparam", "aux_matched_hyperparam_comparison.py",
        ["--seed", seed, "--splits-dir", splits_dir, "--output-dir", qc_dir],
        log_dir / "aux_matched_hyperparam.log",
        sentinels=[
            qc_dir / "run_manifest.json",
            qc_dir / "metrics_summary.csv",
        ])

    # Step 01 BC — sentinel is the trained pkl (last write)
    bc_out = out_root / "outputs_01_AP_BC_Training_OOF"
    if ARGS.force and "01_train_toxfilter_bc" not in ARGS.skip_step:
        clear_dir(bc_models, "BC models dir")  # avoid glob_one stale-match
    run("01_train_toxfilter_bc", "01_train_toxfilter.py",
        [
            "--head", "bc", "--seed", seed,
            "--splits-dir", splits_dir,
            "--output-dir", bc_out,
            "--models-dir", bc_models,
            "--pca-components", 20, 50, 100, 125, 200, 300,
            "--precision-targets", 0.10, 0.20, 0.30, 0.40, 0.50,
                                   0.60, 0.70, 0.80, 0.90,
            "--refit-metric", "ap",
            "--selection-mode", "metric",
            "--min-support", 20,
            "--n-jobs", ARGS.n_jobs,
        ],
        log_dir / "01_train_toxfilter_bc.log",
        sentinels=[
            str(bc_models / "toxfilter_bc_pca*_oof.pkl"),
            bc_out / "OOF_CV" / "thresholds_summary_bc.csv",
        ])

    # Step 01 meta
    meta_out = out_root / "outputs_01_AP_META_Training_OOF"
    if ARGS.force and "01_train_toxfilter_meta" not in ARGS.skip_step:
        clear_dir(meta_models, "META models dir")
    run("01_train_toxfilter_meta", "01_train_toxfilter.py",
        [
            "--head", "meta", "--seed", seed,
            "--splits-dir", splits_dir,
            "--output-dir", meta_out,
            "--models-dir", meta_models,
            "--pca-components", 20, 50, 100, 125, 200, 300,
            "--precision-targets", 0.10, 0.20, 0.30, 0.40, 0.50,
            "--refit-metric", "ap",
            "--selection-mode", "metric",
            "--min-support", 20,
            "--n-jobs", ARGS.n_jobs,
        ],
        log_dir / "01_train_toxfilter_meta.log",
        sentinels=[
            str(meta_models / "toxfilter_meta_pca*_oof.pkl"),
            meta_out / "OOF_CV" / "thresholds_summary_meta.csv",
        ])

    # Resolve actual produced model filenames (PCA winner varies per seed)
    if ARGS.dry_run:
        bc_tox_pkl   = bc_models   / "toxfilter_bc_pca<N>_oof.pkl"
        meta_tox_pkl = meta_models / "toxfilter_meta_pca<N>_oof.pkl"
    else:
        bc_tox_pkl   = glob_one(str(bc_models   / "toxfilter_bc_pca*_oof.pkl"))
        meta_tox_pkl = glob_one(str(meta_models / "toxfilter_meta_pca*_oof.pkl"))
    natfilter_pkl = models_dir / "natfilter_pca20.pkl"

    # Step 01p — Platt recalibration (BC then META, sequential)
    # Non-SVM heads are skipped by 01p, which writes a SKIPPED_non_svm_<short>.txt
    # marker. Downstream falls back to the ORIGINAL bundle for those heads.
    bc_models_platt   = models_dir / "AP-based_BC_platt"
    meta_models_platt = models_dir / "AP-based_META_platt"
    meta_thr_platt    = meta_models_platt / "OOF_CV"
    if ARGS.force and "01p_platt_recalibrate" not in ARGS.skip_step:
        clear_dir(bc_models_platt,   "BC Platt models dir")
        clear_dir(meta_models_platt, "META Platt models dir")
    # Sentinel per head: matches either the calibrated .pkl OR the skip marker.
    # The glob `toxfilter_*_oof.pkl|SKIPPED_*` is expressed as a wildcard match
    # over the dir's leaf entries — the all_exist() helper only requires >=1
    # match for a glob pattern, so we use a permissive pattern and rely on
    # 01p itself failing if it can't produce either output.
    run("01p_platt_recalibrate", "01p_platt_recalibrate.py",
        [
            "--bundle",      bc_tox_pkl, meta_tox_pkl,
            "--splits-dir",  splits_dir,
            "--seed",        seed,
            "--n-jobs",      ARGS.n_jobs,
        ],
        log_dir / "01p_platt_recalibrate.log",
        sentinels=[
            # Per-head: either calibrated bundle or skip marker exists.
            str(bc_models_platt   / "*bc*"),
            str(meta_models_platt / "*meta*"),
        ])

    # Resolve effective downstream bundles (Platt if calibrated, else original).
    if ARGS.dry_run:
        bc_tox_pkl_effective   = bc_models_platt   / "toxfilter_bc_pca<N>_oof.pkl"
        meta_tox_pkl_effective = meta_models_platt / "toxfilter_meta_pca<N>_oof.pkl"
    else:
        bc_tox_pkl_effective = resolve_platt_or_original(
            bc_models_platt, "toxfilter_bc_pca*_oof.pkl",
            "SKIPPED_non_svm_bc.txt", bc_tox_pkl, "BC")
        meta_tox_pkl_effective = resolve_platt_or_original(
            meta_models_platt, "toxfilter_meta_pca*_oof.pkl",
            "SKIPPED_non_svm_meta.txt", meta_tox_pkl, "META")

    # aux_scan_mcc_threshold_meta — scan all unique OOF scores for the MCC-optimal
    # META threshold. Operates on the effective META bundle (Platt where available).
    # Output JSON is read below and passed downstream as --meta-threshold <float>.
    mcc_scan_out = out_root / "outputs_aux_scan_mcc_threshold_meta"
    run("aux_scan_mcc_threshold_meta", "aux_scan_mcc_threshold_meta.py",
        [
            "--bundle",     meta_tox_pkl_effective,
            "--splits-dir", splits_dir,
            "--output-dir", mcc_scan_out,
        ],
        log_dir / "aux_scan_mcc_threshold_meta.log",
        sentinels=[
            mcc_scan_out / "mcc_summary_meta.json",
            mcc_scan_out / "oof_scores_meta.csv",
            mcc_scan_out / "mcc_threshold_scan_meta.csv",
        ])

    # Resolve META threshold (single float) from MCC scan summary.
    if ARGS.dry_run:
        meta_threshold_effective = "<from mcc_summary_meta.json>"
    else:
        meta_threshold_effective = read_meta_threshold_from_scan(mcc_scan_out)
        print(f"  [meta-threshold] {meta_threshold_effective:.6g}  (from {mcc_scan_out}/mcc_summary_meta.json)",
              flush=True)

    # Step 01b — crosscheck (uses effective bundles: Platt where available)
    cc_out = out_root / "outputs_01b_crosscheck_toxfilters"
    run("01b_crosscheck", "01b_crosscheck_toxfilter.py",
        [
            "--bc-bundle",      bc_tox_pkl_effective,
            "--meta-bundle",    meta_tox_pkl_effective,
            "--splits-dir",     splits_dir,
            "--output-dir",     cc_out,
            "--meta-threshold", meta_threshold_effective,
        ],
        log_dir / "01b_crosscheck.log",
        sentinels=[
            cc_out / "score_distribution_by_model_split.png",
        ])

    # Step 02 — NatFilter (standard mode only; thresh dir routed to per-seed sink)
    nat_out        = out_root / "outputs_02_natfilter_OOF"
    nat_out_thresh = out_root / "outputs_02_natfilter_thresh_unused"
    run("02_train_natfilter", "02_train_natfilter.py",
        [
            "--seed", seed,
            "--splits-dir",        splits_dir,
            "--output-dir",        nat_out,
            "--output-dir-thresh", nat_out_thresh,
            "--models-dir",        models_dir,
        ],
        log_dir / "02_train_natfilter.log",
        sentinels=[
            natfilter_pkl,
        ])

    # Step 03 — combined inference (uses effective BC bundle: Platt if available)
    inf_out        = out_root / "outputs_03_DoubleFilter_inference"
    inf_out_thresh = out_root / "outputs_03_thresh_unused"
    run("03_combined_inference", "03_combined_inference.py",
        [
            "--splits-dir",        splits_dir,
            "--bc-tox-model",      bc_tox_pkl_effective,
            "--nat-model",         natfilter_pkl,
            "--output-dir",        inf_out,
            "--output-dir-thresh", inf_out_thresh,
        ],
        log_dir / "03_combined_inference.log",
        sentinels=[
            inf_out / "summary_counts.csv",
            inf_out / "toxfilter_performance.csv",
        ])

    # Step 04 — Leah MPNN tox-comparison (uses effective bundles)
    leah_out = out_root / "outputs_04_LEAH_mpnn"
    run("04_predict_leah", "04_predict_leah.py",
        [
            "--bc-bundle",      bc_tox_pkl_effective,
            "--meta-bundle",    meta_tox_pkl_effective,
            "--output-dir",     leah_out,
            "--meta-threshold", meta_threshold_effective,
        ],
        log_dir / "04_predict_leah.log",
        sentinels=[
            leah_out / "pr_curves_leah.csv",
            leah_out / "roc_curves_leah.csv",
        ])

    # Step 04b — Leah double filter (uses effective BC bundle)
    leah_df_out = out_root / "outputs_04b_LEAH_mpnn_DoubleFilter"
    run("04b_predict_leah_double_filter", "04b_predict_leah_double_filter.py",
        [
            "--bc-bundle",  bc_tox_pkl_effective,
            "--nat-bundle", natfilter_pkl,
            "--output-dir", leah_df_out,
        ],
        log_dir / "04b_predict_leah_double_filter.log",
        sentinels=[
            str(leah_df_out / "*.csv"),  # at least one CSV output
        ])

    # aux_natfilter_bc_vs_meta_auroc
    bvm_out = out_root / "outputs_natfilter_bc_vs_meta_auroc"
    run("aux_natfilter_bc_vs_meta_auroc", "aux_natfilter_bc_vs_meta_auroc.py",
        [
            "--bundle",      natfilter_pkl,
            "--splits-dir",  splits_dir,
            "--output-dir",  bvm_out,
        ],
        log_dir / "aux_natfilter_bc_vs_meta_auroc.log",
        sentinels=[
            str(bvm_out / "*.csv"),
        ])

    banner(f"SEED {seed} COMPLETE — outputs in {out_root}")


def main() -> None:
    mode = "DRY RUN" if ARGS.dry_run else "EXECUTION"
    print(f"=== Seed sensitivity {mode} ===")
    print(f"Python:       {sys.executable}")
    print(f"Seeds:        {ARGS.seeds}")
    print(f"n_jobs (01):  {ARGS.n_jobs}")
    print(f"Skip steps:       {ARGS.skip_step or '(none)'}")
    print(f"Force:            {ARGS.force}")
    print(f"Force-downstream: {ARGS.force_downstream}")
    print(f"Splits root:  {SPLITS_ROOT}")
    print(f"Models root:  {MODELS_ROOT}")
    print(f"Outputs root: {OUTPUTS_ROOT}")

    if not ARGS.skip_env_check:
        check_env()

    t0 = time.time()
    for seed in ARGS.seeds:
        run_seed(seed)
    dt = time.time() - t0

    if not ARGS.dry_run:
        banner(f"ALL SEEDS COMPLETE in {dt/3600:.2f} hours")


if __name__ == "__main__":
    main()
