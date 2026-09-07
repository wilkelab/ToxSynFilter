"""
ToxNatFilterPipeline/orchestrate_seed_sensitivity.py

Full-pipeline seed-sensitivity orchestrator. For each seed S, runs:
    00_cluster_and_split.py
    aux_matched_hyperparam_comparison.py
    01_train_toxfilter.py --head bc    (Platt recalibration baked in for SVM winners)
    01_train_toxfilter.py --head meta  (MCC threshold scan baked in)
    01b_crosscheck_toxfilter.py
    02_train_natfilter.py              (bc-vs-meta AUROC baked in)
    03_combined_inference.py
    04_predict_leah.py
    04b_predict_leah_double_filter.py

with all outputs aggregated under ToxNatFilterPipeline/outputs_0513/seed_<S>/
and per-seed model bundles under models/mfix0611/seed_<S>/.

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
import glob
import importlib
import os
import shutil
import subprocess
import sys
import time

# ── Defaults ─────────────────────────────────────────────────────────────────
sys.path.insert(0, str(_REPO))
from data_paths import (                                    # noqa: E402
    DATA_ROOT,
    SEEDS,
    DF_ORIGINAL,
    UNIREF_EMBEDDINGS,
    LEAH_MPNN_EMBEDDINGS,
    LEAH_RESULTS,
)

DEFAULT_SEEDS = SEEDS
SPLITS_ROOT   = DATA_ROOT
MODELS_ROOT   = Path(str(_REPO / "models/mfix0611"))
OUTPUTS_ROOT  = Path(str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611"))
SCRIPT_DIR    = Path(__file__).resolve().parent
N_JOBS_01     = 48
# Every external path below is passed EXPLICITLY to its step, so an orchestrated run
# never depends on a script's own default. Change the location once, in data_paths.py
# (or via $TOXFILTER_DATA_ROOT), not here.
#   DF_ORIGINAL          mfix-corrected embeddings; guards against the pre-mfix table
#   UNIREF_EMBEDDINGS    the 'natural' class of the NatFilter, consumed by step 00
#   LEAH_MPNN_EMBEDDINGS mpnn subset (--prepend-m never; see prepare_leah_embeddings.py)
#   LEAH_RESULTS         the 12k label table 04/04b join against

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
                     help="Re-run only the post-training steps: "
                          "01b_crosscheck, 02_train_natfilter, 03_combined_inference, "
                          "04_predict_leah, 04b_predict_leah_double_filter. "
                          "Leaves expensive training steps (00, 01) untouched.")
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


# Steps that --force-downstream forces to re-run (everything after 01 training).
_DOWNSTREAM_STEPS = {
    "01b_crosscheck",
    "02_train_natfilter",
    "03_combined_inference",
    "04_predict_leah",
    "04b_predict_leah_double_filter",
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



def read_meta_threshold_from_bundle(bundle_path) -> float:
    """Read meta_mcc_threshold baked into the META training bundle by 01_train_toxfilter."""
    import pickle
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    # Prefer baked-in MCC threshold; fall back to mcc_summary_meta.json for back-compat.
    thr = bundle.get("meta_mcc_threshold")
    if thr is not None:
        return float(thr)
    # Back-compat: read from mcc_summary_meta.json in the OOF_CV dir next to the bundle
    import json
    bundle_dir = Path(bundle_path).parent
    json_path = bundle_dir / "OOF_CV" / "mcc_summary_meta.json"
    if json_path.exists():
        with open(json_path) as f:
            summary = json.load(f)
        thr = summary.get("best_oof_threshold")
        if thr is not None:
            return float(thr)
    raise KeyError(
        f"meta_mcc_threshold not found in bundle {bundle_path} "
        f"and no mcc_summary_meta.json at {json_path}"
    )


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

    # `script` carries its subdirectory (e.g. "train/01_train_toxfilter.py") since the
    # 2026-08-08 reorg; SCRIPT_DIR is still the pipeline root, so the join is unchanged.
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
    splits_dir  = SPLITS_ROOT / f"splits_mfix0611_seed{seed}"
    models_dir  = MODELS_ROOT / f"seed_{seed}"
    out_root    = OUTPUTS_ROOT / f"seed_{seed}"
    log_dir     = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    bc_models   = models_dir / "AP-based_BC"
    meta_models = models_dir / "AP-based_META"

    # Step 00 — cluster + split (Test_combined.csv is the final write)
    # --input is passed EXPLICITLY (mfix-corrected df_original) so 00 can't fall back
    # to its pre-mfix default. The built-in --min-bc-mm guard then aborts if the BC
    # start-codon fix is somehow absent.
    step_00_force_arg = ["--force"] if ARGS.force else []
    run("00_cluster_and_split", "data_prep/00_cluster_and_split.py",
        ["--seed", seed, "--input", DF_ORIGINAL, "--uniref", UNIREF_EMBEDDINGS,
         "--output-dir", splits_dir, *step_00_force_arg],
        log_dir / "00_cluster_and_split.log",
        sentinels=[
            splits_dir / "Test_combined.csv",
            splits_dir / "Train_bindcraft.csv",
            splits_dir / "Train_metagenomic.csv",
            splits_dir / "Train_uniref.csv",
        ])

    # aux_matched_hyperparam — dataset ablation QC (run_manifest.json is final)
    qc_dir = out_root / "outputs_dataset_ablation_QC"
    run("aux_matched_hyperparam", "qc/aux_matched_hyperparam_comparison.py",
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
    run("01_train_toxfilter_bc", "train/01_train_toxfilter.py",
        [
            "--head", "bc", "--seed", seed,
            "--splits-dir", splits_dir,
            "--output-dir", bc_out,
            "--models-dir", bc_models,
            "--pca-components", 20, 50, 100, 125, 200, 300,
            "--precision-targets",
                0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
                0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
            "--refit-metric", "ap",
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
    run("01_train_toxfilter_meta", "train/01_train_toxfilter.py",
        [
            "--head", "meta", "--seed", seed,
            "--splits-dir", splits_dir,
            "--output-dir", meta_out,
            "--models-dir", meta_models,
            "--pca-components", 20, 50, 100, 125, 200, 300,
            "--precision-targets",
                0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
                0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
            "--refit-metric", "ap",
            "--min-support", 20,
            "--n-jobs", ARGS.n_jobs,
        ],
        log_dir / "01_train_toxfilter_meta.log",
        sentinels=[
            str(meta_models / "toxfilter_meta_pca*_oof.pkl"),
            meta_out / "OOF_CV" / "thresholds_summary_meta.csv",
        ])

    # Resolve actual produced model filenames (PCA winner varies per seed).
    # META may be intentionally deferred (--skip-step 01_train_toxfilter_meta) and not yet
    # trained; in that case leave its bundle/threshold unresolved instead of crashing in
    # glob_one. Only 01b_crosscheck and 04_predict_leah consume META downstream.
    meta_glob = str(meta_models / "toxfilter_meta_pca*_oof.pkl")
    meta_deferred = "01_train_toxfilter_meta" in ARGS.skip_step and not glob.glob(meta_glob)
    if ARGS.dry_run:
        bc_tox_pkl   = bc_models / "toxfilter_bc_pca<N>_oof.pkl"
        meta_tox_pkl = None if meta_deferred else meta_models / "toxfilter_meta_pca<N>_oof.pkl"
    else:
        bc_tox_pkl   = glob_one(str(bc_models / "toxfilter_bc_pca*_oof.pkl"))
        meta_tox_pkl = None if meta_deferred else glob_one(meta_glob)
    natfilter_pkl = models_dir / "natfilter_pca20.pkl"

    # Guard: if META is deferred but a META-consuming step is NOT skipped, fail clearly
    # rather than passing a None bundle/threshold downstream.
    if meta_deferred:
        unskipped_consumers = {"01b_crosscheck", "04_predict_leah"} - set(ARGS.skip_step)
        if unskipped_consumers:
            sys.exit(f"  ✗ META deferred (no bundle + --skip-step 01_train_toxfilter_meta) but "
                     f"META-consuming step(s) not skipped: {sorted(unskipped_consumers)}. "
                     f"Add them to --skip-step.")

    # Platt recalibration and META MCC scan are now baked into 01_train_toxfilter.py.
    # BC and META bundles are used directly as the effective downstream bundles.
    bc_tox_pkl_effective   = bc_tox_pkl
    meta_tox_pkl_effective = meta_tox_pkl

    # Resolve META MCC threshold from the baked-in bundle key (None when META deferred).
    if meta_tox_pkl_effective is None:
        meta_threshold_effective = None
        print(f"  [meta-threshold] META deferred — 01b/04 skipped this run", flush=True)
    elif ARGS.dry_run:
        meta_threshold_effective = "<meta_mcc_threshold from bundle>"
    else:
        meta_threshold_effective = read_meta_threshold_from_bundle(meta_tox_pkl_effective)
        print(f"  [meta-threshold] {meta_threshold_effective:.6g}  (from bundle meta_mcc_threshold)",
              flush=True)

    # Step 01b — crosscheck (uses effective bundles: Platt where available)
    cc_out = out_root / "outputs_01b_crosscheck_toxfilters"
    run("01b_crosscheck", "train/01b_crosscheck_toxfilter.py",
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
    run("02_train_natfilter", "train/02_train_natfilter.py",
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
    # Both names must match the defaults in 03_combined_inference.py (:65-66). They did
    # not until 2026-08-08: this step wrote "outputs_03_DoubleFilter_inference" and
    # "outputs_03_thresh_unused", neither of which exists under any seed, while every
    # downstream consumer reads "outputs_03_thresh_p75". A re-run therefore refreshed
    # nothing the figures use, with no error.
    #   inf_out        = tag "standard"  -> argmax NatFilter
    #   inf_out_thresh = tag "thresh"    -> Option-B ratio override; THIS is what
    #                                       Fig 3e, Fig 3d, collate_seed_predictions and
    #                                       the seed report read. inf_out feeds NOTHING
    #                                       except the sentinels below.
    #
    # SENTINEL ORDERING (fixed 2026-09-06): 03 writes the argmax tree FIRST --
    # toxfilter_performance.csv at 03:445, then summary_counts.csv inside the argmax
    # run_analysis (03:374 via 03:447) -- and only then the thresh tree (03:453). While both
    # sentinels lived in inf_out they were therefore BOTH complete before the half every
    # figure reads had started, so a crash inside the thresh run_analysis left the step
    # looking finished: a later re-run printed "[skip] sentinels present" and silently left
    # every figure input stale, with no error. This is the same failure mode as the
    # 2026-08-08 directory-name bug described above, one layer down.
    # inf_out_thresh/summary_counts.csv is now in the sentinel list; already_done() is
    # all_exist(), so the set only reports "done" once BOTH halves have landed.
    # Keep a thresh-side sentinel here if this step is ever re-ordered.
    inf_out        = out_root / "outputs_03_DoubleFilter_inference_p75"
    inf_out_thresh = out_root / "outputs_03_thresh_p75"
    run("03_combined_inference", "inference/03_combined_inference.py",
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
            inf_out_thresh / "summary_counts.csv",
        ])

    # Step 04 — Leah MPNN tox-comparison (uses effective bundles)
    leah_out = out_root / "outputs_04_LEAH_mpnn"
    run("04_predict_leah", "inference/04_predict_leah.py",
        [
            "--bc-bundle",      bc_tox_pkl_effective,
            "--meta-bundle",    meta_tox_pkl_effective,
            "--embeddings",     LEAH_MPNN_EMBEDDINGS,
            "--results-csv",    LEAH_RESULTS,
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
    run("04b_predict_leah_double_filter", "inference/04b_predict_leah_double_filter.py",
        [
            "--bc-bundle",   bc_tox_pkl_effective,
            "--nat-bundle",  natfilter_pkl,
            "--embeddings",  LEAH_MPNN_EMBEDDINGS,
            "--results-csv", LEAH_RESULTS,
            "--output-dir",  leah_df_out,
        ],
        log_dir / "04b_predict_leah_double_filter.log",
        sentinels=[
            str(leah_df_out / "*.csv"),  # at least one CSV output
        ])

    # bc-vs-meta AUROC is now baked into 02_train_natfilter.py — no separate step needed.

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
