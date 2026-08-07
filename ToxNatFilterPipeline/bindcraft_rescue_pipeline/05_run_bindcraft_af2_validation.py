#!/usr/bin/env python3
"""
05_run_bindcraft_af2_validation.py

Stage 5 of the rescue pipeline — AF2/BindCraft-style structural revalidation of the
double-filter survivors. GPU step (colabdesign/JAX + PyRosetta in the BindCraft env).
DEFAULTS TO --dry-run.

Design (mirrors bindcraft.py's validation path): for each parent, the Accepted complex
PDB provides BOTH the target (chain A) and the binder template (chain B), so
mk_afdesign_model(protocol="binder") + prep_inputs(pdb_filename=<accepted>, chain='A',
binder_chain='B', use_binder_template=True) revalidates a given binder sequence WITHOUT a
separate target settings JSON. The actual AF2 calls run in the companion driver
(_bindcraft_af2_driver.py) inside `conda run -n BindCraft` on a GPU node.

This script (CPU, testable):
  1. reads double-filter survivors, downselects per parent to an AF2 budget,
  2. writes per-parent job manifests (binder sequences + Accepted PDB + chains),
  3. emits the driver command (dry-run) or launches it (--run).

After this stage, run 05b (Tier-2 PyRosetta scoring), then 06 (which builds the
merged rescue_final_design_stats.csv from all stage outputs — no --collate step needed).

Downselection ranks survivors by low bc_tox_prob_mean, then high naturalness, dedups
identical sequences, and round-robins across temperatures for coverage.

Usage:
  python 05_run_bindcraft_af2_validation.py                         # dry-run
  python 05_run_bindcraft_af2_validation.py --run                   # launch driver (GPU)
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import RESCUE_PARENTS_CSV, RESCUE_OUT  # noqa: E402
from rescue_lib import resolve_parent_pdb  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_PRED = RESCUE_OUT / "doublefilter_predictions.csv"
DEFAULT_OUT = RESCUE_OUT / "af2_validation"
DEFAULT_DRIVER = HERE / "_bindcraft_af2_driver.py"
# `conda run -n BindCraft` mis-resolves to the repo .venv when it's active, so invoke the
# env python by absolute path with LD_LIBRARY_PATH set (as DougC/BindCraft/bindcraft.slurm does).
CONDA_BASE = "/stor/work/Ellington/drg3433/Global_Conda"
DEFAULT_BC_PYTHON = f"{CONDA_BASE}/envs/BindCraft/bin/python"
# Advanced-settings JSON for revalidation. SpCas9 run dirs don't preserve theirs; the original
# protocol used predict_initial_guess=False (de-novo docking) for DESIGN-time validation, but that
# does NOT reproduce a known binder's pose at re-score time (parent T01A1011 re-scored i_pTM 0.12
# vs original 0.81). With predict_initial_guess=True (binder-template path, using the Accepted
# complex as the starting pose) the parent reproduces i_pTM ~0.83 ✓. For RESCUE re-scoring we want
# the template path, so the default is a copy of the SpCas9 beta settings with initial_guess=True.
# (Switch to de-novo with --advanced-json for a stricter, independent re-docking test.)
DEFAULT_ADVANCED = HERE / "configs" / "bindcraft_advanced_rescue.json"
DEFAULT_FILTERS = Path("/stor/work/Ellington/DougC/BindCraft/settings_filters/default_filters.json")


def parse_args():
    p = argparse.ArgumentParser(description="AF2/BindCraft revalidation of double-filter survivors (Stage 6, GPU).")
    p.add_argument("--pred-csv", type=Path, default=DEFAULT_PRED)
    p.add_argument("--parents-csv", type=Path,
                   default=RESCUE_PARENTS_CSV)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--af2-budget", type=int, default=30,
                   help="Default sequences per parent submitted to AF2.")
    p.add_argument("--per-parent-budget", type=str, default=None,
                   help="Per-parent budget overrides, comma-separated: 'T01A0936:1048,T01A1011:315'. "
                        "Overrides --af2-budget for listed parents.")
    p.add_argument("--only-parents", nargs="+", default=None,
                   help="Restrict run to these parent identifiers only.")
    p.add_argument("--id-col", default="seq_id")
    p.add_argument("--parent-col", default="parent_identifier")
    p.add_argument("--seq-col", default="sequence")
    p.add_argument("--driver", type=Path, default=DEFAULT_DRIVER)
    p.add_argument("--bindcraft-python", default=DEFAULT_BC_PYTHON,
                   help="Absolute path to the BindCraft env python (avoids conda-run venv shadowing).")
    p.add_argument("--cuda-device", default="1", help="GPU index for CUDA_VISIBLE_DEVICES (cuda1 free).")
    p.add_argument("--advanced-json", type=Path, default=DEFAULT_ADVANCED)
    p.add_argument("--filters-json", type=Path, default=DEFAULT_FILTERS)
    p.add_argument("--run", action="store_true", help="Launch the BindCraft AF2 driver (GPU).")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def downselect(pred, args):
    """Per parent: keep doublefilter_pass, dedup sequences, rank, round-robin over temps to budget."""
    surv = pred[pred["doublefilter_pass"] == True].copy()  # noqa: E712
    if "is_control" in surv.columns:
        surv = surv[surv["is_control"] != True]            # noqa: E712 don't AF2 the parent control here
    surv = surv.drop_duplicates(subset=[args.parent_col, args.seq_col])

    # restrict to requested parents only
    if args.only_parents:
        surv = surv[surv[args.parent_col].isin(args.only_parents)]

    # parse per-parent budget overrides: "T01A0936:1048,T01A1011:315"
    per_parent_budget = {}
    if args.per_parent_budget:
        for part in args.per_parent_budget.split(","):
            pid_b, _, n = part.partition(":")
            per_parent_budget[pid_b.strip()] = int(n.strip())

    sort_cols = [c for c in ["bc_tox_prob_mean", "n_natural_seeds"] if c in surv.columns]
    ascending = [True, False][:len(sort_cols)]
    picked = []
    for pid, grp in surv.groupby(args.parent_col):
        budget = per_parent_budget.get(str(pid), args.af2_budget)
        grp = grp.sort_values(sort_cols, ascending=ascending) if sort_cols else grp
        if "temperature" in grp.columns:
            # round-robin across temperatures for coverage
            buckets = {t: list(idx) for t, idx in grp.groupby("temperature").groups.items()}
            order, exhausted = [], False
            while len(order) < budget and not exhausted:
                exhausted = True
                for t in list(buckets):
                    if buckets[t]:
                        order.append(buckets[t].pop(0)); exhausted = False
                    if len(order) >= budget:
                        break
            picked.append(grp.loc[order[:budget]])
        else:
            picked.append(grp.head(budget))
    return pd.concat(picked, ignore_index=True) if picked else surv.head(0)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.pred_csv.exists():
        sys.exit(f"ERROR: predictions CSV not found: {args.pred_csv}. Run Stage 5 (04_*) first.")
    pred = pd.read_csv(args.pred_csv, low_memory=False)
    if "doublefilter_pass" not in pred.columns:
        sys.exit("ERROR: predictions CSV lacks 'doublefilter_pass'.")
    try:
        parents = pd.read_csv(args.parents_csv, low_memory=False) if args.parents_csv.exists() else None
    except pd.errors.EmptyDataError:
        parents = None

    sel = downselect(pred, args)
    budget_desc = args.per_parent_budget or f"{args.af2_budget}/parent (default)"
    print(f"double-filter survivors: {int((pred['doublefilter_pass']==True).sum()):,} "  # noqa: E712
          f"| selected for AF2 (budget: {budget_desc}): {len(sel):,}")
    if sel.empty:
        print("No survivors to validate. (Run Stage 5 with real MPNN variants first.)")
        return

    # warn about stale PDBs that could cause silent skips
    if args.run:
        _warn_stale_pdbs(args.out_dir, args.parents_csv, args.parent_col)

    # per-parent job manifests + driver commands
    cmd_log = args.out_dir / "commands.log"
    manifests = []
    with open(cmd_log, "w") as log:
        for pid, grp in sel.groupby(args.parent_col):
            # Both sources must go through resolve_parent_pdb(): the recorded paths are
            # absolute DARPA-RIDDL locations that do not exist in a delivered bundle, and
            # the mirror under RESCUE_PARENT_STRUCTURES is the only copy there.
            # 03_generate_mpnn_variants.py fills parent_pdb_path straight from
            # accepted_pdb_path, so the fallback needs the same mapping as the primary.
            # pd.notna, not 'is not None': a missing cell is NaN, and NaN reaches
            # Path(nan) as a TypeError instead of the guarded FileNotFoundError.
            cand = None
            if parents is not None:
                row = parents[parents.get("ID", parents.get("identifier")) == pid]
                if len(row):
                    cand = row.iloc[0].get("accepted_pdb_path")
            if not pd.notna(cand) and "parent_pdb_path" in grp.columns:
                cand = grp["parent_pdb_path"].iloc[0]
            if not pd.notna(cand):
                print(f"  WARNING: parent {pid} has no accepted_pdb_path in "
                      f"{args.parents_csv.name} or in the predictions table — skipping "
                      f"({len(grp)} sequences not validated).")
                continue
            try:
                pdb = resolve_parent_pdb(cand)
            except FileNotFoundError as e:
                print(f"  WARNING: parent {pid} PDB unresolvable — skipping "
                      f"({len(grp)} sequences not validated).\n    {e}")
                continue
            man = args.out_dir / f"jobs_{pid}.csv"
            grp[[args.id_col, args.parent_col, args.seq_col]].assign(accepted_pdb_path=pdb).to_csv(man, index=False)
            manifests.append((pid, man, pdb))
            cmd = [args.bindcraft_python, str(args.driver),
                   "--jobs", str(man), "--accepted-pdb", str(pdb),
                   "--advanced-json", str(args.advanced_json), "--filters-json", str(args.filters_json),
                   "--out-dir", str(args.out_dir / pid)]
            gpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.cuda_device,
                       "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                       "LD_LIBRARY_PATH": f"{CONDA_BASE}/lib"}
            printable = f"CUDA_VISIBLE_DEVICES={args.cuda_device} XLA_PYTHON_CLIENT_PREALLOCATE=false " + shlex.join(cmd)
            log.write(printable + "\n")
            if args.run:
                os.makedirs(args.out_dir / pid, exist_ok=True)
                print(f"  [run] AF2 parent {pid} ({len(grp)} seqs) on cuda:{args.cuda_device}")
                subprocess.run(cmd, check=True, env=gpu_env)
            else:
                print(f"  [dry-run] {printable}")

    if not args.run:
        print(f"\n[dry-run] {len(manifests)} parent job(s); commands in {cmd_log}. "
              f"Re-run with --run inside a GPU node.")
        print("NOTE: confirm --advanced-json (af_params_dir / AF2 weights) and --filters-json "
              "are valid on this system before the GPU run.")
        print("After --run completes: run 05b (Tier-2), then 06 (builds rescue_final_design_stats.csv).")
        return


def _warn_stale_pdbs(out_dir, jobs_csv, parent_col):
    """Warn if stale PDB files exist that could trigger silent skipping in predict_binder_complex."""
    import glob as _glob
    stale_found = False
    for pdb in _glob.glob(str(out_dir / "*/MPNN/*.pdb")):
        if "|" in pdb or "=temp" in pdb:
            if not stale_found:
                print("WARNING: stale PDBs with old naming found — they may cause predict_binder_complex")
                print("  to silently SKIP re-prediction. Run 05b --reconcile-existing --apply first, or")
                print("  manually remove them before --run. Stale PDB examples:")
                stale_found = True
            print(f"  {pdb}")


if __name__ == "__main__":
    main()
