#!/usr/bin/env python3
"""
05b_bindcraft_tier2_scoring.py  — Tier-2 BindCraft interface scoring for rescue variants.

Runs DOWNSTREAM of 05_run_bindcraft_af2_validation.py (which handles Tier-1: base AF2
pLDDT/pTM/i_pTM/pAE/i_pAE filtering and writes relaxed PDBs).

What this adds (mirrors bindcraft.py:247-393):
  - Binder-alone AF2 prediction    (GPU, BindCraft env)
  - PyRosetta interface scoring    (CPU: dG, ShapeComplementarity, PackStat, dSASA, hbonds,
                                    hydrophobicity, n_InterfaceResidues, unsatisfied hbonds)
  - Secondary structure breakdown  (CPU: Binder_Helix%, BetaSheet%, Loop%, i_pLDDT, ss_pLDDT)
  - RMSD to parent pose            (CPU: Hotspot_RMSD via unaligned_rmsd, Target_RMSD)
  - Clash counting                 (CPU: Unrelaxed_Clashes, Relaxed_Clashes)
  - Full metric row assembled in generate_dataframe_labels() 'design_labels' format
  - Restartable (caches per-design rows; --recompute to force)
  - Report-only: compute and save all metrics, no hard accept/reject
  - Optional --filters-json: informational 'pass_all_filters' column via check_filters()

--reconcile-existing (CPU-only, runs from any Python env):
  For each PDB under <parent>/MPNN/ and <parent>/MPNN/Relaxed/,
  parse its chain-B sequence, compare to mpnn_variants_metadata.csv:
    match  → rename to safe_design_name scheme
    buggy  → quarantine to <parent>/MPNN/_stale_buggy_seqs/
  Rebuilds af2_design_index.csv. Dry-run by default; --apply executes.

GPU invocation (BindCraft env):
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \\
  LD_LIBRARY_PATH=/stor/work/Ellington/drg3433/Global_Conda/lib \\
  /stor/work/Ellington/drg3433/Global_Conda/envs/BindCraft/bin/python \\
    05b_bindcraft_tier2_scoring.py [--af2-validation-dir ...]

CPU reconcile (any env):
  python 05b_bindcraft_tier2_scoring.py --reconcile-existing [--apply]
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rescue_lib as RL

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import RESCUE_OUT  # noqa: E402

BASE = RESCUE_OUT
BINDCRAFT_FOLDER = "/stor/work/Ellington/DougC/BindCraft"
DEFAULT_FILTERS = Path(BINDCRAFT_FOLDER) / "settings_filters/default_filters.json"
CONDA_BASE = "/stor/work/Ellington/drg3433/Global_Conda"
DEFAULT_BC_PYTHON = f"{CONDA_BASE}/envs/BindCraft/bin/python"


def parse_args():
    p = argparse.ArgumentParser(description="Tier-2 BindCraft interface scoring for rescue variants.")
    p.add_argument("--af2-validation-dir", type=Path, default=BASE / "af2_validation",
                   help="Directory containing per-parent subdirs (output of Stage 6).")
    p.add_argument("--metadata-csv", type=Path,
                   default=BASE / "mpnn_variants/mpnn_variants_metadata.csv",
                   help="mpnn_variants_metadata.csv (for reconcile sequence lookup).")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output dir (default: --af2-validation-dir).")
    p.add_argument("--filters-json", type=Path, default=DEFAULT_FILTERS,
                   help="Filters JSON for check_filters; adds pass_all_filters/filter_failures columns.")
    p.add_argument("--bindcraft-folder", default=BINDCRAFT_FOLDER)
    p.add_argument("--binder-chain", default="B")
    p.add_argument("--target-chain", default="A")
    p.add_argument("--recompute", action="store_true",
                   help="Re-score even if row already cached.")
    # reconcile
    p.add_argument("--reconcile-existing", action="store_true",
                   help="CPU-only: verify PDB sequences vs metadata, rename/quarantine. "
                        "No AF2/PyRosetta needed.")
    p.add_argument("--apply", action="store_true",
                   help="With --reconcile-existing: execute renames/quarantine (default dry-run).")
    return p.parse_args()


# ===================================================================
# reconcile (CPU-only, no BindCraft env required)
# ===================================================================

def reconcile_existing(args):
    """Rename valid PDBs to safe_design_name scheme; quarantine buggy ones by sequence."""
    val_dir = args.af2_validation_dir
    meta_path = args.metadata_csv
    dry = not args.apply
    mode = "DRY-RUN" if dry else "APPLY"
    print(f"[reconcile] {mode} | scanning {val_dir}")

    # build seq -> seq_id lookup from metadata
    seq_to_seqid = {}
    if meta_path.exists():
        meta = pd.read_csv(meta_path, low_memory=False)
        if "sequence" in meta.columns and "seq_id" in meta.columns:
            seq_to_seqid = dict(zip(meta["sequence"].astype(str), meta["seq_id"].astype(str)))
    print(f"  metadata sequences loaded: {len(seq_to_seqid):,}")

    results = []  # (pdb_path, action, safe_name/reason)

    for parent_dir in sorted(val_dir.iterdir()):
        if not parent_dir.is_dir():
            continue
        for subdir_name in ("MPNN", "MPNN/Relaxed"):
            subdir = parent_dir / subdir_name
            if not subdir.exists():
                continue
            stale_dir = subdir / "_stale_buggy_seqs"
            for pdb in sorted(subdir.glob("*.pdb")):
                try:
                    chains = RL.parse_pdb_chains(str(pdb))
                except Exception as e:
                    results.append((pdb, "error", str(e)))
                    continue
                chainB_seq = chains.get(args.binder_chain, ("", []))[0]
                model_suffix = re.search(r"(_model\d+\.pdb)$", pdb.name)
                model_part = model_suffix.group(1) if model_suffix else ""

                if chainB_seq in seq_to_seqid:
                    # valid: rename to safe scheme
                    seq_id = seq_to_seqid[chainB_seq]
                    safe = RL.safe_design_name(seq_id)
                    new_name = safe + model_part if model_part else safe + "_" + pdb.stem + ".pdb"
                    new_path = pdb.parent / new_name
                    if new_path == pdb:
                        results.append((pdb, "already_correct", safe))
                    else:
                        results.append((pdb, "rename", str(new_path)))
                        if not dry:
                            pdb.rename(new_path)
                else:
                    # buggy: quarantine
                    reason = (f"chain-B len={len(chainB_seq)} not in metadata "
                              f"(expected {parent_dir.name} binder)")
                    results.append((pdb, "quarantine", reason))
                    if not dry:
                        stale_dir.mkdir(exist_ok=True)
                        pdb.rename(stale_dir / pdb.name)

    # summary
    from collections import Counter
    counts = Counter(action for _, action, _ in results)
    print(f"\n[reconcile] Results ({mode}):")
    for action, n in sorted(counts.items()):
        print(f"  {action}: {n}")
    if dry:
        print("\n[reconcile] DRY-RUN: no files changed. Re-run with --apply to execute.")
    else:
        # rebuild af2_design_index for each parent
        _rebuild_design_indexes(val_dir, seq_to_seqid, args)
        print("[reconcile] Done.")

    # print details for non-correct items
    non_trivial = [(p, a, r) for p, a, r in results if a not in ("already_correct",)]
    if non_trivial:
        print("\n--- per-PDB details (non-trivial) ---")
        for pdb, action, reason in non_trivial[:40]:
            print(f"  [{action}] {pdb.name} -> {reason}")
        if len(non_trivial) > 40:
            print(f"  ... {len(non_trivial)-40} more")


def _rebuild_design_indexes(val_dir, seq_to_seqid, args):
    for parent_dir in sorted(val_dir.iterdir()):
        if not parent_dir.is_dir():
            continue
        idx_path = parent_dir / "af2_design_index.csv"
        mpnn_dir = parent_dir / "MPNN"
        if not mpnn_dir.exists():
            continue
        rows = []
        for pdb in sorted(mpnn_dir.glob("*.pdb")):
            chains = RL.parse_pdb_chains(str(pdb))
            chainB_seq = chains.get(args.binder_chain, ("", []))[0]
            seq_id = seq_to_seqid.get(chainB_seq, "")
            safe = RL.safe_design_name(seq_id) if seq_id else pdb.stem
            parent, temp, sample = RL.parse_seq_id(seq_id)
            rows.append({"safe_name": safe, "seq_id": seq_id, "parent": parent,
                         "temperature": temp, "sample_index": sample, "sequence": chainB_seq})
        if rows:
            pd.DataFrame(rows).to_csv(idx_path, index=False)
            print(f"  [reconcile] rebuilt {idx_path} ({len(rows)} rows)")


# ===================================================================
# Tier-2 scoring (requires BindCraft env: PyRosetta + JAX + colabdesign)
# ===================================================================

def load_bindcraft(bindcraft_folder):
    """Import BindCraft functions package. Must run inside BindCraft conda env."""
    sys.path.insert(0, bindcraft_folder)
    os.chdir(bindcraft_folder)
    import functions as F
    from colabdesign import mk_afdesign_model, clear_mem
    return F, mk_afdesign_model, clear_mem


def score_one_design(safe_name, parent_out_dir, accepted_pdb, binder_chain, target_chain,
                     prediction_models, advanced_settings, binder_prediction_model,
                     design_labels, F, binder_sequence=None):
    """Compute all Tier-2 metrics for one design. Returns a flat dict or None if skipped."""
    mpnn_dir = parent_out_dir / "MPNN"
    relaxed_dir = parent_out_dir / "MPNN" / "Relaxed"

    # collect per-model stats that predict_binder_complex already produced
    # (pLDDT/pTM/i_pTM/pAE/i_pAE are written to the design PDB we saved)
    per_model = {}
    relaxed_pdbs = {}
    unrelaxed_pdbs = {}
    for model_num in prediction_models:
        n = model_num + 1
        rpdb = relaxed_dir / f"{safe_name}_model{n}.pdb"
        updb = mpnn_dir / f"{safe_name}_model{n}.pdb"
        if rpdb.exists():
            relaxed_pdbs[n] = str(rpdb)
        if updb.exists():
            unrelaxed_pdbs[n] = str(updb)

    if not relaxed_pdbs:
        return None  # no relaxed PDBs → design failed Tier-1

    # seed per_model with Tier-1 AF2 metrics (pLDDT/pTM/i_pTM/pAE/i_pAE) stored by the
    # driver in final_design_stats.csv — PyRosetta scoring below never computes these
    _af2_csv = parent_out_dir / "final_design_stats.csv"
    if _af2_csv.exists():
        _af2 = pd.read_csv(_af2_csv, low_memory=False)
        _match = _af2[_af2["safe_name"] == safe_name]
        if len(_match) == 1:
            _r = _match.iloc[0]
            for _n in list(relaxed_pdbs.keys()):
                for _metric in ("pLDDT", "pTM", "i_pTM", "pAE", "i_pAE"):
                    _col = f"model{_n}_{_metric}"
                    if _col in _r.index and pd.notna(_r[_col]):
                        per_model.setdefault(_n, {})[_metric] = float(_r[_col])

    interface_residues_by_model = {}  # model_n -> ires string (kept out of per_model/averages)
    for model_n, rpdb in relaxed_pdbs.items():
        stats = {}
        # clashes
        try:
            stats["Unrelaxed_Clashes"] = F.calculate_clash_score(
                unrelaxed_pdbs[model_n]) if model_n in unrelaxed_pdbs else None
            stats["Relaxed_Clashes"] = F.calculate_clash_score(rpdb)
        except Exception as e:
            print(f"  [tier2] clash score failed for {safe_name} model{model_n}: {e}")
            stats["Unrelaxed_Clashes"] = stats["Relaxed_Clashes"] = None

        # PyRosetta interface scoring
        try:
            isc, iaa, ires = F.score_interface(rpdb, binder_chain)
            # ires is a string — keep it OUT of per_model so calculate_averages never sees it
            interface_residues_by_model[model_n] = ires
            stats.update({
                "Binder_Energy_Score": isc["binder_score"],
                "Surface_Hydrophobicity": isc["surface_hydrophobicity"],
                "ShapeComplementarity": isc["interface_sc"],
                "PackStat": isc["interface_packstat"],
                "dG": isc["interface_dG"],
                "dSASA": isc["interface_dSASA"],
                "dG/dSASA": isc["interface_dG_SASA_ratio"],
                "Interface_SASA_%": isc["interface_fraction"],
                "Interface_Hydrophobicity": isc["interface_hydrophobicity"],
                "n_InterfaceResidues": isc["interface_nres"],
                "n_InterfaceHbonds": isc["interface_interface_hbonds"],
                "InterfaceHbondsPercentage": isc["interface_hbond_percentage"],
                "n_InterfaceUnsatHbonds": isc["interface_delta_unsat_hbonds"],
                "InterfaceUnsatHbondsPercentage": isc["interface_delta_unsat_hbonds_percentage"],
                "InterfaceAAs": iaa,
            })
        except Exception as e:
            print(f"  [tier2] score_interface failed for {safe_name} model{model_n}: {e}")

        # secondary structure
        try:
            alpha, beta, loops, ai, bi, li, i_plddt, ss_plddt = F.calc_ss_percentage(
                rpdb, advanced_settings, binder_chain)
            stats.update({
                "i_pLDDT": i_plddt, "ss_pLDDT": ss_plddt,
                "Interface_Helix%": ai, "Interface_BetaSheet%": bi, "Interface_Loop%": li,
                "Binder_Helix%": alpha, "Binder_BetaSheet%": beta, "Binder_Loop%": loops,
            })
        except Exception as e:
            print(f"  [tier2] calc_ss_percentage failed for {safe_name} model{model_n}: {e}")

        # RMSDs
        try:
            stats["Hotspot_RMSD"] = F.unaligned_rmsd(
                accepted_pdb, str(rpdb), binder_chain, binder_chain)
        except Exception as e:
            print(f"  [tier2] Hotspot_RMSD failed for {safe_name} model{model_n}: {e}")
            stats["Hotspot_RMSD"] = None
        try:
            stats["Target_RMSD"] = F.target_pdb_rmsd(str(rpdb), accepted_pdb, target_chain)
        except Exception as e:
            stats["Target_RMSD"] = None

        per_model.setdefault(model_n, {}).update(stats)

    # binder-alone AF2 (GPU). predict_binder_alone returns only pLDDT/pTM/pAE; Binder_RMSD is
    # computed separately afterward (mirror bindcraft.py:311-317). accepted_pdb is the space-free copy.
    binder_dir = parent_out_dir / "MPNN" / "Binder"
    os.makedirs(binder_dir, exist_ok=True)
    if binder_sequence:
        try:
            binder_stats = F.predict_binder_alone(
                binder_prediction_model, binder_sequence, safe_name, len(binder_sequence),
                accepted_pdb, binder_chain, prediction_models, advanced_settings,
                {"MPNN/Binder": str(binder_dir)})
            for model_n, bs in binder_stats.items():
                per_model.setdefault(model_n, {}).update({
                    "Binder_pLDDT": bs.get("pLDDT"),
                    "Binder_pTM": bs.get("pTM"),
                    "Binder_pAE": bs.get("pAE"),
                })
            # Binder_RMSD: align binder-alone (chain A) to parent binder (chain B)
            for model_num in prediction_models:
                n = model_num + 1
                bpdb = binder_dir / f"{safe_name}_model{n}.pdb"
                if bpdb.exists():
                    try:
                        per_model.setdefault(n, {})["Binder_RMSD"] = F.unaligned_rmsd(
                            accepted_pdb, str(bpdb), binder_chain, "A")
                    except Exception as e:
                        print(f"  [tier2] Binder_RMSD failed for {safe_name} model{n}: {e}")
        except Exception as e:
            print(f"  [tier2] predict_binder_alone failed for {safe_name}: {e}")
    else:
        print(f"  [tier2] {safe_name}: no sequence available — skipping binder-alone metrics")

    avgs = F.calculate_averages(per_model, handle_aa=True)

    # build a flat row compatible with design_labels
    row = {"safe_name": safe_name}
    for label in design_labels[10:]:   # skip the fixed head fields (Design, Protocol, ...)
        if label.startswith("Average_"):
            metric = label[len("Average_"):]
            row[label] = avgs.get(metric)
        elif "_" in label and label.split("_", 1)[0].isdigit():
            model_n_str, metric = label.split("_", 1)
            model_n = int(model_n_str)
            row[label] = per_model.get(model_n, {}).get(metric)
        else:
            row[label] = None

    # InterfaceResidues is a head field (string, not averageable). Take the first scored
    # model's value (mirrors bindcraft.py recording a single representative per design).
    row["InterfaceResidues"] = next(
        (interface_residues_by_model[n] for n in sorted(interface_residues_by_model)
         if interface_residues_by_model[n]), "")
    return row


def run_tier2_scoring(args):
    """Main scoring path — requires BindCraft env."""
    F, mk_afdesign_model, clear_mem = load_bindcraft(args.bindcraft_folder)

    val_dir = args.af2_validation_dir
    out_dir = args.out_dir or val_dir

    # load optional filters
    filters = {}
    if args.filters_json and Path(args.filters_json).exists():
        with open(args.filters_json) as fh:
            filters = json.load(fh)
        print(f"[tier2] loaded {len(filters)} filter keys from {args.filters_json}")

    _, design_labels, final_labels = F.generate_dataframe_labels()

    # seq_id -> {MPNN_score, MPNN_seq_recovery, parent_design, parent_run_dir} for head fields
    meta_lut = _build_metadata_lookups(args.metadata_csv)
    print(f"[tier2] metadata head-field lookup: {len(meta_lut):,} variants")

    # load advanced settings (for calc_ss_percentage + predict_binder_alone)
    advanced_json = HERE / "configs" / "bindcraft_advanced_rescue.json"
    with open(advanced_json) as fh:
        advanced_settings = json.load(fh)
    advanced_settings = F.perform_advanced_settings_check(advanced_settings, args.bindcraft_folder)

    import pyrosetta as pr
    pr.init(f'-ignore_unrecognized_res -ignore_zero_occupancy -mute all '
            f'-holes:dalphaball {advanced_settings["dalphaball_path"]} '
            f'-corrections::beta_nov16 true -relax:default_repeats 1')

    _, prediction_models, multimer_validation = F.load_af2_models(
        advanced_settings["use_multimer_design"])

    all_rows = []

    for parent_dir in sorted(val_dir.iterdir()):
        if not parent_dir.is_dir() or parent_dir.name.startswith("_"):
            continue
        relaxed_dir = parent_dir / "MPNN" / "Relaxed"
        if not relaxed_dir.exists():
            print(f"[tier2] {parent_dir.name}: no MPNN/Relaxed dir — skipping")
            continue

        # resolve accepted_pdb from af2_design_index or jobs CSV
        accepted_pdb = _resolve_accepted_pdb(parent_dir, val_dir)
        if accepted_pdb is None:
            print(f"[tier2] {parent_dir.name}: cannot resolve accepted_pdb — skipping")
            continue
        # PyRosetta pr.pose_from_pdb cannot open paths with spaces (the parent tree has
        # '/03 Anti-CRISPRs/'); copy to a space-free local path used for all RMSD/align calls.
        import shutil
        accepted_pdb_safe = str(parent_dir / "_parent_accepted.pdb")
        shutil.copy(accepted_pdb, accepted_pdb_safe)

        cache_path = parent_dir / "tier2_interface_stats.csv"
        cached = {}
        if cache_path.exists() and not args.recompute:
            cdf = pd.read_csv(cache_path, low_memory=False)
            if "safe_name" in cdf.columns:
                cached = {r["safe_name"]: dict(r) for _, r in cdf.iterrows()}

        # compile binder-alone model once per parent
        clear_mem()
        binder_len_default = _infer_binder_len(relaxed_dir, args.binder_chain)
        binder_prediction_model = mk_afdesign_model(
            protocol="hallucination", use_templates=False, initial_guess=False,
            use_initial_atom_pos=False,
            num_recycles=advanced_settings["num_recycles_validation"],
            data_dir=advanced_settings["af_params_dir"], use_multimer=multimer_validation)
        binder_prediction_model.prep_inputs(length=binder_len_default)

        # find all safe design names from relaxed PDBs
        safe_names = sorted({
            re.sub(r"_model\d+\.pdb$", "", p.name)
            for p in relaxed_dir.glob("*_model*.pdb")
        })
        print(f"[tier2] {parent_dir.name}: {len(safe_names)} designs to score "
              f"({len(cached)} cached)")

        # score each design
        parent_rows = []
        for safe_name in safe_names:
            if safe_name in cached and not args.recompute:
                # reuse cached metrics, but (re)build the BindCraft head fields from metadata.
                # NOTE: InterfaceResidues comes from PyRosetta scoring — old caches predate this
                # patch and won't have it; run with --recompute to populate it.
                crow = cached[safe_name]
                c_seq_id, c_seq = _lookup_seq(safe_name, parent_dir)
                if not crow.get("seq_id"):
                    crow["seq_id"] = c_seq_id or ""
                _populate_head_fields(crow, crow.get("seq_id", ""),
                                      crow.get("sequence") or c_seq, meta_lut)
                parent_rows.append(crow)
                continue
            # resolve seq_id + sequence from index (sequence needed for binder-alone prediction)
            seq_id, seq = _lookup_seq(safe_name, parent_dir)
            try:
                row = score_one_design(
                    safe_name, parent_dir, accepted_pdb_safe,
                    args.binder_chain, args.target_chain,
                    prediction_models, advanced_settings,
                    binder_prediction_model, design_labels, F, binder_sequence=seq)
            except Exception as e:
                print(f"  [tier2] {safe_name}: EXCEPTION {e}")
                row = None
            if row is None:
                print(f"  [tier2] {safe_name}: no relaxed PDBs (failed Tier-1?)")
                continue

            # inject provenance
            row["safe_name"] = safe_name
            row["seq_id"] = seq_id or ""
            parent_t, temp, sample = RL.parse_seq_id(seq_id or "")
            row["parent_identifier"] = parent_t or parent_dir.name
            row["temperature"] = temp
            row["sequence"] = seq or ""

            # reconstruct BindCraft head fields (Design/Protocol/Seed/Helicity/Target_Hotspot/
            # Length/MPNN_score/MPNN_seq_recovery/InterfaceResidues) from provenance + parent run
            _populate_head_fields(row, seq_id, seq, meta_lut)

            if filters:
                try:
                    flat = [row.get(l) for l in design_labels]
                    verdict = F.check_filters(flat, design_labels, filters)
                    row["pass_all_filters"] = (verdict is True)
                    row["filter_failures"] = "" if verdict is True else str(verdict)
                except Exception:
                    row["pass_all_filters"] = None
                    row["filter_failures"] = "ERROR"

            parent_rows.append(row)
            print(f"  [tier2] {safe_name}: dG={row.get('Average_dG')} "
                  f"isc={row.get('Average_ShapeComplementarity')} "
                  f"hotspot_rmsd={row.get('Average_Hotspot_RMSD')}")

        if parent_rows:
            df = pd.DataFrame(parent_rows)
            df = df.sort_values("Average_i_pTM", ascending=False, na_position="last") \
                if "Average_i_pTM" in df.columns else df
            df.to_csv(cache_path, index=False)
            all_rows.extend(parent_rows)
            print(f"  [tier2] saved {len(parent_rows)} rows -> {cache_path}")

    if all_rows:
        merged = pd.DataFrame(all_rows)
        out_csv = out_dir / "tier2_interface_stats.csv"
        merged.to_csv(out_csv, index=False)
        print(f"\n[tier2] merged {len(merged)} rows -> {out_csv}")

        # BindCraft-adherent table: full final_labels schema (Rank + design_labels) in order.
        _write_bindcraft_final_stats(all_rows, final_labels, out_dir / "rescue_final_design_stats.csv")
    else:
        print("[tier2] no rows scored.")


def _write_bindcraft_final_stats(all_rows, final_labels, out_csv):
    """Emit rows in the exact BindCraft final_design_stats.csv schema (final_labels order),
    with Rank assigned per-parent by descending Average_i_pTM (BindCraft convention)."""
    df = pd.DataFrame(all_rows)

    # Rank within each parent by Average_i_pTM desc (matches BindCraft acceptance ordering).
    df["Rank"] = (
        df.groupby("parent_identifier")["Average_i_pTM"]
          .rank(method="first", ascending=False).astype("Int64")
        if "Average_i_pTM" in df.columns and "parent_identifier" in df.columns
        else range(1, len(df) + 1)
    )

    # ensure every schema column exists, then order exactly as BindCraft does
    for col in final_labels:
        if col not in df.columns:
            df[col] = None
    out = df.sort_values(["parent_identifier", "Rank"], na_position="last") \
        if "parent_identifier" in df.columns else df
    verdict_cols = [c for c in ("pass_all_filters", "filter_failures") if c in df.columns]
    out[final_labels + verdict_cols].to_csv(out_csv, index=False)
    print(f"[tier2] BindCraft-adherent table ({len(final_labels) + len(verdict_cols)} cols) -> {out_csv}")


def _resolve_accepted_pdb(parent_dir, val_dir):
    """Look up accepted_pdb from af2_design_index.csv, or fall back to jobs CSV.

    Both recorded values are absolute DARPA-RIDDL paths, which do not exist in a
    delivered bundle — there, the only copy is the mirror under
    data_paths.RESCUE_PARENT_STRUCTURES. A bare Path(p).exists() therefore returned
    None on every bundle, and the caller turned that into a printed
    "cannot resolve - skipping" and exit 0: a whole parent's Tier-2 scoring vanished,
    indistinguishable from a genuine zero-passers result. RL.resolve_parent_pdb()
    prefers the recorded path and falls back to the mirror.
    """
    def _try(val):
        if not pd.notna(val):
            return None
        try:
            return str(RL.resolve_parent_pdb(str(val)))
        except (FileNotFoundError, TypeError):
            return None

    idx = parent_dir / "af2_design_index.csv"
    if idx.exists():
        df = pd.read_csv(idx, nrows=1)
        if "accepted_pdb" in df.columns:
            p = _try(df["accepted_pdb"].iloc[0])
            if p:
                return p
    pid = parent_dir.name
    jobs = val_dir / f"jobs_{pid}.csv"
    if jobs.exists():
        df = pd.read_csv(jobs, nrows=1)
        if "accepted_pdb_path" in df.columns:
            p = _try(df["accepted_pdb_path"].iloc[0])
            if p:
                return p
    return None


def _infer_binder_len(relaxed_dir, binder_chain):
    """Read chain-B length from the first relaxed PDB."""
    for pdb in sorted(relaxed_dir.glob("*.pdb"))[:3]:
        chains = RL.parse_pdb_chains(str(pdb))
        if binder_chain in chains:
            return len(chains[binder_chain][0])
    return 80  # safe fallback


def _lookup_seq(safe_name, parent_dir):
    """Return (seq_id, sequence) for a safe_name from the af2_design_index.csv if present."""
    idx = parent_dir / "af2_design_index.csv"
    if idx.exists():
        df = pd.read_csv(idx, low_memory=False)
        if "safe_name" in df.columns:
            row = df[df["safe_name"] == safe_name]
            if len(row):
                return (str(row.iloc[0].get("seq_id", "")),
                        str(row.iloc[0].get("sequence", "")))
    return None, None


# ---- BindCraft-adherent head-field reconstruction ---------------------------
# The rescue tier-2 row only carries the metric body; the 10 BindCraft head fields
# (Design, Protocol, Length, Seed, Helicity, Target_Hotspot, Sequence, InterfaceResidues,
# MPNN_score, MPNN_seq_recovery) plus Rank must be reconstructed from provenance:
#   - Protocol/Seed/Helicity/Target_Hotspot/TargetSettings inherited from the PARENT
#     BindCraft run's final_design_stats.csv (the variant has no trajectory of its own)
#   - MPNN_score/MPNN_seq_recovery from mpnn_variants_metadata.csv (this variant's MPNN run)
#   - InterfaceResidues computed by tier-2 PyRosetta (stored in the row above)
#   - Length from the sequence; Design from safe_name; Rank assigned at final merge.

_SOURCE_RE = re.compile(r"source=([^|]+)\.pdb\s*$")
_parent_stats_cache = {}   # parent_run_dir -> {design_name: {Protocol,Seed,Helicity,...}}


def _parent_design_from_seq_id(seq_id):
    """'…|source=spcas9_l81_s271722_mpnn17_model2.pdb' -> 'spcas9_l81_s271722_mpnn17'.

    Strips the trailing _model<N> AF2-model suffix to match the parent's Design column.
    """
    m = _SOURCE_RE.search(str(seq_id))
    if not m:
        return None
    src = m.group(1)  # e.g. spcas9_l81_s271722_mpnn17_model2
    return re.sub(r"_model\d+$", "", src)


def _load_parent_stats(parent_run_dir):
    """Load+cache a parent BindCraft run's final_design_stats.csv keyed by Design name."""
    key = str(parent_run_dir)
    if key in _parent_stats_cache:
        return _parent_stats_cache[key]
    table = {}
    fpath = Path(parent_run_dir) / "final_design_stats.csv"
    if fpath.exists():
        df = pd.read_csv(fpath, low_memory=False)
        if "Design" in df.columns:
            for _, r in df.iterrows():
                table[str(r["Design"])] = r.to_dict()
    _parent_stats_cache[key] = table
    return table


def _build_metadata_lookups(metadata_csv):
    """From mpnn_variants_metadata.csv build seq_id-keyed lookups for the head fields:
    MPNN_score, MPNN_seq_recovery, parent run dir (from parent_pdb_path), parent_design."""
    lut = {}
    if not Path(metadata_csv).exists():
        return lut
    meta = pd.read_csv(metadata_csv, low_memory=False)
    for _, r in meta.iterrows():
        ppath = str(r.get("parent_pdb_path", ""))
        # parent run dir = the dir ABOVE Accepted/ in the parent_pdb_path
        parent_run_dir = ""
        if ppath:
            p = Path(ppath)
            parent_run_dir = str(p.parent.parent) if p.parent.name == "Accepted" else str(p.parent)
        lut[str(r.get("seq_id", ""))] = {
            "MPNN_score": r.get("mpnn_overall_confidence"),
            "MPNN_seq_recovery": r.get("mpnn_seq_rec"),
            "parent_design": str(r.get("parent_design", "")),
            "parent_run_dir": parent_run_dir,
        }
    return lut


def _populate_head_fields(row, seq_id, sequence, meta_lut):
    """Fill the BindCraft head fields (except Rank) on a tier-2 row, in place."""
    safe_name = row.get("safe_name", "")
    m = meta_lut.get(str(seq_id), {})

    row["Design"] = safe_name
    row["Sequence"] = sequence or ""
    row["Length"] = len(sequence) if sequence else None
    row["MPNN_score"] = m.get("MPNN_score")
    row["MPNN_seq_recovery"] = m.get("MPNN_seq_recovery")
    # InterfaceResidues already set by score_one_design (may be "")
    row.setdefault("InterfaceResidues", "")

    # inherit trajectory-level fields from the parent BindCraft run
    parent_design = m.get("parent_design") or _parent_design_from_seq_id(seq_id)
    parent_run_dir = m.get("parent_run_dir") or ""
    pstats = _load_parent_stats(parent_run_dir).get(str(parent_design), {}) if parent_run_dir else {}
    row["Protocol"] = pstats.get("Protocol")
    row["Seed"] = pstats.get("Seed")
    row["Helicity"] = pstats.get("Helicity")
    row["Target_Hotspot"] = pstats.get("Target_Hotspot")
    _ts = row.get("TargetSettings")
    if _ts is None or (isinstance(_ts, float) and pd.isna(_ts)) or str(_ts).strip() in ("", "nan"):
        row["TargetSettings"] = pstats.get("TargetSettings")
    return row


def main():
    args = parse_args()

    if args.reconcile_existing:
        reconcile_existing(args)
        return

    run_tier2_scoring(args)


if __name__ == "__main__":
    main()
