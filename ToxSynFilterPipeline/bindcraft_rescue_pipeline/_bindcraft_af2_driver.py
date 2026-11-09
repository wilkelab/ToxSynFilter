#!/usr/bin/env python3
"""Run the Tier-1 AF2 confidence check on rescue sequences, inside the BindCraft GPU environment.

A worker: stage 05 launches it with a job CSV, it is not run by hand. The parent Accepted
complex (chain A target, chain B binder) templates the target chain; the binder chain is
templated too only when predict_initial_guess or predict_bigbang is set in the advanced JSON.
Writes one row per sequence, keyed by seq_id, to <out-dir>/final_design_stats.csv.
Set CUDA_VISIBLE_DEVICES and XLA_PYTHON_CLIENT_PREALLOCATE=false before launch.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# site-specific: point BINDCRAFT_FOLDER at your own BindCraft checkout, or pass
# --bindcraft-folder. The AF2 weights and dalphaball are resolved underneath it.
BINDCRAFT_FOLDER = os.environ.get("BINDCRAFT_FOLDER", "/stor/work/Ellington/DougC/BindCraft")


def parse_args():
    p = argparse.ArgumentParser(description="BindCraft AF2 revalidation worker (run in BindCraft env).")
    p.add_argument("--jobs", required=True, help="CSV with seq_id, parent_identifier, sequence(, accepted_pdb_path).")
    p.add_argument("--accepted-pdb", required=True, help="Parent Accepted complex PDB (chain A target, chain B binder).")
    p.add_argument("--advanced-json", required=True)
    p.add_argument("--filters-json", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bindcraft-folder", default=BINDCRAFT_FOLDER)
    p.add_argument("--target-chain", default="A")
    p.add_argument("--id-col", default="seq_id")
    p.add_argument("--seq-col", default="sequence")
    p.add_argument("--max-seqs", type=int, default=None, help="Cap sequences (smoke testing).")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, args.bindcraft_folder)
    os.chdir(args.bindcraft_folder)            # BindCraft uses relative resource paths
    # BindCraft's own scripts do `from functions import *`, which Python forbids inside a
    # function body, so import the module and qualify every call as F.<name>.
    import functions as F
    from colabdesign import mk_afdesign_model, clear_mem
    import pyrosetta as pr
    import pandas as pd
    import rescue_lib as RL          # script dir is on sys.path; only needs numpy

    jobs = pd.read_csv(args.jobs)
    if args.max_seqs:
        jobs = jobs.head(args.max_seqs)
    binder_len = len(str(jobs[args.seq_col].iloc[0]))

    # check_jax_gpu() calls exit() when no GPU is visible, raising SystemExit. That is not a
    # subclass of Exception, so the handler below cannot swallow it and a missing GPU still
    # halts the run; the handler is only there for errors raised while JAX starts up.
    try:
        F.check_jax_gpu()
    except Exception as e:
        print(f"[driver] check_jax_gpu warning: {e}")

    # ---- target settings: F.load_json_settings reads them from a file, so write one ----
    # It takes the target, filters and advanced JSONs together, the way bindcraft.py does.
    target_settings = {
        "design_path": os.path.join(args.out_dir, ""),     # trailing sep, like BindCraft
        "binder_name": Path(args.jobs).stem,
        "starting_pdb": args.accepted_pdb,
        "chains": args.target_chain,
        "target_hotspot_residues": "",
        "lengths": [binder_len, binder_len],
        "number_of_final_designs": 1,
    }
    target_json = os.path.join(args.out_dir, "_target_settings.json")
    with open(target_json, "w") as f:
        json.dump(target_settings, f, indent=2)

    target_settings, advanced_settings, filters = F.load_json_settings(
        target_json, args.filters_json, args.advanced_json)
    advanced_settings = F.perform_advanced_settings_check(advanced_settings, args.bindcraft_folder)

    pr.init(f'-ignore_unrecognized_res -ignore_zero_occupancy -mute all '
            f'-holes:dalphaball {advanced_settings["dalphaball_path"]} '
            f'-corrections::beta_nov16 true -relax:default_repeats 1')

    design_models, prediction_models, multimer_validation = F.load_af2_models(
        advanced_settings["use_multimer_design"])
    design_paths = F.generate_directories(target_settings["design_path"])
    failure_csv = os.path.join(args.out_dir, "failure_csv.csv")
    F.create_dataframe(failure_csv, ['FailureType', 'Count'])

    # ---- compile the complex prediction model once (binder protocol) ----
    clear_mem()
    complex_prediction_model = mk_afdesign_model(
        protocol="binder", num_recycles=advanced_settings["num_recycles_validation"],
        data_dir=advanced_settings["af_params_dir"], use_multimer=multimer_validation,
        use_initial_guess=advanced_settings["predict_initial_guess"],
        use_initial_atom_pos=advanced_settings["predict_bigbang"])
    if advanced_settings["predict_initial_guess"] or advanced_settings["predict_bigbang"]:
        complex_prediction_model.prep_inputs(
            pdb_filename=args.accepted_pdb, chain="A", binder_chain="B", binder_len=binder_len,
            use_binder_template=True, rm_target_seq=advanced_settings["rm_template_seq_predict"],
            rm_target_sc=advanced_settings["rm_template_sc_predict"], rm_template_ic=True)
    else:
        complex_prediction_model.prep_inputs(
            pdb_filename=target_settings["starting_pdb"], chain=target_settings["chains"],
            binder_len=binder_len, rm_target_seq=advanced_settings["rm_template_seq_predict"],
            rm_target_sc=advanced_settings["rm_template_sc_predict"])

    out_csv = os.path.join(args.out_dir, "final_design_stats.csv")
    idx_csv = os.path.join(args.out_dir, "af2_design_index.csv")

    def _append_row(csv_path, rec):
        # Union columns by name because metric fields vary by design.
        # Positional appends can produce ragged CSVs and break resumed runs.
        df_new = pd.DataFrame([rec])
        if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
            df_new = pd.concat([pd.read_csv(csv_path), df_new], ignore_index=True)
        df_new.to_csv(csv_path, index=False)

    # Which designs are already finished, so an interrupted run can resume. Prefer
    # af2_design_index.csv: it gets a row per sequence whether or not it passed, while
    # relaxed PDBs exist only for passers, so that fallback would redo every failure.
    import re
    done_names = set()
    if os.path.exists(idx_csv) and os.path.getsize(idx_csv) > 0:
        try:
            done_df = pd.read_csv(idx_csv, usecols=["safe_name"])
            done_names = set(done_df["safe_name"].dropna().astype(str))
        except Exception:
            pass
    if not done_names:
        relaxed_dir = os.path.join(args.out_dir, "MPNN", "Relaxed")
        if os.path.isdir(relaxed_dir):
            for fname in os.listdir(relaxed_dir):
                m = re.match(r"^(.+)_model\d+\.pdb$", fname)
                if m:
                    done_names.add(m.group(1))
    if done_names:
        print(f"[driver] resume: skipping {len(done_names)} already-completed sequences")

    # ---- loop sequences ----
    n_done = 0
    for _, job in jobs.iterrows():
        seq = str(job[args.seq_col])
        seq_id = str(job[args.id_col])
        # The design name becomes a filename (<name>_model<N>.pdb), and a raw seq_id carries
        # '|', '=' and '.pdb', so sanitise it. The full seq_id stays in the output columns.
        design_name = RL.safe_design_name(seq_id)
        parent, temp, sample = RL.parse_seq_id(seq_id)

        if design_name in done_names:
            print(f"[driver] skip (already done): {design_name}")
            continue

        stats, pass_af2 = F.predict_binder_complex(
            complex_prediction_model, seq, design_name,
            args.accepted_pdb, args.target_chain, len(seq), args.accepted_pdb,
            prediction_models, advanced_settings, filters, design_paths, failure_csv)
        rec = {args.id_col: seq_id, "safe_name": design_name,
               "parent_identifier": job.get("parent_identifier", parent),
               "temperature": temp, "sequence": seq, "pass_af2_filters": bool(pass_af2)}
        # predict_binder_complex always returns {model_number: {pLDDT, pTM, i_pTM, pAE, i_pAE}},
        # with a model missing if its PDB already exists or an earlier model failed the filters.
        # Flatten to model<N>_<metric> columns so every row in the CSV shares one schema.
        if isinstance(stats, dict):
            for k, v in stats.items():
                if isinstance(v, dict):
                    for mk, mv in v.items():
                        rec[f"model{k}_{mk}"] = mv
                else:
                    rec[k] = v
        idx_rec = {"safe_name": design_name, "seq_id": seq_id, "parent": parent,
                   "temperature": temp, "sample_index": sample, "sequence": seq,
                   "accepted_pdb": args.accepted_pdb, "pass_af2_filters": bool(pass_af2)}
        _append_row(out_csv, rec)
        _append_row(idx_csv, idx_rec)
        n_done += 1
        print(f"[driver] {design_name}: pass_af2_filters={pass_af2}")

    print(f"[driver] done. processed {n_done} sequences this run → {out_csv} + {idx_csv}")


if __name__ == "__main__":
    main()
