#!/usr/bin/env python3
"""
03_generate_mpnn_variants.py

Stage 4 of the BindCraft toxic-design rescue pipeline. GPU step (LigandMPNN /
SolubleMPNN). DEFAULTS TO --dry-run: prints the exact commands and writes nothing
until you pass --run.

For each selected parent (Stage 3 output), run SolubleMPNN on the Accepted complex
PDB, redesigning the binder chain (B) while keeping the target chain (A) fixed and
fixing the binder INTERFACE residues (from the Stage 2 index) so binding is preserved
(i.e. the binder is diversified, not fully redesigned). A temperature ladder is swept
and the original accepted sequence is kept as a control.

GPU safety: parents x temperatures are run STRICTLY SEQUENTIALLY (one MPNN process at a
time) via `conda run -n <env>`. No joblib / multiprocessing — never parallelize CUDA here.

Outputs (to --out-dir):
  mpnn_raw/<identifier>/temp_<T>/seqs/<pdb_stem>.fa   raw LigandMPNN output
  mpnn_variants.fasta                                 collated, provenance IDs
  mpnn_variants_metadata.csv                          one row per generated sequence
  commands.log

Provenance FASTA id: parentIdentifier|temp=0.7|mpnn_sample=000123|source=<acceptedPDBbasename>

Usage:
  python 03_generate_mpnn_variants.py                      # dry-run, pilot (1000/temp)
  python 03_generate_mpnn_variants.py --run                # actually launch MPNN (GPU)
  python 03_generate_mpnn_variants.py --run --n-per-temp 10000     # expansion
  python 03_generate_mpnn_variants.py --collate-only       # parse existing .fa outputs
"""

import argparse
import math
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import RESCUE_PARENTS_CSV, RESCUE_OUT  # noqa: E402
from rescue_lib import resolve_parent_pdb  # noqa: E402

DEFAULT_PARENTS = RESCUE_PARENTS_CSV
DEFAULT_OUT = RESCUE_OUT / "mpnn_variants"
LIGANDMPNN_RUN = Path("/stor/work/Ellington/drg3433/LigandMPNN/run.py")
# Invoke the env python by abs path (conda run mis-resolves to the repo .venv when it's active).
CONDA_BASE = "/stor/work/Ellington/drg3433/Global_Conda"
DEFAULT_LIGANDMPNN_PYTHON = f"{CONDA_BASE}/envs/ligandmpnn_env/bin/python"
DEFAULT_TEMPS = [0.3, 0.5, 0.7, 1.0, 100.0]  # 100.0 = "infinite" temp (randomize)


def parse_args():
    p = argparse.ArgumentParser(description="Generate SolubleMPNN variants for selected parents (Stage 4, GPU).")
    p.add_argument("--parents-csv", type=Path, default=DEFAULT_PARENTS)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--temps", type=float, nargs="+", default=DEFAULT_TEMPS)
    p.add_argument("--n-per-temp", type=int, default=1000, help="Sequences per parent per temp (pilot=1000).")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--binder-chain", default="B")
    p.add_argument("--ligandmpnn-run", type=Path, default=LIGANDMPNN_RUN)
    p.add_argument("--ligandmpnn-python", default=DEFAULT_LIGANDMPNN_PYTHON,
                   help="Abs path to ligandmpnn_env python (avoids conda-run venv shadowing).")
    p.add_argument("--cuda-device", default="1", help="GPU index for CUDA_VISIBLE_DEVICES (cuda1 free).")
    p.add_argument("--mpnn-checkpoint", type=Path, default=None,
                   help="Override soluble_mpnn checkpoint (else LigandMPNN default).")
    p.add_argument("--id-col", default="ID")
    p.add_argument("--run", action="store_true", help="Actually launch MPNN (otherwise dry-run).")
    p.add_argument("--collate-only", action="store_true", help="Skip generation; only parse existing .fa.")
    p.add_argument("--force", action="store_true", help="Re-run temps whose .fa already exists.")
    return p.parse_args()


def build_cmd(args, parent, temp, out_folder):
    nb = max(1, math.ceil(args.n_per_temp / args.batch_size))
    cmd = [args.ligandmpnn_python, str(args.ligandmpnn_run),
           "--model_type", "soluble_mpnn",
           "--pdb_path", str(resolve_parent_pdb(parent["accepted_pdb_path"])),
           "--out_folder", str(out_folder) + "/",
           "--chains_to_design", args.binder_chain,
           "--temperature", str(temp),
           "--batch_size", str(args.batch_size),
           "--number_of_batches", str(nb),
           "--seed", str(args.seed),
           "--save_stats", "1"]
    fixed = str(parent.get("fixed_residues", "") or "").strip()
    if fixed:
        cmd += ["--fixed_residues", fixed]          # keep interface; redesign the rest of chain B
    if args.mpnn_checkpoint:
        cmd += ["--checkpoint_soluble_mpnn", str(args.mpnn_checkpoint)]
    cmd += ["--omit_AA", "C"]   # match BindCraft default: no cysteines (avoids disulfide issues)
    return cmd, nb


def parse_fasta(fa_path):
    """Yield (header, seq). LigandMPNN: 1st record = input; generated have 'id=' in header."""
    header, seq = None, []
    with open(fa_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq)
                header, seq = line[1:], []
            elif line:
                seq.append(line)
    if header is not None:
        yield header, "".join(seq)


def header_fields(header):
    """Parse 'name, id=1, T=0.3, ..., seq_rec=0.5' -> dict (name + key=val pairs)."""
    parts = [p.strip() for p in header.split(",")]
    out = {"name": parts[0]}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def collate(args, parents):
    """Parse every temp's .fa into the provenance FASTA + metadata CSV."""
    rows, fasta_lines, seen_seq = [], [], {}
    for _, parent in parents.iterrows():
        pid = str(parent[args.id_col])
        src = str(parent["accepted_pdb_basename"])
        pdb_stem = src[:-4] if src.endswith(".pdb") else src
        # control: original accepted sequence
        ctrl_seq = str(parent.get("accepted_sequence_chainB", "") or "")
        if ctrl_seq:
            cid = f"{pid}|temp=control|mpnn_sample=000000|source={src}"
            fasta_lines.append(f">{cid}\n{ctrl_seq}")
            rows.append(dict(seq_id=cid, parent_identifier=pid, parent_design=parent.get("Design"),
                             parent_pdb_path=parent["accepted_pdb_path"], temperature="control",
                             sample_index=0, sequence=ctrl_seq, is_control=True,
                             fixed_residues=parent.get("fixed_residues"),
                             redesignable_residues=parent.get("redesignable_residues"),
                             mpnn_overall_confidence=None, mpnn_seq_rec=None,
                             duplicate=False, mpnn_command=None))
            seen_seq[ctrl_seq] = cid
        for temp in args.temps:
            out_folder = args.out_dir / "mpnn_raw" / pid / f"temp_{temp}"
            seqs_dir = out_folder / "seqs"
            if not seqs_dir.exists():
                print(f"  [collate] missing {seqs_dir} (skip)"); continue
            for fa in sorted(seqs_dir.glob("*.fa")):
                for i, (hdr, seq) in enumerate(parse_fasta(fa)):
                    flds = header_fields(hdr)
                    if "id" not in flds:
                        continue  # first record = input sequence, skip (control handled above)
                    # LigandMPNN outputs full complex as "chainA:chainB" — extract binder (last chain)
                    if ':' in seq:
                        seq = seq.split(':')[-1]
                    sample = int(flds.get("id", i))
                    sid = f"{pid}|temp={temp}|mpnn_sample={sample:06d}|source={src}"
                    dup = seq in seen_seq
                    if not dup:
                        seen_seq[seq] = sid
                    fasta_lines.append(f">{sid}\n{seq}")
                    rows.append(dict(seq_id=sid, parent_identifier=pid, parent_design=parent.get("Design"),
                                     parent_pdb_path=parent["accepted_pdb_path"], temperature=temp,
                                     sample_index=sample, sequence=seq, is_control=False,
                                     fixed_residues=parent.get("fixed_residues"),
                                     redesignable_residues=parent.get("redesignable_residues"),
                                     mpnn_overall_confidence=flds.get("overall_confidence"),
                                     mpnn_seq_rec=flds.get("seq_rec"),
                                     duplicate=dup, mpnn_command=str(fa)))
    meta = pd.DataFrame(rows)
    fasta_path = args.out_dir / "mpnn_variants.fasta"
    meta_path = args.out_dir / "mpnn_variants_metadata.csv"
    with open(fasta_path, "w") as f:
        f.write("\n".join(fasta_lines) + ("\n" if fasta_lines else ""))
    meta.to_csv(meta_path, index=False)
    # validation
    if len(meta):
        assert meta["seq_id"].is_unique, "duplicate seq_id generated!"
    print(f"\nCollated {len(meta):,} sequences "
          f"({int(meta['duplicate'].sum()) if len(meta) else 0} duplicate seqs flagged).")
    print(f"Saved: {fasta_path}")
    print(f"Saved: {meta_path}")


def main():
    args = parse_args()
    if not args.parents_csv.exists():
        sys.exit(f"ERROR: parents CSV not found: {args.parents_csv}. Run Stage 3 (02_*) first.")
    parents = pd.read_csv(args.parents_csv, low_memory=False)
    need = ["accepted_pdb_path", "accepted_pdb_basename", "fixed_residues", args.id_col]
    miss = [c for c in need if c not in parents.columns]
    if miss:
        sys.exit(f"ERROR: parents CSV missing columns: {miss}")
    os.makedirs(args.out_dir, exist_ok=True)
    cmd_log = args.out_dir / "commands.log"

    print(f"Parents: {len(parents)} | temps: {args.temps} | n/temp: {args.n_per_temp} "
          f"| total target: {len(parents) * len(args.temps) * args.n_per_temp:,}")

    if not args.collate_only:
        with open(cmd_log, "a") as log:
            log.write(f"\n# === MPNN generation {datetime.now().isoformat(timespec='seconds')} ===\n")
            for _, parent in parents.iterrows():
                pid = str(parent[args.id_col])
                for temp in args.temps:
                    out_folder = args.out_dir / "mpnn_raw" / pid / f"temp_{temp}"
                    done = (out_folder / "seqs").exists() and any((out_folder / "seqs").glob("*.fa"))
                    if done and not args.force:
                        print(f"  [skip] {pid} T={temp} (exists)"); continue
                    cmd, nb = build_cmd(args, parent, temp, out_folder)
                    gpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.cuda_device,
                               "LD_LIBRARY_PATH": f"{CONDA_BASE}/lib"}
                    printable = f"CUDA_VISIBLE_DEVICES={args.cuda_device} " + shlex.join(cmd)  # shell-safe
                    log.write(printable + "\n")
                    if args.run:
                        os.makedirs(out_folder, exist_ok=True)
                        print(f"  [run] {pid} T={temp} (batches={nb} x bs={args.batch_size}) on cuda:{args.cuda_device}")
                        # LigandMPNN loads checkpoints as ./model_params/<name>.pt (relative path)
                        subprocess.run(cmd, check=True, env=gpu_env,
                                       cwd=str(args.ligandmpnn_run.parent))
                    else:
                        print(f"  [dry-run] {printable}")
        if not args.run:
            print(f"\n[dry-run] commands written to {cmd_log}. Re-run with --run to launch (GPU). "
                  f"No FASTA/metadata produced in dry-run.")
            return

    # collate (after a real run, or --collate-only)
    collate(args, parents)
    print(f"\nDone. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
