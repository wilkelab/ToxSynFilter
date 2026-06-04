#!/usr/bin/env python3
"""
measure_met_impact.py  —  READ-ONLY measurement of N-terminal Met impact.

Measurement A: ~140 ATG-native 7k bindcraft training sequences (in DESeq2 CSV).
  Current training: M (single Met, because find_and_translate skips prepend for ATG-native).
  Real biology:    MM (cloning prepended ATG unconditionally, confirmed from raw NGS reads).
  Q: How much do verdicts change M→MM?

Measurement B: rescue MPNN sequences that lack a leading M (63% of 12003).
  Current inference: raw sequence (no M).
  Corrected:        +M prepended.
  Q: How much do verdicts change raw→+M?

Both: embed each version, run production 05_predict_general_DF_inference_multiseed.py, diff.

Usage (ESMC env with sklearn):
  python measure_met_impact.py --cuda-device 1
  python measure_met_impact.py --no-cuda --n-rescue 20
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

# ── paths ──────────────────────────────────────────────────────────────────
HERE          = Path(__file__).resolve().parent
EMBED_SCRIPT  = HERE / "embed_sequences.py"
PRED_SCRIPT   = HERE / "05_predict_general_DF_inference_multiseed.py"
FASTA_7K      = Path("/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References/reference7kLib.fa")
DESEQ_7K      = HERE.parent / "data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"
RESCUE_META   = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/mpnn_variants/mpnn_variants_metadata.csv")
OUT_DIR       = Path("/tmp/met_impact")
# ───────────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cuda-device", default=None, help="GPU index, e.g. 1")
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--n-rescue", type=int, default=50,
                   help="How many no-M rescue seqs to sample for Measurement B")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return p.parse_args()


def embed(csv_path, out_path, cuda_device, seq_col="Sequence", id_col="ID"):
    """Embed sequences in csv_path → out_path using embed_sequences.py.
    Uses --prepend-m never because this script controls M itself to measure the effect."""
    cmd = [sys.executable, str(EMBED_SCRIPT),
           "--input",     str(csv_path),
           "--output",    str(out_path),
           "--seq",       seq_col,
           "--id",        id_col,
           "--prepend-m", "never"]
    if cuda_device:
        cmd += ["--device", f"cuda:{cuda_device}"]
    print(f"  [embed] {csv_path.name} → {out_path.name}")
    subprocess.run(cmd, check=True)


def predict(emb_path, out_dir):
    """Run 05_predict multiseed on embeddings, return predictions_per_seed.csv as df."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(PRED_SCRIPT),
           "--embeddings", str(emb_path),
           "--output-dir", str(out_dir)]
    print(f"  [predict] {emb_path.name} → {out_dir.name}/")
    subprocess.run(cmd, check=True)
    return pd.read_csv(out_dir / "predictions_per_seed.csv", low_memory=False)


def find_and_translate(dna, unconditional_prepend=False):
    """Translate DNA to protein.
    unconditional_prepend=False → current behaviour (skip prepend if ATG-native).
    unconditional_prepend=True  → biology-correct (prepend ATG always).
    """
    dna = str(dna).upper()
    if unconditional_prepend or not dna.startswith("ATG"):
        dna = "ATG" + dna
    p = dna.find("ATG")
    if p < 0:
        return None
    try:
        return str(Seq(dna[p:]).translate(to_stop=True))
    except Exception:
        return None


def diff_predictions(df_a, df_b, label_a, label_b, id_col="ID"):
    """Report verdict deltas between two prediction DataFrames keyed by id_col."""
    score_col = "avg_bc_score"
    verdict_col = "final_verdict"

    merged = df_a[[id_col, score_col, verdict_col]].merge(
        df_b[[id_col, score_col, verdict_col]],
        on=id_col, suffixes=(f"_{label_a}", f"_{label_b}"))

    merged["delta_score"] = merged[f"{score_col}_{label_b}"] - merged[f"{score_col}_{label_a}"]
    merged["verdict_changed"] = merged[f"{verdict_col}_{label_a}"] != merged[f"{verdict_col}_{label_b}"]

    n = len(merged)
    flipped = merged["verdict_changed"].sum()
    ds = merged["delta_score"]
    print(f"\n  {label_a} → {label_b}:  n={n}")
    print(f"    mean tox score {label_a}: {merged[f'{score_col}_{label_a}'].mean():.4f}")
    print(f"    mean tox score {label_b}: {merged[f'{score_col}_{label_b}'].mean():.4f}")
    print(f"    delta_score: mean={ds.mean():+.4f}  max={ds.max():+.4f}  min={ds.min():+.4f}")
    print(f"    verdict FLIPPED: {flipped}/{n}")

    # show flipped examples
    for _, row in merged[merged["verdict_changed"]].head(5).iterrows():
        print(f"      {row[id_col][:60]}  "
              f"{label_a}={row[f'{score_col}_{label_a}']:.3f}→"
              f"{label_b}={row[f'{score_col}_{label_b}']:.3f}  "
              f"verdict {row[f'{verdict_col}_{label_a}']}→{row[f'{verdict_col}_{label_b}']}")
    return merged


def main():
    args = parse_args()
    cuda_device = None if args.no_cuda else args.cuda_device
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("MEASUREMENT A: 140 ATG-native 7k seqs — M (current) vs MM (biology)")
    print("="*60)

    # load 7k FASTA and find ATG-native seqs that are in the DESeq2 CSV
    fmap = {r.id: str(r.seq) for r in SeqIO.parse(FASTA_7K, "fasta")}
    deseq_ids = set()
    if DESEQ_7K.exists():
        deseq_ids = set(pd.read_csv(DESEQ_7K, usecols=["ID"])["ID"].astype(str))
    atg_native = [(i, s) for i, s in fmap.items()
                  if str(s).upper().startswith("ATG")
                  and (not deseq_ids or i in deseq_ids)]
    print(f"  ATG-native seqs in DESeq2: {len(atg_native)}")

    # translate both ways
    rows_m, rows_mm = [], []
    for i, dna in atg_native:
        m  = find_and_translate(dna, unconditional_prepend=False)  # current: M
        mm = find_and_translate(dna, unconditional_prepend=True)   # biology: MM
        if m and mm:
            rows_m.append({"ID": i, "Sequence": m})
            rows_mm.append({"ID": i, "Sequence": mm})
    print(f"  Valid translations: {len(rows_m)}")
    if rows_m:
        print(f"  Example  M: {rows_m[0]['Sequence'][:20]}")
        print(f"  Example MM: {rows_mm[0]['Sequence'][:20]}")

    csv_m  = args.out_dir / "A_seqs_M.csv"
    csv_mm = args.out_dir / "A_seqs_MM.csv"
    emb_m  = args.out_dir / "A_emb_M.csv"
    emb_mm = args.out_dir / "A_emb_MM.csv"
    pd.DataFrame(rows_m).to_csv(csv_m,   index=False)
    pd.DataFrame(rows_mm).to_csv(csv_mm, index=False)

    embed(csv_m,  emb_m,  cuda_device)
    embed(csv_mm, emb_mm, cuda_device)

    pred_m  = predict(emb_m,  args.out_dir / "A_pred_M")
    pred_mm = predict(emb_mm, args.out_dir / "A_pred_MM")
    diff_a  = diff_predictions(pred_m, pred_mm, "M_current", "MM_biology")
    diff_a["measurement"] = "A_140_ATG_native_7k"
    diff_a.to_csv(args.out_dir / "A_delta.csv", index=False)

    print(f"\n{'='*60}")
    print(f"MEASUREMENT B: rescue no-M seqs — raw vs +M  (sample n={args.n_rescue})")
    print("="*60)

    meta = pd.read_csv(RESCUE_META, low_memory=False)
    no_m = meta[~meta["sequence"].astype(str).str.startswith("M")].copy()
    sample = no_m.sample(min(args.n_rescue, len(no_m)), random_state=42)
    print(f"  No-M rescue seqs: {len(no_m)}/{len(meta)} total; sampling {len(sample)}")

    rows_raw = [{"ID": r["seq_id"], "Sequence": r["sequence"]} for _, r in sample.iterrows()]
    rows_pm  = [{"ID": r["seq_id"], "Sequence": "M" + r["sequence"]} for _, r in sample.iterrows()]

    csv_raw = args.out_dir / "B_seqs_raw.csv"
    csv_pm  = args.out_dir / "B_seqs_pm.csv"
    emb_raw = args.out_dir / "B_emb_raw.csv"
    emb_pm  = args.out_dir / "B_emb_pm.csv"
    pd.DataFrame(rows_raw).to_csv(csv_raw, index=False)
    pd.DataFrame(rows_pm).to_csv(csv_pm,  index=False)

    embed(csv_raw, emb_raw, cuda_device)
    embed(csv_pm,  emb_pm,  cuda_device)

    pred_raw = predict(emb_raw, args.out_dir / "B_pred_raw")
    pred_pm  = predict(emb_pm,  args.out_dir / "B_pred_pm")
    diff_b   = diff_predictions(pred_raw, pred_pm, "raw_no_M", "plus_M")
    diff_b["measurement"] = "B_rescue_no_M"
    diff_b.to_csv(args.out_dir / "B_delta.csv", index=False)

    print(f"\n{'='*60}")
    print(f"DONE. CSVs in {args.out_dir}")
    print(f"  A_delta.csv  — per-seq deltas for 140 ATG-native 7k (M vs MM)")
    print(f"  B_delta.csv  — per-seq deltas for {len(sample)} no-M rescue seqs (raw vs +M)")


if __name__ == "__main__":
    main()
