"""
holdoutDoubleFilter/00_consolidate_data.py

Processes DESeq2 output CSVs (bindcraft + metagenomic) into a df_original.csv-like
file with ESMC embeddings, ready for 01_prepare_splits.py.

Pipeline per input CSV:
  1. Filter rows with baseMean < BASECOUNT_MIN
  2. Metagenomic only: drop rows whose ID contains 'mpnn'
  3. Match IDs against the reference FASTA to retrieve Protein_Sequence
  4. Assign label: padj < PADJ_THRESHOLD AND log2FoldChange < L2FC_THRESHOLD → 1, else 0
  5. Add source_class column ("bindcraft" or "metagenomic")

Then concatenate both batches, save the pre-embedding CSV (analogous to
Round1AcrToxData.csv, with labels and source_class added), and extract ESMC
embeddings via extract_esmc_embeddings.py to produce the final df_original.csv.

Usage:
    python 00_consolidate_data.py \\
        --bindcraft-deseq   /path/to/bc_deseq2_results.csv \\
        --metagenomic-deseq /path/to/meta_deseq2_results.csv \\
        --bindcraft-fasta   /path/to/bc_reference.fa \\
        --metagenomic-fasta /path/to/meta_reference.fa
"""

import sys as _sys
from pathlib import Path as _Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = _Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_sys.path.insert(0, str(_find_repo_root()))
from data_paths import GSAF_REF_7K, GSAF_REF_30K, DATA_ROOT  # noqa: E402

# ==================== CONFIGURATION ====================
BINDCRAFT_DESEQ_CSV   = "../data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"   # fill in or pass via --bindcraft-deseq
METAGENOMIC_DESEQ_CSV = "../data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv"   # fill in or pass via --metagenomic-deseq
BINDCRAFT_REF_FASTA   = str(GSAF_REF_7K)   # fill in or pass via --bindcraft-fasta
METAGENOMIC_REF_FASTA = str(GSAF_REF_30K)   # fill in or pass via --metagenomic-fasta (can be same as above)

# Output paths — datestamped by default so each run lives alongside the old files.
# When you're satisfied with the results, rename to the canonical names:
#   combined_labeled.csv  →  used as reference / analogous to Round1AcrToxData.csv
#   df_original.csv       →  fed into 01_prepare_splits.py
# The _YYYYMMDD suffix is filled in at runtime (see main()).
DATA_DIR   = str(DATA_ROOT / "MMseqs2_output")

BASECOUNT_MIN  = 5      # drop rows with baseMean < this
PADJ_THRESHOLD = 0.05   # DESeq2 significance threshold
L2FC_THRESHOLD = -1.0   # log2FoldChange < this AND padj < PADJ_THRESHOLD → label=1 (toxic)
MODEL_NAME     = "esmc_300m"
DEVICE         = "cuda:1"   # physical device passed to extract_esmc_embeddings.py
# =======================================================

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl
from Bio import SeqIO
from Bio.Seq import Seq


def find_and_translate(dna_sequence, force_prepend_m=False):
    """Translate a DNA sequence to protein, reading strictly left-to-right from
    position 0 (the construct's true 5' end). We do NOT search for an internal ATG
    and we never consider the reverse complement — both could silently translate the
    wrong frame/protein. The references are full ORFs that begin at their own ATG.

    force_prepend_m=True (BindCraft): the wet-lab cloning prepended a start ATG to
    EVERY construct unconditionally, so we mirror that by translating ATG + dna.
    Designs whose DNA already starts with ATG therefore yield a leading 'MM' — the
    true assayed construct (E. coli MAP retains the N-terminal M when residue 2 is
    also Met).

    force_prepend_m=False (metagenomic/default): the references already start at
    their native ATG and the assay used a single native start M (NGS-confirmed), so
    we translate the sequence as given, from position 0.
    """
    dna = str(dna_sequence).upper()
    if force_prepend_m:
        dna = "ATG" + dna
    try:
        return str(Seq(dna).translate(to_stop=True))
    except Exception:
        return None


def load_fasta_index(fasta_path, force_prepend_m=False):
    """Return dict of {record_id: translated_protein_sequence} from a DNA FASTA file."""
    index = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        protein = find_and_translate(str(record.seq), force_prepend_m=force_prepend_m)
        if protein:
            index[record.id] = protein
    print(f"  Loaded {len(index):,} sequences from {Path(fasta_path).name}")
    return index


def process_batch(deseq_csv, fasta_path, source_class, drop_mpnn=False, force_prepend_m=False):
    path = Path(deseq_csv)
    print(f"\n--- {source_class.upper()} ---")
    print(f"  Reading: {path.name}")

    df = pl.read_csv(path, ignore_errors=True)

    required = {"baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj", "ID"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"Missing required columns in {path.name}: {missing}")

    before = len(df)
    df = df.filter(pl.col("baseMean") >= BASECOUNT_MIN)
    print(f"  baseMean filter: {before:,} → {len(df):,} rows (dropped {before - len(df):,})")

    if drop_mpnn:
        before = len(df)
        df = df.filter(~pl.col("ID").str.contains("mpnn"))
        print(f"  mpnn filter:    {before:,} → {len(df):,} rows (dropped {before - len(df):,})")

    fasta_index = load_fasta_index(fasta_path, force_prepend_m=force_prepend_m)
    df = df.with_columns(
        pl.col("ID").map_elements(
            lambda seq_id: fasta_index.get(seq_id, None), return_dtype=pl.Utf8
        ).alias("Protein_Sequence")
    )
    missing_seqs = df.filter(pl.col("Protein_Sequence").is_null()).shape[0]
    if missing_seqs:
        print(f"  WARNING: {missing_seqs:,} IDs not found in FASTA — these rows will be dropped.")
        df = df.filter(pl.col("Protein_Sequence").is_not_null())

    df = df.with_columns(
        pl.when(
            (pl.col("padj") < PADJ_THRESHOLD) & (pl.col("log2FoldChange") < L2FC_THRESHOLD)
        ).then(pl.lit(1))
        .otherwise(pl.lit(0))
        .cast(pl.Int8)
        .alias("label")
    )
    n_toxic    = (df["label"] == 1).sum()
    n_nontoxic = (df["label"] == 0).sum()
    print(f"  Labels: {n_toxic:,} toxic / {n_nontoxic:,} nontoxic")

    df = df.with_columns(pl.lit(source_class).alias("source_class"))
    print(f"  Final: {len(df):,} rows")
    return df


def run_embeddings(labels_csv, output_csv, id_col, seq_col, model, device):
    """Run embed_sequences.py via subprocess (GPU work isolated).
    Uses --prepend-m never because find_and_translate already applied the correct
    M-prepend to all sequences before writing labels_csv."""
    extractor = _find_repo_root() / "ToxNatFilterPipeline" / "data_prep" / "embed_sequences.py"
    if Path(output_csv).exists():
        Path(output_csv).unlink()
        print(f"  Removed existing file at {output_csv} to force fresh extraction.")
    print(f"\nExtracting ESMC embeddings → {output_csv}")
    print("  (this will use GPU and may take several minutes)")
    subprocess.run(
        [sys.executable, str(extractor),
         "--input",      str(labels_csv),
         "--id",         id_col,
         "--seq",        seq_col,
         "--label",      "label",
         "--output",     str(output_csv),
         "--model",      model,
         "--device",     device,
         "--prepend-m",  "never"],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate DESeq2 results into df_original.csv with ESMC embeddings"
    )
    parser.add_argument("--bindcraft-deseq",   default=BINDCRAFT_DESEQ_CSV,
                        help="DESeq2 CSV for bindcraft sequences")
    parser.add_argument("--metagenomic-deseq", default=METAGENOMIC_DESEQ_CSV,
                        help="DESeq2 CSV for metagenomic sequences")
    parser.add_argument("--bindcraft-fasta",   default=BINDCRAFT_REF_FASTA,
                        help="Reference FASTA for bindcraft IDs")
    parser.add_argument("--metagenomic-fasta", default=METAGENOMIC_REF_FASTA,
                        help="Reference FASTA for metagenomic IDs")
    stamp = datetime.now().strftime("%Y%m%d")
    parser.add_argument("--labels-csv",  default=f"{DATA_DIR}/combined_labeled_{stamp}.csv",
                        help="Output path for pre-embedding CSV (analogous to Round1AcrToxData.csv)")
    parser.add_argument("--output",      default=f"{DATA_DIR}/df_original_{stamp}.csv",
                        help="Final output CSV with embeddings (analogous to df_original.csv)")
    parser.add_argument("--model",       default=MODEL_NAME)
    parser.add_argument("--device",      default=DEVICE,
                        help="Physical CUDA device for embedding extraction (e.g. cuda:1) or cpu")
    args = parser.parse_args()

    for name, val in [
        ("--bindcraft-deseq",   args.bindcraft_deseq),
        ("--metagenomic-deseq", args.metagenomic_deseq),
        ("--bindcraft-fasta",   args.bindcraft_fasta),
        ("--metagenomic-fasta", args.metagenomic_fasta),
    ]:
        if not val:
            sys.exit(f"Required argument {name} is not set (fill in CONFIG or pass as arg).")

    print(f"\n{'='*55}\nCONSOLIDATING DATA\n{'='*55}")
    print(f"Thresholds: baseMean >= {BASECOUNT_MIN}, padj < {PADJ_THRESHOLD}, log2FC < {L2FC_THRESHOLD}")

    bc   = process_batch(args.bindcraft_deseq,   args.bindcraft_fasta,   "bindcraft",   drop_mpnn=False, force_prepend_m=True)
    meta = process_batch(args.metagenomic_deseq, args.metagenomic_fasta, "metagenomic", drop_mpnn=True,  force_prepend_m=False)

    df = pl.concat([bc, meta], how="diagonal")
    print(f"\nCombined: {len(df):,} rows  ({(df['label']==1).sum():,} toxic / {(df['label']==0).sum():,} nontoxic)")

    # column order: DESeq2 stats first, then ID, Protein_Sequence, label, source_class
    col_order = ["baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj",
                 "ID", "Protein_Sequence", "label", "source_class"]
    available = [c for c in col_order if c in df.columns]
    extra     = [c for c in df.columns if c not in col_order]
    df = df.select(available + extra)

    Path(args.labels_csv).parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.labels_csv)
    print(f"\nSaved labeled CSV → {args.labels_csv}")

    # Confirm compatibility with 01_prepare_splits.py before embedding
    for col in ["ID", "Protein_Sequence", "label", "source_class"]:
        if col not in df.columns:
            sys.exit(f"ERROR: column '{col}' missing from labels CSV — check upstream logic.")
    print("Compatibility check passed: ID, Protein_Sequence, label, source_class all present.")

    run_embeddings(args.labels_csv, args.output, "ID", "Protein_Sequence", args.model, args.device)
    print(f"\nDone. Final output: {args.output}")


if __name__ == "__main__":
    main()