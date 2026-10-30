"""Compute 960-dimensional ESMC mean-pooled embeddings from CSV, XLSX, or FASTA.

--prepend-m policies:
  m_conditional (default): prepend M only when absent.
  auto: prepend M to every sequence unless all already start with M.
  always: prepend M to every sequence.
  never: leave sequence starts unchanged.

Writes IDs, sequences, optional labels, and column_0 through column_959.
FASTA metadata columns are ID, Name, and Protein. See --help for input options
and tools/embeddings_manifest.json for each artifact's sequence policy.
"""

MODEL_NAME = "esmc_300m"
DEVICE     = "cpu"

import argparse
import glob
import os
from pathlib import Path

# Set CUDA_VISIBLE_DEVICES before torch import.
import argparse as _ap
_pp = _ap.ArgumentParser(add_help=False)
_pp.add_argument("--device", default=DEVICE)
_pre, _ = _pp.parse_known_args()
if _pre.device.startswith("cuda:"):
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre.device.split(":", 1)[1]
    _RESOLVED_DEVICE = "cuda:0"
else:
    _RESOLVED_DEVICE = _pre.device


import polars as pl
import torch
from tqdm import tqdm

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers


# ── Protein sequence cleaning ─────────────────────────────────────────────────

def clean_protein_seqs(seqs, ids=None):
    """Truncate at the first stop, strip whitespace, and uppercase sequences.

    Returns (cleaned sequences, changed-ID/reason pairs). Removes stop and whitespace
    tokens that ESMC would otherwise encode as unknown residues.
    """
    import re
    cleaned, changed = [], []
    for i, s in enumerate(seqs):
        orig = str(s)
        s2 = orig.upper()
        reasons = []
        if "*" in s2:
            s2 = s2.split("*", 1)[0]
            reasons.append("truncated at stop codon")
        if re.search(r"\s", s2):
            s2 = re.sub(r"\s+", "", s2)
            reasons.append("whitespace stripped")
        if reasons:
            changed.append((ids[i] if ids else i, "; ".join(reasons)))
        cleaned.append(s2)
    return cleaned, changed


def report_cleaning(changed, total):
    if not changed:
        print(f"[clean] no changes needed across {total} sequences")
        return
    print(f"[clean] modified {len(changed)}/{total} sequences:")
    for sid, reason in changed[:10]:
        print(f"    {sid}: {reason}")
    if len(changed) > 10:
        print(f"    ... and {len(changed) - 10} more")


# ── M-prepend helpers ──────────────────────────────────────────────────────────

def resolve_prepend_flags(seqs, mode, token="M"):
    """Return a per-sequence list[bool]: whether to prepend token to each sequence."""
    if mode == "never":
        return [False] * len(seqs)
    if mode == "always":
        return [True] * len(seqs)
    if mode == "m_conditional":
        # per-sequence: prepend only to sequences lacking the token
        return [not s.startswith(token) for s in seqs]
    # auto: whole-batch — prepend all if ANY sequence lacks the token
    prepend_all = not all(s.startswith(token) for s in seqs)
    return [prepend_all] * len(seqs)


def apply_prepend(seqs, flags, token="M"):
    return [token + s if f else s for s, f in zip(seqs, flags)]


# ── Input-type detection ───────────────────────────────────────────────────────

def detect_input_type(path):
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return "csv"
    if ext in (".xlsx", ".xls"):
        return "xlsx"
    if ext in (".fa", ".fasta", ".fna"):
        return "fasta"
    raise ValueError(
        f"Cannot auto-detect input type from extension '{ext}'. "
        "Use --input-type {{csv,xlsx,fasta,dna_fasta}}."
    )


# ── DNA translation ────────────────────────────────────────────────────────────

def find_and_translate(dna, prepend_atg):
    """Translate ad hoc DNA inputs from the first ATG, optionally prepending ATG.

    Training-data consolidation instead translates from position 0; use its
    translation path when reproducing training embeddings.
    """
    from Bio.Seq import Seq
    dna = str(dna).upper()
    if prepend_atg:
        dna = "ATG" + dna
    atg_pos = dna.find("ATG")
    if atg_pos == -1:
        return None
    try:
        protein = str(Seq(dna[atg_pos:]).translate(to_stop=True))
        return protein if protein else None
    except Exception:
        return None


# ── FASTA header parsing ───────────────────────────────────────────────────────

def parse_fasta_header(record):
    """Extract ID and Name from a FASTA record."""
    parts = record.description.split()
    seq_id = record.id
    name = ""
    for i, part in enumerate(parts):
        if part.startswith("length:"):
            name = " ".join(parts[i + 1:])
            break
    if not name:
        name = record.description[len(seq_id):].strip()
    return seq_id, name


# ── Core embedding loop ────────────────────────────────────────────────────────

def embed_sequences(id_seq_pairs, model_name, device, cache=None):
    """Embed (id, sequence) pairs, adding to `cache` and returning it.

    Values are 960-d: tensors for freshly embedded ids, plain lists for any
    load_cache_dir preloaded. build_output_df accepts either.
    """
    if cache is None:
        cache = {}
    need = [(sid, seq) for sid, seq in id_seq_pairs if str(sid) not in cache]
    if not need:
        return cache

    print(f"Loading {model_name} on {device} ...")
    tokenizer = get_esmc_model_tokenizers()
    # Load on CPU so esm cannot pick the weight precision for us, then round to bfloat16
    # here: every stored embedding came from bf16 weights, so a host with no GPU must match.
    model = (ESMC.from_pretrained(model_name, device=torch.device("cpu"))
             .to(torch.bfloat16).to(torch.float32).to(device))
    model.eval()

    with torch.no_grad():
        for seq_id, sequence in tqdm(need, desc="Extracting embeddings"):
            tokens = tokenizer([sequence], padding=False, truncation=False,
                               return_tensors="pt")["input_ids"].to(device)
            output = model(sequence_tokens=tokens)
            cache[str(seq_id)] = output.embeddings[0][1:-1].mean(dim=0).cpu()
    return cache


# ── Cache-dir loader (from embedCSV) ──────────────────────────────────────────

EMB_COLS = [f"column_{i}" for i in range(960)]

def load_cache_dir(cache_dir, want_ids, want_seqs=None):
    """Pull pre-existing embeddings from a directory of CSVs.

    With want_seqs ({id: sequence}), a hit is reused only when its cached sequence matches the
    one about to be embedded, so an edited sequence under a reused ID does not keep the old vector.
    """
    cached = {}
    n_stale = 0
    cache_files = sorted(glob.glob(os.path.join(cache_dir, "*.csv")))
    print(f"Scanning {len(cache_files)} cache file(s) in {cache_dir} ...")
    for cpath in cache_files:
        if not (set(want_ids) - cached.keys()):
            break
        try:
            cdf = pl.read_csv(cpath)
        except Exception as e:
            print(f"  [skip] {Path(cpath).name}: {e}")
            continue
        id_col_cache = None
        for c in cdf.columns:
            if c in EMB_COLS:
                continue
            try:
                cdf.get_column(c).cast(pl.Float64)
            except Exception:
                id_col_cache = c
                break
        if id_col_cache is None or not all(c in cdf.columns for c in EMB_COLS):
            continue
        seq_col_cache = next((c for c in cdf.columns if c.lower() == "sequence"), None)
        if want_seqs and seq_col_cache is None:
            print(f"  [skip] {Path(cpath).name}: no sequence column, cannot verify hits")
            continue
        cdf = cdf.with_columns(pl.col(id_col_cache).cast(pl.Utf8).alias("__id"))
        hits = cdf.filter(pl.col("__id").is_in(set(want_ids) - cached.keys()))
        n_dup = hits.height - hits.get_column("__id").n_unique()
        if n_dup:
            print(f"  WARNING: {Path(cpath).name}: {n_dup} duplicate id(s), first row wins")
        for row in hits.iter_rows(named=True):
            sid = row["__id"]
            if sid in cached:
                continue
            if want_seqs and str(row[seq_col_cache]) != want_seqs.get(sid):
                n_stale += 1
                continue
            cached[sid] = [row[c] for c in EMB_COLS]
        if hits.height:
            print(f"  {Path(cpath).name}: {hits.height} hits")
    if n_stale:
        print(f"  WARNING: ignored {n_stale} cache hit(s) whose stored sequence differs "
              "from the input; those IDs will be re-embedded")
    print(f"  Cache supplied {len(cached)}/{len(want_ids)} embeddings")
    return cached


# ── Assemble output DataFrame ──────────────────────────────────────────────────

def build_output_df(meta_df, id_col, cache):
    """Join cached embeddings onto meta_df and rename columns."""
    ids = meta_df[id_col].cast(pl.Utf8).to_list()
    embed = (
        pl.DataFrame({sid: (cache[sid].tolist() if hasattr(cache[sid], "tolist") else cache[sid])
                      for sid in ids if sid in cache})
        .transpose(include_header=True, header_name=id_col)
    )
    rename = {c: f"column_{i}" for i, c in enumerate(c for c in embed.columns if c != id_col)}
    embed = embed.rename(rename).with_columns(pl.col(id_col).cast(meta_df[id_col].dtype))
    return meta_df.join(embed, on=id_col, how="left")


# ── Per-input-type handlers ────────────────────────────────────────────────────

def run_table(args, device, input_type):
    """Embed a tabular input (CSV or XLSX). Identical logic; only the read differs."""
    output_csv = args.output or str(
        Path(args.input).parent / (Path(args.input).stem + "_embeddings.csv"))

    if os.path.exists(output_csv):
        print(f"Embeddings already exist at {output_csv} — skipping extraction.")
        return

    if input_type == "xlsx":
        # with no --sheet, polars reads the workbook's first sheet
        df = pl.read_excel(args.input, sheet_id=args.sheet) if args.sheet is not None \
            else pl.read_excel(args.input)
    else:
        df = pl.read_csv(args.input, ignore_errors=True)
    missing = [c for c in [args.id_col, args.seq_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    keep = [args.id_col, args.seq_col]
    required = [args.id_col, args.seq_col]
    if args.label_col and args.label_col in df.columns:
        keep.append(args.label_col)
        required.append(args.label_col)
    for c in (args.keep_cols or []):
        if c in df.columns and c not in keep:
            keep.append(c)          # carried through but NOT used to drop rows
        elif c not in df.columns:
            print(f"  WARNING: --keep-cols '{c}' not found in input, skipping")
    df = df.select(keep).drop_nulls(subset=required)
    print(f"  {len(df):,} sequences")

    all_ids = df[args.id_col].cast(pl.Utf8).to_list()

    # Clean BEFORE the prepend decision: leading whitespace would defeat startswith("M").
    seqs = df[args.seq_col].to_list()
    seqs, changed = clean_protein_seqs(seqs, all_ids)
    report_cleaning(changed, len(seqs))

    flags = resolve_prepend_flags(seqs, args.prepend_m)
    n_prepend = sum(flags)
    if n_prepend:
        print(f"[prepend-m={args.prepend_m}] prepending M to {n_prepend}/{len(seqs)} sequences")
        seqs = apply_prepend(seqs, flags)
    else:
        print(f"[prepend-m={args.prepend_m}] no prepend (all sequences already M-led)")
    # always write back, so the output CSV shows exactly what was embedded
    df = df.with_columns(pl.Series(args.seq_col, seqs))
    cache = {}
    if args.cache_dir:
        cache = load_cache_dir(args.cache_dir, all_ids, dict(zip(all_ids, seqs)))
    id_seq_pairs = [(sid, seq) for sid, seq in zip(all_ids, seqs) if sid not in cache]

    cache = embed_sequences(id_seq_pairs, args.model, device, cache)

    result = build_output_df(df, args.id_col, cache)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    result.write_csv(output_csv)
    print(f"Saved {len(result):,} rows → {output_csv}")


def run_fasta(args, device):
    from Bio import SeqIO
    output_csv = args.output or str(
        Path(args.input).parent / (Path(args.input).stem + "_embeddings.csv"))

    if os.path.exists(output_csv):
        print(f"Embeddings already exist at {output_csv} — skipping.")
        return

    records = []
    for rec in SeqIO.parse(args.input, "fasta"):
        seq_id, name = parse_fasta_header(rec)
        records.append({"ID": seq_id, "Name": name, "Protein": str(rec.seq)})
    print(f"Loaded {len(records)} sequences from {args.input}")

    seqs = [r["Protein"] for r in records]
    seqs, changed = clean_protein_seqs(seqs, [r["ID"] for r in records])
    report_cleaning(changed, len(seqs))
    for r, s in zip(records, seqs):
        r["Protein"] = s

    flags = resolve_prepend_flags(seqs, args.prepend_m)
    n_prepend = sum(flags)
    if n_prepend:
        print(f"[prepend-m={args.prepend_m}] prepending M to {n_prepend}/{len(seqs)} sequences")
        seqs = apply_prepend(seqs, flags)
    else:
        print(f"[prepend-m={args.prepend_m}] no prepend")

    df = pl.DataFrame(records)
    id_seq_pairs = [(r["ID"], seq) for r, seq in zip(records, seqs)]
    cache = embed_sequences(id_seq_pairs, args.model, device)

    result = build_output_df(df, "ID", cache)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    result.write_csv(output_csv)
    print(f"Saved {len(result):,} rows → {output_csv}")


def run_dna_fasta(args, device):
    from Bio import SeqIO
    output_csv = args.output or str(
        Path(args.input).parent / (Path(args.input).stem + "_embeddings.csv"))

    if os.path.exists(output_csv):
        print(f"Embeddings already exist at {output_csv} — skipping.")
        return

    raw_dnas = [(str(rec.id), rec.description[len(rec.id):].strip(), str(rec.seq))
                for rec in SeqIO.parse(args.input, "fasta")]

    dna_seqs = [d for _, _, d in raw_dnas]
    atg_flags = resolve_prepend_flags(dna_seqs, args.prepend_m, token="ATG")
    n_prepend = sum(atg_flags)
    if n_prepend:
        print(f"[prepend-m={args.prepend_m}] prepending ATG to {n_prepend}/{len(dna_seqs)} DNA sequences")
    else:
        print(f"[prepend-m={args.prepend_m}] no ATG prepend")

    records = []
    for (seq_id, name, dna), prepend_atg in zip(raw_dnas, atg_flags):
        protein = find_and_translate(dna, prepend_atg=prepend_atg)
        if protein is None:
            print(f"  WARNING: skipping {seq_id} (no ORF / translation error)")
            continue
        records.append({"ID": seq_id, "Name": name, "Protein": protein})
    print(f"Translated {len(records)} sequences")

    df = pl.DataFrame(records)
    id_seq_pairs = [(r["ID"], r["Protein"]) for r in records]
    cache = embed_sequences(id_seq_pairs, args.model, device)

    result = build_output_df(df, "ID", cache)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    result.write_csv(output_csv)
    print(f"Saved {len(result):,} rows → {output_csv}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",       required=True,  help="Input CSV, XLSX, or FASTA file")
    parser.add_argument("--output",      default=None,   help="Output CSV path (default: <input_stem>_embeddings.csv)")
    parser.add_argument("--input-type",  default="auto", choices=["auto","csv","xlsx","fasta","dna_fasta"],
                        help="Input format (default: auto-detect from extension)")
    parser.add_argument("--sheet",       default=None,   type=int,
                        help="XLSX sheet number (1-based) to read (default: first sheet)")
    parser.add_argument("--prepend-m",   default="m_conditional", choices=["auto","always","never","m_conditional"],
                        dest="prepend_m",
                        help="M-prepend policy (default: m_conditional — per-sequence, prepend M only "
                             "where missing; auto = whole-batch prepend-all if not all already M-led)")
    parser.add_argument("--id",          default="ID",   dest="id_col",  help="ID column (CSV only)")
    parser.add_argument("--seq",         default="Protein_Sequence", dest="seq_col", help="Sequence column (CSV only)")
    parser.add_argument("--label",       default="",     dest="label_col", help="Label column to carry through (CSV only)")
    parser.add_argument("--keep-cols",   nargs="+", default=None, dest="keep_cols",
                        help="Extra columns to carry through into the output (CSV/XLSX only), e.g. mpnn_used")
    parser.add_argument("--model",       default=MODEL_NAME)
    parser.add_argument("--device",      default=DEVICE,
                        help="Physical CUDA device (e.g. cuda:1) or cpu")
    parser.add_argument("--cache-dir",   default=None,
                        help="Directory of pre-existing embedding CSVs to pull from (CSV/XLSX input only)")
    args = parser.parse_args()

    device = _RESOLVED_DEVICE if torch.cuda.is_available() else "cpu"

    input_type = args.input_type
    if input_type == "auto":
        input_type = detect_input_type(args.input)
    print(f"Input type: {input_type}  |  prepend-m: {args.prepend_m}  |  device: {device}")

    if input_type in ("csv", "xlsx"):
        run_table(args, device, input_type)
    elif input_type == "fasta":
        run_fasta(args, device)
    elif input_type == "dna_fasta":
        run_dna_fasta(args, device)
    else:
        raise ValueError(f"Unknown input type: {input_type}")


if __name__ == "__main__":
    main()
