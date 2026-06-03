"""
holdoutDoubleFilter/extract_esmc_embeddings.py

Extracts per-sequence mean ESMC embeddings from a CSV and saves the result.

For each sequence the model produces a (seq_len, 960) embedding matrix.
The [CLS] and [EOS] boundary tokens are removed, then the remaining positions
are averaged to produce a single 960-dimensional vector per sequence.

Output columns: {id_col}, {seq_col}, {label_col} (if present), column_0 … column_959

Usage:
    python extract_esmc_embeddings.py
    python extract_esmc_embeddings.py --input /path/to/seqs.csv --id global_id --seq sequence --label my_label --output /path/to/out.csv
"""

INPUT_CSV  = "/home/dhc837/bits-to-binders/data/12k_all_results.csv"
OUTPUT_CSV = "/stor/home/dhc837/ToxFilter_data/12k_all_results_esmc_embeddings.csv"
ID_COL     = "global_id"
SEQ_COL    = "sequence"
LABEL_COL  = "leah_12k_detected"   # set to "" to omit
MODEL_NAME = "esmc_300m"
DEVICE     = "cuda:1"              # physical device; "cpu" also valid

import argparse
import os

# Set CUDA_VISIBLE_DEVICES before torch import so the process never touches
# other GPUs. Parse --device with a lightweight pre-pass so the env var is
# set before torch is imported below.
import argparse as _ap
_pp = _ap.ArgumentParser(add_help=False)
_pp.add_argument("--device", default=DEVICE)
_pre, _ = _pp.parse_known_args()
if _pre.device.startswith("cuda:"):
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre.device.split(":", 1)[1]
    _RESOLVED_DEVICE = "cuda:0"
else:
    _RESOLVED_DEVICE = _pre.device  # "cpu"

import polars as pl
import torch
from tqdm import tqdm

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers


def extract(input_csv, output_csv, id_col, seq_col, label_col, model_name, device=None):
    if os.path.exists(output_csv):
        print(f"Embeddings already exist at {output_csv} — skipping extraction.")
        return

    print(f"Loading {input_csv} ...")
    df = pl.read_csv(input_csv, ignore_errors=True)

    keep = [id_col, seq_col]
    if label_col:
        keep.append(label_col)
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in CSV: {missing}")
    df = df.select(keep).drop_nulls()
    print(f"  {len(df):,} sequences")

    if device is None:
        device = _RESOLVED_DEVICE if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_name} on {device} ...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained(model_name).to(torch.float32).to(device)
    model.eval()

    mean_reps = {}
    with torch.no_grad():
        for seq_id, sequence in tqdm(
            df.select([id_col, seq_col]).iter_rows(),
            desc="Extracting embeddings",
            total=len(df),
        ):
            tokens = tokenizer([sequence], padding=False, truncation=False,
                               return_tensors="pt")["input_ids"].to(device)
            output = model(sequence_tokens=tokens)
            embeddings = output.embeddings[0]          # (L+2, 960)
            mean_reps[str(seq_id)] = embeddings[1:-1].mean(dim=0).cpu()

    embed = (
        pl.DataFrame(mean_reps)
        .transpose(include_header=True, header_name=id_col)
    )
    # rename generic float columns → column_0, column_1, …
    embed_dim_cols = [c for c in embed.columns if c != id_col]
    rename = {c: f"column_{i}" for i, c in enumerate(embed_dim_cols)}
    embed = embed.rename(rename)

    # cast id column to match original dtype before joining
    id_dtype = df[id_col].dtype
    embed = embed.with_columns(pl.col(id_col).cast(id_dtype))

    result = df.join(embed, on=id_col, how="left")

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    result.write_csv(output_csv)
    print(f"Saved {len(result):,} rows → {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Extract ESMC embeddings from a CSV")
    parser.add_argument("--input",      default=INPUT_CSV)
    parser.add_argument("--output",     default=OUTPUT_CSV)
    parser.add_argument("--id",         default=ID_COL,    dest="id_col")
    parser.add_argument("--seq",        default=SEQ_COL,   dest="seq_col")
    parser.add_argument("--label",      default=LABEL_COL, dest="label_col")
    parser.add_argument("--model",      default=MODEL_NAME)
    parser.add_argument("--device",     default=DEVICE,
                        help="Physical CUDA device (e.g. cuda:1) or cpu. "
                             "Sets CUDA_VISIBLE_DEVICES automatically.")
    args = parser.parse_args()

    extract(args.input, args.output, args.id_col, args.seq_col,
            args.label_col, args.model, device=_RESOLVED_DEVICE)


if __name__ == "__main__":
    main()
