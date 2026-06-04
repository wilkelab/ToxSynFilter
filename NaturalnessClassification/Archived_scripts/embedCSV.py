import argparse
import glob
import os

import torch
import polars as pl
from tqdm import tqdm

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

torch.cuda.empty_cache()

parser = argparse.ArgumentParser(description="Embed protein sequences from a CSV using ESMC.")
parser.add_argument("--input",     required=True,  help="Path to input CSV")
parser.add_argument("--output",    default=None,   help="Path to output CSV (default: <input_stem>_embeddings.csv beside input)")
parser.add_argument("--id-col",    default="ID",   help="Column name for sequence IDs (default: ID)")
parser.add_argument("--seq-col",   default="Protein_Sequence", help="Column name for sequences (default: Protein_Sequence)")
parser.add_argument("--cache-dir",    default=None,   help="Directory of pre-existing embedding CSVs to pull from before running ESMC")
parser.add_argument("--cuda-device",  default=None,   help="CUDA device index to use, e.g. 0 or 1 (sets CUDA_VISIBLE_DEVICES)")
args = parser.parse_args()

if args.cuda_device is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)

if args.output is None:
    stem = os.path.splitext(os.path.basename(args.input))[0]
    args.output = os.path.join(os.path.dirname(args.input), f"{stem}_embeddings.csv")

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {device}")

# ==================== LOAD DATA ====================

data = pl.read_csv(args.input)
print(f"Loaded {len(data)} rows from {args.input}")

if args.id_col not in data.columns:
    raise ValueError(f"ID column '{args.id_col}' not found. Available: {data.columns}")
if args.seq_col not in data.columns:
    raise ValueError(f"Sequence column '{args.seq_col}' not found. Available: {data.columns}")

data = data.filter(pl.col(args.seq_col).is_not_null() & (pl.col(args.seq_col) != ""))
print(f"  {len(data)} rows after dropping empty sequences")

# ==================== EXTRACT EMBEDDINGS ====================

if os.path.exists(args.output):
    print(f"\nFound existing embeddings at {args.output} — skipping extraction.")
    embed_df = pl.read_csv(args.output)

else:
    EMB_COLS = [f"column_{i}" for i in range(960)]
    all_ids = data[args.id_col].cast(pl.Utf8).to_list()
    cached = {}  # id -> tensor (960,)

    # ---- pull from cache dir if provided ----
    if args.cache_dir:
        cache_files = sorted(glob.glob(os.path.join(args.cache_dir, "*.csv")))
        print(f"\nScanning {len(cache_files)} cache file(s) in {args.cache_dir} ...")
        for cpath in cache_files:
            if not cached.keys() < set(all_ids):
                break  # all found
            try:
                cdf = pl.read_csv(cpath)
            except Exception as e:
                print(f"  [skip] {os.path.basename(cpath)}: {e}")
                continue
            # find the id column: first non-embedding column whose values are not all numeric
            id_col_cache = None
            for c in cdf.columns:
                if c in EMB_COLS:
                    continue
                try:
                    cdf.get_column(c).cast(pl.Float64)
                    continue  # all-numeric column, skip
                except Exception:
                    id_col_cache = c
                    break
            if id_col_cache is None or not all(c in cdf.columns for c in EMB_COLS):
                continue
            cdf = cdf.with_columns(pl.col(id_col_cache).cast(pl.Utf8).alias("__id"))
            want = set(all_ids) - cached.keys()
            hits = cdf.filter(pl.col("__id").is_in(want))
            for row in hits.iter_rows(named=True):
                cached[row["__id"]] = [row[c] for c in EMB_COLS]
            if hits.height:
                print(f"  {os.path.basename(cpath)}: {hits.height} hits")
        print(f"  Cache supplied {len(cached)}/{len(all_ids)} embeddings")

    # ---- embed whatever is still missing ----
    need_ids  = [i for i in all_ids if i not in cached]
    need_data = data.filter(pl.col(args.id_col).cast(pl.Utf8).is_in(need_ids))

    if need_ids:
        print(f"\nExtracting {len(need_ids)} embeddings via ESMC...")
        tokenizer = get_esmc_model_tokenizers()
        model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
        model.eval()

        with torch.no_grad():
            for seq_id, sequence in tqdm(
                need_data.select([args.id_col, args.seq_col])
                         .with_columns(pl.col(args.id_col).cast(pl.Utf8))
                         .iter_rows(),
                desc="Processing sequences",
                leave=False,
                total=len(need_data),
            ):
                if not sequence.startswith("M"):
                    sequence = "M" + sequence
                tokens = tokenizer([sequence], padding=False, truncation=False, return_tensors='pt')
                tokens = tokens['input_ids'].to(device)
                output = model(sequence_tokens=tokens)
                embeddings = output.embeddings[0]
                cached[str(seq_id)] = embeddings[1:-1, :].detach().cpu().mean(dim=0).tolist()
    else:
        print("\nAll embeddings satisfied from cache — skipping ESMC.")

    # ---- assemble final dataframe in input row order ----
    embed_rows = {sid: cached[sid] for sid in all_ids if sid in cached}
    embed = pl.DataFrame(embed_rows).transpose(
        include_header=True, header_name=args.id_col
    )
    embed_df = data.with_columns(pl.col(args.id_col).cast(pl.Utf8)).join(
        embed.with_columns(pl.col(args.id_col).cast(pl.Utf8)),
        on=args.id_col,
    )

    embed_df.write_csv(args.output)
    print(f"Saved embeddings to {args.output}")

print(embed_df.shape)
