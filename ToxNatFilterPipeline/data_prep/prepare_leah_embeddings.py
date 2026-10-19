"""Build the Leah 12k CAR-T embeddings and split them by MPNN use.

Uses --prepend-m never: these binders were internal fusion domains without an
added start Met. Joins the committed data_refs/12k_mpnn_used_map.csv on global_id.
Writes 12k_esmc_embeddings.csv and its _mpnn/_no_mpnn subsets under --out-dir.
Replaces existing outputs; device-dependent precision can change embeddings.
See PROVENANCE.md for the historical inputs used in the published figures.

    python prepare_leah_embeddings.py --device cpu --out-dir /tmp/leah_embeddings
"""

import argparse
import subprocess
import sys
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import polars as pl

HERE          = Path(__file__).resolve().parent
EMBED_SCRIPT  = _REPO / "ToxNatFilterPipeline" / "data_prep" / "embed_sequences.py"
MPNN_MAP_CSV  = _REPO / "ToxNatFilterPipeline" / "data_refs" / "12k_mpnn_used_map.csv"

sys.path.insert(0, str(_REPO))
from data_paths import DATA_ROOT, LEAH_MPNN_EMBEDDINGS, LEAH_RESULTS  # noqa: E402

SOURCE_CSV = LEAH_RESULTS

# Derive basenames from the paths used by downstream inference scripts.
MPNN_NAME     = LEAH_MPNN_EMBEDDINGS.name                       # 12k_esmc_embeddings_mpnn.csv
COMBINED_NAME = MPNN_NAME.replace("_mpnn.csv", ".csv")          # 12k_esmc_embeddings.csv
NO_MPNN_NAME  = MPNN_NAME.replace("_mpnn.csv", "_no_mpnn.csv")  # ..._no_mpnn.csv

ID_COL    = "global_id"
SEQ_COL   = "sequence"
LABEL_COL = "leah_12k_detected"
SPLIT_COL = "mpnn_used"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=SOURCE_CSV)
    p.add_argument("--out-dir", type=Path, default=DATA_ROOT)
    p.add_argument("--device", default="cuda:1", help="cuda:N or cpu")
    p.add_argument("--prepend-m", default="never", choices=["auto", "always", "never"],
                   help="M-prepend policy (default never — see docstring rationale)")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing embedding CSVs in --out-dir")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    combined = args.out_dir / COMBINED_NAME

    # --out-dir defaults to DATA_ROOT, where these three CSVs are ~140 MiB of external
    # input that data_paths hands to stages 04/04b. They are not in git, so an accidental
    # rewrite is not recoverable -- require --force rather than clobbering silently.
    existing = [p for p in (combined, args.out_dir / MPNN_NAME, args.out_dir / NO_MPNN_NAME)
                if p.exists()]
    if existing and not args.force:
        raise SystemExit(
            "refusing to overwrite existing embeddings (pass --force, or use --out-dir):\n  "
            + "\n  ".join(str(p) for p in existing))

    # ── Step 1: embed all 12k via embed_sequences.py (carry mpnn_used through) ──
    cmd = [
        sys.executable, str(EMBED_SCRIPT),
        "--input",     str(args.source),
        "--output",    str(combined),
        "--id",        ID_COL,
        "--seq",       SEQ_COL,
        "--label",     LABEL_COL,
        "--prepend-m", args.prepend_m,
        "--device",    args.device,
    ]
    print(f"[1/3] Embedding {args.source.name} → {combined.name}  (prepend-m={args.prepend_m})")
    subprocess.run(cmd, check=True)

    # ── Step 2: join mpnn_used from the committed mapping ──
    print(f"[2/3] Joining {SPLIT_COL} from {MPNN_MAP_CSV.name} ...")
    df = pl.read_csv(combined)
    mpnn_map = pl.read_csv(MPNN_MAP_CSV)
    df = df.join(mpnn_map, on=ID_COL, how="left")
    n_missing = df.filter(pl.col(SPLIT_COL).is_null()).height
    if n_missing:
        raise RuntimeError(f"{n_missing} rows have no {SPLIT_COL} mapping — check global_id alignment.")
    df.write_csv(combined)   # rewrite combined with the mpnn_used column included

    # ── Step 3: split by mpnn_used ──
    print(f"[3/3] Splitting by {SPLIT_COL} ...")
    mpnn    = df.filter(pl.col(SPLIT_COL) == True)   # noqa: E712
    no_mpnn = df.filter(pl.col(SPLIT_COL) == False)  # noqa: E712

    mpnn_path    = args.out_dir / MPNN_NAME
    no_mpnn_path = args.out_dir / NO_MPNN_NAME
    mpnn.write_csv(mpnn_path)
    no_mpnn.write_csv(no_mpnn_path)

    print(f"  Combined: {len(df):,} → {combined}")
    print(f"  mpnn:     {len(mpnn):,} → {mpnn_path}")
    print(f"  no_mpnn:  {len(no_mpnn):,} → {no_mpnn_path}")
    print("Done.")


if __name__ == "__main__":
    main()
