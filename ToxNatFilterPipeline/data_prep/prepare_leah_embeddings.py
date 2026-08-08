"""
ToxNatFilterPipeline/data_prep/prepare_leah_embeddings.py

Reproduces the Leah 12k ESMC embedding CSVs consumed by 04_predict_leah.py
(no_mpnn) and 04b_predict_leah_double_filter.py (mpnn).

Provenance / why --prepend-m never:
  The Leah 12k library is a CAR-T / cytotoxicity screen (bits-to-binders project),
  NOT the GSAF E. coli depletion assay. Each 80-aa designed binder was cloned as an
  INTERNAL fusion domain — "between the CD8α leader sequence and the Whitlow 218
  linker" — via Twist oligo-pool cloning. The translation start Met sits on the CD8α
  leader far upstream; the binder's N-terminus is preceded by CD8α leader residues,
  NOT a prepended Met. So the binder sequences are embedded AS-IS (no M prepend).
  This differs from the BindCraft GSAF training data, where the binder was the
  expressed protein and cloning added an N-terminal Met (--prepend-m always there).
  Cross-assay representation difference is acknowledged in the methods.

Source (external working dir, not in this repo):
  /home/dhc837/bits-to-binders/data/12k_all_results.csv
  Columns used: global_id, sequence, leah_12k_detected

mpnn_used provenance:
  mpnn_used is a derived bits-to-binders annotation NOT present in the source CSV
  (it was computed in an external notebook). To keep this repo self-contained, the
  stable global_id → mpnn_used mapping is committed at
  data_refs/12k_mpnn_used_map.csv (9,156 True / 2,844 False) and joined here.

Pipeline:
  1. Embed all 12,000 sequences with embed_sequences.py --prepend-m never.
  2. Join mpnn_used from data_refs/12k_mpnn_used_map.csv on global_id.
  3. Split by mpnn_used → _mpnn.csv (True) / _no_mpnn.csv (False).

Outputs (default --out-dir = DATA_ROOT). Basenames are derived from
data_paths.LEAH_MPNN_EMBEDDINGS, so they always match what 04_predict_leah.py reads:
  12k_esmc_embeddings.csv          — all 12,000
  12k_esmc_embeddings_mpnn.csv     — mpnn_used == True   <- LEAH_MPNN_EMBEDDINGS, Fig 5b/5b
  12k_esmc_embeddings_no_mpnn.csv  — mpnn_used == False

WARNING — re-running this OVERWRITES the file Fig 5b/5b is built on. The current
12k_esmc_embeddings_mpnn.csv dates from 2026-04-27 and was verified consistent with
--prepend-m never (9,156 rows; 1,441 M-initial, only 21 MM — an always-prepend run would
show ~9,156 M-initial and ~1,441 MM). Re-embedding needs the GPU env and will not be
bit-identical to it. Only run this if you intend to replace those inputs.

Note: 12k_mpnn_global_id_sequence_embeddings.csv (LEAH_GLOBALID_EMBEDDINGS, Fig 5d) is
NOT produced here — it has no generator in this repo.

GPU note: embedding runs via .venv_cuda (ESMC on GPU). The split is CPU/polars.

Usage:
    python prepare_leah_embeddings.py --device cuda:1
    python prepare_leah_embeddings.py --device cpu --out-dir /tmp/leah_test
"""

import argparse
import subprocess
import sys
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



import polars as pl

HERE          = Path(__file__).resolve().parent
EMBED_SCRIPT  = _find_repo_root() / "ToxNatFilterPipeline" / "data_prep" / "embed_sequences.py"
MPNN_MAP_CSV  = _find_repo_root() / "ToxNatFilterPipeline" / "data_refs" / "12k_mpnn_used_map.csv"

sys.path.insert(0, str(_find_repo_root()))
from data_paths import DATA_ROOT, LEAH_MPNN_EMBEDDINGS, LEAH_RESULTS  # noqa: E402

SOURCE_CSV = LEAH_RESULTS

# Output basenames are DERIVED from data_paths so this generator and the scripts that read
# its output cannot drift apart. They had: this script wrote
# 12k_esmc_embeddings_mfix{,_mpnn,_no_mpnn}.csv, which NOTHING reads, while
# 04_predict_leah.py reads LEAH_MPNN_EMBEDDINGS (12k_esmc_embeddings_mpnn.csv). Re-running
# it therefore refreshed nothing — silently, because both names look equally plausible.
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
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    combined = args.out_dir / COMBINED_NAME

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
