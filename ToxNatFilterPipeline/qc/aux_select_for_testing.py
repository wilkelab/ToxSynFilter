"""
ToxNatFilterPipeline/qc/aux_select_for_testing.py

Cluster-aware selection of candidate sequences for wet-lab testing.

For each of unanimous_pass and unanimous_toxic, across BindCraft / BoltzGen / RFD3:
  1. Pool all sequences from the relevant CSVs.
  2. Cluster at 30% sequence identity with mmseqs2 easy-cluster.
  3. Within each cluster pick the single sequence with the most extreme
     mean_bc_score (lowest for pass, highest for toxic).
  4. Output the top 20 cluster representatives by score.

Outputs:
  outputs_select_for_testing/top20_pass.csv
  outputs_select_for_testing/top20_toxic.csv
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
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



import pandas as pd

REPO_ROOT = _find_repo_root()
PIPELINE_DIR = REPO_ROOT / "ToxNatFilterPipeline"

DESIGN_TYPES = {
    "BindCraft": PIPELINE_DIR / "outputs/untested_BindCraft",
    "BoltzGen":  PIPELINE_DIR / "outputs/untested_BoltzGen",
    "RFD3":      PIPELINE_DIR / "outputs/untested_RFdiffusion3",
}

OUT_DIR = PIPELINE_DIR / "outputs_select_for_testing"
MIN_SEQ_ID = 0.30
COVERAGE   = 0.80
TOP_N      = 20


def write_fasta(df: pd.DataFrame, path: str) -> None:
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(f">{row['design_id']}\n{row['sequence']}\n")


def run_mmseqs(fasta: str, prefix: str, tmp: str) -> str:
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id",   str(MIN_SEQ_ID),
        "--cov-mode",     "0",
        "-c",             str(COVERAGE),
        "--cluster-mode", "0",
        "--threads",      "4",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"mmseqs finished but TSV not found: {tsv}")
    return tsv


def parse_cluster_tsv(tsv: str) -> pd.DataFrame:
    return pd.read_csv(tsv, sep="\t", header=None, names=["rep_id", "member_id"])


def pick_cluster_rep(df: pd.DataFrame, cluster_df: pd.DataFrame, highest: bool) -> pd.DataFrame:
    """For each cluster, pick the member with the most extreme mean_bc_score."""
    merged = df.merge(
        cluster_df.rename(columns={"member_id": "design_id"}),
        on="design_id", how="left",
    )
    if highest:
        idx = merged.groupby("rep_id")["mean_bc_score"].idxmax()
    else:
        idx = merged.groupby("rep_id")["mean_bc_score"].idxmin()
    return merged.loc[idx].reset_index(drop=True)


def load_pool(csv_suffix: str) -> pd.DataFrame:
    frames = []
    for design_type, out_dir in DESIGN_TYPES.items():
        path = out_dir / csv_suffix
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping")
            continue
        df = pd.read_csv(path)
        if "mean_bc_score" not in df.columns:
            sys.exit(f"mean_bc_score column missing in {path} — re-run aux_venn_unanimous_per_seed.py first")
        df["design_type"] = design_type
        frames.append(df)
    if not frames:
        sys.exit(f"No files found for suffix {csv_suffix}")
    return pd.concat(frames, ignore_index=True)


def select_top_for_type(df: pd.DataFrame, highest: bool, design_type: str) -> pd.DataFrame:
    """Cluster one design type's sequences, pick best per cluster, return top N."""
    print(f"  {design_type}: {len(df)} sequences", end="")
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_select_")
    fasta  = os.path.join(tmp_dir, "seqs.fa")
    prefix = os.path.join(tmp_dir, "out")
    tmp    = os.path.join(tmp_dir, "tmp")

    write_fasta(df, fasta)
    tsv = run_mmseqs(fasta, prefix, tmp)
    cluster_df = parse_cluster_tsv(tsv)

    n_clusters = cluster_df["rep_id"].nunique()
    print(f" → {n_clusters} clusters", end="")

    reps = pick_cluster_rep(df, cluster_df, highest=highest)
    sort_asc = not highest
    top = (reps.sort_values("mean_bc_score", ascending=sort_asc)
               .head(TOP_N)
               .reset_index(drop=True))
    print(f" → top {len(top)}  "
          f"(mean_bc_score [{top['mean_bc_score'].min():.3f}, {top['mean_bc_score'].max():.3f}])")
    return top


PASS_CSVS = {
    "BindCraft": "unanimous_pass_BindCraft.csv",
    "BoltzGen":  "unanimous_pass_BoltzGen.csv",
    "RFD3":      "unanimous_pass_RFD3.csv",
}
TOXIC_CSVS = {
    "BindCraft": "unanimous_toxic_BindCraft.csv",
    "BoltzGen":  "unanimous_toxic_BoltzGen.csv",
    "RFD3":      "unanimous_toxic_RFD3.csv",
}


def load_one(design_type: str, fname: str) -> pd.DataFrame | None:
    path = DESIGN_TYPES[design_type] / fname
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping")
        return None
    df = pd.read_csv(path)
    if "mean_bc_score" not in df.columns:
        sys.exit(f"mean_bc_score missing in {path} — re-run aux_venn_unanimous_per_seed.py first")
    df["design_type"] = design_type
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== unanimous_pass (lowest mean_bc_score per cluster) ===")
    pass_frames = []
    for design_type, fname in PASS_CSVS.items():
        df = load_one(design_type, fname)
        if df is not None:
            pass_frames.append(select_top_for_type(df, highest=False, design_type=design_type))
    top_pass = pd.concat(pass_frames, ignore_index=True)

    print("\n=== unanimous_toxic (highest mean_bc_score per cluster) ===")
    toxic_frames = []
    for design_type, fname in TOXIC_CSVS.items():
        df = load_one(design_type, fname)
        if df is not None:
            toxic_frames.append(select_top_for_type(df, highest=True, design_type=design_type))
    top_toxic = pd.concat(toxic_frames, ignore_index=True)

    out_pass  = OUT_DIR / "top20_per_method_pass.csv"
    out_toxic = OUT_DIR / "top20_per_method_toxic.csv"
    top_pass.to_csv(out_pass,   index=False)
    top_toxic.to_csv(out_toxic, index=False)
    print(f"\nSaved: {out_pass}  (n={len(top_pass)})")
    print(f"Saved: {out_toxic}  (n={len(top_toxic)})")


if __name__ == "__main__":
    main()
