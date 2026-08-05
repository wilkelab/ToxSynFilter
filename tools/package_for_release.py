#!/usr/bin/env python3
"""
package_for_release.py — build the Box bundle: everything a third party needs, nothing else.

The repo is self-contained for CODE but not for DATA. Splits, embeddings, the consolidated
table and the raw reads all live outside the checkout. This assembles exactly the external
pieces, under directory names that match what the scripts expect, and tars them up.

Layout produced (unpack anywhere, then export two variables):

    toxfilter_bundle/
      README_BUNDLE.md
      ToxFilter_data/                  -> export TOXFILTER_DATA_ROOT=<...>/ToxFilter_data
      bits_to_binders_data/            -> export BITS_TO_BINDERS_DATA=<...>/bits_to_binders_data
      BaseSpace/FirstToxGSAFrun/       NGS stage: references, scripts, sample lists
      raw_fastq/<sample>/              the 30 raw paired-end FASTQ, original dir names

WHAT IS DELIBERATELY LEFT OUT, and why
  - train.csv / test.csv / Test_uniref.csv from every splits dir. Written by
    00_cluster_and_split.py and read by NOTHING (verified by grep across the repo).
    1.14 GB per seed, 5.7 GB over the five.
  - embeddings_PCA_UMAP_mfix/. Its class files are Train_<src>.csv + Test_<src>.csv
    concatenated -- regenerable from the splits that are in the bundle. 1.06 GB.
  - Everything under a BaseSpace sample's Trimmed_data/ (trimmed FASTQ, BAM/BAI, QC).
    Regenerable by re-running the NGS scripts. ~24 GB.
  - outputs_model_training_0611/ (18 GB). Regenerable; the trained models ship in the repo.

Usage
-----
    python tools/package_for_release.py --dry-run              # manifest + sizes only
    python tools/package_for_release.py --out-dir /path        # stage + tar.gz
    python tools/package_for_release.py --out-dir /path --no-fastq   # skip the 6.7 GB of reads
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data_paths import DATA_ROOT, BITS_TO_BINDERS_DATA, SEEDS  # noqa: E402

GSAF = Path("/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun")

# Split files that are actually READ downstream. Verified against every .py/.R in the repo:
# train.csv, test.csv and Test_uniref.csv are produced by 00_cluster_and_split.py:345-353
# and never opened again, so they are omitted.
SPLIT_KEEP = [
    "Train_bindcraft.csv", "Train_metagenomic.csv", "Train_uniref.csv",
    "Test_bindcraft.csv", "Test_metagenomic.csv", "Test_combined.csv",
    "sentinel.csv",
    # tiny, and they are the only record of how the homology split was drawn
    "cluster_assignments.csv", "cluster_sizes.csv", "sentinel_cluster_summary.csv",
]


def plan(include_fastq: bool) -> list[tuple[Path, str]]:
    """Return [(source, path_inside_bundle)] — the single source of truth for the bundle."""
    items: list[tuple[Path, str]] = []

    def add(src: Path, dst: str) -> None:
        if src.exists():
            items.append((src, dst))
        else:
            print(f"  WARNING missing, skipped: {src}", file=sys.stderr)

    # ---- external data root -------------------------------------------------
    add(DATA_ROOT / "MMseqs2_output/df_original_mfix0603.csv",
        "ToxFilter_data/MMseqs2_output/df_original_mfix0603.csv")
    add(DATA_ROOT / "MMseqs2_output/combined_labeled_mfix0603.csv",
        "ToxFilter_data/MMseqs2_output/combined_labeled_mfix0603.csv")
    add(DATA_ROOT / "Naturalness_classification/embeddings/uniref50_sample_embeddings.csv",
        "ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv")
    add(DATA_ROOT / "Property_analysis/raw/uniref50_sample.fasta",
        "ToxFilter_data/Property_analysis/raw/uniref50_sample.fasta")
    add(DATA_ROOT / "12k_esmc_embeddings_mpnn.csv",
        "ToxFilter_data/12k_esmc_embeddings_mpnn.csv")
    add(DATA_ROOT / "12k_mpnn_global_id_sequence_embeddings.csv",
        "ToxFilter_data/12k_mpnn_global_id_sequence_embeddings.csv")

    for s in SEEDS:
        for f in SPLIT_KEEP:
            add(DATA_ROOT / f"splits_mfix0611_seed{s}" / f,
                f"ToxFilter_data/splits_mfix0611_seed{s}/{f}")

    joint = DATA_ROOT / "joint_untested_csvs_BC_BG_RF3"
    if joint.is_dir():
        for f in sorted(joint.iterdir()):
            if f.is_file() and f.name.endswith("_joint_embeddings.csv"):
                add(f, f"ToxFilter_data/joint_untested_csvs_BC_BG_RF3/{f.name}")

    add(BITS_TO_BINDERS_DATA / "12k_all_results.csv",
        "bits_to_binders_data/12k_all_results.csv")

    # ---- NGS stage ----------------------------------------------------------
    for f in ("References/reference7kLib.fa", "References/reference30kLib.fna",
              "scripts/adapter_list_pristine.fa", "scripts/merge_counts.py",
              "scripts/DualReadScripts/minimap2_7klibR1R2.sh",
              "scripts/DualReadScripts/minimap2_30klibR1R2.sh",
              "fastqc_input_7k.txt", "fastqc_input_30k.txt"):
        add(GSAF / f, f"BaseSpace/FirstToxGSAFrun/{f}")
    add(Path("/stor/work/Ellington/DougC/6klib/scripts/count_fasta_occurences.py"),
        "BaseSpace/FirstToxGSAFrun/scripts/count_fasta_occurences.py")

    # ---- raw reads ----------------------------------------------------------
    if include_fastq:
        for lib in ("7k", "30k"):
            lst = GSAF / f"fastqc_input_{lib}.txt"
            if not lst.exists():
                continue
            for line in lst.read_text().splitlines():
                d = Path(line.strip())
                if not d.is_dir():
                    continue
                for fq in sorted(d.glob("*.fastq.gz")):        # top level only: raw, not Trimmed_data/
                    add(fq, f"raw_fastq/{d.name}/{fq.name}")
    return items


def human(n: int) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}"
        n /= 1024
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=None, help="where to stage and write the tarball")
    ap.add_argument("--name", default="toxfilter_bundle")
    ap.add_argument("--dry-run", action="store_true", help="print the manifest and sizes, write nothing")
    ap.add_argument("--no-fastq", action="store_true", help="omit the 6.7 GB of raw reads")
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args()

    items = plan(include_fastq=not args.no_fastq)
    total = sum(s.stat().st_size for s, _ in items)

    groups: dict[str, list[int]] = {}
    for s, d in items:
        groups.setdefault(d.split("/")[0], []).append(s.stat().st_size)
    print(f"\n{'component':34s} {'files':>7s} {'size':>12s}")
    for g, sizes in sorted(groups.items()):
        print(f"  {g:32s} {len(sizes):7d} {human(sum(sizes)):>12s}")
    print(f"  {'TOTAL (uncompressed)':32s} {len(items):7d} {human(total):>12s}\n")

    if args.dry_run:
        print("Dry run — nothing written.")
        return 0
    if args.out_dir is None:
        print("ERROR: --out-dir is required unless --dry-run", file=sys.stderr)
        return 2

    # Stage as symlinks so nothing is copied twice; tar dereferences them (-h).
    stage = args.out_dir / args.name
    if stage.exists():
        shutil.rmtree(stage)
    for src, dst in items:
        p = stage / dst
        p.parent.mkdir(parents=True, exist_ok=True)
        p.symlink_to(src)

    readme = REPO / "docs" / "BUNDLE.md"
    if readme.exists():
        shutil.copy2(readme, stage / "README_BUNDLE.md")

    tarball = args.out_dir / f"{args.name}.tar.gz"
    compressor = "pigz" if shutil.which("pigz") else "gzip"
    cmd = ["tar", "-C", str(args.out_dir), "-chf", str(tarball),
           "-I", f"{compressor} -p {args.threads}" if compressor == "pigz" else compressor,
           args.name]
    print(f"Creating {tarball}\n  {' '.join(cmd)}\n")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print("ERROR: tar failed", file=sys.stderr)
        return rc

    size = tarball.stat().st_size
    print(f"\nDone.  {tarball}")
    print(f"  uncompressed : {human(total)}")
    print(f"  tar.gz       : {human(size)}   ({100*size/total:.0f}% of original)")
    shutil.rmtree(stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
