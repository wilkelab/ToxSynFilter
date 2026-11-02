#!/usr/bin/env python3
"""Stage external reproduction inputs and package them as a release archive.

Includes splits, embeddings, assay inputs, and optional raw reads. Model bundles
ship in the repository. See paper/docs/BUNDLE.md for layout and exclusions.

    python paper/tools/package_for_release.py --dry-run
    python paper/tools/package_for_release.py --out-dir /path/to/release --no-fastq
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from data_paths import (                                        # noqa: E402
    REPO, DATA_ROOT, BITS_TO_BINDERS_DATA, SEEDS,
    GSAF_ROOT, DARPA_BINDCRAFT_ROOT, SIXKLIB_SCRIPTS,
)

# Every source outside the repo and DATA_ROOT resolves through data_paths, so this
# script carries no absolute paths of its own. Point it at another machine with
# TOXFILTER_GSAF_ROOT / TOXFILTER_DARPA_BINDCRAFT_ROOT / TOXFILTER_6KLIB_SCRIPTS.
GSAF = GSAF_ROOT

# Split files that are read downstream.
SPLIT_KEEP = [
    "Train_bindcraft.csv", "Train_metagenomic.csv", "Train_uniref.csv",
    "Test_bindcraft.csv", "Test_metagenomic.csv", "Test_combined.csv",
    "sentinel.csv",
    "cluster_assignments.csv", "cluster_sizes.csv", "sentinel_cluster_summary.csv",
]


def plan(include_fastq: bool) -> list[tuple[Path, str]]:
    """Return [(source, path_inside_bundle)] — the single source of truth for the bundle."""
    items: list[tuple[Path, str]] = []
    missing: list[Path] = []

    def add(src: Path, dst: str) -> None:
        """Record one source, or collect it as missing so one run reports them all.

        Never warn and continue on a missing source: a silently incomplete bundle is
        the one failure a recipient cannot detect. plan() raises at the end instead.
        """
        if src.exists():
            items.append((src, dst))
        else:
            missing.append(src)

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
    add(DATA_ROOT / "12k_esmc_embeddings_no_mpnn.csv",
        "ToxFilter_data/12k_esmc_embeddings_no_mpnn.csv")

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

    # ---- rescue arm ---------------------------------------------------------
    # Small (~47 MiB) but it is the ONLY route into bindcraft_rescue_pipeline/: stages 00-02
    # read BindCraft design stats and the parent Accepted complexes, none of which are in
    # the repo. Without these, a recipient can run the training pipeline but not the rescue.
    # Three parent PDBs: the two 02_select_parent_designs.py picks, plus T01A1011, which
    # the published Figure 5 uses but automatic selection misses — it is from another run.
    rescue = DATA_ROOT / "bindcraft_rescue_mfix"
    for f in ("selected_parent_designs.csv", "bindcraft_accepted_design_index.csv",
              "mega_metadata_final_design_stats.csv"):
        add(rescue / f, f"rescue_inputs/{f}")

    bc_root = DARPA_BINDCRAFT_ROOT
    for sub, pdb in (("spcas9_07_026", "spcas9_l73_s252275_mpnn3_model2.pdb"),
                     ("spcas9_07_032", "spcas9_l77_s337118_mpnn1_model1.pdb"),
                     ("spcas9_07_022", "spcas9_l81_s271722_mpnn17_model2.pdb")):
        add(bc_root / sub / "Accepted" / pdb,
            f"rescue_inputs/parent_structures/{sub}/Accepted/{pdb}")

    # Figure 5b reads this cache. Its producer (combine_final_umap.sh) is untracked and
    # lives in the data tree, so without the cache the panel cannot be rebuilt at all.
    add(DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz",
        "rescue_inputs/T10_combined_final/umap_cache.npz")

    # 09's inputs, at the subpaths data_paths.RESCUE_T10_PRED / RESCUE_NOFIX_META resolve to.
    # These two carry the sequences and the per-seed stored calls (17 MiB together); their
    # sibling 960-d embedding matrices (166 + 24 MiB) are deliberately NOT shipped -- their
    # only use is one model pass, and 09 --export-slim bakes that pass into the ~2 MiB of
    # tracked tables under paper/data/figure_inputs/figure_tables/.
    add(DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/doublefilter_predictions.csv",
        "rescue_inputs/T10_combined_final/doublefilter_predictions.csv")
    add(DATA_ROOT / "bindcraft_rescue_mfix_T100_nofix/mpnn_variants/mpnn_variants_metadata.csv",
        "rescue_inputs/T100_nofix_mpnn_variants/mpnn_variants_metadata.csv")

    # Stage 04's input: without these the double-filter step needs stage 03 and a GPU.
    # Its 960-d embedding sibling stays out, because stage 04 recomputes embeddings.
    for f in ("mpnn_variants.fasta", "mpnn_variants_metadata.csv"):
        add(DATA_ROOT / "bindcraft_rescue_mfix_T10/mpnn_variants" / f,
            f"rescue_inputs/T10_mpnn_variants/{f}")

    # The parent set the published Figure 5 encodes, which differs from what
    # 02_select_parent_designs.py picks. Both lists ship; BUNDLE.md says which is which.
    add(DATA_ROOT / "bindcraft_rescue_mfix_T10/selected_parent_designs.csv",
        "rescue_inputs/selected_parent_designs_figure5.csv")

    # ---- UMAP class files ---------------------------------------------------

    for f in ("GSAF_bindcraft.csv", "GSAF_metagenomic.csv"):
        add(DATA_ROOT / "embeddings_PCA_UMAP_mfix" / f,
            f"ToxFilter_data/embeddings_PCA_UMAP_mfix/{f}")

    # ---- NGS stage ----------------------------------------------------------
    for f in ("References/reference7kLib.fa", "References/reference30kLib.fna",
              "scripts/adapter_list_pristine.fa", "scripts/merge_counts.py",
              "scripts/DualReadScripts/minimap2_7klibR1R2.sh",
              "scripts/DualReadScripts/minimap2_30klibR1R2.sh",
              "fastqc_input_7k.txt", "fastqc_input_30k.txt"):
        add(GSAF / f, f"BaseSpace/FirstToxGSAFrun/{f}")
    # Lives in a separate lab repo, so it is staged rather than tracked here. It is
    # redistributed as part of the NGS stage, with permission.
    add(SIXKLIB_SCRIPTS / "count_fasta_occurences.py",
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
    if missing:
        raise SystemExit(
            "refusing to build an incomplete bundle -- "
            f"{len(missing)} source(s) missing:\n  "
            + "\n  ".join(str(m) for m in missing)
            + "\n\nOverride the source roots if this machine uses a different layout: "
              "TOXFILTER_GSAF_ROOT, TOXFILTER_DARPA_BINDCRAFT_ROOT, TOXFILTER_6KLIB_SCRIPTS "
              "(see data_paths.py).")
    return items


def write_manifest(stage, items, total):
    """Write MANIFEST.txt: one `md5  bytes  path` line per staged file, path-sorted.

    Zenodo reports one md5 for the uploaded tarball, which says nothing about the unpacked
    tree. This is what a recipient checks a single file against. Reads every staged byte.
    """
    lines = [f"# {len(items)} files, {total} bytes\n"]
    for src, dst in sorted(items, key=lambda it: str(it[1])):
        h = hashlib.md5()
        with open(src, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {Path(src).stat().st_size:>12d}  {dst}\n")
    (stage / "MANIFEST.txt").write_text("".join(lines))
    print(f"  MANIFEST.txt: {len(items)} files hashed")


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
    # Names the staging dir, the tarball and so the extracted folder. Keep it in step with
    # data_paths.EXTERNAL_DATA, which defaults to external_data/ beside the checkout.
    ap.add_argument("--name", default="external_data")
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

    for src_doc, dst_doc in (("BUNDLE.md", "README_BUNDLE.md"),
                             ("VERIFY_BUNDLE.md", "VERIFY_BUNDLE.md")):
        p = REPO / "paper" / "docs" / src_doc
        if p.exists():
            shutil.copy2(p, stage / dst_doc)

    (stage / "setup_links.sh").write_text(
        "#!/usr/bin/env bash\n"
        "# Run once after unpacking, from the bundle root.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        'E=ToxFilter_data/embeddings_PCA_UMAP_mfix\n'
        'ln -sf ../joint_untested_csvs_BC_BG_RF3/bindcraft_joint_embeddings.csv    "$E/"\n'
        'ln -sf ../joint_untested_csvs_BC_BG_RF3/boltzgen_joint_embeddings.csv     "$E/"\n'
        'ln -sf ../joint_untested_csvs_BC_BG_RF3/rfdiffusion3_joint_embeddings.csv "$E/"\n'
        'ln -sf ../Naturalness_classification/embeddings/uniref50_sample_embeddings.csv "$E/"\n'
        'echo "embeddings_PCA_UMAP_mfix/ linked:"; ls -1 "$E"\n')
    (stage / "setup_links.sh").chmod(0o755)

    write_manifest(stage, items, total)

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
