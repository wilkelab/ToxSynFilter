#!/usr/bin/env python3
"""Stage external reproduction inputs and package them as a release archive.

Includes splits, embeddings, assay inputs, and optional raw reads. Model bundles
ship in the repository. See docs/BUNDLE.md for layout and exclusions.

    python tools/package_for_release.py --dry-run
    python tools/package_for_release.py --out-dir /path/to/release --no-fastq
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
    # Both CAR-T arms. _mpnn (108 MiB) is stage 04/04b's input; _no_mpnn (34 MiB) is the
    # control arm, read by tools/natfilter_rule_sensitivity.py and the only input to the two
    # leah_no_mpnn supplementals -- it was missing while the mpnn arm shipped twice.
    # 12k_mpnn_global_id_sequence_embeddings.csv was the second copy (182 MiB): same 9,156
    # global_ids, but the always-prepend-M sequences the M-fix retired (rel L2 0.105 from
    # _mpnn), and nothing in the repo produces or reads it. Dropped 2026-10-19.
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
    # The parent PDBs are the two designs 02_select_parent_designs.py picks (T01A1279 /
    # T01A1470 -> spcas9_l73_s252275_mpnn3, spcas9_l77_s337118_mpnn1).
    rescue = DATA_ROOT / "bindcraft_rescue_mfix"
    for f in ("selected_parent_designs.csv", "bindcraft_accepted_design_index.csv",
              "mega_metadata_final_design_stats.csv"):
        add(rescue / f, f"rescue_inputs/{f}")

    bc_root = Path("/stor/work/Ellington/DougC/DARPA-RIDDL/03_Anti-CRISPRs/BindCraft/SpCas9")
    for sub, pdb in (("spcas9_07_026", "spcas9_l73_s252275_mpnn3_model2.pdb"),
                     ("spcas9_07_032", "spcas9_l77_s337118_mpnn1_model1.pdb")):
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
    # tracked tables under ToxNatFilterPipeline/outputs/figure_tables/.
    add(DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/doublefilter_predictions.csv",
        "rescue_inputs/T10_combined_final/doublefilter_predictions.csv")
    add(DATA_ROOT / "bindcraft_rescue_mfix_T100_nofix/mpnn_variants/mpnn_variants_metadata.csv",
        "rescue_inputs/T100_nofix_mpnn_variants/mpnn_variants_metadata.csv")

    # ---- UMAP class files ---------------------------------------------------
    # embeddings_PCA_UMAP_mfix/ has four consumers: PlotEmbeddingsPCA_UMAP.py (Fig 4a),
    # 07_plot_rescue_umap.py (Fig 5b), 02_train_natfilter_5class.py and
    # umap_neighbors_sweep.py. Four of its six entries are symlinks to files already in the
    # bundle, so only these two are new; setup_links.sh recreates the links on unpack.
    for f in ("GSAF_bindcraft.csv", "GSAF_metagenomic.csv"):
        add(DATA_ROOT / "embeddings_PCA_UMAP_mfix" / f,
            f"ToxFilter_data/embeddings_PCA_UMAP_mfix/{f}")

    # ---- supplemental tox-score distribution --------------------------------
    # plot_tox_score_dist.R reads these two from the archive; 74 KB, and without them that
    # supplemental panel has no input.
    arch = Path("/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804")
    for sub in ("bhcas12b_predictions", "lbcas12a_predictions"):
        add(arch / sub / "predictions_per_seed.csv",
            f"supplemental/{sub}/predictions_per_seed.csv")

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

    for src_doc, dst_doc in (("BUNDLE.md", "README_BUNDLE.md"),
                             ("VERIFY_BUNDLE.md", "VERIFY_BUNDLE.md")):
        p = REPO / "docs" / src_doc
        if p.exists():
            shutil.copy2(p, stage / dst_doc)

    # embeddings_PCA_UMAP_mfix/ needs four symlinks back into files the bundle already
    # carries once. Writing them at unpack time keeps the archive from storing 1.1 GB of
    # duplicate content, and keeps the directory looking exactly as the scripts expect.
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
