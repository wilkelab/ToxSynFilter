# PROVENANCE.md — the complete input → output record

What `FIGURES.md` does for *figures*, this file does for the *whole pipeline*: every stage from
raw Illumina FASTQ to the trained models, manuscript panels and wet-lab order list, with the
exact file that goes in and the exact file that comes out.

**Scope note.** `FIGURES.md` answers "what made this plot". This file answers "what would I have
to possess, and run, in what order, to rebuild everything from the sequencer".

Initially compiled 2026-08-04; current paths and claims refreshed after the 2026-09-07 audit.
Claims marked **[V]** record execution/checksums at the stated historical date, not a fresh
full-pipeline rerun; **[R]** denotes source inspection. The audit's status tracker and
evidence report are local working notes and are deliberately not versioned.

---

## Part 1 — The chain

```mermaid
flowchart TD
    subgraph EXT["STAGE 0 · NGS — OUTSIDE THE REPO (BaseSpace)"]
        FQ["Raw FASTQ (Illumina BCLConvert)<br/>JA26147-499729338/BCLConvert_05_01_2026.../<br/>Doug_{7k,30k}_T#M#R#-ds.&lt;hash&gt;/*_R{1,2}_*.fastq.gz"]
        REF["References/<br/>reference7kLib.fa (BindCraft)<br/>reference30kLib.fna (metagenomic)<br/>+ .mmi indexes"]
        ADP["scripts/adapter_list_pristine.fa"]
        MM["scripts/DualReadScripts/<br/><b>minimap2_7klibR1R2.sh</b><br/><b>minimap2_30klibR1R2.sh</b><br/>cutadapt → minimap2 -ax sr → samtools → count_fasta_occurences.py"]
        CNT["&lt;SAMPLE&gt;_R1R2_read_id_counts.csv<br/>(ID, Sequence, Count) × 15 samples per library"]
        FQ --> MM
        REF --> MM
        ADP --> MM
        MM --> CNT
    end

    CNT -->|"plain copy, md5-identical"| GS["R_scripts/Deseq2_pipeline/<br/>GSAF_data_7k/ · GSAF_data_30k/<br/>15 CSVs each"]
    CNT -->|"merge_counts.py over T0M1 only"| MG["data/merged_7k_BindCraft_counts.csv<br/>data/merged_30k_metagenomic_counts.csv"]

    GS --> DS["<b>DESEQ2_pipeline_080426_7k.R</b><br/><b>DESEQ2_pipeline_080426_30k.R</b><br/>DESeq2, ~replicate+group, poscounts, apeglm"]
    DS --> DSO["deseq2_results_GSAF_{7k,30k}/&lt;stamp&gt;/<br/>T2_M1_vs_M2_DESeq2_shrunken.csv + 3 more contrasts"]
    DSO -->|"promote_deseq2_labels.py; provenance written only on copy"| LAB["data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv<br/>data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv<br/><b>THE LABELS</b>"]

    MG --> PD["R_scripts/PlotDistribution.R<br/>(read-count distribution panels)"]

    LAB --> C0["ToxNatFilterPipeline/data_prep/00_consolidate_data.py<br/>+ reference FASTAs → translate → label"]
    C0 --> EMB["embed_sequences.py (ESMC, GPU)"]
    EMB --> DFO["ToxFilter_data/MMseqs2_output/<br/>df_original_mfix0603.csv (437 MB)<br/>ID, Protein_Sequence, label, column_0..959"]

    UNI["uniref50_sample_embeddings.csv<br/>tools/embed_all.sh --run uniref<br/>(recovered FASTA + embed_sequences.py)"] --> C1
    DFO --> C1["00_cluster_and_split.py<br/>MMseqs2 cluster + sentinel holdout + 80/20"]
    C1 --> SPL["ToxFilter_data/splits_mfix0611_seed&lt;S&gt;/<br/>train/test/sentinel CSVs × 5 seeds (5132026–5132030)"]

    SPL --> T1["01_train_toxfilter.py<br/>PCA → selected classifier; BC P75 / META MCC"]
    SPL --> T2["02_train_natfilter.py<br/>PCA20 → 3-class"]
    T1 --> M1["models/mfix0611/seed_&lt;S&gt;/<br/>AP-based_BC/toxfilter_bc_pca&lt;N&gt;_oof.pkl<br/>AP-based_META/toxfilter_meta_pca300_oof.pkl"]
    T2 --> M2["models/mfix0611/seed_&lt;S&gt;/natfilter_pca20.pkl"]

    M1 --> INF["03_combined_inference.py · 01b_crosscheck · 04/04b (CAR-T) · 05 (untested)"]
    M2 --> INF
    INF --> OUT["ToxNatFilterPipeline/outputs_model_training_0611/ (18 GB)<br/>outputs/untested_* · outputs/unanimous_tox_BC_GSAF"]

    SPL --> P2C["aux_compute_PCA_embeddings.py<br/>(compute only → pca_coords.csv)"]
    P2C --> P2R["R_scripts/plot_Fig2_PCA.R<br/>(ggplot2 + patchwork → Fig 2b)"]

    OUT --> F["figures/ · ToxNatFilterPipeline/ · PropertyAnalysis/<br/>manuscript panels"]
    OUT --> R6["06_filter_unanimous_toxic_bindcraft.py<br/>→ removed_unanimous_toxic.csv"]
    R6 --> SEL["automatic parents T01A1279 / T01A1470"]
    SEL --> EXP["published experiment: T01A1011 / T01A1470<br/>separate T01A1011 run; selection rationale unrecorded"]
    EXP --> RES["bindcraft_rescue_pipeline/ 00→09<br/>SolubleMPNN → double filter → AF2 → Fig 6"]
    OUT --> ORD["validation/order_list/<br/>collated_order_list_draft_0710_26_NT_v3.xlsx"]

    style UNI fill:#eef,stroke:#66c
    style LAB fill:#dfd,stroke:#0a0
    style MM fill:#eef,stroke:#66c
```

**Driver for the middle of the chain:** `ToxNatFilterPipeline/orchestrate_seed_sensitivity.py`
runs 00_cluster_and_split → 01 → 02 → 01b → 03 → 04 → 04b per seed. There is **no** orchestration
covering the complete upstream/downstream chain. Individual scripts and notebooks provide
other branches, including `PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb`;
there is no single command here that rebuilds every stage from FASTQ.

---

## Part 2 — Stage-by-stage record

### Stage 0 · NGS → read counts (external, `/stor/work/Ellington/DougC/BaseSpace/`)

| | |
|---|---|
| **Producer** | `FirstToxGSAFrun/scripts/DualReadScripts/minimap2_7klibR1R2.sh` and `minimap2_30klibR1R2.sh` |
| **Raw input** | `JA26147-499729338/BCLConvert_05_01_2026_12_33_19Z-921177266/Doug_{7k,30k}_T#M#R#-ds.<hash>/*_R{1,2}_*.fastq.gz` |
| **Sample list** | `FirstToxGSAFrun/fastqc_input_{7k,30k}.txt` (one absolute sample dir per line) |
| **Reference** | `References/reference7kLib.fa` / `reference30kLib.fna` (+ `.mmi`, built once by `minimap2 -d`) |
| **Adapters** | `scripts/adapter_list_pristine.fa` |
| **Output** | `<sample>/Trimmed_data/<sample>_R1R2_read_id_counts.csv` |

Exact steps **[R]**, from `minimap2_7klibR1R2.sh:88–150`:

```bash
cutadapt -a file:$ADAPTOR_LIST -A file:$ADAPTOR_LIST \
         -G "CGAATTCATTAAAGAGGAGAAAGGCTGCAGGAGAGAAAATT;max_errors=2" \
         -g "TCGGGCTTTGTTAGCAGCCGGATCAAGTTTTCCTCAGCGGCCGCTTA;max_errors=2" \
         --minimum-length 60 --quality-cutoff 20,20 --discard-untrimmed \
         -o R1_trimmed.fastq.gz -p R2_trimmed.fastq.gz <(zcat R1...) <(zcat R2...)
minimap2 -ax sr --MD -t $THREADS ref.mmi R1_trimmed R2_trimmed \
  | samtools view -b -F 0x800 - | samtools sort -o aligned_sorted.bam
samtools view -b -F 0x900 aligned_sorted.bam > primary.bam       # drop secondary+supplementary
samtools view primary.bam | awk '{print ">"$3"\n"$10}' > R1R2.fa # reference ID becomes FASTA header
python /stor/work/Ellington/DougC/6klib/scripts/count_fasta_occurences.py R1R2.fa out.csv
```

**Filename decoding [R]:** `Doug_7k_T0M1R1-ds.b88c0c74…` is `basename` of the BaseSpace sample
directory — `<GSAF sample name>-ds.<32-hex BaseSpace dataset id>`. The hash is assigned by
Illumina BaseSpace, is **not** a content hash and is **not** reproducible; re-downloading the run
yields different filenames. `_R1R2` is a literal string at line 124 marking that both mates were
used; the four scripts directly in `scripts/` hardcode `_R2` or `_R1` instead and did **not**
produce the repo's CSVs. Sample name = `Doug_{library}_T{timepoint}M{condition}R{replicate}`,
M1 = uninduced control, M2 = induced.

**[V] The repo's 30 count CSVs are byte-identical copies of the BaseSpace outputs** — all 30
md5-checked, 0 mismatches. Spot check: `Doug_7k_T0M1R1-ds.b88c0c74…_R1R2_read_id_counts.csv` =
`5d9a5d8e1f53c7247a3a597ed785db32` in both trees.

**Second branch out of this stage [V]:** `scripts/merge_counts.py` sums `Count` per ID over a
recursive glob and drops the `*` unmapped row, producing `data/merged_{7k,30k}_counts.csv`. These
are **T0M1 (input pool) only**, not the whole run — verified by recomputation:

| File | IDs | Reads | Matches |
|---|---|---|---|
| `merged_7k_BindCraft_counts.csv` | 7,286 | 3,030,132 | **T0M1 exactly** (T1M1 7,321/5,380,458; T2M2 6,537/3,882,694 — no other group matches) |
| `merged_30k_metagenomic_counts.csv` | 28,812 | 10,185,318 | **T0M1 exactly** |

Consumer: `R_scripts/PlotDistribution.R` (the `bc`/`meta` input reads). These pooled-input
counts are separate from the per-sample DESeq2 input.

### Stage 1 · read counts → DESeq2 → the labels

| | |
|---|---|
| **Producer** | `R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426_7k.R` / `_30k.R` |
| **cwd** | **must be `R_scripts/Deseq2_pipeline/`** — `dir_path` is the literal relative string `"GSAF_data_7k"` |
| **Input** | `GSAF_data_{7k,30k}/*_read_id_counts.csv` (15 each, parsed by the `T(\d+)M(\d+)R(\d+)` regex in the filename) |
| **Output** | `deseq2_results_GSAF_{7k,30k}/<YYYYMMDD_HHMMSS>/` |

Settings **[R]**: `DESeqDataSetFromMatrix(design = ~ replicate + group)`, `DESeq(sfType="poscounts")`,
`lfcShrink(type="apeglm")`, `min_row_sum=0`. Four contrasts, all `ref` → `treat`:

| Name | ref | treat | Meaning |
|---|---|---|---|
| `T1_M1_vs_M2` | T1M1 | T1M2 | induction effect, mid timepoint |
| `T2_M1_vs_M2` | T2M1 | T2M2 | **induction effect, final timepoint — this is the label source** |
| `M1_T0_vs_T2` | T0M1 | T2M1 | uninduced drift control |
| `M2_T1_vs_T2` | T1M2 | T2M2 | induced drift |

Per contrast the current scripts write 5 files: `_DESeq2_shrunken.csv`, `_PCA.png`,
`_dispersion.png`, `_scatter.png`, `_volcano.png` (20 per run), plus two run-level
panels added 2026-08-08 — **22 per run**:

| Run-level file | What it is |
|---|---|
| `replicate_scatter_T2.png` | 2×3 grid of log10(normalized + 1) replicate scatters. Rows = `T2M1` / `T2M2`, columns = `R1 vs R2` / `R1 vs R3` / `R2 vs R3`, each annotated with Pearson and Spearman r. Normalized counts come from the fitted `dds` of the `T2_M1_vs_M2` contrast, so the QC panel uses the same size factors as the volcano beside it (an all-sample `DESeqDataSet` would not). |
| `volcano_panel_3.png` | 1×3 volcano overview: `M1_T0_vs_T2`, `T1_M1_vs_M2`, `T2_M1_vs_M2`. **No y cap and no highlighting** — each contrast free-ranges, because a shared hard limit would misrepresent the others (`M1_T0_vs_T2` tops out near 11 while the other two reach ~310). The per-contrast `_volcano.png` files are unchanged: they keep `y_cap = 70`, the off-scale triangles and the gold tested-in-monoculture points. |

`plot_volcano()` now accepts `y_cap = NULL` to mean "no display cap"; the capped path is
untouched. Neither addition changes any DESeq2 result — verified by re-running the 7k
pipeline and `promote_deseq2_labels.py`, which reported `7330 rows / 2032 toxic /
same labels`.

**→ The labels.** `R_scripts/Deseq2_pipeline/promote_deseq2_labels.py` copies the selected
`T2_M1_vs_M2_DESeq2_shrunken.csv` files to `data/T2_M1_vs_M2_DESeq2_shrunken_{7k,30k}.csv`.
Its default compares only; `--force` permits copying when its label comparator detects a change.
An actual copy also writes `data/LABELS_PROVENANCE.json`. Currently that sidecar is absent:
matching toxic-ID sets cause an early return even with `--force`. The comparator also does not
establish equality of all nontoxic IDs or numeric DESeq2 values. Thus the promotion tool exists,
but it does not yet close the historical provenance/comparison gap.

**[V] Reproduction verified 2026-08-04.** Re-running both libraries from the count CSVs reproduces
the committed identities and toxicity calls, with small floating-point differences:

| | 7k | 30k |
|---|---|---|
| IDs | 7,330 / 7,330 shared | 29,957 / 29,957 shared |
| Toxic calls (`padj<0.05 & log2FC<-1`) | 2,032 both | 2,200 both |
| Label agreement | **100.000%** | **100.000%** |
| max abs Δ log2FoldChange | 2.68e-07 | 3.26e-07 |
| max abs Δ padj | 3.73e-09 | 3.45e-08 |

**[V] Induction-dependence control holds.** The uninduced-only contrast `M1_T0_vs_T2` shows
0/935 (7k) and 2/25,154 (30k) depleted, against 2,032/7,316 (27.8%) and 2,200/28,659 (7.7%) for
`T2_M1_vs_M2`. Uninduced populations are stable over ~14 generations while induced populations
deplete — which is exactly the precondition the toxic label requires.

### Stage 2 · labels → embedded table

`ToxNatFilterPipeline/data_prep/00_consolidate_data.py` uses CWD-relative default DESeq2
paths `../data/…`. Run `python data_prep/00_consolidate_data.py` from `ToxNatFilterPipeline/`,
or use this explicit-input command from the repo root:

```bash
python ToxNatFilterPipeline/data_prep/00_consolidate_data.py \
  --bindcraft-deseq data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv \
  --metagenomic-deseq data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv
```

This launches embedding extraction; it is not a figure-only replot.

Reads the two label CSVs + both reference FASTAs; translates DNA→protein (**7k: `force_prepend_m=True`,
i.e. `"ATG"+dna`; 30k: no prepend, native start**); assigns `label`; then shells out to
`embed_sequences.py` (ESMC, `DEVICE="cuda:1"` hardcoded) for the 960-d embeddings.

Writes `ToxFilter_data/MMseqs2_output/combined_labeled_<YYYYMMDD>.csv` then
`df_original_<YYYYMMDD>.csv` (437 MB; `ID, Protein_Sequence, label, column_0..column_959`).
The canonical `df_original_mfix0603.csv` is **a manual rename** of `df_original_20260603.csv` —
a new run uses that run's date, and downstream canonical paths do not automatically retarget.
Use `--labels-csv` and `--output` to name explicit destinations when preparing a new version.

`source_class` is written into `combined_labeled` but **dropped** from `df_original`; the next stage
re-derives it from the ID prefix `T0`.

### Stage 3 · embedded table → splits

`00_cluster_and_split.py` — cwd-independent (all constants absolute). Needs the `mmseqs` binary.
Clusters `df_original` + the UniRef sample, holds out 4 sentinel clusters, splits 80/20 at cluster
level. The orchestrator writes `ToxFilter_data/splits_mfix0611_seed<S>/` for five seeds;
standalone write defaults use `splits_standalone_run/`. The producer writes split-specific
and aggregate tables plus cluster/sentinel summaries; retained snapshots can contain a subset.

**MMseqs2 is run without a fixed seed**, so splits are not bit-reproducible; ~4.6% of IDs change
cluster representative between runs.

### Stage 4 · splits → models

`01_train_toxfilter.py` (both heads) and `02_train_natfilter.py`, per seed, via
`orchestrate_seed_sensitivity.py`. **[V]** 16 bundles on disk:

```
models/mfix0611/seed_{5132026,5132027,5132028,5132029,5132030}/
  natfilter_pca20.pkl                             (1.17–1.19 MB)
  AP-based_BC/toxfilter_bc_pca{125,300,300,200,300}_oof.pkl   ← PCA differs per seed
  AP-based_META/toxfilter_meta_pca300_oof.pkl     (2.3 MB, except seed 5132030 = 40.8 MB)
models/5class_run_mfix/natfilter_5class_pca20.pkl
```

The *write* defaults in `01`/`02` use `models/outputs_replication/single_seed_replica/`;
standalone outputs go under `outputs_replication/single_seed_replica/`. They do not target
canonical bundles unless explicitly requested. `--regenerate-canonical` retargets destinations
and seed, but does not restore the orchestrator's PCA/precision search grids; see `FIGURES.md`.

### Stage 4b · splits → Figure 2b (a two-language step, added 2026-08-04)

Figure 2b does **not** come off the model outputs — it branches directly from the split CSVs, and
since commit `f2e750e` it is a two-step Python→R chain. `aux_plot_PCA_embeddings.py` no longer
exists.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 · compute | `ToxNatFilterPipeline/naturalness_analysis/aux_compute_PCA_embeddings.py` | `splits_mfix0611_seed5132026/*` (drops uniref + unlabeled), `ToxNatFilterPipeline/sentinel_ids.csv` | `outputs/Fig2_PCA_embeddings/pca_coords.csv` + `pca_meta.csv` |
| 2 · render | `Rscript R_scripts/plot_Fig2_PCA.R` | those two CSVs | `outputs/Fig2_PCA_embeddings/pca_combined.png` |

**Both steps anchor `ToxNatFilterPipeline/outputs/Fig2_PCA_embeddings/` to the repo root**,
not to cwd — Python finds the root by markers; R resolves it from its script location.
That is deliberate: a cwd-relative default previously put the two halves in different directories.
So this pair is **cwd-independent**, unlike most of the figure code.

Why the split: PCA stays in Python so the published coordinates are unchanged (re-running `prcomp`
in R risks component sign flips and LAPACK differences), and R reads a ~2 MB coordinate table
instead of ~380 MB of 960-column embeddings. The rendering moved off plotly because plotly's static
export needs kaleido, and kaleido ≥1 drives a real headless Chrome that hung indefinitely at 0% CPU
on this host; a brief plotnine version preceded the R port. `requirements.txt` deliberately does
**not** list kaleido — plotly remains only for interactive HTML.

### Stage 5 · models → predictions → figures

See `FIGURES.md` for the panel-by-panel map and explicit input flags. The bulk output is
`ToxNatFilterPipeline/outputs_model_training_0611/` — **18 GB**, larger than everything else in the repo
combined by ~350×, and gitignored.

Figure 6c renders stored **unanimous 5/5** rescue counts.
`09_plot_rescue_temperature_panels.py --panel bars` reads
`summary_unan5/funnel_per_temperature.csv` under the three data roots
`bindcraft_rescue_mfix_T01A1011`, `bindcraft_rescue_mfix`, and `bindcraft_rescue_mfix_T10`.
ToxFilter uses 5/5 nontoxic votes and double-filter uses 5/5 same-seed joint passes;
AF2 adds the Tier-1 confidence gate. The plot selects `T01A1011` and `T01A1470` and reports
percent generated, mean ± SD over those two parents. The automatic selector instead returns
`T01A1279`/`T01A1470`; T01A1011 is a separately introduced experimental parent, measured
depleted and predicted toxic by 4/5 models, not a unanimous-selector output. Historical `summary/` tables are not
its default inputs. See `FIGURES.md` for the Figure 4b cache's eight sentinel-cluster IDs
and the deployed META MCC marker provenance.

### Stage 5b · rescue monoculture plates → Figure 6d + two supplementals

A wet-lab branch that touches no model. Two plate-reader exports in
`validation/monoculture/Plotting_monoculture/Rescue/` are the only inputs; both scripts take
**no arguments**, so this chain has no invocation to record — that is deliberate, and it is
what closed the "PROVENANCE UNRESOLVED" note the old Fig 6d carried.

```
rescue_trial_1.csv                      (replicate 1, plate-reader wide export)
rescue_trial_3/Rescue trial 3.csv       (replicate 2)
  -> Rescue/tidy_monoculture_od.py      (PLATES / OUTDIR / TIME_ROUND are module constants)
     -> pooled/rescue_pooled_tidy.csv           tracked
        pooled/rescue_pooled_well_summary.csv   tracked
  -> Rescue/plot_monoculture_rescue.py  (TIDY / TMAX_H / FAMILY_LABEL / FIGURES, module constants)
     -> pooled/rescue_pooled_to12h_big_rescue_temperature_trialunit_sem_errorbar.png   Fig 6d
        pooled/rescue_pooled_to12h_rescue_temperature_bytrial_T01A1011_errorbar.png    suppl
        pooled/rescue_pooled_to12h_rescue_temperature_bytrial_T01A1470_errorbar.png    suppl
```

Three things about this branch are not recoverable from the code alone:

- **`trial` is the REPLICATE index, not the plate run number.** A second plate was run and
  failed — contaminated throughout, with no usable blank of its own — and was retired
  2026-09-07 along with the `--blank-from` donor path that had been lending it replicate 1's
  baseline. The third plate run took the vacated number, so replicate 2 **is**
  `Rescue trial 3.csv`. The `source_file` column names the physical plate; `trial` does not.
  `rescue_trial_2/rescue_trial_2.csv` is kept as the raw record of the failed run and nothing
  reads it.
- **Which wells are dropped is a property of each plate**, recorded in `PLATES`: replicate 1
  loses its whole H row (every H well contaminated — H3 reached OD 0.78), replicate 2 loses
  G4, H1 and H12. H12 gained +0.072 OD over its own t0 (edge evaporation) which is *under*
  both automatic contamination flags, so it had to be named by hand or it would have lifted
  the induced blank mean by ~0.008 silently.
- **`time_h` is snapped to 3 dp before the plates are concatenated.** The two exports
  timestamp the same nominal 15-minute read a few ms apart (900.009 s vs 900.014 s), enough
  to make them distinct x values; unsnapped, the figures' error-bar thinning lands on
  timepoints belonging to one plate only and the pooled means alternate between n=6 and n=3.
  `time_s` keeps the exact reading; the largest shift is 0.62 s.

The variant → MPNN-temperature mapping is separate and equally unrecoverable from the plate:
the export records well position, not provenance. `RESCUE_VARIANT` in
`Rescue/tidy_monoculture_od.py` holds it, confirmed against an experimenter well table on
2026-08-21, and it deliberately disagrees with the "Rescue (8)" sheet of
`validation/monoculture/Sequence ordering planning.xlsx`, which is an earlier draft.

---

## Part 2b — Relocating the external data (`data_paths.py`)

Everything in Part 3 lives outside the checkout, so every path to it used to be an absolute
`/stor/home/dhc837/...` literal repeated in each script. They had drifted: **five pointed at split
directories that no longer existed**, so those scripts crashed when run standalone — they only ever
worked because `orchestrate_seed_sensitivity.py` overrode every path on the command line.

`data_paths.py` (repo root) is now the single source of truth. To run this pipeline against data in
a different location, set one variable instead of editing ten files:

```bash
export TOXFILTER_DATA_ROOT=/path/to/ToxFilter_data
export BITS_TO_BINDERS_DATA=/path/to/bits-to-binders/data   # only needed by 04 / 04b
```

| Constant | Default (under `TOXFILTER_DATA_ROOT`) | Consumed by |
|---|---|---|
| `CANONICAL_SPLITS` | `splits_mfix0611_seed5132030/` | 01, 01b, 02, 03, `aux_matched_hyperparam` |
| `DF_ORIGINAL` | `MMseqs2_output/df_original_mfix0603.csv` | 00_cluster_and_split |
| `UNIREF_EMBEDDINGS` | `Naturalness_classification/embeddings/uniref50_sample_embeddings.csv` | 00_cluster_and_split |
| `LEAH_MPNN_EMBEDDINGS` | `12k_esmc_embeddings_mpnn.csv` | 04 |
| `LEAH_GLOBALID_EMBEDDINGS` | `12k_mpnn_global_id_sequence_embeddings.csv` | **nothing** (04b repointed to `LEAH_MPNN_EMBEDDINGS`) |
| `LEAH_RESULTS` | `$BITS_TO_BINDERS_DATA/12k_all_results.csv` | 04, 04b |
| `STANDALONE_SPLITS_SINK` | `splits_standalone_run/` | 00_cluster_and_split **(write)** |

**The write default is deliberately not a canonical split.** `00_cluster_and_split.py` *writes* its
output directory; if that default were `splits_mfix0611_seed5132030/`, a stray
`python 00_cluster_and_split.py` would overwrite the exact splits every model in `models/mfix0611/`
was trained on — and since MMseqs2 runs unseeded it could not reproduce them. Same protective
convention as the model write-defaults in 01/02 (see `FIGURES.md`).

Orchestrated runs are unaffected: the orchestrator passes every path explicitly, and now also passes
`--uniref` and `--results-csv`, which were previously the only two paths left to a script's own
default. **[V]** verified by `--force --dry-run` on seed 5132030: all `--splits-dir` resolve to
`splits_mfix0611_seed5132030`, and every default resolves to a file that exists.

## Part 3 — External roots (none of these come with a `git clone`)

| Root | Holds | Size |
|---|---|---|
| `/stor/work/Ellington/DougC/BaseSpace/` | raw FASTQ, NGS scripts, reference FASTAs | large |
| `/stor/home/dhc837/ToxFilter_data/` | splits, embeddings, `df_original`, rescue trees | ~100s GB |
| `/stor/work/Ellington/DougC/BindCraft/` | BindCraft design outputs (rescue parents) | large |
| `/stor/work/Ellington/DougC/ToxicityFilter_archive/` | retired outputs + archived data | 5.9 GB+ |
| `/stor/work/Ellington/DougC/EEB384K-workshops-main/` | **recovered upstream producers** (see Part 4) | — |
| `/stor/home/dhc837/bits-to-binders/data/` | Leah / CAR-T source tables | — |
| `/stor/work/Ellington/DougC/6klib/scripts/` | `count_fasta_occurences.py` (NGS counter) | — |
| `/stor/work/Ellington/drg3433/` | LigandMPNN + BindCraft conda envs | — |

---

## Part 4 — Recovered upstream producers

These are the "missing scripts" — inputs that no repo script produces, traced to a real producer
by following references. **This is the section that did not exist before.**

| Dangling input | Producer — RECOVERED | Where |
|---|---|---|
| `bindcraft_joint.csv`, `boltzgen_joint.csv`, `rfdiffusion3_joint.csv` → Fig 4d, 4c, 30 order rows | `build_method_joint_csvs.py` **[V exists]** | `EEB384K-workshops-main/weeks8-10/milestone2_2_1/` |
| `embeddingsNaturalness.csv` | `embedNaturalness.sh` (a *join*, not an embedder) **[V exists]** | `EEB384K-workshops-main/weeks8-10/outputs_naturalness/` |
| `12k_esmc_embeddings_mpnn.csv` → Fig 5b/5c/5e | 2-script chain: `extract_esmc_embeddings.py` → `add_mpnn_split.py` **[V exists]** — **not** `prepare_leah_embeddings.py` | `ToxicityFilter_archive/holdoutDoubleFilter_paper/` |
| `12k_mpnn_global_id_sequence_embeddings.csv` | ~~→ Fig 5d~~ **READ BY NOTHING as of 2026-08-18.** `04b` was repointed to `LEAH_MPNN_EMBEDDINGS`; see its embedding-input constants. Measured 2026-08-18: this file was embedded with `--prepend-m always`, so 15.5% of its rows are `MM`-led and out-of-distribution — which is *why* it differed from the shipped Fig 5d. Recorded as target `leah_globalid` in `tools/embeddings_manifest.json`, deliberately not regenerated. Still listed at `data_paths.py:59` and shipped by `docs/VERIFY_BUNDLE.md:59` (190 MB orphan). | archive + bash history |
| `data/merged_{7k,30k}_counts.csv` | `merge_counts.py` over **T0M1 only** **[V by recomputation]** | `BaseSpace/FirstToxGSAFrun/scripts/` |
| `combine_final_umap.sh` (07b/07c error out demanding it) + the whole AF2 sharding layer | untracked scripts living **inside the data tree** **[V exists]** | `ToxFilter_data/bindcraft_rescue_mfix_T10/`, `…_T01A1011/af2_parallel/`, `…/followon/` |
| `aux_collate_BindCraft_metrics.csv` (10 MB, git-tracked) | `aux_collate_BindCraft_metrics.py` **[V exists]** — only in the repo named `DELETEME` | `ToxicityFilter_DELETEME_20260804/PropertyAnalysis/` |

### The `embeddings_PCA_UMAP_mfix/` class files — RESOLVED, they are trivially regenerable

An earlier pass reported `uniref50_sample_embeddings.csv` and `GSAF_metagenomic.csv` as having
no producer. **That was wrong, and the files were never missing.** Both are present:

```
/stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP_mfix/uniref50_sample_embeddings.csv  623 MB
/stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP_mfix/GSAF_metagenomic.csv            354 MB
```

**[V] They are `Train_<source>.csv` + `Test_<source>.csv` concatenated from a splits directory.**
Column lists are identical (`ID, sequence, label, source_class, compound_label, Name, cluster_rep,
split` + `column_0..column_959`) and the row counts match exactly:

| Class file | Rows | Train + Test (`splits_mfix0611_seed5132026`) |
|---|---|---|
| `GSAF_metagenomic.csv` | 28,183 | 22,466 + 5,717 ✔ |
| `GSAF_bindcraft.csv` | 6,751 | 5,386 + 1,365 ✔ |
| `uniref50_sample_embeddings.csv` | 50,000 | 40,007 + 9,993 ✔ |

The BindCraft count discriminates the source: the pre-M-fix `holdoutDoubleFilter_splits_GSAF_0501`
gives 6,759, so the on-disk file came from an **M-fixed** split. `aux_build_5class_embeddings_mfix.py`
is the assembler for this directory and documents the recipe.

**The underlying UniRef embeddings have a scripted producer.** Target `uniref` in
`tools/embeddings_manifest.json` writes
`Naturalness_classification/embeddings/uniref50_sample_embeddings.csv` via
`bash tools/embed_all.sh --run uniref`. That raw embedding table is distinct from the
`embeddings_PCA_UMAP_mfix/` class table assembled from splits above. Its `--prepend-m never`
policy was **recovered and
verified 2026-08-18** by three independent checks: the stored file is 88.9% M-leading /
1.5% MM-leading (the natural base rate — `always`/`auto` would give 100% / ~89%); its
`ID,Name,Protein` columns are `embed_sequences.py run_fasta()`'s exact output convention;
and its 50,000 IDs match the surviving FASTA one-for-one, in order.

**Deeper origin (for the record).** The oldest copies live in
`EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings/`
(`uniref50_sample_embeddings.csv` 2026-04-09, `GSAF_metagenomic.csv` 2026-05-19). The UniRef arm
was first embedded by that tree's `embedAnything.py`, whose output convention
`embeddings/<fasta_stem>_embeddings.csv` reproduces the filename exactly. Its hardcoded input
`/stor/home/dhc837/EEB384K-workshops-main/…/natural_seqs/uniref50_sample.fasta` is gone (that whole
home-directory tree no longer exists), **but a `uniref50_sample.fasta` with exactly 50,000 records
survives** at `/stor/home/dhc837/ToxFilter_data/Property_analysis/raw/uniref50_sample.fasta` — the
same count as the embeddings table. The UniRef FASTA itself is bootstrapped by
`tools/download_Uniref50_filter.py` (streams UniRef50, filters to 70–140 AA).

Regenerating the class files is a concat over preserved split CSVs. Re-deriving them from
scratch requires the UniRef FASTA and consolidate→split chain; that does not guarantee the
same clustering, embeddings or UMAP coordinates. Preserve published caches for exact replay.

### Genuinely without a producer (by nature)

| Input | Status |
|---|---|
| `sentinel_ids.csv`, `data_refs/12k_mpnn_used_map.csv`, 9 `validation/monoculture/` panel files | Hand-curated. No producer, by design. `sentinel_ids.csv`'s 4 IDs are additionally hardcoded at `00_cluster_and_split.py:31` — two sources of truth, nothing keeping them in sync. |

---

## Part 4b — Reference library nucleotide provenance (ref7k / ref30k)

Both GSAF reference libraries were codon-optimized with **DNAChisel**, through the Forsberg lab's
`CodonOptimize.py` — recovered 2026-07-10 from `/home2/s224567/Github/ForsbergLabScripts/` and now
shipped at `tools/codon_optimization/CodonOptimize.py`. The call is the one in
`DARPA_bakeoff_optimize.py:29`:

```python
optimize(protein, "e_coli", "CACCTGC", 0.3, 0.7, 0.2)
```

species `e_coli`; avoid AarI/PaqCI `CACCTGC` (the `pacCl_site` variable name is a typo); GC window
0.3–0.7 over 30 nt with a relaxed 0.2–0.9 retry; rare-codon floor 0.2; `numpy.random.seed(123)`.
`AvoidPattern("AAAAA")` / `("TTTTT")` cap A and T runs at 4 — the G/C run cap is emergent, not enforced.
`optimize()` reverse-translates then strips a leading ATG (`CodonOptimize.py:13-15`), so its output
encodes the protein **minus** the start Met.

**Evidence it is this tool.** Re-running that exact call on 12 random library sequences and comparing
against the actual library nucleotides (measured 2026-09-11):

| | ref7k | ref30k |
|---|---|---|
| bit-identical | 4 / 12 | 2 / 12 |
| mean codon identity | 96.28 % | 94.03 % |

A stochastic optimizer landing bit-exact on a quarter of the library is only possible if it is the
same tool. The residual is DNAChisel **version** drift; both libraries predate 3.2.16.

**Full-library constraint audit** (all 7,334 and 30,179 records, measured 2026-09-11):

| | ref7k | ref30k |
|---|---|---|
| AarI sites | 0 | 0 |
| BsaI sites | 107 | 0 |
| insert starts `ATG` | 1.9 % | 100 % |
| homopolymer run > 4 | 0.0 % | 0.0 % |
| a 30-nt window outside GC 0.3–0.7 | 2.3 % | 87.2 % |
| outside even the 0.2–0.9 fallback | 0.0 % | 9.6 % |

**Three ways the two runs differ.** Same codon table, same homopolymer and AarI constraints, but:

1. **ref30k had no `EnforceGCContent`.** 87.2 % of it violates the 0.3–0.7 window and 9.6 % violates
   even the relaxed fallback, which that constraint cannot produce. ref7k's 2.3 % / 0.0 % is the
   signature of the constraint with its fallback active.
2. **ref30k inserts keep their start `ATG`; ref7k inserts omit it** (1.9 %, only where residue 2 is M).
   This matches `00_consolidate_data.py` prepending M for 7k only, and it is why the 10 `reference30k`
   order-list rows are stored as library nt **minus** the leading ATG, with the flank supplying it.
3. **ref30k contains no BsaI sites; ref7k contains 107.** Scaling ref7k's density to ref30k's size
   predicts several hundred, so this is not chance — the 30k run evidently also avoided BsaI.
   *Not independently confirmed:* the 30k driver script has not been recovered, so the avoid-set is
   inferred from the output, not read from source.

Consequence for the order list: the 46 design rows were optimized with this same script and params
(`tools/codon_optimization/run_dnachisel_optimize_designs.py`), which is what makes them consistent
with the reference libraries. The 26 GSAF rows keep their exact assayed library nt and are
deliberately not re-optimized.

**Retired replica — do not resurrect.** `protein_to_dna_ref7k_optimizer.py` was a hand-rolled
reverse-engineering of this scheme, written before the original was located. Its header claimed to
reproduce the library scheme and excused its low bit-identity as inherent to a stochastic optimizer;
both claims are wrong. On the full library it reached 2/7,334 bit-identical and 89.41 % codon
identity, against DNAChisel's ~25 % and ~96 %. It also added BsaI avoidance, which ref7k never had.
Retired 2026-09-11; recoverable with:

```bash
git checkout attic-retired-0911 -- attic/tools/codon_optimization/ref7k_optimizer/
```

Its derived 5.4 MB `ref7k_reoptimized_comparison.csv` was moved, not deleted, to
`ToxicityFilter_archive/ref7k_optimizer_retired_20260911/`.

---

## Part 5 — Reproduction limitations and historical fixes

Original verification dates are retained below; current status was checked against the
2026-09-07 audit. Documentation corrections are separate from unresolved code/data gaps.

1. ~~`biopython` absent from `requirements.txt`~~ — **FIXED 2026-08-04.** It is required by
   `00_consolidate_data.py:53-54` (`from Bio import SeqIO`), the pipeline's first step.
2. ~~`outputs/eval_natfilter_3class_on_generated/` missing → Figure 4c unbuildable~~ —
   **REGENERATED 2026-08-04, and it reproduced the published panel exactly** (all 9 counts and all
   9 recall ± SD values identical to the prior render). **[V]** Two things this exposed:

   - **The inference producer has a cwd contract.** From `ToxNatFilterPipeline/`, run
     `python inference/eval_natfilter_3class_on_generated.py`; its output is cwd-relative.
     The confusion-matrix renderer is a separate repo-root command and reads the canonical
     pipeline CSVs. `FIGURES.md` now distinguishes those two routes.
   - **Clone survival — FIXED.** `**/outputs_*/` was swallowing both of the directories
     `FIGURES.md` declares to be *inputs*, and everything upstream of them lives outside the repo,
     so a fresh clone could not build **Figure 4c or Figure 6 at all** — not even by re-running the
     code. `.gitignore` now re-includes the small tables and keeps ignoring the bulk dumps and
     rendered panels, which *are* regenerable from them:

     | Now tracked | Size | Unblocks |
     |---|---|---|
     | `outputs/eval_natfilter_3class_on_generated/{confusion_matrix_summary,confusion_matrix_counts_per_seed,nonbindcraft_pct_by_class}.csv` | 2.4 KB | Figure 4c |
     | `outputs/unanimous_tox_BC_GSAF/{removed_unanimous_toxic.csv,summary.csv,run_args.json}` | 38 KB | Automatic rescue-parent selection (T01A1279 / T01A1470); actual Figure6 uses the separate T01A1011 run |

     Still ignored, deliberately: `confusion_matrix.{png,pdf}`, `figures/_renders/cm_playground_*`, the two
     ~3 MB per-sequence prediction dumps, and all of `outputs_model_training_0611/` (18 GB).

     **[V] Verified by actually cloning**: a fresh `git clone` (172 MB) contains both input sets,
     omits `outputs_model_training_0611/`, and renders Figure 4c correctly with no access to `ToxFilter_data`.

     Rebuild from scratch (needs `ToxFilter_data`); rendering alone needs only the clone:
     ```bash
     cd ToxNatFilterPipeline
     python inference/eval_natfilter_3class_on_generated.py   # cwd matters
     cd ..
     python figures/scripts/render_confusion_matrices.py
     ```

   **Version-robustness note [V]:** the seed bundles were pickled under scikit-learn 1.8.0 and this
   run used 1.9.0. sklearn raised `InconsistentVersionWarning` for every PCA and SVC, but every
   predicted count was identical — so the NatFilter argmax predictions are stable across that
   version step. `sklearn` is deliberately left unpinned in `requirements.txt` (only `esm` and
   `plotnine` are pinned there, both load-bearing), so this is worth re-checking after any sklearn
   upgrade; it is not guaranteed in general.
3. **The promotion tool does not backfill missing provenance on a same-label return.**
   `promote_deseq2_labels.py` exists; its early return and limited comparator are described
   in Stage 1 above.
4. **`df_original` / `combined_labeled` filenames are datestamped**, and the canonical `mfix0603`
   names are manual renames. Re-running produces files nothing consumes.
5. **MMseqs2 runs unseeded** — splits are not bit-reproducible (~4.6% cluster-rep churn).
6. **The BaseSpace `-ds.<hash>` filenames are not reproducible** — a fresh download renames every
   count CSV, and the DESeq2 script parses group/replicate out of those filenames.
7. **Rescue Fig 6b cannot be rebuilt from the repo** — `combine_final_umap.sh` and the AF2 sharding
   scripts are untracked files inside the data tree.
8. **KernelSHAP is not deterministic run-to-run**, despite `RNG_SEED = 0` being defined in
   `PropertyAnalysis/09_shap_pc_property_analysis.py`. **[V]** Two identical invocations of the
   same script on the same 60-sequence subsample gave Pearson 0.999 on `mean_abs_shap` but a
   **different top-10 PC ordering**. The leading PCs are stable (top-6 agreed to within 1.6%);
   the churn is confined to PCs in the noise floor (≈0.01–0.03 against a leading value of 0.52).
   The script's `RNG_SEED` controls optional test-row subsampling; it does not establish
   deterministic KernelSHAP explanations. `--shap-nsamples` counts perturbation samples per
   explanation, whereas `--max-test` controls explained sequences. The historical 60-sequence
   probe is not directly comparable to `--shap-nsamples 100`, and does not prove smaller noise
   at the production setting. Ranking stability needs its own repeated-run assessment.
9. **No end-to-end orchestration or automated scientific replay gate.**
   `orchestrate_seed_sensitivity.py` covers the middle of the chain; individual upstream and
   figure branches need their own commands and inputs. The audit's successful probes/rerenders
   are verification evidence, not a continuously enforced pipeline test suite.

---

## Part 6 — What was executed during compilation

Both DESeq2 libraries were re-run end-to-end from the count CSVs and checked against the committed
labels; results in Part 2, Stage 1. That run's output directories (`20260804_200333`) were
superseded by a concurrent session's re-run with the split `_7k.R`/`_30k.R` scripts
(`20260804_204748`, `20260804_205446`). The split is **statistically identical** — same `sfType`,
shrinkage, design formula, contrasts and thresholds — and drops only `filter_results()`,
`plot_barplot()` and `plot_pvalue_hist()`, so the verification above still describes the current
scripts. **[V]**
