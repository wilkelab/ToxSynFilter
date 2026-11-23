# PROVENANCE — input to output lineage

**The per-sample read counts already ship in the repo**, under
`paper/R_scripts/Deseq2_pipeline/GSAF_data_{7k,30k}/`, so Stage 0 is provenance rather than a
dependency and the fastest real entry point is the DESeq2 step. Downloads and setup:
[REPRODUCIBILITY.md](REPRODUCIBILITY.md). Panels and the `cwd` each one needs: [FIGURES.md](FIGURES.md).

## The chain

```mermaid
flowchart TD
    subgraph EXT["STAGE 0 · NGS — ships in the downloads, not the repo"]
        FQ["<b>NGS_raw_toxicity.tar.gz</b><br/>&lt;sample&gt;/*_R{1,2}_*.fastq.gz (Illumina BCLConvert), 30 samples"]
        REF["<b>analysis bundle</b> · BaseSpace/FirstToxGSAFrun/<br/>References/reference7kLib.fa (BindCraft) · reference30kLib.fna (metagenomic) + .mmi<br/>scripts/adapter_list_pristine.fa"]
        MM["BaseSpace/FirstToxGSAFrun/scripts/DualReadScripts/<br/><b>minimap2_{7k,30k}libR1R2.sh</b><br/>cutadapt → minimap2 -ax sr → samtools → count_fasta_occurences.py"]
        CNT["&lt;sample&gt;/Trimmed_data/&lt;sample&gt;_R1R2_read_id_counts.csv<br/>(ID, Sequence, Count) × 15 samples per library"]
        FQ --> MM
        REF --> MM
        MM --> CNT
    end
    CNT -->|"plain copy, md5-identical"| GS["paper/R_scripts/Deseq2_pipeline/<br/>GSAF_data_7k/ · GSAF_data_30k/ — 15 CSVs each"]
    CNT -->|"scripts/merge_counts.py &lt;out.csv&gt; &lt;the T0M1 sample dirs&gt;<br/>rglobs *_read_id_counts.csv, sums duplicate IDs"| MG["paper/data/merged_7k_BindCraft_counts.csv<br/>paper/data/merged_30k_metagenomic_counts.csv"]
    GS --> DS["<b>DESEQ2_pipeline_080426.R 7k</b> · <b>DESEQ2_pipeline_080426.R 30k</b><br/>DESeq2, ~replicate+group, poscounts, apeglm"]
    DS --> DSO["deseq2_results_GSAF_{7k,30k}/&lt;stamp&gt;/<br/>T2_M1_vs_M2_DESeq2_shrunken.csv"]
    DSO -->|"promote_deseq2_labels.py; provenance written only on copy"| LAB["paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv<br/>paper/data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv<br/><b>THE LABELS</b>"]
    MG --> PD["paper/R_scripts/PlotDistribution.R<br/>(read-count distribution panels)"]
    LAB --> C0["data_prep/00_consolidate_data.py<br/>+ the reference FASTAs → translate → label, where 1 is toxic"]
    C0 --> EMB["data_prep/embed_sequences.py — ESM-C, 960-d mean pool, GPU"]
    EMB --> DFO["ToxFilter_data/MMseqs2_output/df_original_mfix0603.csv<br/>ID, Protein_Sequence, label, column_0..959"]
    UNI["ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv<br/>bash paper/tools/embed_all.sh --run uniref"] --> C1
    DFO --> C1["data_prep/00_cluster_and_split.py<br/>MMseqs2 cluster → sentinel holdout → 80/20"]
    C1 --> SPL["ToxFilter_data/splits_mfix0611_seed&lt;S&gt;/<br/>train/test/sentinel CSVs × 5 seeds (5132026–5132030)"]
    SPL --> T1["train/01_train_toxfilter.py --head bc · --head meta<br/>PCA → selected classifier; thresholds are per seed<br/>(BC at precision target 0.75, META at best out-of-fold MCC)"]
    SPL --> T2["train/02_train_natfilter.py<br/>PCA20 → 3-class: bindcraft / metagenomic / uniref"]
    T1 --> M1["models/ToxSynFilter_5seeds/seed_&lt;S&gt;/<br/>AP-based_BC/toxfilter_bc_pca&lt;N&gt;_oof.pkl (N varies by seed)<br/>AP-based_META/toxfilter_meta_pca300_oof.pkl"]
    T2 --> M2["models/ToxSynFilter_5seeds/seed_&lt;S&gt;/natfilter_pca20.pkl"]
    M1 --> INF["inference/03_combined_inference · train/01b_crosscheck<br/>inference/04, 04b (CAR-T), 05 (untested)"]
    M2 --> INF
    INF --> OUT["ToxSynFilterPipeline/outputs_model_training_0611/<br/>outputs/untested_* · outputs/unanimous_tox_BC_GSAF/<br/>the tracked subset is copied to paper/data/figure_inputs/"]
    SPL --> P2C["naturalness_analysis/aux_compute_PCA_embeddings.py<br/>(compute only → pca_coords.csv)"]
    P2C --> P2B["paper/figures/fig2/panel_2b.py<br/>(the published Figure 2 panel B)"]
    P2C --> P2R["paper/R_scripts/plot_Fig2_PCA.R → pca_combined.png<br/>(same coordinates; target 2b of paper/tools/render_std_explore.sh)"]
    OUT --> F["paper/figures/figure1.py … figure5.py<br/>one composite per manuscript figure, from the panel modules in<br/>paper/figures/fig1…fig5/; supplemental panels from<br/>ToxSynFilterPipeline/ · paper/PropertyAnalysis/"]
    OUT --> R6["inference/06_filter_unanimous_toxic_bindcraft.py<br/>→ removed_unanimous_toxic.csv"]
    R6 --> SEL["bindcraft_rescue_pipeline/02_select_parent_designs.py → rescue parents"]
    SEL --> RES["bindcraft_rescue_pipeline/ 00→09<br/>SolubleMPNN → double filter → AF2 → Figure 5"]
    OUT --> ORD["paper/validation/order_list/<br/>collated_order_list_draft_0710_26_NT_v2.xlsx"]
    SPL --> PLLI["paper/PropertyAnalysis/build_pll_inputs.py"]
    PLLI --> PLLS["compute_esmc_pll.py — ESM-C masked marginals, GPU<br/>+ validate_esmc_pll_shuffle.py (residue-order control)"]
    OUT --> PLLS
    PLLS --> PLLO["paper/data/figure_inputs/esmc_pll/pll_*.csv<br/><b>TRACKED</b>, so the notebook needs no GPU"]
    PLLO --> PLLF["esmc_pll_vs_natfilter.ipynb<br/>pll_auroc_and_roc · pll_auroc_by_generator"]
    style LAB fill:#dfd,stroke:#0a0
    style PLLO fill:#dfd,stroke:#0a0
```

## Drivers

`ToxSynFilterPipeline/orchestrate_seed_sensitivity.py` runs the middle of the chain per seed,
in order: `00_cluster_and_split`, `aux_matched_hyperparam` (dataset-ablation QC),
`01_train_toxfilter_bc`, `01_train_toxfilter_meta`, `01b_crosscheck`, `02_train_natfilter`,
`03_combined_inference`, `04_predict_leah`, `04b_predict_leah_double_filter`. It stops at `04b`,
so stage 05 is manual and needs `--embeddings`, `--output-dir` and `--nat-threshold 0` — any
non-zero value suffixes the output directory `_natrelaxed` ([FIGURES.md](FIGURES.md),
"Supplemental"). `paper/tools/render_all_figures.sh` drives the manuscript panels; every other
branch is launched one script at a time. No single command rebuilds every stage from FASTQ.

## Supplementary analyses

`paper/tools/cart_recovery_rule_sensitivity.py` → `paper/data/cart_recovery_rule_sensitivity.csv`.
Re-scores the CAR-T transfer result under a CD20-negative-only recovery rule, which drops the
antigen-exposed cocultures from the recovery definition. Reads the tracked
`figure_inputs/figure_tables/leah_canonical/predictions.csv` and the external
`12k_all_results.csv` (`data_paths.LEAH_RESULTS`). It renders no panel, so no figure
regeneration follows it.

## Known gaps

- `esmc_pll_vs_natfilter.ipynb` also needs the seed-5132030 splits and the three gitignored
  `outputs/untested_*/predictions_per_seed.csv`; without them the notebook raises partway
  through and neither panel is written — [FIGURES.md](FIGURES.md), "ESM-C pLL run order".
- `02_select_parent_designs.py` does not return the parent pair the published Figure 5 encodes;
  one parent came from a separate run — see the
  [rescue README](../../ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).
- Clustering has no fixed random seed, so a fresh split is not the paper's. Use the bundled
  splits — [REPRODUCIBILITY.md](REPRODUCIBILITY.md), "Reproducibility".
