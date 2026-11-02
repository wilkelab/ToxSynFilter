# PROVENANCE.md — the complete input → output record

What `FIGURES.md` does for *figures*, this file does for the *whole pipeline*: every stage from
raw Illumina FASTQ to the trained models, manuscript panels and wet-lab order list, with the
exact file that goes in and the exact file that comes out.

---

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

    CNT -->|"plain copy, md5-identical"| GS["paper/R_scripts/Deseq2_pipeline/<br/>GSAF_data_7k/ · GSAF_data_30k/<br/>15 CSVs each"]
    CNT -->|"merge_counts.py over T0M1 only"| MG["paper/data/merged_7k_BindCraft_counts.csv<br/>paper/data/merged_30k_metagenomic_counts.csv"]

    GS --> DS["<b>DESEQ2_pipeline_080426.R 7k</b><br/><b>DESEQ2_pipeline_080426.R 30k</b><br/>DESeq2, ~replicate+group, poscounts, apeglm"]
    DS --> DSO["deseq2_results_GSAF_{7k,30k}/&lt;stamp&gt;/<br/>T2_M1_vs_M2_DESeq2_shrunken.csv + 3 more contrasts"]
    DSO -->|"promote_deseq2_labels.py; provenance written only on copy"| LAB["paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv<br/>paper/data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv<br/><b>THE LABELS</b>"]

    MG --> PD["paper/R_scripts/PlotDistribution.R<br/>(read-count distribution panels)"]

    LAB --> C0["ToxSynFilterPipeline/data_prep/00_consolidate_data.py<br/>+ reference FASTAs → translate → label"]
    C0 --> EMB["embed_sequences.py (ESMC, GPU)"]
    EMB --> DFO["ToxFilter_data/MMseqs2_output/<br/>df_original_mfix0603.csv (437 MB)<br/>ID, Protein_Sequence, label, column_0..959"]

    UNI["uniref50_sample_embeddings.csv<br/>paper/tools/embed_all.sh --run uniref<br/>(recovered FASTA + embed_sequences.py)"] --> C1
    DFO --> C1["00_cluster_and_split.py<br/>MMseqs2 cluster + sentinel holdout + 80/20"]
    C1 --> SPL["ToxFilter_data/splits_mfix0611_seed&lt;S&gt;/<br/>train/test/sentinel CSVs × 5 seeds (5132026–5132030)"]

    SPL --> T1["01_train_toxfilter.py<br/>PCA → selected classifier; BC P75 / META MCC"]
    SPL --> T2["02_train_natfilter.py<br/>PCA20 → 3-class"]
    T1 --> M1["models/mfix0611/seed_&lt;S&gt;/<br/>AP-based_BC/toxfilter_bc_pca&lt;N&gt;_oof.pkl<br/>AP-based_META/toxfilter_meta_pca300_oof.pkl"]
    T2 --> M2["models/mfix0611/seed_&lt;S&gt;/natfilter_pca20.pkl"]

    M1 --> INF["03_combined_inference.py · 01b_crosscheck · 04/04b (CAR-T) · 05 (untested)"]
    M2 --> INF
    INF --> OUT["ToxSynFilterPipeline/outputs_model_training_0611/ (18 GB)<br/>outputs/untested_* · outputs/unanimous_tox_BC_GSAF<br/>the tracked subset is copied to paper/data/figure_inputs/"]

    SPL --> P2C["aux_compute_PCA_embeddings.py<br/>(compute only → pca_coords.csv)"]
    P2C --> P2B["paper/figures/fig2/panel_2b.py<br/>(the published Figure 2 panel B)"]
    P2C --> P2R["paper/R_scripts/plot_Fig2_PCA.R<br/>(ggplot2 + patchwork → pca_combined.png;<br/>same coordinates, no longer collected)"]

    OUT --> F["paper/figures/figure1.py … figure5.py<br/>one composite per manuscript figure, drawn from the<br/>panel modules in paper/figures/fig1…fig5/<br/>supplemental panels from ToxSynFilterPipeline/ · paper/PropertyAnalysis/"]
    OUT --> R6["06_filter_unanimous_toxic_bindcraft.py<br/>→ removed_unanimous_toxic.csv"]
    R6 --> SEL["automatic parents T01A1279 / T01A1470"]
    SEL --> EXP["published experiment: T01A1011 / T01A1470<br/>both automatic parents were run; only T01A1470 yielded anything testable in monoculture<br/>T01A1011 was then added from a separate run: higher-magnitude DESeq2 log2FC depletion,<br/>toxic in 4 of 5 ToxFilter seeds"]
    EXP --> RES["bindcraft_rescue_pipeline/ 00→09<br/>SolubleMPNN → double filter → AF2 → Figure 5"]
    OUT --> ORD["paper/validation/order_list/<br/>collated_order_list_draft_0710_26_NT_v2.xlsx"]

    SPL --> PLLI["paper/PropertyAnalysis/build_pll_inputs.py<br/>natural 68,199 · labelled BindCraft 6,751"]
    PLLI --> PLLS["compute_esmc_pll.py — ESM-C masked marginals, GPU<br/>+ validate_esmc_pll_shuffle.py (residue-order control)"]
    OUT --> PLLS
    PLLS --> PLLO["paper/data/figure_inputs/esmc_pll/<br/>pll_*.csv — <b>TRACKED</b>, so the notebook needs no GPU"]
    PLLO --> PLLF["esmc_pll_vs_natfilter.ipynb<br/>pll_auroc_and_roc · pll_auroc_by_generator"]

    style UNI fill:#eef,stroke:#66c
    style LAB fill:#dfd,stroke:#0a0
    style MM fill:#eef,stroke:#66c
    style PLLO fill:#dfd,stroke:#0a0
```

**Driver for the middle of the chain:** `ToxSynFilterPipeline/orchestrate_seed_sensitivity.py`
runs these steps per seed, in order: `00_cluster_and_split`, `aux_matched_hyperparam`
(dataset-ablation QC), `01_train_toxfilter_bc`, `01_train_toxfilter_meta`, `01b_crosscheck`,
`02_train_natfilter`, `03_combined_inference`, `04_predict_leah` and
`04b_predict_leah_double_filter`. It covers neither the NGS and DESeq2 work above it nor the
analysis below it. The manuscript panels have their own driver,
`paper/tools/render_all_figures.sh`, documented in [`FIGURES.md`](FIGURES.md); other branches,
including `paper/PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb`, are launched one
script at a time. No single command rebuilds every stage from FASTQ.

**The ESM-C pLL branch is the one stage whose intermediates are tracked rather than
regenerated.** Scoring is a masked forward pass per residue over ~75k sequences, so the eight
tables the notebook reads are committed and it replots both panels on CPU in minutes. A fresh
clone still needs two inputs those tables do not carry: the seed-5132030 splits under
`TOXFILTER_DATA_ROOT`, and the three `untested_*/predictions_per_seed.csv` tables written by
`05_predict_general_DF_inference_multiseed.py`, which are gitignored. Without both, the
notebook raises partway through and neither panel is written. `build_pll_inputs.py` rebuilds
the scoring inputs from the splits when the scores themselves need recomputing. Per-step
commands and the orphan files in that directory are in [`FIGURES.md`](FIGURES.md) under
"ESM-C pLL run order".
