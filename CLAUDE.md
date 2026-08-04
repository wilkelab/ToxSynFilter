# ToxicityFilter — Project Context for Claude

This is the canonical repo. See [`FIGURES.md`](FIGURES.md) for the map from every
manuscript panel, model and wet-lab order-list row to the script that produced it.

## Goal
Build and validate a double-filter pipeline to improve the hit rate of synthetic
protein binder designs (BindCraft outputs) by predicting which designs are:
1. Non-toxic (ToxFilter), and
2. "Natural-looking" / metagenomic (NatFilter)

Target application: screen BindCraft designs before in-vitro testing to enrich
for designs that do NOT impose an induction-dependent host-fitness burden in E. coli.
"Toxic" here is a host-fitness-burden / depletion phenotype, NOT intrinsic toxicity and
NOT an expression measurement — see "## What the Toxicity Assay Measures" below for the
precise (asymmetric) semantics. Paper in preparation.

## What the Toxicity Assay Measures (read before interpreting any "toxic" label)

Inducible **pooled NGS growth-depletion assay in E. coli**. Each construct is in a plasmid
library; grown ~14 generations under induced vs uninduced conditions; plasmid abundances
measured by NGS. Readout = depletion after induction relative to control.

**Directly measures:** induction-dependent **host-fitness burden** at the plasmid/variant
population level. Toxic class (e.g. `padj < 0.05 & log2FC < -1`) = "cells carrying this
plasmid became less abundant during induced growth" = expressing this construct reduces
E. coli growth/survival/plasmid maintenance/competitive fitness over ~14 generations.
Possible (non-specific) causes: intrinsic toxicity, misfolding/aggregation, proteostasis/
chaperone burden, slow/stalled translation, nonspecific DNA/RNA/protein binding, membrane
or metabolic disruption, plasmid loss/viability — or any combination. The assay does NOT
distinguish among these.

**Does NOT measure: protein expression level.** It is expression-*related* (toxicity is
revealed only after induction) but is NOT an expression-abundance assay — it measures the
fitness *consequence* of induction, not how much protein is made.

**The assay is ASYMMETRIC — this is the central caveat:**
- **Depletion after induction = strong evidence of host-fitness burden.**
- **Lack of depletion is NOT evidence of good behavior.** A non-toxic call means only
  "no detected induction-dependent fitness defect." A non-depleted sequence could be:
  (1) truly expressed & non-toxic, (2) poorly expressed & therefore harmless, (3) rapidly
  degraded, (4) insoluble but not burdensome enough, (5) nonfunctional but tolerated, or
  (6) functional & non-harmful. Do NOT conclude a non-toxic sequence expresses well, folds,
  is soluble, binds, or is functional without an orthogonal protein/RNA-level measurement.

**Model naming:** ToxFilter is a **host-fitness-burden / induction-dependent-depletion
predictor**, NOT a pure "intrinsic toxicity" or "expression" predictor.
- Predicted toxic ⇒ "predicted to cause induction-dependent depletion / host-fitness burden
  in the E. coli pooled assay."
- Predicted non-toxic ⇒ "predicted NOT to cause detectable induction-dependent depletion
  under assay conditions" — says nothing about expression/folding/binding/function.

**"Sequence recovery" is overloaded — keep the two meanings separate:**
- *This assay's* sequence recovery = whether a plasmid/variant is still detectable by NGS at
  sufficient read depth after growth (a population-representation concept).
- *ProteinMPNN* sequence recovery = how often the model recovers the native AA given a backbone.
  These are unrelated; do not conflate them.

Recovery-pattern interpretation: recovered in both uninduced & induced ⇒ no detectable
induction-dependent burden; recovered uninduced but depleted induced ⇒ induction-dependent
burden; low/absent in the **input** pool ⇒ library synthesis/cloning/representation issue
(NOT biological toxicity — do not call toxic); depleted in both ⇒ possible library/growth
issue or basal/leaky toxicity. Induction-dependence is only supportable if uninduced groups
stay stable over ~14 generations while induced groups deplete.

**Rescue-experiment implication:** Passing MPNN/SolubleMPNN variants through ToxFilter selects
for predicted *reduced host-fitness burden*, NOT for expression. Rescued variants should ideally
also clear: (1) ToxFilter/burden filter, (2) naturalness filter, (3) structural revalidation
(preserve fold/interface), (4) later experimental validation for both depletion phenotype and,
if possible, expression/folding/function. (Direct expression would need separate assays:
RT-qPCR/RNA-seq for transcript, western/ELISA/flow/MS for protein, soluble-vs-insoluble
fractionation, or tagged single-clone validation.)

## Commands
- Make sure that you don't look at csvs and dataframes for more than 3 rows, unless you explicitly ask me and make sure to ask clearly for it if you need to
- Whenever you are requested to audit for correctness, for every claim you make, cite the specific file and line numbers. If you say something 'looks good', show me the lines that justify that. Also list 3 things that could be wrong but you can't verify without running the code.

## Model Architecture

All models use:
- **ESMC embeddings** (960-dim) of protein sequences → PCA (N_PCA components, configurable per script) → SVM
- Embeddings are stored as `column_0` through `column_959` in the split CSVs

### ToxFilter (binary classifier: 0=nontoxic, 1=toxic)
- Two heads, trained per seed into `models/mfix0611/seed_<S>/`:
  - `AP-based_BC/toxfilter_bc_pca<N>_oof.pkl` — BindCraft head (PCA N varies by seed: 125/200/300)
  - `AP-based_META/toxfilter_meta_pca300_oof.pkl` — metagenomic head
- Ground-truth labels from `data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv` (bindcraft) and
  `_30k.csv` (metagenomic) — DESeq2 results from the FirstToxGSAFrun NGS screen
- **Label encoding**: `label=1` = **toxic** (depleted in recovery condition M2, negative log2FC), `label=0` = **nontoxic** (recovers well in M2)
- **Important**: log2FoldChange in DESeq2 CSVs is NOT the same as the label. Use the `label` column in the split CSVs, not log2FC values, to determine ground truth.

### NatFilter (3-class: 0=bindcraft / 1=metagenomic / 2=uniref)
- `models/mfix0611/seed_<S>/natfilter_pca20.pkl`
- Separates BindCraft-designed sequences from naturally occurring ones
- "Metagenomic-predicted" = passes naturalness filter (the desired outcome)
- Ratio-threshold variant (Option B): overrides bindcraft→metagenomic if
  P(meta)/(P(meta)+P(bc)) ≥ 0.15 #subject to change arbitrarily by user
- A 5-class variant (+boltzgen, +rfdiffusion3) trains into `models/5class_run_mfix/`
  via `02_train_natfilter_5class.py`

## Data Sources

| Source | Description |
|---|---|
| `bindcraft` | BindCraft-designed binders (synthetic, ~100–140 AA) |
| `metagenomic` | Metagenomically mined natural proteins (from environmental databases) |
| `uniref` | UniRef50 representative sequences (natural, no toxicity labels) |

GSAF reference FASTAs (used by `00_consolidate_data.py`):
- `/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References/reference7kLib.fa` — bindcraft
- `/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References/reference30kLib.fna` — metagenomic

Splits and embeddings live **outside** the repo, under `/stor/home/dhc837/ToxFilter_data/`:
- `splits_mfix0611_seed<S>/` for the 5 canonical seeds (5132026–5132030)
- `MMseqs2_output/df_original_mfix0603.csv` — the consolidated table 00 feeds on
- `00_cluster_and_split.py` re-runs MMseqs2 without a fixed seed, so splits are **not**
  bit-reproducible across runs

## Repo layout

```
ToxNatFilterPipeline/     the pipeline (00 → 06) + aux_* analyses
  bindcraft_rescue_pipeline/   toxic-design rescue (00 → 09), Figure 6
NaturalnessClassification/ UMAP / PCA embedding figures, lookalike analysis
PropertyAnalysis/         SHAP PC↔property analysis, sequence metrics
figures/                  shared style package + per-figure panel scripts
validation/               monoculture (Fig 1), Kaci IVTT, wet-lab order list
tools/                    utilities + codon-optimization order provenance
R_scripts/                DESeq2 log2FC / read-count density plots
models/                   mfix0611 (canonical, 5 seeds) + 5class_run_mfix
data/                     DESeq2 CSVs + count tables
colors.py                 shared palette
FIGURES.md                figure → script map (start here)
```

**Depth contract (important):** scripts assume they sit **one directory below the repo
root** and compute the root from `__file__`, then append a literal subpath. Moving a
script between directory levels silently retargets that — no error, it just reads and
writes the wrong tree. Check the depth before relocating anything.

## Double-Filter Logic

A sequence "passes" if:
- `pred_tox_BCmodel == 0` (nontoxic) **AND** `natfilter_pass_strict == True` (metagenomic)

Two groups evaluated:
- **Group A**: uses metagenomic-trained ToxFilter + strict NatFilter
- **Group B**: uses BindCraft-trained ToxFilter + strict NatFilter
- **Both agree**: both ToxFilter models predict nontoxic + strict NatFilter pass

## Conventions

- All plots use `colors.py` palette
- Plots use `plotnine` (ggplot-style), saved to `outputs_*/` directories
- `outputs_*/` directories are gitignored — outputs are not versioned.
  **Two exceptions are INPUTS, not outputs** — do not clear them:
  `ToxNatFilterPipeline/outputs_eval_natfilter_3class_on_generated/` (feeds Fig 4c) and
  `ToxNatFilterPipeline/outputs_unanimous_tox_BC_GSAF/` (feeds Fig 6 rescue parents)
- Several scripts use **relative** output paths, so they write wherever you launch them.
  `FIGURES.md` records the required cwd per figure — this is load-bearing.
- **Figure font sizes**: all text elements must be within 2 pt of the largest font used in
  the figure. Do not use large gaps between font sizes across elements.
- **Manuscript figures — shared convention**: any NEW or regenerated paper figure should use
  the shared package at `figures/` — do NOT hand-roll `fontsize=`/`figure_size`.
  - matplotlib/seaborn: `from figures.figure_style import apply_style, FS, save_figure`;
    call `apply_style()`, size text with `FS`, save with `save_figure(fig, stem, width_class=...)`.
  - plotnine: `+ paper_theme()` and `save_plotnine(p, stem, width_class=...)`; confusion
    matrices use `figures.cm_plotnine` (`cm_style`, `CM_COUNT_SIZE`, `CM_PCT_SIZE`).
  - Baked in: body text **8 pt, titles 9 pt** (≤2 pt spread), nothing outside 6–12 pt;
    panel letters (deck-added) exempt; width classes one_col/intermediate/two_col
    (8.7/11.4/17.8 cm); vector PDF + 600-dpi PNG; no `bbox_inches='tight'` for width.
  - `FIG_AUDIT=1` still emits `*.audit.json` sidecars and warns inline. There is **no
    automated gate** — `audit_figure_text.py` and the pre-commit hook were retired
    2026-08-04 (they checked font size only, never width/height, and scanned a separate
    re-render tree). See `figures/README.md`.

## What the Paper Claims

1. The ESMC-based double filter reduces the proportion of toxic / un-natural designs
2. The NatFilter separates BindCraft designs from naturally-occurring sequences
3. Physicochemical analysis shows the model captures signals beyond classical sequence properties (BUT DONT FORCE THINGS TO SHOW THIS, I WANT UNBIASED RESULTS)
4. Validated on held-out NGS toxicity data

## ToxFilter Operating Threshold Selection

All ToxFilter training in `ToxNatFilterPipeline/` uses a **precision-sweep + metric-selection strategy**:

### Model Selection (`01_train_toxfilter.py`)
- **Stage 1 & 2 GridSearchCV** evaluates models across a coarse then refined parameter grid
- **Refit metric** (default: `ap`) selects the best model:
  - `--refit-metric ap` — maximum Average Precision (default)
  - `--refit-metric mcc` — maximum Matthews Correlation Coefficient
  - `--refit-metric recall_at_p60/65/70/75/80` — maximum recall at a fixed precision target
  - `--selection-mode hybrid` — constrained hybrid selection (max recall among models within `--hybrid-ap-drop` of best AP)

### Threshold Sweep (same script)
- **Independent of model selection**, sweep precision targets (10%, 20%, ..., 90% by default)
- For each target: find lowest score threshold on OOF that achieves that precision (with `--min-support` = 20 positives minimum)
- Save all thresholds to bundle: `{"0.1": t_0.1, "0.2": t_0.2, ..., "0.9": t_0.9}`
- Metrics computed at each threshold: precision, recall, MCC, F0.5 (on both OOF train and held-out test)

### Inference Usage
- **BC head** (`01b_crosscheck_toxfilter.py`, `04_predict_leah.py`):
  - Default precision target = 75%
  - `--bc-tox-threshold` can override directly
- **META head** (`01b_crosscheck_toxfilter.py`, `04_predict_leah.py`):
  - Default precision target = 20% if `--meta-threshold-csv` not provided
  - If `--meta-threshold-csv` provided: selects threshold with **highest OOF MCC**
  - Can also pass explicit threshold with `--bc-tox-threshold`
- **Combined inference** (`03_combined_inference.py`):
  - Uses BC head only; only loads BC bundle
  - Applies NatFilter (3-class) for naturalness decision
  - Default: BC @ 75% precision + NatFilter strict metagenomic

### Key Distinction
- **Model selection** (which estimator wins the grid search) is controlled by `--refit-metric`
- **Operating point** (which threshold to apply at inference) is independent — can be changed post-hoc by precision target or explicit threshold
- This decouples model evaluation criteria from deployment operating points

## Notes / Decisions

- UniRef sequences have no toxicity labels — they are used as "natural" class for NatFilter only
- No pseudo log-likelihood (pLL) is used in the final models (too slow for deployment)
- Do not combine GPU/CUDA code with broad joblib multiprocessing unless the linter really knows each process is isolated safely. Linter is newbie to these cuda stuff. Run sklearn / joblib / XGBoost training separately on CPU.
- **Embedding reproducibility**: `esm` supplies ESM-C and therefore decides the 960-d
  embeddings every model was trained on. `requirements.txt` is unpinned; a rebuild was
  verified bit-identical across a torch 2.11→2.13 upgrade, but that test never exercised an
  `esm` version change. Re-run `tools/embed_probe.py` if pip ever resolves a different `esm`.
  Gate on **relative L2, never cosine** — stored embeddings came from GPU (bf16-rounded
  weights) and sit ~5e-3 rel-L2 from any CPU re-embed regardless of versions.

## Rescue Workflow (MPNN → ToxFilter/NatFilter → BindCraft revalidation)

Goal: computationally "rescue" toxic / predicted-toxic BindCraft-derived binder
sequences by diversifying them, filtering cheaply on sequence, then structurally
revalidating only the survivors. The three stages chain ToxFilter (this repo),
SolubleMPNN (LigandMPNN install), and BindCraft AF2 revalidation.

**Experimental basis for "toxic":** NGS pooled depletion assay in E. coli — each
plasmid encodes a binder variant; after induction + ~14 generations, plasmid
abundances are sequenced. Variants depleted *only* under induction = induction-
dependent host fitness burden. This measures growth/fitness harm, NOT expression
level. Experimentally toxic = significant depletion (e.g. padj < 0.05 & log2FC < -1).
ToxFilter = multiple seed-trained models; consensus toxic = predicted toxic by all 5.

**Stage 1 — diversify (SolubleMPNN):** For each toxic parent binder, start from the
parent **Accepted** complex PDB (preferred: diversify around a validated final binder,
not redo the trajectory→MPNN step; the Trajectory PDB is a secondary comparison only).
Run SolubleMPNN on the **binder chain only, keeping the target chain fixed**. Generate
many variants (~5k–10k per parent) across a temperature ladder: 0.2 conservative /
0.3 moderate / 0.5 aggressive / 0.7 high-diversity / 1.0 exploratory. Save per-variant
metadata: parent ID, parent PDB path, temperature, MPNN score, sequence, % identity to
parent, AA composition, Arg/Lys/Glu (K+E) features, net charge, hydrophobicity, entropy.

**Stage 2 — cheap sequence-based filters (do NOT structurally validate all variants):**
ToxFilter consensus (pass if non-toxic by ≥4/5 or 5/5 seed models) → Naturalness filter
(pass above threshold) → sanity (no invalid residues, no extreme low-complexity, no long
poly-K/R/E runs, no excessive Cys unless intentional, no extreme net charge/hydrophobicity;
optional K+E helix fraction if predicted SS available).

**Stage 3 — structural revalidation (only the survivors):** Reuse BindCraft repo code to
AF2-revalidate the filtered MPNN sequences (BindCraft-style), then pick a small set for
experimental testing. BindCraft env: Global_Conda at
`/stor/work/Ellington/drg3433/Global_Conda/envs/BindCraft`, hfogcomp04. SolubleMPNN
runs via the existing `ligandmpnn_env` + `/stor/work/Ellington/drg3433/LigandMPNN/run.py`
(`--model_type "soluble_mpnn"`), writing outputs to your own space (not drg's dir).

**Rescue parent selection (easy to miss):** the parents come from
`06_filter_unanimous_toxic_bindcraft.py` → `removed_unanimous_toxic.csv`, which is the
hardcoded `DEFAULT_TOXIC` of `bindcraft_rescue_pipeline/02_select_parent_designs.py`.

**BindCraft output layout reference (parent source PDBs):**
- `Trajectory/relaxed/*.pdb` = original AF2-hallucinated binder–target backbone (pre-MPNN)
- `MPNN/relaxed/*_mpnnX_modelY.pdb` = MPNN/SolubleMPNN redesigns, relaxed
- `Accepted/*_mpnnX_modelY.pdb` = MPNN designs that passed BindCraft's final filters ← preferred rescue start
