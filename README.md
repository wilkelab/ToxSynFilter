# ToxicityFilter

Double-filter pipeline for screening out "expression-toxic" BindCraft protein binder designs before in-vitro testing.
Predicts which designs are (1) non-toxic and (2) "natural-binder like" (metagenomic) using
ESMC embeddings → PCA (20 components) → SVM classifiers. Paper in preparation.

---

## Repo Layout

```
holdoutDoubleFilter/        Core pipeline scripts (01–06) + inference helpers
Leah_classifier/            Leah-dataset-specific ToxFilter training
PropertyAnalysis/           Physicochemical metric scripts and paper figures
NaturalnessClassification/  UMAP / embedding-space visualizations (optional)
models/holdoutDoubleFilter/ Saved .pkl model bundles (pca + clf); overwritten on retrain
data/                       Round1AcrToxData.csv — ground-truth toxicity labels
colors.py                   Shared color palette for all plots
```

---

## Data Conventions

| Item | Path |
|---|---|
| Merged embeddings + labels | `/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original.csv` |
| UniRef50 embeddings | `/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv` |
| Split CSVs | `/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_30pct/` |
| Toxicity labels | `data/Round1AcrToxData.csv` |
| Saved models | `models/holdoutDoubleFilter/*.pkl` |

**ID conventions**
- IDs starting with `T0` → BindCraft sequences
- All other IDs → metagenomic sequences
- `UniRef50_*` → UniRef50 sequences (no toxicity label)

**Embedding format**: 960-dim ESMC mean-pool, stored as `column_0` … `column_959`

**Toxicity label encoding**: `0` = nontoxic, `1` = toxic

---

## End-to-End Re-Run (new sequences + updated labels)

### Back up models first

Models are **auto-backed-up** to a timestamped sibling directory
(`models/holdoutDoubleFilter_YYYYMMDD_HHMMSS/`) at the start of each training run.
No manual backup step is needed.

---

### Step 0 — Consolidate inputs into `df_original.csv`

```bash
cd holdoutDoubleFilter
python 00_consolidate_data.py \
    --bindcraft-deseq   /path/to/bc_deseq2_results.csv \
    --metagenomic-deseq /path/to/meta_deseq2_results.csv \
    --bindcraft-fasta   /path/to/bc_reference.fa \
    --metagenomic-fasta /path/to/meta_reference.fa
```

- **Reads**: two DESeq2 output CSVs (`baseMean, log2FoldChange, lfcSE, pvalue, padj, ID`)
  and two reference FASTA files mapping IDs to sequences
- **Filters**: drops rows with `baseMean < 5`; drops rows with `mpnn` in the ID
  (metagenomic batch only)
- **Labels**: `padj < 0.05 AND log2FoldChange < -1` → `label=1` (toxic), else `label=0`
- **Writes**:
  - `ToxFilter_data/MMseqs2_output/combined_labeled.csv` — DESeq2 stats + sequences +
    labels + `source_class` (no embeddings; analogous to `data/Round1AcrToxData.csv`)
  - `ToxFilter_data/MMseqs2_output/df_original.csv` — above + ESMC embeddings
    (`column_0`–`column_959`)
- **Note**: `source_class` column (`bindcraft` / `metagenomic`) is set explicitly here,
  so `01_prepare_splits.py` does not need to infer it from ID prefixes.
  The T0-prefix inference remains as a fallback for legacy data.
- **Runtime**: embedding extraction uses GPU and may take 10–30+ min depending on
  sequence count.

**Check before moving on**: `df_original.csv` has `ID`, `Protein_Sequence`, `label`,
`source_class`, and `column_0`–`column_959` columns.

---

### Step 1 — Generate splits (MMseqs2 clustering)

```bash
cd holdoutDoubleFilter
python 01_prepare_splits.py
```

- **Reads**: `df_original.csv`, `uniref50_sample_embeddings.csv`
- **Writes**: `holdoutDoubleFilter_splits_30pct/{Train,Test}_{metagenomic,bindcraft,uniref,combined}.csv`
- **Runtime**: ~5–15 min (MMseqs2 clustering dominates)

**Check**: `Test_combined.csv` should be ~10,594 rows (430 meta / 149 bc / 10,015 uniref).
A sharp deviation suggests a bad join or changed input.

---

### Step 2 — Train ToxFilter

```bash
cd holdoutDoubleFilter
python 02_train_toxfilter.py
```

- **Reads**: `Train_metagenomic.csv`, `Train_bindcraft.csv`, test split CSVs
- **Writes**:
  - `models/holdoutDoubleFilter/toxfilter_metagenomic_pca20.pkl`
  - `models/holdoutDoubleFilter/toxfilter_bindcraft_pca20.pkl`
  - `outputs_toxfilter/` — CV results, confusion matrices, PCA plots
- **Runtime**: ~5–20 min (GridSearchCV across 6 model families)

**Check**: GridSearchCV picks the best model by CV MCC across 6 families (including SVM).
If the saved `.pkl` is not an RBF SVM, note it — the paper text currently asserts SVM.
Check `outputs_toxfilter/cross_eval_summary.csv` for test-set MCC.

---

### Step 3 — Train NatFilter

```bash
cd holdoutDoubleFilter
python 03_train_natfilter.py
```

- **Reads**: all three train split CSVs; test split CSVs
- **Writes**:
  - `models/holdoutDoubleFilter/natfilter_pca20.pkl`
  - `outputs_natfilter/` — standard argmax predictions
  - `outputs_natfilter_thresh0.25/` — Option B ratio-threshold predictions
- **Runtime**: ~5–10 min

**Note**: NatFilter must be retrained whenever new BindCraft or metagenomic sequences are added,
not just when ToxFilter labels change — its training set is all three sources.

---

### Step 4 — Combined inference

```bash
cd holdoutDoubleFilter
python 04_combined_inference.py
```

- **Reads**: split CSVs, both ToxFilter models, NatFilter model, `data/Round1AcrToxData.csv`
- **Writes**:
  - `outputs_combined_inference_30pct/test_combined_all_predictions.csv` — main output
  - `outputs_combined_inference_30pct/` — confusion matrices, performance CSV
  - `outputs_combined_inference_30pct_thresh0.25/` — Option B variants
- **Runtime**: ~2–5 min

**Check**: The script automatically cross-references Round1 held-out labeled sequences and
prints how many are predicted correctly. If counts changed materially from a prior run,
double-check the splits.

---

### Step 5 — Baseline classifiers (paper figures only)

Only needed for regenerating paper comparison baselines.

```bash
cd holdoutDoubleFilter
python 05_train_properties_classifier.py
python 06_train_KE_ratio_classifier.py
```

---

### Step 6 — Leah classifier retrain + inference

Retrain only if Leah's training data (`12k_all_results.csv`) changed.
Always re-run `predict_leah.py` because it uses the Round1-trained ToxFilter models
(which changed in Step 2), so its predictions change even if Leah's data did not.

```bash
# Retrain (only if Leah training data changed):
cd Leah_classifier
python leah_toxfilter_pipeline.py
# Saves: models/holdoutDoubleFilter/toxfilter_leah_{mpnn,nompnn}_pca20.pkl

# Re-run inference (always after Step 2):
cd holdoutDoubleFilter
python predict_leah.py \
    --embeddings /stor/home/dhc837/ToxFilter_data/12k_all_results_esmc_embeddings.csv
# Writes: outputs_leah_inference_no_mpnn/predictions.csv
```

---

### Step 7 — Property analysis figures

Must be run after Step 4, because these scripts read from
`outputs_combined_inference_30pct/test_combined_all_predictions.csv`.

```bash
cd PropertyAnalysis
python 05_physicochemical_analysis.py
python 05b_full_library_analysis.py
python 06_figure_model_comparison.py
python 07_correlation_filter.py
# Outputs written to: PropertyAnalysis/outputs_physicochemical/
```

---

## Shortened Re-Run (labels changed only, no new sequences)

If only `data/Round1AcrToxData.csv` was updated and no new sequences were added:

1. **Skip** Steps 0–1 (splits are unchanged)
2. **Run** Steps 2, 4, 6 (predict_leah.py only), 7
3. **Skip** Step 3 (NatFilter does not use toxicity labels)

---

## Critical Sanity Checks

- No train/test cluster overlap — enforced by MMseqs2 cluster-level splitting in Step 1
- PCA is fit on train only — applied to test without refitting (enforced in scripts)
- Verify saved model class after Step 2 (see Step 2 note above)
- `Test_combined.csv` ~10,594 rows after Step 1
- `outputs_combined_inference_30pct/test_combined_all_predictions.csv` exists before running Step 7

---

## UMAP Figures (optional, not in critical path)

If the paper needs the embedding-space UMAP figure regenerated:

```bash
cd NaturalnessClassification
python PlotEmbeddingsPCA_UMAP.py
```

This uses the same split data but is independent of the holdoutDoubleFilter pipeline.

---

## Orchestration

Run the full pipeline (steps 01–04) with:

```bash
./run_pipeline.sh                       # steps 1–4
./run_pipeline.sh --from 2 --to 4       # retrain ToxFilter onward
./run_pipeline.sh --include-properties  # also run PropertyAnalysis
```

Step 0 is not included in the orchestrator because it requires dataset-specific
input paths. Run `00_consolidate_data.py` directly when new data arrives (see Step 0 above).