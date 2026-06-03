# M-fix retrain — isolated mirror workspace

This is an **isolated mirror clone** for the BindCraft start-codon (MM) fix + 5-seed retrain.
Live repo: `/home/dhc837/ToxicityFilter` (do NOT touch its data during this work).

## Conventions (agreed 2026-06-03)
- **Branch:** `mfix_retrain` (off `Rescue_toxic_seqs` @ 0df267c).
- **Interpreters (two venvs — use the right one for each step):**
  - GPU / ESMC embedding: `/home/dhc837/ToxicityFilter/.venv_cuda/bin/python`
    (torch 2.6.0+cu124, cuda.is_available()==True, esm importable)
  - Training / CPU / plotting: `/home/dhc837/ToxicityFilter/.venv/bin/python`
    (torch 2.11+cu130 but cuda unavailable on this host; sklearn, plotnine, polars OK)
  Neither venv is copied/symlinked into the mirror — invoke by absolute path from anywhere.
- **Corrected data output:** NEW dated paths in `ToxFilter_data/`, suffix `_mfix0603`, e.g.
  - `df_original_mfix0603.csv`  (corrected, re-embedded)
  - `holdoutDoubleFilter_splits_mfix0603_seed<SEED>/`  (re-clustered splits)
  The live `df_original_20260501.csv` + `holdoutDoubleFilter_splits_revamped_OOF_0513_seed*` are the
  **diff baseline** and must remain untouched.
- **Models/outputs:** write to mirror-local dirs (e.g. `models/mfix0603/`, `ToxNatFilterPipeline/outputs_mfix0603/`).
- **GPU (ESMC embedding):** check `nvidia-smi` first, pass a free device explicitly. GPU work stays in
  the `extract_esmc_embeddings.py` subprocess (no joblib/CUDA mixing — CLAUDE.md).

## Data flow (verified)
`00_consolidate_data.py` (translate FASTA — M-bug at :57-68 → re-embed via extract_esmc_embeddings.py,
GPU) → `df_original_*.csv` → `00_cluster_and_split.py` (mmseqs JOINT clustering, non-deterministic;
grouped split) → per-seed split dirs → `01_train_toxfilter.py` etc.

## Checkpoint resolved
Metagenomic library uses a SINGLE native start M (NGS-confirmed: only 1.7% double-M = base rate). The
M-fix is **BindCraft-only**. See memory `meta_single_m_confirmed`.
