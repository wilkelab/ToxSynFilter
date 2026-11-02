# BindCraft Toxic-Design Rescue

**What this does.** Some BindCraft binder designs are toxic when expressed in *E. coli* — they
deplete from a pooled NGS growth assay after induction. This pipeline tries to *rescue* them:
keep the backbone and the binding interface, resample the sequence with SolubleMPNN, then throw
away everything that our sequence-level filters predict is still toxic or still looks synthetic,
and finally re-fold the survivors with AlphaFold2 to check the binder still folds and still
docks. What comes out is a short list of variants worth ordering.

**Sampling and replay.** Stage 03 passes `--seed` to SolubleMPNN (default **42**). Sampling is
stochastic but seeded; exact sequence replay also depends on the upstream revision, weights,
structure inputs and execution environment. Keep the saved variant FASTA and embeddings when
reproducing the published downstream counts and plots. A similar funnel trend alone does not
establish exact reproduction.

---

## TL;DR — what "passing" means

Sequence-level filters use **five independently trained model seeds** (5132026–5132030). A
variant is scored by all five, and the passes are counted. All three rules require **unanimity**:

| Filter | Rule | Why this rule |
|---|---|---|
| **ToxFilter pass** | non-toxic in **all 5 seeds** | Toxicity is what we are trying to remove. |
| **NatFilter pass** | "natural" in **all 5 seeds** | "Natural" = the 3-class model calls `metagenomic` **or** `uniref` — i.e. *not* `bindcraft`. Stage 04 applies the relaxed ratio-0.2 rule by default; see "Per-seed calls" below. |
| **Double-filter pass** | **all 5 seeds** where *that same seed* says **both** non-toxic **and** natural | Every seed individually agrees on both. |

> **The double-filter is a per-seed conjunction, not `ToxFilter pass AND NatFilter pass`.** At
> 5/5 the two happen to coincide, but the counting is still per-seed (`nontoxic & natural` within
> a seed, then counted across seeds) so that a looser threshold cannot be satisfied by disjoint
> sets of models.

> **History.** These defaults were **≥4/5 tox, ≥3/5 nat, ≥3/5 double** until 2026-08-16. The
> historical comparison reported 6,659 versus 6,393 double-filter variants for the then
> compared inputs; this is not a total for the expanded current Figure 5 temperature grid.
> All 10 rescue variants on the wet-lab order list were already unanimous. Reconstructing
> the stored runs at 5/5 moved Tier-2 candidate counts from 27 → 20 and 63 → 48.
> The `--min-*-seeds` flags still accept any threshold if you want to reproduce the old runs.

Per-seed calls, before the vote:

- **toxic** if the BindCraft-head ToxFilter score ≥ that seed's threshold at a **precision target
  of 0.75**, read from the model bundle (the threshold differs per seed — it is not a fixed number).
- **natural** if the 3-class NatFilter call is `metagenomic` or `uniref`, i.e. not `bindcraft`.
  Stage 04 applies the **relaxed ratio-0.2 override by default**
  (`--nat-threshold` defaults to `RL.NAT_RATIO_DEFAULT`), the same rule as the
  rest of the repo: natural when `P(bindcraft) <= 0.8`. The override is monotone, so it can
  only move a call bindcraft → natural. Pass `--nat-threshold 0` for plain argmax; a relaxed
  run suffixes its output `_natrelaxed` so it cannot overwrite a base-rule one.

### What an "AF2 passer" is — specifically

There are **two** structural gates, and they are not the same thing. Both apply BindCraft's own
filter set (`settings_filters/default_filters.json`, 54 active thresholds), but they can only
evaluate the metrics that have actually been computed at that point.

**Tier 1 — `pass_af2_filters`** (stage 05). AlphaFold2 re-folds the binder against the fixed
target and BindCraft checks its **prediction-confidence** metrics. This is the only thing the
Tier-1 output table contains — `model{1,2}_{pLDDT, pTM, i_pTM, pAE, i_pAE}` — so it is the only
family of thresholds that can gate here:

| Metric | Threshold | Meaning |
|---|---|---|
| `pLDDT` | ≥ 0.80 | per-residue confidence; is the fold confident |
| `pTM` | ≥ 0.55 | global fold confidence |
| `i_pTM` | ≥ 0.50 | **interface** confidence — does it still dock |
| `i_pAE` | ≤ 0.35 | interface positional error; lower is better |

applied to the average and to each of the 2 prediction models.

**Tier 2 — `pass_all_filters`** (stage 05b). PyRosetta scores the actual interface, then the
**full** BindCraft filter set is applied — the confidence metrics above *plus* the physics and
geometry terms that need a scored structure:

| Metric | Threshold | | Metric | Threshold |
|---|---|---|---|---|
| `dG` | ≤ 0 | | `ShapeComplementarity` | ≥ 0.60 avg / 0.55 per-model |
| `dSASA` | ≥ 1 | | `n_InterfaceResidues` | ≥ 7 |
| `n_InterfaceHbonds` | ≥ 3 | | `n_InterfaceUnsatHbonds` | ≤ 4 |
| `Binder_Energy_Score` | ≤ 0 | | `Surface_Hydrophobicity` | ≤ 0.35 |
| `Binder_RMSD` | ≤ 3.5 Å | | `Hotspot_RMSD` | ≤ 6 Å |
| `Binder_pLDDT` | ≥ 0.80 | | `Binder_Loop%` | ≤ 90 |

**The final rescue candidates are Tier 2.** `08_export_rescue_candidates.py` requires
`pass_all_filters` **and** `toxfilter_pass` **and** `naturalness_pass`, not `pass_all_filters`
alone. Tier-1 passers are an intermediate, not the deliverable.

**Figure 5c uses unanimous 5/5 votes.** Run
`python 09_plot_rescue_temperature_panels.py --panel bars` to render it from the tracked
canonical funnel `paper/data/figure_inputs/rescue_funnel/funnel_per_temperature_canonical.csv`
— the `FUNNELS` default in that script, used when `--funnels` is not given.
`funnel_per_temperature_base.csv` and `_relaxed_meta.csv` sit alongside it for the three-way
rule comparison and are selected with `--funnels`. The funnel requires all five ToxFilter
seeds to call nontoxic and all five same-seed ToxFilter/NatFilter pairs to pass for
double-filter survival. The plot selects parents `T01A1011` and `T01A1470`; its bars are
mean percent generated ± SD over the two parents.

> **The `summary_unan5/funnel_per_temperature.csv` route is RETIRED.** Those tables, under
> `ToxFilter_data/bindcraft_rescue_mfix{_T01A1011,,_T10}/`, were `--funnels`' default until
> 2026-10-18. They are dated 2026-08 and predate both the 2026-09-03 naturalness fix and the
> 2026-10-15 canonical switch, so the old documented command rebuilt a panel matching nothing
> shipped. The ordinary `summary/` tables retain historical vote settings and were never a
> plotting default.

> **Read the axis before comparing numbers.** The survival figure (Fig 5c,
> `09_plot_rescue_temperature_panels.py`, `build_funnel`) plots `n_af2_pass / n_generated` — its
> `Tox+Nat+AF2` bar is **Tier 1 only**, the AF2 confidence gate. The exported candidate list is
> Tier 2. Their relationship depends on the parent and run; the bar height is not the
> final Tier-2 candidate yield.

---

## Historical `bindcraft_rescue_mfix` run

This stored run used `T01A1279` and `T01A1470`, with 5 temperatures × 1,000 sampled
sequences per parent plus parent controls. The table is its **5/5 reconstruction**, from
`summary_unan5/funnel_summary_global.csv`; it is not the combined Figure 5 dataset.
Figure 5 uses `T01A1011` and `T01A1470`, combining the `bindcraft_rescue_mfix_T01A1011`,
`bindcraft_rescue_mfix` and `bindcraft_rescue_mfix_T10` run directories.
The current automatic stage-02 input selects `T01A1279`/`T01A1470`; it does not recover the
separately included `T01A1011` parent from the manuscript.

| Stage | Count | Rate (denominator) |
|---|---:|---:|
| MPNN variants generated | 10,002 | — |
| unique | 9,999 | 100.0% of generated (rounded) |
| ToxFilter pass (5/5) | 8,373 | 83.7% of unique |
| NatFilter pass (5/5) | 3,599 | 36.0% of unique |
| **Double-filter pass (5/5)** | **3,553** | 35.5% of unique |
| submitted to AF2 | 3,248 | 91.4% of double passers |
| **Tier-1 AF2 pass** | **499** | 15.4% of submitted |
| Tier-2 scored | 499 | 100% of Tier-1 passers |
| **Tier-2 all-filters pass** | **20** | 4.0% of Tier-2 scored |

This run produced **20 unanimous rescue candidates**, all from `T01A1470`. `T01A1279`
produced Tier-1 passers but **zero** survived Tier-2. Parent-dependent failure is an observed
outcome here, not a guaranteed outcome for a new run.

**The temperature trend is the result worth reproducing.** As MPNN sampling temperature rises,
sequences drift further from the toxic parent, so the sequence filters pass more often — but the
structure degrades, so AF2 survival eventually collapses. Double-filter pass rate for `T01A1279`:

| Temperature | 0.3 | 0.5 | 0.7 | 1.0 | 100 |
|---|---:|---:|---:|---:|---:|
| double-filter pass (5/5) | 0.3% | 1.7% | 5.6% | 35.6% | 98.0% |

T=100 is the "infinite temperature" control — essentially random sequence. It passes the sequence
filters ~100% of the time and fails structurally, which is exactly the sanity check you want: it
confirms the sequence filters alone are not sufficient, and that the AF2 stage is doing real work.

---

## Setting up

You need **three** separate environments. They conflict; do not try to merge them.

### 1. BindCraft (AF2 + PyRosetta) — you must install your own

Follow the upstream instructions at <https://github.com/martinpacesa/BindCraft>. You need a GPU,
the AF2 weights, and a **PyRosetta licence** (free for academics, from
<https://els2.comotion.uw.edu/product/pyrosetta>). Then set:

```bash
export BINDCRAFT_REPO=/path/to/your/BindCraft
export BINDCRAFT_PYTHON=/path/to/conda/envs/BindCraft/bin/python
```

Stage 05 defaults to this machine's interpreter and filters paths. Override them with
`--bindcraft-python "$BINDCRAFT_PYTHON"` and
`--filters-json "$BINDCRAFT_REPO/settings_filters/default_filters.json"`; the exported
variables are not read automatically by stage 05. Its subprocess environment also uses the
hardcoded `CONDA_BASE/lib` for `LD_LIBRARY_PATH`, which must match the target installation.
Keep the same filters file when reproducing the reported acceptance criteria.

### 2. LigandMPNN / SolubleMPNN

From <https://github.com/dauparas/LigandMPNN>. Run its weight-download script. This pipeline calls
`run.py --model_type soluble_mpnn`; select your install using
`--ligandmpnn-python` and `--ligandmpnn-run` in stage 03.

### 3. ESMC embeddings

The `esm` package with GPU support (the repo's `.venv_cuda`). Used once, to embed MPNN variants
before the sequence filters.

### Inputs you also need

- **Trained filter models** — `models/mfix0611/seed_*/`, shipped in this repo.
- **Parent structures** — BindCraft `Accepted/*.pdb` complexes for the designs you want to rescue.
  The three parents behind Figure 5 ship in the analysis bundle under
  `rescue_inputs/parent_structures/`, so stages 02 onward run without a design campaign. To
  rescue your own designs, point `01_build_bindcraft_design_index.py` at your own
  `Accepted/` trees with `--bindcraft-roots`.
- **A toxic-design list** — `paper/data/figure_inputs/unanimous_tox_BC_GSAF/removed_unanimous_toxic.csv`,
  tracked in this repo. These are designs predicted toxic by all 5 seeds *and* experimentally
  depleted. To rescue your own designs, substitute your list via `--toxic-csv`.

---

## Running it

The stage defaults share a run root outside the repo, with separate paths for variants,
predictions, AF2 and summaries. When using another run, pass each stage's input and output
arguments explicitly; there is no single global `--out-dir` switch. **Scripts 03 and 05**
default to dry runs that write command/selection files without launching their GPU jobs.
Stage 04 runs inference immediately and encodes if its embedding cache is missing
(`--device cpu` by default; request a CUDA device for GPU encoding). Stage 06 writes summaries.

From the analysis bundle alone, stages 02 and 04 and 06-09 run on a CPU with no
third-party install. Stages 00-01 need the design campaign, which is why their outputs ship
as `rescue_inputs/`; stage 03 needs LigandMPNN and stages 05/05b need BindCraft.

```bash
export TOXFILTER_EXTERNAL_DATA=/path/to/external_data
cd ToxSynFilterPipeline/bindcraft_rescue_pipeline
B="$TOXFILTER_EXTERNAL_DATA/rescue_inputs"

python 02_select_parent_designs.py --top-n 5
python 04_predict_doublefilter_from_fasta.py \
    --fasta    "$B/T10_mpnn_variants/mpnn_variants.fasta" \
    --meta-csv "$B/T10_mpnn_variants/mpnn_variants_metadata.csv" \
    --out      /your/scratch/doublefilter_predictions.csv
python 06_summarize_rescue_funnel.py
python 09_plot_rescue_temperature_panels.py --panel bars
```

To rescue your own designs instead, run the whole chain:

```bash
cd ToxSynFilterPipeline/bindcraft_rescue_pipeline

python 00_make_mega_metadata_final_design_stats.py     # CPU, merge design stats
python 01_build_bindcraft_design_index.py              # CPU, index Accepted PDBs
python 02_select_parent_designs.py --top-n 5           # CPU; current input yields 1279/1470

python 03_generate_mpnn_variants.py                    # dry run — inspect the commands
python 03_generate_mpnn_variants.py --run              # GPU, SolubleMPNN

python 04_predict_doublefilter_from_fasta.py \
    --fasta   <out>/mpnn_variants/mpnn_variants.fasta \
    --meta-csv <out>/mpnn_variants/mpnn_variants_metadata.csv \
    --embeddings-csv <out>/mpnn_variants/mpnn_variants_embeddings.csv   # cache; reused by the UMAP

python 05_run_bindcraft_af2_validation.py              # dry run
python 05_run_bindcraft_af2_validation.py --run        # GPU, AF2 Tier 1

$BINDCRAFT_PYTHON 05b_bindcraft_tier2_scoring.py       # GPU + PyRosetta, Tier 2

python 06_summarize_rescue_funnel.py                   # CPU, the funnel table
python 08_export_rescue_candidates.py                  # CPU, final FASTA + CSV
```

**Budget.** AF2 dominates. Stage 05 takes `--af2-budget` (default 30 per parent). For a
pilot, run stage 03 with `--n-per-temp 20 --temps 0.5`, then stage 04, and read the
double-filter pass rate before scaling.

**Do not parallelise the GPU stages.** They are launched one at a time as subprocesses
using the selected environment's Python executable. Wrapping them in joblib or multiprocessing will hang the GPU.

---

## Caveats worth knowing before you trust the output

- **`predict_initial_guess = True`** in `configs/bindcraft_advanced_rescue.json`. AF2 is seeded
  with the parent complex, so Tier 1 is a *template re-scoring*, not independent de-novo docking.
  It is the right test for "did this mutation break the fold", and the wrong test for "would this
  bind if I had never seen the parent". For the stricter version, use `configs/bindcraft_denovo.json`.
- **`_bindcraft_af2_driver.py` mirrors BindCraft's validation path but was written against one
  revision of it.** Confirm the `mk_afdesign_model` / `predict_binder_complex` signatures and the
  AF2 weights directory against your BindCraft checkout before trusting a large run.
- **Figure 5b can be redrawn from the existing combined cache** with
  `python 07b_plot_temp_panels_umap_grouped.py --palette damped --parent all`. This
  does not fit UMAP. Rebuilding the combined cache has additional provenance
  requirements: the historical `combine_final_umap.sh` lives outside this repo and its saved
  command is stale. See `paper/docs/FIGURES.md`; the funnel table and Figure 5c do not use that cache.
- Non-toxic here means "no detected induction-dependent fitness defect in the pooled assay". It
  says nothing about expression, folding *in vivo*, solubility or binding. See the assay semantics
  in the repo root `CLAUDE.md`.

## Files

| Stage | Script | Compute |
|---|---|---|
| 00 | `00_make_mega_metadata_final_design_stats.py` | CPU |
| 01 | `01_build_bindcraft_design_index.py` | CPU |
| 02 | `02_select_parent_designs.py` | CPU |
| 03 | `03_generate_mpnn_variants.py` | **GPU** (LigandMPNN) |
| 04 | `04_predict_doublefilter_from_fasta.py` | GPU encode + CPU filter |
| 05 | `05_run_bindcraft_af2_validation.py` + `_bindcraft_af2_driver.py` | **GPU** (BindCraft) |
| 05b | `05b_bindcraft_tier2_scoring.py` | **GPU** + PyRosetta |
| 06 | `06_summarize_rescue_funnel.py` | CPU |
| 07 | `07_plot_rescue_umap.py` (fits the UMAP and writes the combined cache); `07b_plot_temp_panels_umap_grouped.py` (cached panels; `--palette damped` is Fig 5b) | CPU |
| 08 | `08_export_rescue_candidates.py` | CPU |
| 09 | `09_plot_rescue_temperature_panels.py` | CPU (Fig 5c) |

### Stage 07: the combined-run invocation behind the Figure 5b cache

`07_plot_rescue_umap.py` writes the `umap_cache.npz` that 07b reads. To rebuild it, point
`--umap-cache` at that file and pass the combined inputs from every rescue run:

```bash
python 07_plot_rescue_umap.py \
  --rescue-embeddings <combined>/combined_embeddings.csv \
  --doublefilter-csv <combined>/doublefilter_predictions.csv \
  --af2-merged-csv   <combined>/rescue_final_design_stats.csv \
  --tier2-csv        <combined>/tier2_interface_stats.csv \
  --out-dir <combined> --umap-cache <combined>/umap_cache.npz \
  --no-final-figure --point-edge 0.25
```

An existing `--umap-cache` is loaded instead of refitting, so delete it to force a refit.
**Provenance gap:** the driver that originally assembled the combined inputs
(`combine_final_umap.sh`) lives outside this repo and its saved interpreter path no longer
resolves, so the exact cache behind the published Figure 5b is not rebuildable from this
repo alone. The invocation above is the reproducible part.

`rescue_lib.py` holds PDB chain parsing and provenance-id handling. Model-bundle loading and
the NatFilter decision rule live in the repo-root `toxsynfilter.py` and are re-exported here.
Embedding lives upstream: stage 04 calls `data_prep/embed_sequences.py` through
`data_prep/embed_runner.py` with `--prepend-m m_conditional`, so a start Met is prepended
only to sequences that do not already begin with one.

Stage 04 is standalone and not rescue-specific — point it at any protein FASTA to get 5-seed
double-filter predictions.

Developer and agent notes are in `AGENTS.md`.
