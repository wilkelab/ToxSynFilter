# BindCraft Toxic-Design Rescue

**What this does.** Some BindCraft binder designs are toxic when expressed in *E. coli* — they
deplete from a pooled NGS growth assay after induction. This pipeline tries to *rescue* them:
keep the backbone and the binding interface, resample the sequence with SolubleMPNN, then throw
away everything that our sequence-level filters predict is still toxic or still looks synthetic,
and finally re-fold the survivors with AlphaFold2 to check the binder still folds and still
docks. What comes out is a short list of variants worth ordering.

**Will you reproduce my exact sequences? No.** SolubleMPNN sampling is stochastic and unseeded,
so your variants will differ from mine. What *should* reproduce is the shape of the funnel — the
pass rates at each stage, and the monotone trend across the temperature ladder. If your pass
rates land in the same ballpark as the table below, you have reproduced this work.

---

## TL;DR — what "passing" means

Sequence-level filters use **five independently trained model seeds** (5132026–5132030). A
variant is scored by all five, and the passes are counted. All three rules require **unanimity**:

| Filter | Rule | Why this rule |
|---|---|---|
| **ToxFilter pass** | non-toxic in **all 5 seeds** | Toxicity is what we are trying to remove. |
| **NatFilter pass** | "natural" in **all 5 seeds** | "Natural" = the 3-class model's **argmax** is `metagenomic` **or** `uniref` — i.e. *not* `bindcraft`. |
| **Double-filter pass** | **all 5 seeds** where *that same seed* says **both** non-toxic **and** natural | Every seed individually agrees on both. |

> **The double-filter is a per-seed conjunction, not `ToxFilter pass AND NatFilter pass`.** At
> 5/5 the two happen to coincide, but the counting is still per-seed (`nontoxic & natural` within
> a seed, then counted across seeds) so that a looser threshold cannot be satisfied by disjoint
> sets of models. Do not "simplify" it to the conjunction of the two marginals.

> **History.** These defaults were **≥4/5 tox, ≥3/5 nat, ≥3/5 double** until 2026-08-16. The
> looser rule was never load-bearing: on the two figure parents it admitted only 4.0% more
> variants (6,659 vs 6,393), and all 10 rescue variants on the wet-lab order list were already
> unanimous. Tightening to 5/5 moved the final Tier-2 candidate counts from 27 → 20 and 63 → 48.
> The `--min-*-seeds` flags still accept any threshold if you want to reproduce the old runs.

Per-seed calls, before the vote:

- **toxic** if the BindCraft-head ToxFilter score ≥ that seed's threshold at a **precision target
  of 0.75**, read from the model bundle (the threshold differs per seed — it is not a fixed number;
  the five land between 0.687 and 0.832).
- **natural** if the 3-class NatFilter argmax is `metagenomic` or `uniref`. Plain argmax — the
  0.15 ratio override used elsewhere in this project is **not** applied here.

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

**The final rescue candidates are Tier 2** — `08_export_rescue_candidates.py` selects
`pass_all_filters == True`. Tier-1 passers are an intermediate: 499 became 20, so Tier 2 is
about 25× stricter.

> **Read the axis before comparing numbers.** The survival figure (Fig 6c,
> `09_plot_rescue_temperature_panels.py:400`) plots `n_af2_pass / n_generated` — its
> `Tox+Nat+AF2` bar is **Tier 1 only**, the AF2 confidence gate. The exported candidate list is
> Tier 2. The two differ by roughly 20×, so the bar height is not the rescue yield.

---

## What my run produced

Two parent designs (`T01A1279`, `T01A1470`), 5 temperatures × 1000 sequences each.

| Stage | Count | Of previous |
|---|---:|---:|
| MPNN variants generated | 10,002 | — |
| unique | 9,999 | 100% |
| ToxFilter pass (5/5) | 8,373 | 83.7% |
| NatFilter pass (5/5) | 3,599 | 36.0% |
| **Double-filter pass (5/5)** | **3,553** | 35.5% |
| submitted to AF2 | 3,248 | 91.4% |
| **Tier-1 AF2 pass** | **499** | 15.4% |
| Tier-2 scored | 499 | 100% |
| **Tier-2 all-filters pass** | **20** | 4.0% |

Final deliverable: **20 rescue candidates**, all from `T01A1470`. `T01A1279` produced Tier-1
passers but **zero** survived Tier-2 — it hit a shape-complementarity wall. Expect one of your
parents to fail completely; that is a real outcome, not a bug.

Under the pre-2026-08-16 majority rule the same run gave 3,873 double-filter passers, 601 Tier-1
passers and **27** Tier-2 candidates; the 20 unanimous candidates are a strict subset of those 27.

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

Two paths in `05_run_bindcraft_af2_validation.py` are hardcoded to my install and **must** be
changed: `DEFAULT_BC_PYTHON` (line 48) and `DEFAULT_FILTERS` (line 57), which points at
`$BINDCRAFT_REPO/settings_filters/default_filters.json`. Keep the default filters file unless you
mean to change the acceptance criteria — the numbers above assume it.

### 2. LigandMPNN / SolubleMPNN

From <https://github.com/dauparas/LigandMPNN>. Run its weight-download script. This pipeline calls
`run.py --model_type soluble_mpnn`; update the interpreter and `run.py` paths at the top of
`03_generate_mpnn_variants.py`.

### 3. ESMC embeddings

The `esm` package with GPU support (the repo's `.venv_cuda`). Used once, to embed MPNN variants
before the sequence filters.

### Inputs you also need

- **Trained filter models** — `models/mfix0611/seed_*/`, shipped in this repo.
- **Parent structures** — BindCraft `Accepted/*.pdb` complexes for the designs you want to rescue.
  These are *your* BindCraft outputs; mine are not redistributable. Point
  `01_build_bindcraft_design_index.py` at them with `--bindcraft-roots`.
- **A toxic-design list** — `ToxNatFilterPipeline/outputs/unanimous_tox_BC_GSAF/removed_unanimous_toxic.csv`,
  tracked in this repo. These are designs predicted toxic by all 5 seeds *and* experimentally
  depleted. To rescue your own designs, substitute your list via `--toxic-csv`.

---

## Running it

Everything writes to one `--out-dir`, outside the repo (the tables are large). Stages are strictly
linear. Stages 4 and 6 **default to a dry run** — they print the exact GPU commands without
launching anything, so check them before committing compute.

```bash
cd ToxNatFilterPipeline/bindcraft_rescue_pipeline

python 00_make_mega_metadata_final_design_stats.py     # CPU, merge design stats
python 01_build_bindcraft_design_index.py              # CPU, index Accepted PDBs
python 02_select_parent_designs.py --top-n 3           # CPU, pick parents by depletion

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

**Budget.** AF2 dominates. Stage 05 takes `--af2-budget` (default 30) so you can cap it; my full
run submitted 3,594 sequences. Do a pilot first: `03 --n-per-temp 20 --temps 0.5` then `04`, and
read the double-filter pass rate before scaling.

**Do not parallelise the GPU stages.** They are launched one at a time as separate `conda run`
subprocesses, deliberately. Wrapping them in joblib or multiprocessing will hang the GPU.

---

## Caveats worth knowing before you trust the output

- **`predict_initial_guess = True`** in `configs/bindcraft_advanced_rescue.json`. AF2 is seeded
  with the parent complex, so Tier 1 is a *template re-scoring*, not independent de-novo docking.
  It is the right test for "did this mutation break the fold", and the wrong test for "would this
  bind if I had never seen the parent". For the stricter version, use `configs/bindcraft_denovo.json`.
- **`_bindcraft_af2_driver.py` mirrors BindCraft's validation path but was written against one
  revision of it.** Confirm the `mk_afdesign_model` / `predict_binder_complex` signatures and the
  AF2 weights directory against your BindCraft checkout before trusting a large run.
- **The Fig 6b UMAP needs a script that is not in this repo** (`combine_final_umap.sh`, which lives
  in the data tree). The funnel table and Fig 6c do not.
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
| 07 | `07_plot_rescue_umap.py`, `07b/07c_plot_temp_panels_umap*.py` | CPU |
| 08 | `08_export_rescue_candidates.py` | CPU |
| 09 | `09_plot_rescue_temperature_panels.py` | CPU (Fig 6c) |

`rescue_lib.py` holds shared helpers: PDB chain parsing and model-bundle loading.
Embedding is no longer here — `esmc_embed` was removed 2026-08-18 and stage 04 now calls
`data_prep/embed_sequences.py` through `data_prep/embed_runner.py` with
`--prepend-m m_conditional`, which reproduces the old `ensure_leading_met` behaviour
exactly (verified byte-identical on the full 10,002-variant run).

Stage 04 is standalone and not rescue-specific — point it at any protein FASTA to get 5-seed
double-filter predictions.

Developer and agent notes are in `AGENTS.md`.
