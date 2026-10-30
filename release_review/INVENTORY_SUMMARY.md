# ToxSynFilter — public-release script inventory

Classification of all **98 tracked Python scripts** for public GitHub release.
Companion file: [`script_inventory.csv`](script_inventory.csv) — one row per script, 18 columns.

The inventory below was produced read-only. **A follow-up fix pass then landed on
2026-10-19**, so the sections marked ✅ describe defects that are now repaired in the
working tree (uncommitted). Everything else still stands.

> ### Retired after this snapshot — 2026-10-30
>
> `tests/test_nat_ratio.py`, `tests/test_cart_teams.py` and `tests/test_embed_cache.py` were
> removed at the author's request; the last of the three post-dated this inventory and never
> had a row. Their `KEEP` dispositions below are the 2026-10-19 reading and were not
> revisited, so the properties they pinned — `apply_nat_ratio` monotonicity, the Fig 4e team
> join, the embedding cache's stale-vector refusal — are now unasserted while the functions
> themselves are unchanged. Recover any of them from `git show 078bc07:<path>`.
>
> `tests/test_predict.py` absorbed the encode step the same day: its default case runs
> `predict.py --fasta`, so ESM-C is now on the test path. Every "no ESM-C weights needed"
> statement below describes only its second case, which still replays the stored embeddings.
> See [`../docs/DEVELOPMENT_NOTES.md`](../docs/DEVELOPMENT_NOTES.md) for why that case compares
> probabilities and not votes.

> ### ✅ Fixed on 2026-10-19 (16 files, +105/−47, uncommitted)
>
> - **§1.1 orchestrator stage-03/04b sentinels.** Stage 03's sentinel watches
>   `outputs_03_threshnat_p75`, the tree it unconditionally writes; 04b's sentinel
>   is a glob so it tracks the `_natrelaxed` dir under either rule. Verified: all nine stages
>   now appear in `--dry-run --force`.
>   *Correction to §1.1 as written:* on **this** machine the defect was masked — leftover
>   pre-migration `outputs_03_thresh_p75/` and `outputs_04b_..._DoubleFilter/` dirs satisfied
>   the stale sentinel, so the steps were silently **skipped** rather than failing. On a fresh
>   clone there is nothing to mask it and it is fatal. Works-on-my-machine, both ways.
> - **§1.2 predict.py naturalness rule.** Now routes through `toxsynfilter.apply_nat_ratio`
>   with `--nat-threshold` (default 0.2) and reports the rule it used. Toxicity output is
>   bit-identical; 8 of 60 per-seed naturalness calls flip BC→natural (monotone, never the
>   reverse), moving 1 of 12 sequences to `passes_double_filter=YES`.
>   `tests/expected_predictions.csv` regenerated; `--nat-threshold 0` reproduces the previous
>   fixture exactly. 18/18 tests pass.
> - **§1.4 both hardcoded lab paths** → `data_paths.DATA_ROOT`, so both honour
>   `$TOXFILTER_DATA_ROOT`.
> - **§6 all eleven doc-drift items**, plus two phantom facts found while fixing:
>   `--min-bc-mm` existed *only* in an orchestrator comment, and the rescue README cited
>   `09:63` for a default that lives at `09:80`. `README_cart_panels.md` named the wrong
>   default input directory entirely.
> - **§7 `.vscode/launch.json`** untracked (kept on disk) and added to `.gitignore`.
>
> **Not fixed, by decision:** collaborator naming (§7 — names will be on the paper, so this
> is withdrawn as an issue), `CodonOptimize.py` licence (§1.5 — needs upstream terms from
> you; I will not invent them), the §4 overwrite hazards and `05_predict_general`'s missing
> argparse defaults (both change behaviour beyond the defect), and everything in §8.
>
> Nothing is committed. `git diff` shows the whole change.

| | |
|---|---|
| Scripts inventoried | 98 of 98 tracked `.py` (coverage asserted programmatically) |
| Independently executable | 87 |
| Disposition | **KEEP 90 · OPTIONAL 6 · EXCLUDE 2** |
| Category membership (scripts carry several) | REPRODUCTION 89 · UTILITY 38 · CORE 27 · EXPLORATORY 10 · OBSOLETE 1 |
| Confidence | HIGH 81 · MEDIUM 17 · LOW 0 |
| Flagged for human review | 39 |
| Method | 6 parallel subsystem inventories → 6 adversarial verifiers → 3 cross-cutting audits (methods integrity, figure coverage, completeness critic). 15 agents, 533 tool calls. 30 corrections accepted. |

**The headline is that almost nothing should be cut.** This repo has already been groomed
for release: `README.md`, `FIGURES.md`, `PROVENANCE.md`, `docs/BUNDLE.md`,
`docs/VERIFY_BUNDLE.md` and `tools/package_for_release.py` exist and are largely accurate.
No file is abandoned by date — the oldest last-touch is 2026-08-04 and the bulk were
touched 2026-09-23/24 or 2026-10-18/19.

The real risk in this release is **not clutter. It is five verified defects that would stop
a reproducer** (next section), plus documentation that has drifted behind the
relaxed-NatFilter migration.

---

## 1. Blocking defects — verified by direct code reading

These were found by the audit and then re-verified by hand. They are not style issues.

### 1.1 The documented retraining command aborts before it finishes
[orchestrate_seed_sensitivity.py:366,379](../ToxNatFilterPipeline/orchestrate_seed_sensitivity.py#L366)
passes `--output-dir-thresh .../outputs_03_thresh_p75` and then requires
`outputs_03_thresh_p75/summary_counts.csv` as a post-run sentinel. But
[03_combined_inference.py](../ToxNatFilterPipeline/inference/03_combined_inference.py)
rewrites that directory to `outputs_03_threshnat_p75` unconditionally. The `--nat-arm` flag
that used to gate this was removed along with the metagenomic-only arm.

Stage 03 therefore exits 0 having written the *right* outputs to the *other* directory, and
`run()` at [:200-204](../ToxNatFilterPipeline/orchestrate_seed_sensitivity.py#L200-L204)
hits `sys.exit(1)` with "appeared to succeed BUT missing sentinels". **Stages 04 and 04b
never run.** `README.md:124-129` presents this as the way to retrain.
The same mismatch affects the 04b sentinel (`outputs_04b_LEAH_mpnn_DoubleFilter` vs the
`_natrelaxed` suffix the default adds).

### 1.2 The public tool and the paper disagree on the naturalness rule
[predict.py:132](../predict.py#L132) applies **plain argmax**:
`is_natural = (nat_idx == META_IDX) | (nat_idx == UNIREF_IDX)`. It never calls
`toxsynfilter.apply_nat_ratio` and exposes no `--nat-threshold`.
`README.md:11-19` says the relaxed rule (natural when `P(bindcraft) <= 0.8`) "is the default
of every inference entry point" and "Pass `--nat-threshold 0` to any of them" — neither is
true of `predict.py`. `README.md:177-179` then describes it correctly, so the README
contradicts itself. The relaxed-default commits (`9a3cb01`, `293f767`) touched 05, 06, 04b
and `eval_natfilter_3class` but not `predict.py`.

Author decision, with a consequence: routing `predict.py` through `apply_nat_ratio` means
regenerating `tests/expected_predictions.csv`.

### 1.3 Four sole producers of shipped panels are not Python
Out of scope for a Python inventory, but they **must ship** or the figure set is
unreproducible. They are listed in [`non_python_appendix.md`](non_python_appendix.md).
`R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426.R` is the most critical file in the repo
that this inventory does not cover — it produces the toxicity labels every ToxFilter head
trains on.

### 1.4 Two scripts cannot run outside this machine, and one is a bundle artifact
[panel_nat_threshold_sweep.py:36](../figures/scripts/panel_nat_threshold_sweep.py#L36) and
`tools/natfilter_rule_sensitivity.py` both
hardcode `Path('/stor/home/dhc837/ToxFilter_data')` instead of importing
`data_paths.DATA_ROOT`, so they ignore `$TOXFILTER_DATA_ROOT`. The identical literal was
deliberately removed from `tools/natfilter_cm_tables.py` on 2026-10-18 for exactly this
reason. **RESOLVED 2026-10-20:** `natfilter_rule_sensitivity.py` and `natfilter_cm_tables.py`
were both deleted when Fig 3d / 4b / untested_score_dist moved onto their native producers,
so only `panel_nat_threshold_sweep.py` remains. The claim that the output directory was a
shipped artifact at `docs/VERIFY_BUNDLE.md:175` was wrong when written — that line said the
directory is gitignored and NOT in the bundle.

### 1.5 Vendored third-party code with a licence gap
[tools/codon_optimization/CodonOptimize.py](../tools/codon_optimization/CodonOptimize.py)
carries no author, licence or attribution. Its only provenance is a comment in the sibling
`DARPA_bakeoff_optimize.py:5-8` naming the Forsberg lab's ForsbergLabScripts. The repo ships
under a single root MIT `LICENSE`, which would relicense another lab's code. It is
load-bearing (`run_dnachisel_optimize_designs.py` imports it) so it should **not** be cut —
it needs permission plus an attribution header, or replacement by a thin `dnachisel` wrapper.
Separately it runs a process-global `numpy.random.seed(123)` at import time.

---

## 2. The only scripts not marked KEEP

Per your standing rules, EXCLUDE was proposed only on positive evidence, and never on
"nothing imports it".

| Script | Call | Evidence |
|---|---|---|
| `tools/codon_optimization/DARPA_bakeoff_optimize.py` | **EXCLUDE** · OBSOLETE+EXPLORATORY | Its own header at `:4-7` says "not part of the reproducible pipeline". Both hardcoded paths (`/home2/s224567/...`) point into another user's home on a different cluster — I confirmed both are absent. The sibling `run_dnachisel_optimize_designs.py` does the same job against the in-repo module and a tracked input. **Caveat:** it is the only in-repo record of how the three bakeoff libraries' ordered nucleotides were produced. |
| `tools/make_lite_csv.py` | **EXCLUDE** · UTILITY+EXPLORATORY | Author-facing timing tool. Its output pattern `*_sample_lite{n}.csv` has no reader in any `.py`, `.sh` or notebook, and its input dir `Property_analysis/processed` is not in `package_for_release.py`'s plan, so it cannot run on a clone. |
| `figures/scripts/aux_replot_pr_overlay_matched.py` | **OPTIONAL** · EXPLORATORY+REPRODUCTION | `FIGURES.md:32` and `render_all_figures.sh:72` both name `01b_crosscheck_toxfilter.py` as Fig 3b's producer and this script as explicitly not the shipped panel. **Live hazard:** a bare run overwrites the exact file the collector publishes as main Fig 3b, with a different palette. See §4. |
| `tools/cluster_csv.py` | **OPTIONAL** · UTILITY+EXPLORATORY | Duplicates the MMseqs2 block already inlined at `00_cluster_and_split.py:61-116` and `02_train_natfilter_5class.py:170-201`, with different defaults, so it cannot be assumed to have produced any shipped `cluster_rep`. Independently useful; in no documented workflow. |
| `validation/.../plot_monoculture_subset.py` | **OPTIONAL** · EXPLORATORY+REPRODUCTION | Absent from all three registries (`FIGURES.md`, `render_all_figures.sh`, `collect_figures.py`) and no matching PNG in either gallery. Runnable on tracked data. Not downgraded further — a toxic/nontoxic sibling-pair comparison is a plausible supplemental. **Your call.** |
| `figures/scripts/panel_nat_threshold_choice.py` | **OPTIONAL** · EXPLORATORY+REPRODUCTION | Unregistered in `FIGURES.md` and `render_all_figures.sh`; gitignored inputs and output tree. Documents *why* the shipped operating point is `t = 0.2` (`CHOSEN_T` at `:34`). **Author-confirmed OPTIONAL 2026-10-19.** |
| `figures/scripts/panel_nat_threshold_sweep.py` | **OPTIONAL** · EXPLORATORY+REPRODUCTION | Same standing; single commit `37a47b3`. Its sweep is explicitly leakage-aware (`:10-13`, `:46-66` separate the in-sample library from each seed's held-out split). **Author-confirmed OPTIONAL 2026-10-19.** |
| `figures/scripts/plot_naturalness_vs_toxicity_auroc.py` | **OPTIONAL** · EXPLORATORY+REPRODUCTION | Same standing; single commit `c6c770b`. Measures the paper's stated premise (`:7-8`) on held-out BindCraft against the NGS depletion label. **Author-confirmed OPTIONAL 2026-10-19.** |

The audit had provisionally upgraded those last three to KEEP, on the grounds that they are
the only code justifying the shipped `t = 0.2` threshold. **The author overruled that on
2026-10-19**, so the original evidence-based call stands: unregistered in both figure
registries, with gitignored inputs and outputs. The per-file rationale remains in the CSV's
`reasoning` and `verifier_notes` columns.

**The `t = 0.2` operating point is justified by Figure 3e** (author, 2026-10-19), whose
producer `figures/scripts/panel_toxicity_funnel_5seed.py` is KEEP + REPRODUCTION at HIGH
confidence and reads the canonical ratio-override tree directly
(`TREE = "outputs_03_threshnat_p75"`, `:49`, with `--tree` to swap rules). So the shipped
release does carry a runnable, rule-sensitive demonstration of the operating point in a main
panel; the three OPTIONAL scripts above are supporting exploration, not the only evidence.
This retires the concern that prompted the provisional upgrade.

---

## 3. Execution workflows

### W1 — Public inference · the only workflow a clone runs with no external data
`predict.py` → `data_prep/embed_runner.py` → subprocess `data_prep/embed_sequences.py`
(ESM-C, 960-d mean pool, `prepend_m="m_conditional"`) → per-seed bundles from
`models/mfix0611/` loaded through `toxsynfilter.resolve_seed_paths` → 5-seed unanimity vote →
`inference/output/predictions.csv`.
Verified by `python -m unittest discover tests` — scores 12 stored embeddings against a
committed table, no ESM-C weights needed. Since 2026-10-30 the suite also runs the encode
step itself, which does need the weights; see the note at the top. All 16 model bundles are tracked (81 MB).

### W2 — Labels · NGS → toxicity calls
Outside repo: FASTQ → cutadapt/minimap2/samtools → per-sample count CSVs.
In repo: `DESEQ2_pipeline_080426.R {7k,30k}` → timestamped run dir →
**`promote_deseq2_labels.py`** (the one manual lift; writes `LABELS_PROVENANCE.json` only
on `--force`) → `data/T2_M1_vs_M2_DESeq2_shrunken_{7k,30k}.csv` = **the labels**.
Only Python step: `promote_deseq2_labels.py`.

### W3 — Data prep · labels → leakage-safe splits
`00_consolidate_data.py` (joins labels to reference FASTAs, translates, applies
`padj < 0.05 AND log2FC < -1`) → subprocess `embed_sequences.py --prepend-m never` →
`df_original_mfix0603.csv` → `00_cluster_and_split.py` (MMseqs2 30% id / 80% cov,
four sentinel clusters held out whole, 80/20 whole-cluster split, two integrity assertions)
→ `splits_mfix0611_seed<S>/` × 5 seeds.
Needs MMseqs2 on `PATH`. **Unseeded clustering ⇒ splits are not bit-reproducible.**

### W4 — Training + inference · the orchestrated chain
`orchestrate_seed_sensitivity.py` subprocess-runs, per seed:
`00_cluster_and_split` → `aux_matched_hyperparam_comparison` → `01_train_toxfilter` ×2
(BC + META heads) → `01b_crosscheck_toxfilter` → `02_train_natfilter` →
`03_combined_inference` → `04_predict_leah` → `04b_predict_leah_double_filter`.
Resume is sentinel-existence based, not freshness based — `--force` is required after an
input change. **See §1.1: this chain currently aborts at stage 03.**

### W5 — Figures
`bash tools/render_all_figures.sh [--run] [--full] [target]` — 34 targets in three tiers,
each with a required `cwd`, then `collect_figures.py` copies into `figures/main/` and
`figures/supplemental/` and `--check` reports staleness. Quick tier rebuilds from a stored
table or coordinate cache; the 8 slow targets retrain, re-infer, recompute SHAP or rewrite
the label directory. `FIGURES.md` is the panel → script map and is load-bearing because
several scripts write to relative paths.

### W6 — Rescue (Figure 5)
`bindcraft_rescue_pipeline/` 00→09, run with that directory as `cwd`. Needs **two external
environments**: LigandMPNN/SolubleMPNN (stage 03) and BindCraft AF2 + PyRosetta (05, 05b).
Has its own README. Stages 00–02 default to absolute paths inside the unpublished
DARPA-RIDDL tree; their outputs ship pre-built, so they are provenance records rather than
runnable steps.

### W7 — Side branches
- **ESM-C pLL baseline:** `build_pll_inputs.py` → `compute_esmc_pll.py`
  (+ `validate_esmc_pll_shuffle.py` control) → **tracked** `pll_*.csv` →
  `esmc_pll_vs_natfilter.ipynb`. Intermediates are committed so the notebook runs on CPU.
- **SHAP:** `09_shap_pc_property_analysis.py` (`--from-slices` reproduces the shipped
  beeswarms; a fresh KernelSHAP run does not, it is unseeded) / `09c_regenerate_heatmaps.py`.
- **Embedding regeneration:** `tools/embed_all.sh` → `tools/_manifest_query.py` →
  `embed_sequences.py`, driven by the tracked `tools/embeddings_manifest.json`.
- **Release packaging:** `tools/package_for_release.py`.

---

## 4. Overwrite hazards — a no-argument run destroys a tracked figure input

Four scripts default to writing over files that are tracked in git and are figure inputs.
Worth fixing before strangers run them.

| Script | What a bare run overwrites |
|---|---|
| `figures/scripts/aux_replot_pr_overlay_matched.py` | The exact file published as **main Fig 3b**, with a deliberately different palette (`:30-32` dir + `:39` stem + `:45` out_dir default). |
| `validation/.../tidy_monoculture_od.py` (root) | `monoculture_odtrial2_tidy.csv` — the tracked trial-2 table `combine_trials.py:25` reads as **Fig 1c**'s input (`:182` outdir + `:211` hardcoded name). |
| `ToxNatFilterPipeline/data_prep/prepare_leah_embeddings.py` | `12k_esmc_embeddings{,_mpnn,_no_mpnn}.csv` in place — the files `data_paths.py:46-47` hands to 04/04b (`:49` defaults `--out-dir` to `DATA_ROOT`, no guard). |
| `naturalness_analysis/summarize_overlap_report.py` | Lookalike CSVs beside its input (`:175`, `:191`), which are tracked figure inputs. |

Related, and already handled correctly: `data_paths.STANDALONE_SPLITS_SINK` (`:122-127`)
exists precisely so a bare `00_cluster_and_split.py` cannot overwrite the canonical splits
the shipped models were trained on. That guard is deliberate — do not "simplify" it.

---

## 5. Methods-integrity notes

Where the sensitive machinery lives, and what an auditor should know.

**Data-leakage prevention — implemented correctly, but unverifiable by a public user.**
MMseqs2 clustering and whole-cluster splitting are at
`00_cluster_and_split.py:61-116` (clustering), `:121-134,:287-301` (sentinel holdout) and
`:310-319` (integrity assertion). `01_train_toxfilter.py:723-727` re-asserts it inside CV.
Both assertions only fire *while regenerating*, which `00` refuses by default because
MMseqs2 is unseeded. **Gap:** nothing checks the *shipped* `cluster_assignments.csv`. A
~15-line `tests/test_split_integrity.py` asserting each `cluster_rep` maps to exactly one
split, and that no sentinel rep appears elsewhere, would make the central claim
independently checkable on a clone. Recommended, not required.

**In-sample by design, and fine.** `06_filter_unanimous_toxic_bindcraft.py` scores
Train+Test bindcraft together, so the Fig 5 rescue-parent list is predominantly in-sample.
Rescue is a proof of concept, so parent *selection* does not need a held-out guarantee.
Author-confirmed 2026-10-19; no change needed.

Similarly, `01_train_toxfilter.py` does model selection (`:349-359`, `:764`) and derives the
deployed thresholds from OOF scores (`:783`) on the *same* `StratifiedGroupKFold` folds and
seed, so the OOF precision printed beside each target is optimistically biased relative to
the held-out test column. The held-out numbers are the honest ones.

**Thresholds.** BC head = 75%-precision point resolved per seed from the bundle
(`toxsynfilter.threshold_from_bundle`, which raises rather than silently defaulting —
good). META head = MCC-optimal, no precision fallback. NatFilter = relaxed ratio, natural
when `P(bindcraft) <= 0.8` (`toxsynfilter.apply_nat_ratio`). Note
`toxsynfilter.resolve_seed_paths` silently **prefers** an `AP-based_BC_platt` bundle
when exactly one exists — no Platt directory exists in the shipped tree, so public users get
`AP-based_BC`, but the preference is implicit and worth a comment.

**Random seeds.** Five canonical seeds 5132026–5132030 (`data_paths.py:22-23`).
Three documented non-reproducibility sources: unseeded MMseqs2, unseeded UMAP, unseeded
KernelSHAP — all three handled by shipping the stored artifact as the published one.
**Two seed anomalies:** `02_train_natfilter.py:27` sets `SEED = 5112026`, which is not a
canonical seed and reads as a 513→511 typo (the orchestrator passes `--seed` explicitly, so
shipped bundles are unaffected — but a standalone run trains on a seed in no provenance
record). And `makePieChart.py:24`, `aux_compute_PCA_embeddings.py:22` and
`analyze_lookalike_toxicity.py:52` hardcode `splits_dir(5132026)` while `FIGURES.md:51`
names 5132030 as the representative seed.

**Duplicated split logic.** `02_train_natfilter_5class.py:162-256` **copies** `cluster_all`,
`attach_clusters` and `two_way_split` from `00_cluster_and_split.py` (acknowledged in the
comment at `:162`) and runs its own MMseqs2 pass at `:278`. So the release ships two
independent implementations of the leakage control, and the 5-class split is independent of
the canonical splits. (My own briefing to the audit agents wrongly said this was an *import*;
the verifier caught it.)

---

## 6. Documentation drift behind the relaxed-NatFilter migration

Not code defects, but they will mislead a reproducer. All are one-line fixes.

| Location | Says | Actually |
|---|---|---|
| `README.md:11-19` | relaxed is the default of *every* inference entry point | not `predict.py` (§1.2) |
| `eval_natfilter_3class_on_generated.py:3-6` | "plain per-seed rule … byte-identical to every previously shipped run" | argparse default is the relaxed 0.2 override (`:67-68`) |
| `04b_predict_leah_double_filter.py:1` | "argmax NatFilter" | default is relaxed 0.2 (`:70-71`, applied `:135-137`) |
| `tests/test_nat_ratio.py:11-16` (file retired 2026-10-30) | callers without `--nat-threshold` are byte-identical to shipped runs | every caller now defaults to relaxed |
| rescue `README.md:26,46-47` | "ratio-0.2 override … is **not** applied here" | stage 04's default is `NAT_RATIO_DEFAULT = 0.2` |
| rescue `README.md:82-83` | stage 08 selects `pass_all_filters == True` | `08:74-77` also requires `toxfilter_pass` AND `naturalness_pass` |
| `08_export_rescue_candidates.py:72-73` | gates are "majority-vote across seeds" | stage 04 ships 5/5 unanimity |
| `docs/BUNDLE.md:43` | MMseqs2 needed for "stage 00" only | `02_train_natfilter_5class.py:172-183` shells out to it too |
| `orchestrate_seed_sensitivity.py:220-221` | cites a `--min-bc-mm` guard | no such flag exists anywhere |
| `figures/scripts/README_cart_panels.md:11,23` | default input `outputs_04b_LEAH_mpnn_DoubleFilter`; natural = argmax | code defaults to the tracked `leah_canonical` table built under relaxed 0.2 |
| `CLAUDE.md` (untracked) | Fig 3d counts hardcoded at `render_confusion_matrices.py:275` | removed 2026-10-14/18; all counts now read from tracked tables |

Also: `collate_seed_predictions.py:21` still reads `outputs_03_thresh_p75` — the **retired
metagenomic-only** tree that a default `03` run no longer writes. Any existing `collated/`
table was produced under the legacy rule.

---

## 7. Release hygiene

- **Collaborator names in the public API.** `data_paths.py:43-48`
  (`LEAH_MPNN_EMBEDDINGS`, `LEAH_RESULTS`), ~16 tracked files with `leah` in filenames or
  variables, `validation/kaci_ivtt/` and a tracked `Kaci_ivtt_tox.csv` of a collaborator's
  raw measurements. Needs a data-release + co-authorship sign-off, and possibly renaming to
  neutral identifiers (`cart_12k`, `ivtt_validation`) — which is a repo-wide rename best
  done before the first public commit, not after.
- **`.vscode/launch.json` is tracked** and embeds the author's absolute home paths. No
  reproduction value; recommend untracking.
- **`validation/Toxicity of potential inhibitors.xlsx`** is tracked with zero consumers
  anywhere in the repo. Identify or drop.
- **`tools/package_for_release.py` vendors out-of-repo code** into the public bundle:
  `:135` packages `/stor/work/.../6klib/scripts/count_fasta_occurences.py`, a file in no
  inventory and under no stated licence. It also reads three other lab-only absolute trees
  (`:21`, `:90`, `:123`), and a missing source is only a stderr WARNING — so a bundle can be
  built silently incomplete.
- **No CI.** Three tests ship with no workflow, no `conftest.py`, no `pyproject.toml`. A
  minimal GitHub Actions job running `python -m unittest discover tests` would make the
  release self-verifying for the cost of ~10 lines.
- **`docs/figure_audit/` (13 files, ~900 KB) is untracked**, so the line-anchored audit notes
  that currently document 8 otherwise-undocumented scripts **will not ship**. Decide whether
  they are release material.

---

## 8. Ambiguous — needs your decision

39 rows carry `needs-human-review`. These are the ones where I could not responsibly decide,
ranked by consequence. Full per-file detail is in the CSV's `verifier_notes` column.

1. **`predict.py` naturalness rule** — align the public tool with the paper, or carve it out
   in the README? Regenerating `tests/expected_predictions.csv` is the cost. (§1.2)
2. **Orchestrator stage-03/04b sentinels** — fix the directory derivation before release.
   Without it the documented retrain path does not complete. (§1.1)
3. **Collaborator naming and data permission** — the one item that is cheapest now and
   most expensive after the repo is public. (§7)
4. **`CodonOptimize.py` licence** — permission + attribution header, or replace with a
   `dnachisel` wrapper? (§1.5)
5. ~~**The three unregistered threshold/premise scripts**~~ — **RESOLVED 2026-10-19: author
   confirmed OPTIONAL.** The threshold justification is carried by prose and tables, not by
   shipped code. (§2)
6. ~~**Four shipped rescue supplementals have no `FIGURES.md` row**~~ — **RESOLVED
   2026-10-19:** four rows added plus targets `rescueumap_each` and `rescuepanels`.
7. ~~**Two SHAP beeswarms are reproducible but unwired**~~ — **RESOLVED 2026-10-19:**
   `always`-tier target `shapbees` runs `--from-slices` twice; row added.
8. ~~**The monoculture tidy chain is undocumented**~~ — **RESOLVED 2026-10-19:** new
   "Monoculture tidy chain" section in `FIGURES.md` documents
   `tidy_monoculture_od.py` (×3, not interchangeable) → `combine_trials.py` →
   `monoculture_od_combined_tidy.csv`, and names the overwrite hazard.
9. ~~**Rescue parent mismatch**~~ — **RESOLVED 2026-10-19: not a mismatch, it is history.**
   Both automatic parents (`T01A1279`/`T01A1470`) were run; only `T01A1470` yielded anything
   testable in monoculture, so `T01A1011` was added from a separate run on higher-magnitude
   DESeq2 log2FC depletion and 4-of-5 ToxFilter seeds. Recorded in `PROVENANCE.md`.
10. ~~**`05_predict_general_DF_inference_multiseed.py` cannot run as documented**~~ —
    **RESOLVED 2026-10-19.** `untested_full` now runs three explicit arms and `FIGURES.md`
    records the required flags. **There is no rule decision here** — an earlier draft of this
    section wrongly called one open. The shipped `untested_score_dist` supplemental **is** on
    the canonical relaxed rule: `panel_untested_score_dist.py` recomputes naturalness itself
    from the stored per-seed probabilities at ratio 0.2 (`:59`, `:76-80`). The stored
    `untested_*` tables must therefore stay **argmax**, because `:113-115` asserts the base
    rule against their `double_pass__<seed>` columns before plotting. So the target's
    `--nat-threshold 0` is load-bearing, and regenerating those tables relaxed would break
    the self-check.
11. **Fig 4b / 5c rebuild inputs** — **DOWNGRADED 2026-10-19: not broken.** An earlier draft
    called this blocking; it is not. Both panels **render on a clean clone**, because their
    input tables are tracked: Fig 4b's `confusion_matrix_summary_canonical.csv` (5 tracked
    files in `outputs/eval_natfilter_3class_on_generated/`) and Fig 5c's
    `outputs/rescue_funnel/` (3 tracked). Only *re-deriving* those tables from scratch is
    blocked, which needs the gitignored `outputs_natfilter_rule_sensitivity/` and the six
    Tier-2 AF2 trees. That matches `FIGURES.md`'s existing position that for several of these
    directories the stored table **is** the figure.
12. **`validation/.../tidy_monoculture_od.R`** — a 265-line R file beside the 221-line root
    `.py` with the same name and interface. Is the `.R` the superseded predecessor? If so it
    is the one genuine OBSOLETE candidate I did not classify (it is not Python).
13. **`tools/run_relaxed_natfilter.sh`** — **RETIRED in `4b5cb6f` (2026-10-19).** Its premise
    ("relaxed is a non-default side experiment") was inverted by `9a3cb01`. It also encoded
    the only written recipe
    for the Fig 5c AF2 symlink collection.
14. **`natfilter_pca20.pkl` pickles `threshold=0.15`** while the trainer default is now 0.2.
    Should the released trainer reproduce the shipped bundle byte-for-byte, or ship the
    corrected default? Nothing reads the pickled value to make a decision.
15. **`aux_matched_hyperparam_comparison.py:55`** defaults `--output-dir` to a pre-mfix
    `outputs_0513/` tree nothing else references. Both documented invocations override it.

---

## 9. Method, and where it is weak

**Pipeline.** Inline scouting (structure, docs, import graph, orchestrator stages, figure
targets, git recency, absolute-path audit) → 6 parallel subsystem inventory agents, each
reading every assigned file → 6 adversarial verifiers prompted to *refute*, attacking
EXCLUDE/OBSOLETE calls first → 3 cross-cutting audits → deterministic assembly, with
coverage asserted (`assert not missing`).

**Corrections accepted: 30.** The verifiers caught real errors, including two in my own
briefing. Category edits were applied through an explicit, auditable map in the build script
rather than by free-text patching; every one is listed with its evidence in the CSV.

**Known weaknesses, stated rather than hidden:**

1. **My "24 scripts have zero documentation references" figure was wrong.** In this shell
   `grep` is a gitignore-aware wrapper function, so my recursive search silently skipped the
   13 untracked `docs/figure_audit/*.md` files. Re-run with `command grep`, the true
   zero-reference set is **11**, not 24 — 8 of the files I flagged are documented there.
   I seeded the wrong number into the audit brief; it biased agents toward scrutinising
   8 files harder than warranted, which is the safe direction, but it was still wrong.
2. **Nothing was executed.** Every claim is from reading code, docs and git history. "Cannot
   run" findings rest on absent paths and missing argparse defaults, not on observed failures.
   §1.1 in particular is a strong static inference about control flow, not a test run.
3. **17 of 98 rows are MEDIUM confidence**, concentrated in `validation/monoculture/` and
   `tools/`, where the question is usually "does this feed a manuscript panel?" — which the
   three registries answer incompletely and only you can settle.
4. **Per project rule, no CSV was read beyond 3 rows**, so claims about *data* content
   (row counts, column presence) are inherited from code and docs, not verified against the
   files.
5. **The 2 EXCLUDE calls are the riskiest output here.** Both were verified by hand and both
   are recoverable from git. Neither removes a manuscript analysis; `DARPA_bakeoff_optimize.py`
   does remove an ordering-provenance record, which is noted in its row.
