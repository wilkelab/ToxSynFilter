# TODO

## Active
- [ ] continue editing the scripts for conciseness. start with orchestrate_seed_sensitivity
The META head of 01 was never trained post-edit — my smoke run was --head bc only. The META path is textually clean but unexecuted, including its meta_mcc_threshold computation.
No orchestrator run. orchestrate_seed_sensitivity.py was never invoked, so end-to-end step wiring (sentinels, --meta-threshold plumbing) is unverified for seeds other than 5132030.
04 end-to-end — I tested load_oof_bundle in isolation, not the full script (needs the Leah embeddings CSV). Downstream handling of threshold_target=None for META is proven in 01b but not in 04's plotting/CSV code.
- [x] replot_01_curves.py was outdated for META threshold labeling — confirmed, it marked the
      20% precision sweep row instead of the deployed OOF-MCC threshold. Fixed; ships in
      commit bundle 3 below.

## Commit bundles — the 2026-09-07 audit work (done 2026-09-22)
66 changed paths. Landed on main as 11 commits, plus 2 topic branches. FIGURES.md/PROVENANCE.md
went last so the manifests describe the final tree. .gitignore and PROVENANCE.md each carried
hunks for several commits; split by staging progressive file contents, since git add -p isn't
available in this environment.

- [ ] 1. esmc-pll baseline. STILL DEFERRED, uncommitted in the worktree. The two .py files are
      fine; the markdown between the notebook cells reads LLM-ish and needs rewriting in my
      voice first. Could also split and land the .py files alone.
- [x] 2. volcano highlights (22c726f). Verified: PNGs re-rendered in place, DESeq2 CSVs
      untouched, both collected panels byte-identical to their run dirs. 13-ID list confirmed.
- [x] 3. META PR curve at the deployed MCC threshold (79b5d4e). Re-render reproduced the
      committed PNG byte-for-byte; all 5 seeds pass the new validators.
- [x] 4. Fig 6c defaults to summary_unan5 (c49a358). Proven by re-render: new default is
      byte-identical to the shipped panel, old default is not (56.85% vs 44.25% at T=0.3).
- [x] 5. growth-panel legends + Fig 1c induced-only (3ae860d). Both Fig 1c panels trace to
      their sources by md5. Folded in the rfd3 --only help-text fix.
- [x] 6. figures/ package docs (eed774e). AST-identical with docstrings stripped.
- [x] 7. PropertyAnalysis docs (217b6df).
- [x] 8. pipeline + DESeq2 docs (3aaed52).
- [x] 9. monoculture tidy docs (20f01ec). Fixed a real sign error: an elevated blank LOWERS
      OD600_corr (it is subtracted); the old text said it inflated it.
- [x] 10. K+E notebook narrative (92f1fb7). Nothing re-run; no computed number moved.
- [x] 11. ref7k/ref30k nt provenance, PROVENANCE Part 4b (010cc0a). The 911 Twist order CLI
      went to branch `codon-order-911` instead — that order was never placed.
- [x] 12. K+E panel re-cuts -> branch `ke-panel-recuts` (8a7e5c1), kept off main.
- [x] 13. FIGURES/PROVENANCE audit refresh (8b2d5c0).
- [x] housekeeping: ignore local scratch (0c32d0a) — 911 CSVs and figures/temp.

All three audit docs (STATUS, REPORT, the duplicate .ipynb) are gitignored: internal working
notes, not something a fresh clone should carry. Their resolutions live in FIGURES.md and
PROVENANCE.md instead, and no tracked file links to them any more.

Still open from the audit, not addressed here:
- [ ] figures/README.md:157 cites figure_style.py:75 for the external-path basename collapse;
      :75 is `def std_stem` and the collapse is a few lines below
- [ ] KE notebook `cv_auc` fits StandardScaler before splitting folds (audit KE-F03) — move
      scaling inside each training fold. Prior fold-corrected check moved AUC by <=5.1e-5 and
      no plotted supplemental depends on those CV scores
- [ ] Fig 5c significance is computed over individual sequences while Fig 5e resamples teams
      (audit D-F06) — state the sequence-level estimand or do a team-aware analysis
- [ ] the two R density producers plot KDE x group size; y-axis should read sequences per unit
      log2 fold change, not counts (audit F-F05/L-F04)
- [ ] collected metagenomic log2FC-density PNG has no identified current producer (audit L-F15)

## Backlog
- [ ]

## Done
- [x] Centralized embeddings (2026-08-18). `tools/embeddings_manifest.json` declares all 10
      artifacts + their `--prepend-m` policy; `tools/embed_all.sh` drives them through
      embed_sequences.py (dry-run by default). Deleted the duplicate engine
      `rescue_lib.esmc_embed` and `tools/embed_probe.py`; 04_predict_doublefilter now goes
      through the shared `data_prep/embed_runner.py` and was verified byte-identical.
      NOT collapsed, deliberately: `00_consolidate_data.py` and `prepare_leah_embeddings.py`
      keep their own embed calls because embedding is a small step inside DESeq2-label
      building / mpnn join+split respectively; `aux_build_5class_embeddings_mfix.py` never
      embedded anything (it symlinks and concatenates).
- [x] Public inference entry point (2026-08-18). `predict.py` + `inference/` + README rewrite
      (setup / score-your-own / reproduce). Zenodo DOI still a placeholder.
