# TODO

## Active
- [ ] continue editing the scripts for conciseness. start with orchestrate_seed_sensitivity
The META head of 01 was never trained post-edit — my smoke run was --head bc only. The META path is textually clean but unexecuted, including its meta_mcc_threshold computation.
No orchestrator run. orchestrate_seed_sensitivity.py was never invoked, so end-to-end step wiring (sentinels, --meta-threshold plumbing) is unverified for seeds other than 5132030.
04 end-to-end — I tested load_oof_bundle in isolation, not the full script (needs the Leah embeddings CSV). Downstream handling of threshold_target=None for META is proven in 01b but not in 04's plotting/CSV code.
- [ ] I think replot_01_curves.py is outdated for META threshold labeling. Double check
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
