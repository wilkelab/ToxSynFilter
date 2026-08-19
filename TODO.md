# TODO

## Active
- [ ] continue editing the scripts for conciseness. start with orchestrate_seed_sensitivity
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
