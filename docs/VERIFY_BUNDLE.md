# Verifying the bundle, part by part

Seven independent checks. Each states what it proves, the command, and the number you
should see. Run them in order — a failure tells you which link is broken rather than just
"it doesn't work".

Checks 1–4 are cheap (seconds to a couple of minutes). Check 5 takes ~5 min. Checks 6–7 are
optional and heavy.

Set this up once:

```bash
tar -xzf toxfilter_bundle.tar.gz
export BUNDLE=$PWD/toxfilter_bundle
export TOXFILTER_DATA_ROOT=$BUNDLE/ToxFilter_data
export BITS_TO_BINDERS_DATA=$BUNDLE/bits_to_binders_data

git clone <repo-url> ToxicityFilter && cd ToxicityFilter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## 1 · The archive arrived intact

*Proves: nothing was corrupted in transit to or from Box.*

```bash
gzip -t toxfilter_bundle.tar.gz && echo "archive OK"
tar -tzf toxfilter_bundle.tar.gz | wc -l
```

**Expect:** `archive OK`, and **180** entries (129 files plus their directories).

If the entry count is right but a later check fails, suspect the data, not the transfer.

---

## 2 · The layout is what the code expects

*Proves: the two environment variables are enough — no path editing.*

```bash
ls $BUNDLE
python -c "
import sys; sys.path.insert(0,'.')
import data_paths as d
from pathlib import Path
for n in ['DATA_ROOT','CANONICAL_SPLITS','DF_ORIGINAL','UNIREF_EMBEDDINGS',
          'LEAH_MPNN_EMBEDDINGS','LEAH_GLOBALID_EMBEDDINGS','LEAH_RESULTS']:
    p = getattr(d, n)
    print(('OK      ' if Path(p).exists() else 'MISSING ') + n, p)"
```

**Expect:** five top-level entries (`BaseSpace`, `ToxFilter_data`, `bits_to_binders_data`,
`raw_fastq`, `README_BUNDLE.md`) and **`OK` on all seven paths**.

Any `MISSING` here means the env vars are wrong or the extract was partial — fix before going on.

---

## 3 · The read counts are the ones the paper used

*Proves: the NGS stage output in the repo matches what produced the published labels.*

The 30 count CSVs are committed in the repo, so this checks the repo, not the bundle:

```bash
ls R_scripts/Deseq2_pipeline/GSAF_data_7k/*.csv | wc -l     # expect 15
ls R_scripts/Deseq2_pipeline/GSAF_data_30k/*.csv | wc -l    # expect 15
md5sum R_scripts/Deseq2_pipeline/GSAF_data_7k/Doug_7k_T0M1R1-ds.*_R1R2_read_id_counts.csv
```

**Expect:** 15 and 15, and md5 `5d9a5d8e1f53c7247a3a597ed785db32`.

---

## 4 · The splits are sound

*Proves: no train/test leakage, and the homology-aware split did what it claims.*

```bash
python - <<'PY'
import os, polars as pl
from pathlib import Path
S = Path(os.environ["TOXFILTER_DATA_ROOT"]) / "splits_mfix0611_seed5132030"
cols = ["ID","source_class","cluster_rep","split"]
tr = pl.concat([pl.read_csv(S/f"Train_{s}.csv", columns=cols)
                for s in ["bindcraft","metagenomic","uniref"]])
te = pl.read_csv(S/"Test_combined.csv", columns=cols)
print("train rows", tr.height, " test rows", te.height)
print("ID overlap          :", len(set(tr['ID']) & set(te['ID'])))
print("cluster_rep overlap :", len(set(tr['cluster_rep']) & set(te['cluster_rep'])))
sent = {"t08a0445","t08a0263","t08a0152","t03a0593"}
allids = {i.lower() for i in tr['ID']} | {i.lower() for i in te['ID']}
print("sentinels leaked in :", sorted(sent & allids))
PY
```

**Expect:**

```
train rows 67996  test rows 16938
ID overlap          : 0
cluster_rep overlap : 0
sentinels leaked in : []
```

The cluster overlap is the important one. **Zero** means no sequence in the test set shares
a 30%-identity cluster with anything in training — if this is non-zero the split is
contaminated and every downstream metric is optimistic.

---

## 5 · The models reproduce their published predictions

*Proves: the bundled splits + the repo's models give exactly the recorded results. This is
the single most informative check — if it passes, the data half of the pipeline is correct.*

```bash
cd ToxNatFilterPipeline
CUDA_VISIBLE_DEVICES="" python 03_combined_inference.py \
  --bc-tox-model ../models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl \
  --nat-model    ../models/mfix0611/seed_5132030/natfilter_pca20.pkl \
  --output-dir /tmp/verify_03 --output-dir-thresh /tmp/verify_03/thresh
cat /tmp/verify_03/summary_counts.csv
```

**Expect exactly:**

```
group,n,bindcraft,metagenomic,uniref
strict,6842,13,4505,2324
lenient,15340,13,5409,9918
nontoxic_bc_natfilter_bindcraft,1362,1289,53,20
```

CPU only, ~5 minutes. scikit-learn will warn that the bundles were pickled under 1.8.0 —
that is expected and does not change predictions (checked against 1.9.0).

If the counts differ, the splits or the models are not the ones this project shipped.

---

## 6 · A figure rebuilds *(optional)*

*Proves: the figure layer works end to end.* Figure 4c is the cheapest — its input is
committed, so it needs no bundle data at all:

```bash
cd ..           # repo root
python figures/render_confusion_matrices.py
```

**Expect** `figures/cm_playground_natgen.png`, whose top row reads **2954 / 48 / 6** and
**98.2% ± 0.1 / 1.6% ± 0.1 / 0.2% ± 0.1**.

To regenerate its input from the bundle instead of trusting the committed copy:

```bash
cd ToxNatFilterPipeline && python eval_natfilter_3class_on_generated.py
```

That is ~2 min on CPU and must be run from `ToxNatFilterPipeline/` — the script writes a
cwd-relative output directory while the renderer reads a fixed one.

---

## 7 · Rebuilding from the raw reads *(optional, heavy)*

*Proves: the whole chain, from the sequencer.* Only worth doing if you distrust the
committed count CSVs. Needs cutadapt, minimap2, samtools and a few hours.

```bash
ls $BUNDLE/raw_fastq | wc -l                      # expect 30 sample directories
ls $BUNDLE/raw_fastq/*/ | grep -c fastq.gz        # expect 60 files
```

The two producing scripts are in `$BUNDLE/BaseSpace/FirstToxGSAFrun/scripts/DualReadScripts/`.
**They contain absolute paths to the original sequencing tree** — edit `REFERENCE`,
`ADAPTOR_LIST` and `INPUT` at the top of each, and rewrite the sample lists
(`fastqc_input_{7k,30k}.txt`) to point at `$BUNDLE/raw_fastq/`. Then compare your
`*_read_id_counts.csv` against the committed ones from check 3.

---

## Re-deriving the labels yourself

Independent of the checks above, and the most direct test of the DESeq2 stage:

```bash
cd R_scripts/Deseq2_pipeline
Rscript DESEQ2_pipeline_080426_7k.R          # ~2 min
Rscript DESEQ2_pipeline_080426_30k.R         # ~8 min
python promote_deseq2_labels.py              # compares, writes nothing
```

**Expect:**

```
lib   source run                rows  toxic   current labels
7k    <your timestamp>          7330   2032   same labels (bytes differ — float formatting only)
30k   <your timestamp>         29957   2200   same labels (bytes differ — float formatting only)
```

`same labels` is the pass condition. It compares **toxic calls**, not bytes, because
re-running DESeq2 moves the last decimal places without moving a single label — a byte
comparison would report a difference on a perfectly good run. Add `--force` to adopt your
run as the labels and record its provenance in `data/LABELS_PROVENANCE.json`.

---

## What is expected *not* to reproduce

Do not treat these as failures:

| | |
|---|---|
| **Re-running `00_cluster_and_split.py`** | MMseqs2 is unseeded — you get a different split (~4.6% of IDs change cluster representative) and therefore slightly different retrained models. Use the bundled splits to match the paper. |
| **Retraining the models** | Follows from the above. The shipped models correspond to the shipped splits. |
| **The rescue pipeline** | SolubleMPNN sampling is stochastic. Expect the funnel *shape* (10,002 → 8,937 → 3,873 → 601 → 27) and the temperature trend, not the same sequences. |
| **SHAP top-10 PC lists** | KernelSHAP is not seeded. Leading PCs are stable; the tail reorders between identical runs. |
| **Byte-level CSV equality after re-running DESeq2** | Float formatting drifts ~1e-7. Compare labels, not bytes. |
