# Checking that everything works

Seven tests. Each one says what it proves, what to run, and the number you should get. Run
them in order, so a failure tells you which piece is broken instead of just "it doesn't work".

Tests 1–4 take seconds. Test 5 takes about 5 minutes. Tests 6 and 7 are optional.

Set up once:

```bash
cd external_data
./setup_links.sh
export TOXFILTER_DATA_ROOT=$PWD/ToxFilter_data
export BITS_TO_BINDERS_DATA=$PWD/bits_to_binders_data

cd ../ToxicityFilter                    # your clone, whatever it is named
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Cloning names that folder after the repo, so it is `ToxicityFilter/` unless you renamed it.
Substitute your own name wherever it appears below.

The numbers below are exact. If one comes out close but not identical, a differently
versioned package is the first thing to suspect.

---

## 1 · The download arrived complete

```bash
ls -d */                      # from the folder holding both: your clone and external_data/
find external_data -type f | wc -l
git log --oneline -1          # from inside your clone
```

**Expect:** both folders listed, **82** files under `external_data`, and a working `git log`.

If `git log` fails, the `.git` folder did not survive the transfer. Nothing here needs git
history, so you can still use everything.

---

## 2 · The code can find the data

```bash
python -c "
import sys; sys.path.insert(0,'.')
import data_paths as d
from pathlib import Path
for n in ['DATA_ROOT','CANONICAL_SPLITS','DF_ORIGINAL','UNIREF_EMBEDDINGS',
          'LEAH_MPNN_EMBEDDINGS','LEAH_RESULTS',
          'GSAF_REFS','RESCUE_INPUTS','RESCUE_UMAP_CACHE']:
    p = getattr(d, n)
    print(('OK      ' if Path(p).exists() else 'MISSING ') + n, p)"
```

**Expect:** `OK` on all nine.

Any `MISSING` means the two variables are wrong or the download was incomplete. Fix it
before going further.

The last three fall back to original lab paths if they are not found in the download, so on
a machine that has those, `OK` means "found somewhere", not "found in the download".

---

## 3 · The read counts are the ones the paper used

These 30 files are in the repo, and there is a second copy inside the sequencing archive, so
this also confirms the two agree.

```bash
ls R_scripts/Deseq2_pipeline/GSAF_data_7k/*.csv | wc -l     # expect 15
ls R_scripts/Deseq2_pipeline/GSAF_data_30k/*.csv | wc -l    # expect 15
md5sum R_scripts/Deseq2_pipeline/GSAF_data_7k/Doug_7k_T0M1R1-ds.*_R1R2_read_id_counts.csv
```

**Expect:** 15 and 15, and md5 `5d9a5d8e1f53c7247a3a597ed785db32`.

---

## 4 · The train/test split is clean

This is the one that matters most for trusting any score.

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

The cluster overlap is the important line. **Zero** means nothing in the test set is similar
to anything the model trained on. If it is not zero, every score you get is too good.

---

## 5 · The models give their published answers

The most informative test. If this passes, the data side of the pipeline is correct.

```bash
cd ToxNatFilterPipeline
CUDA_VISIBLE_DEVICES="" python inference/03_combined_inference.py \
  --bc-tox-model ../models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl \
  --nat-model    ../models/mfix0611/seed_5132030/natfilter_pca20.pkl \
  --output-dir /tmp/verify_03 --output-dir-thresh /tmp/verify_03/thresh
cat /tmp/verify_03/summary_counts.csv
```

**Expect exactly:**

```
group,n,bindcraft,metagenomic,uniref
double_pass,15340,13,5409,9918
nontoxic_bc_natfilter_bindcraft,1362,1289,53,20
```

Runs on CPU, about 5 minutes. A warning that the models were saved under scikit-learn 1.8.0
is expected and does not change the answers.

If the counts differ, the splits or the models are not the ones this project shipped.

---

## 6 · A figure rebuilds *(optional)*

Figure 4c is cheapest — its input is in the repo, so it needs no downloaded data.

```bash
cd ..           # repo root
python figures/scripts/render_confusion_matrices.py
```

**Expect** `figures/_renders/cm_playground_natgen.png`, top row reading **2954 / 48 / 6** and
**98.2% ± 0.1 / 1.6% ± 0.1 / 0.2% ± 0.1**.

To rebuild its input instead of trusting the copy in the repo:

```bash
cd ToxNatFilterPipeline && python eval_natfilter_3class_on_generated.py
```

About 2 minutes on CPU. It must run from inside `ToxNatFilterPipeline/`, because it writes
to a folder relative to wherever you launch it.

---

## 7 · Rebuilding from the sequencing reads *(optional, heavy)*

Needs `NGS_raw_toxicity.tar.gz` (18.2 GB), plus `cutadapt`, `minimap2`, and `samtools`.
Expect hours and roughly 30 GB of free space once unpacked.

```bash
tar -xzf NGS_raw_toxicity.tar.gz -C <somewhere with 30 GB free>
```

Before running anything, open
`external_data/BaseSpace/FirstToxGSAFrun/scripts/DualReadScripts/minimap2_7klibR1R2.sh` and
edit the three paths in its `CONFIG` block at the top — `REFERENCE`, `ADAPTOR_LIST`, and
`INPUT` — to point at your own copies. `INPUT` is a text file listing one sample folder per
line, so regenerate it for wherever you unpacked the archive:

```bash
ls -d <unpack path>/Doug_7k_* > my_input_7k.txt
```

Then run that script, and its `30k` twin, and compare the read counts it produces against
the md5 from test 3.

The archive also already contains every intermediate — trimmed reads, alignments, and the
read counts themselves — so you can check any single step without rerunning the whole thing.

---

## Rebuilding the labels yourself

The most direct test of the statistics step. Independent of the tests above.

```bash
cd R_scripts/Deseq2_pipeline
Rscript DESEQ2_pipeline_080426.R 7k          # ~2 min
Rscript DESEQ2_pipeline_080426.R 30k         # ~8 min
python promote_deseq2_labels.py              # compares only, writes nothing
```

**Expect:**

```
lib   source run                rows  toxic   current labels
7k    <your timestamp>          7330   2032   same labels (bytes differ — float formatting only)
30k   <your timestamp>         29957   2200   same labels (bytes differ — float formatting only)
```

`same labels` is the pass. It compares which sequences are called toxic, not the raw bytes,
because rerunning the statistics shifts the last few decimal places without changing a single
call. Add `--force` to adopt your run as the labels.

---

## Things that are supposed to differ

Not failures:

| | |
|---|---|
| **Rerunning `00_cluster_and_split.py`** | The clustering step has no fixed random seed, so you get a different split (about 4.6% of sequences move) and slightly different retrained models. Use the bundled splits to match the paper. |
| **Retraining the models** | Follows from the above. The shipped models go with the shipped splits. |
| **The rescue pipeline** | It samples sequences randomly. Expect the same shape of funnel (10,002 → 8,937 → 3,873 → 601 → 27) and the same trend, not the same sequences. |
| **SHAP rankings** | No fixed seed. The top entries are stable; the tail reorders between identical runs. |
| **Byte-for-byte CSV equality after rerunning DESeq2** | Decimals drift around 1e-7. Compare the toxic calls, not the bytes. |
