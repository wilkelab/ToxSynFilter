# Checking that everything works

Seven tests, each with the command to run and the number you should get back. Run them in
order and a failure will tell you which piece is broken.

Tests 1–4 take seconds. Test 5 takes about 5 minutes. Tests 6 and 7 are optional.

Set up once:

```bash
cd external_data
./setup_links.sh
export TOXFILTER_DATA_ROOT=$PWD/ToxFilter_data
export BITS_TO_BINDERS_DATA=$PWD/bits_to_binders_data
export TOXFILTER_STRICT_BUNDLE=1        # recommended; see below

cd ../ToxicityFilter                    # your clone, whatever it is named
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

`TOXFILTER_STRICT_BUNDLE=1` makes a handful of names resolve to the bundle only. Without
it they fall back to absolute paths on the machine that built the bundle, which on your
machine do not exist — so you get a missing-file error naming a stranger's home directory
instead of naming the bundle entry that is actually missing. Setting it costs nothing and
makes any gap point at your own copy. Test 1 does not need it, or any of the exports.

It covers only the names that resolve through `data_paths._bundle_or_lab()` — the rescue
entry points and the two GSAF reference FASTAs. `TOXFILTER_DATA_ROOT` and
`BITS_TO_BINDERS_DATA` are unaffected, so the splits, `DF_ORIGINAL`, the UniRef embeddings
and both CAR-T tables still come from wherever those two variables point. Export them per
the commands above before trusting a strict run.

Tests 2, 4, 5 and 6 are Python; tests 1 and 3 are shell one-liners. Test 7 additionally needs
`cutadapt`, `minimap2` and `samtools`. The DESeq2 section below needs `Rscript` plus the
packages listed in `paper/R_scripts/requirements-R.txt`.

A fresh `git clone` names that folder `ToxSynFilter/`, while the commands below write
`ToxicityFilter/` — substitute whatever your clone is called. The name is not load-bearing:
`pip install -e .` records the path to your clone, and every script gets the root from
`from data_paths import REPO`.

The numbers below are exact. If one comes out close but not identical, check your package
versions first.

---

## 1 · The download arrived complete

```bash
ls -d */                      # from the folder holding both: your clone and external_data/
find external_data -type f | wc -l
git log --oneline -1          # from inside your clone
```

**Expect:** both folders listed, **87** files under `external_data`, and a working `git log`.

If `git log` fails, the `.git` folder didn't survive the transfer. Nothing here needs git
history, so everything else still works.

---

## 2 · The code can find the data

```bash
python -c "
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

Of the nine, `GSAF_REFS`, `RESCUE_INPUTS` and `RESCUE_UMAP_CACHE` are defined twice — once as
a bundle subpath, once as a path on the machine that built the bundle. With
`TOXFILTER_STRICT_BUNDLE=1` set as above the second location is switched off, so `OK` means the
bundle itself holds the file; without it, `OK` only tells you the file was found somewhere.

---

## 3 · The read counts are the ones the paper used

These 30 files are in the repo; the sequencing archive carries a second copy. The md5 below is
the reference value — test 7 is where you compare counts rebuilt from the reads against it.

```bash
ls paper/R_scripts/Deseq2_pipeline/GSAF_data_7k/*.csv | wc -l     # expect 15
ls paper/R_scripts/Deseq2_pipeline/GSAF_data_30k/*.csv | wc -l    # expect 15
md5sum paper/R_scripts/Deseq2_pipeline/GSAF_data_7k/Doug_7k_T0M1R1-ds.*_R1R2_read_id_counts.csv
```

**Expect:** 15 and 15, and md5 `5d9a5d8e1f53c7247a3a597ed785db32`.

---

## 4 · The train/test split is clean

Run this one before you trust any score the models give you.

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

Watch the cluster overlap. Zero means no test sequence shares an MMseqs2 cluster with a
training sequence, and clusters are cut at 30% identity over 80% coverage, so nothing that
similar straddles the split. Anything above zero and the scores are inflated.

---

## 5 · The models give their published answers

The most useful test here. If it passes, the data side of the pipeline is sound.

```bash
cd ToxSynFilterPipeline
CUDA_VISIBLE_DEVICES="" python inference/03_combined_inference.py \
  --bc-tox-model ../models/ToxSynFilter_5seeds/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl \
  --nat-model    ../models/ToxSynFilter_5seeds/seed_5132030/natfilter_pca20.pkl \
  --output-dir /tmp/verify_03 --output-dir-thresh /tmp/verify_03/thresh
cat /tmp/verify_03/summary_counts.csv
```

**Expect exactly:**

```
group,n,bindcraft,metagenomic,uniref
double_pass,15340,13,5409,9918
nontoxic_bc_natfilter_bindcraft,1362,1289,53,20
```

Runs on CPU in about 5 minutes. You'll see a warning that the models were saved under
scikit-learn 1.8.0; it doesn't change the answers.

If the counts differ, your splits or models aren't the ones this project shipped.

These counts are the plain-argmax naturalness rule. The same run writes a second copy under
`--output-dir-thresh`, applying the relaxed rule (natural = metagenomic or UniRef50 once the
probability-ratio override has run); that is the tree the published figures read, so its
counts are not the same.

---

## 6 · A figure rebuilds *(optional)*

Figure 4b is the cheapest one. Its input lives in the repo, so it needs no downloaded data.

```bash
cd ..           # repo root
python paper/figures/scripts/render_confusion_matrices.py
```

**Expect** `paper/figures/_renders/cm_playground_natgen.png`, top row reading **2888 / 108 / 12** and
**96.0% ± 0.2 / 3.6% ± 0.1 / 0.4% ± 0.1**.

Those are the relaxed-NatFilter numbers: natural = metagenomic or UniRef50 once the
probability-ratio override has run. The panel reads `confusion_matrix_summary_canonical.csv`;
the plain-argmax table tracked beside it, `confusion_matrix_summary.csv`, holds different
counts, so check which file you opened before comparing.

To rebuild its input instead of trusting the copy in the repo:

```bash
cd ToxSynFilterPipeline && python inference/eval_natfilter_3class_on_generated.py && cd ..
python paper/tools/export_figure_tables.py --panel 4b
```

The first command is the producer — it scores the three generated sets through all five
NatFilter bundles and writes `confusion_matrix_summary.csv` into its own `_natrelaxed`
directory. The second publishes that file under the tracked `_canonical` name the panel
reads; the two are byte-identical. It needs the joint-untested embedding CSVs under
`$TOXFILTER_DATA_ROOT`, so on a fresh clone without the data root the stored `_canonical`
table is the only copy and both steps have to be skipped.

---

## 7 · Rebuilding from the sequencing reads *(optional, heavy)*

You'll need `NGS_raw_toxicity.tar.gz` (18.2 GB), plus `cutadapt`, `minimap2` and `samtools`.
Budget several hours and about 30 GB of free space once unpacked.

```bash
tar -xzf NGS_raw_toxicity.tar.gz -C <somewhere with 30 GB free>
```

Before running anything, open
`external_data/BaseSpace/FirstToxGSAFrun/scripts/DualReadScripts/minimap2_7klibR1R2.sh` and
point the three paths in its `CONFIG` block at your own copies: `REFERENCE`, `ADAPTOR_LIST`
and `INPUT`. A fourth absolute path sits outside that block, near the end of both this script
and its `30k` counterpart: the `python .../count_fasta_occurences.py` call that writes the
per-ID counts. Repoint it at the bundle's copy,
`external_data/BaseSpace/FirstToxGSAFrun/scripts/count_fasta_occurences.py`, or every sample
dies at its last step. `INPUT` is a text file listing one sample folder per line, so regenerate
it for wherever you unpacked the archive:

```bash
ls -d <unpack path>/Doug_7k_* > my_input_7k.txt
```

Then run that script and its `30k` counterpart, and check the read counts they produce against
the md5 from test 3.

The archive also holds every intermediate: trimmed reads, alignments and the read counts
themselves. You can check any single step without rerunning the whole thing.

---

## Rebuilding the labels yourself

The most direct check on the statistics step, and independent of the tests above.

```bash
cd paper/R_scripts/Deseq2_pipeline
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

`same labels` is the pass. It compares which sequences are called toxic rather than the raw
bytes, because rerunning the statistics shifts the last few decimal places without changing a
single call. Add `--force` to adopt your run as the labels.

---

## Things that are supposed to differ

None of these are failures.

| | |
|---|---|
| **Rerunning `00_cluster_and_split.py`** | The clustering step has no fixed random seed, so you get a different split (about 4.6% of sequences move) and slightly different retrained models. Use the bundled splits to match the paper. |
| **Retraining the models** | Follows from the above. The shipped models go with the shipped splits. |
| **The rescue pipeline** | It samples sequences at random. You should get the same funnel shape and the same temperature trend as the stored run tabulated in `ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md`, but not the same sequences. |
| **SHAP rankings** | No fixed seed. The top entries hold steady while the tail reorders between identical runs. |
| **Byte-for-byte CSV equality after rerunning DESeq2** | Decimals drift around 1e-7. Compare the toxic calls, not the bytes. |
