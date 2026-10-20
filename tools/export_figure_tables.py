#!/usr/bin/env python
"""Export the slim, tracked tables that Fig 3e, Fig 4e and the supplemental
untested_score_dist panel render from.

Why. Those three panels read inference outputs under `outputs_*/`, which `.gitignore`
excludes, so a fresh clone could not reproduce them -- the figure was correct but
unverifiable without `TOXFILTER_DATA_ROOT` and a re-run of stages 03/04b/05. Fig 3d, Fig 4b
and Fig 5c were already fixed by tracking the one small table each reads; this does the same
for the remaining three.

What it does NOT do: re-run inference or re-score anything. It copies the columns the panel
scripts actually read out of the existing canonical outputs. `sequence` is the bulk of every
source file and no panel uses it, so dropping it is most of the saving.

    python tools/export_figure_tables.py --panel all

Re-run after a fresh inference pass under the relaxed rule; the panels then render from
the tracked copies with no flags.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")
sys.path.insert(0, str(_REPO))
from data_paths import LEAH_RESULTS  # noqa: E402
from toxsynfilter import NAT_RATIO_DEFAULT  # noqa: E402

OUT = _REPO / "ToxNatFilterPipeline/outputs/figure_tables"
PIPE = _REPO / "ToxNatFilterPipeline"
TRAIN = PIPE / "outputs_model_training_0611"
UNTESTED = PIPE / "outputs/untested_{name}/predictions_per_seed.csv"
SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
SETS = ["BindCraft", "BoltzGen", "RFdiffusion3"]
TREE = "outputs_03_threshnat_p75"          # canonical
LEAH_DIR = "outputs_04b_LEAH_canonical_natrelaxed"

# Fig 3d and Fig 4b render from a tracked table each. Both are published here from the
# pipeline stage that already computed them, so the renderer never derives a decision rule.
NATTEST_OUT = PIPE / "outputs/natfilter_test_cm/nattest_cm_counts_canonical.csv"
NATGEN_SRC = PIPE / "outputs/eval_natfilter_3class_on_generated_natrelaxed/confusion_matrix_summary.csv"
NATGEN_OUT = PIPE / "outputs/eval_natfilter_3class_on_generated/confusion_matrix_summary_canonical.csv"
NAT_CLASS_NAMES = {0: "BindCraft", 1: "Metagenomic", 2: "UniRef50"}
NATTEST_ROWS = ["bindcraft", "metagenomic", "uniref"]
NATTEST_SEED = 5132030     # Fig 3d is one seed: the per-seed test splits are near-disjoint


def _say(p, before=None):
    kb = p.stat().st_size / 1024
    extra = f"  (from {before/1024:,.0f} KB)" if before else ""
    print(f"  wrote {p.relative_to(_REPO)}  {kb:,.0f} KB{extra}")


def _provenance(out_path, producer, source, **extra):
    """Write a sibling provenance.json recording which rule produced a table.

    Nothing inside these CSVs records the naturalness rule, and the two stage-03 trees differ
    by four characters, so "which rule is this number on?" has repeatedly cost real time. No
    timestamp: the record stays deterministic, so re-publishing an unchanged table leaves the
    working tree clean.
    """
    try:
        commit = subprocess.run(["git", "-C", str(_REPO), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    rec = {
        "table": out_path.name,
        "producer": producer,
        "source": str(Path(source).relative_to(_REPO)) if Path(source).is_absolute() else str(source),
        "nat_rule": "relaxed: natural = metagenomic OR uniref",
        "nat_threshold": NAT_RATIO_DEFAULT,
        "repo_commit": commit,
        **extra,
    }
    p = out_path.parent / "provenance.json"
    p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(f"    + {p.relative_to(_REPO)}")


def export_3e(dest):
    """Fig 3e reads 4 of 14 columns; `sequence` is ~95% of the file."""
    cols = ["source_class", "label", "pred_tox_bcmodel", "natfilter_pass"]
    for s in SEEDS:
        src = TRAIN / f"seed_{s}/{TREE}/test_combined_all_predictions.csv"
        if not src.exists():
            raise SystemExit(f"missing {src}\nRun stage 03 under the relaxed rule first.")
        have = pd.read_csv(src, nrows=0).columns
        use = [c for c in cols if c in have]
        if "natfilter_pass" not in use:
            use.append("pred_nat_str")      # older trees; the panel derives the flag itself
        d = pd.read_csv(src, usecols=use)
        p = dest / f"funnel_seed_{s}.csv"
        d.to_csv(p, index=False)
        _say(p, src.stat().st_size)
    _provenance(dest / f"untested_preds_{SETS[0]}.csv",
                "ToxNatFilterPipeline/inference/05_predict_general_DF_inference_multiseed.py",
                Path(str(UNTESTED).format(name=SETS[0])),
                derivation="double_pass__ is base rule (--nat-threshold 0); "
                           "relaxed group derived by the panel from bc_nat_prob__")


def export_3d(dest):
    """Fig 3d: crosstab stage 03's own canonical predictions for one seed.

    Stage 03 already applied the naturalness rule when it wrote `pred_nat`, so this is a
    pivot and nothing else. Reading the argmax tree instead would give a different matrix.
    """
    src = TRAIN / f"seed_{NATTEST_SEED}/{TREE}/test_combined_all_predictions.csv"
    if not src.exists():
        raise SystemExit(f"missing {src}\nRun stage 03 for seed {NATTEST_SEED} first.")
    d = pd.read_csv(src, usecols=["source_class", "pred_nat"])
    ct = (pd.crosstab(d.source_class, d.pred_nat)
          .reindex(index=NATTEST_ROWS, columns=list(NAT_CLASS_NAMES)).fillna(0).astype(int))
    rows = [{"actual": a, "predicted": NAT_CLASS_NAMES[j], "count": int(ct.loc[a, j])}
            for a in NATTEST_ROWS for j in NAT_CLASS_NAMES]
    NATTEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(NATTEST_OUT, index=False)
    _say(NATTEST_OUT, src.stat().st_size)
    _provenance(NATTEST_OUT, "tools/export_figure_tables.py --panel 3d", src,
                seed=NATTEST_SEED, derivation="crosstab(source_class, pred_nat)")


def export_4b(dest):
    """Fig 4b: publish eval_natfilter_3class_on_generated's own summary under the tracked name.

    That stage scores the three generated sets through all five bundles and writes this table
    itself; the `_natrelaxed` suffix on its directory marks that the override was applied.
    """
    if not NATGEN_SRC.exists():
        raise SystemExit(
            f"missing {NATGEN_SRC}\nRun, from ToxNatFilterPipeline/, "
            "python inference/eval_natfilter_3class_on_generated.py")
    NATGEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    NATGEN_OUT.write_bytes(NATGEN_SRC.read_bytes())
    _say(NATGEN_OUT, NATGEN_SRC.stat().st_size)
    _provenance(NATGEN_OUT, "inference/eval_natfilter_3class_on_generated.py", NATGEN_SRC,
                derivation="verbatim copy under the tracked name")


def export_untested(dest):
    """Supplemental untested_score_dist: one slim table per design set.

    `bc_nat_prob__` is P(bindcraft) per seed, which is all the relaxed override needs, so the
    panel reads only these tables -- no probability matrix and no re-scoring. Stage 05 must
    have been run with --nat-threshold 0 so `double_pass__` is the base-rule group.
    """
    cols = ("bc_score__", "pred_tox__", "pred_nat__", "bc_nat_prob__", "double_pass__")
    for name in SETS:
        src = Path(str(UNTESTED).format(name=name))
        if not src.exists():
            raise SystemExit(f"missing {src}\nRun stage 05 for the untested sets first.")
        have = pd.read_csv(src, nrows=0).columns
        use = ["design_id"] + [c for c in have if c.startswith(cols)]
        d = pd.read_csv(src, usecols=use)
        p = dest / f"untested_preds_{name}.csv"
        d.to_csv(p, index=False)
        _say(p, src.stat().st_size)
    _provenance(dest / f"untested_preds_{SETS[0]}.csv",
                "ToxNatFilterPipeline/inference/05_predict_general_DF_inference_multiseed.py",
                Path(str(UNTESTED).format(name=SETS[0])),
                derivation="double_pass__ is base rule (--nat-threshold 0); "
                           "relaxed group derived by the panel from bc_nat_prob__")


def export_4e(dest):
    """Fig 4e needs 4 columns plus the CAR-T `team` label its cluster bootstrap resamples on.

    `team` lives in LEAH_RESULTS, a 5.4 MB third-party table outside the repo. Only the
    id -> team key is folded in here, so the tracked file is self-contained; without it the
    scripts fall back to singleton teams and the CIs change.
    """
    src = TRAIN / f"seed_5132030/{LEAH_DIR}/predictions.csv"
    if not src.exists():
        raise SystemExit(f"missing {src}\nRun stage 04b under the relaxed rule first.")
    d = pd.read_csv(src)
    d = d[[c for c in d.columns if c != "sequence"]]
    lr = Path(LEAH_RESULTS)
    if lr.exists() and "team" not in d.columns:
        teams = pd.read_csv(lr, usecols=["global_id", "team"])
        d = d.merge(teams, on="global_id", how="left")
        print(f"    merged team for {d.team.notna().sum():,}/{len(d):,} rows")
    sub = dest / "leah_canonical"
    sub.mkdir(parents=True, exist_ok=True)
    p = sub / "predictions.csv"             # the panel scripts read <dir>/predictions.csv
    d.to_csv(p, index=False)
    _say(p, src.stat().st_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", choices=["3d", "3e", "4b", "untested", "4e", "all"], default="all")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for key, fn in (("3d", export_3d), ("3e", export_3e), ("4b", export_4b),
                    ("untested", export_untested), ("4e", export_4e)):
        if a.panel in (key, "all"):
            print(f"[{key}]")
            fn(a.out_dir)
    total = sum(f.stat().st_size for f in a.out_dir.rglob("*") if f.is_file())
    print(f"\ntotal tracked: {total/1048576:.1f} MB")


if __name__ == "__main__":
    main()
