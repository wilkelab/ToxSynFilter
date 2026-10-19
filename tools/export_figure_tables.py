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

Re-run after a fresh inference pass under the canonical rule; the panels then render from
the tracked copies with no flags.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")
sys.path.insert(0, str(_REPO))
from data_paths import LEAH_RESULTS  # noqa: E402

OUT = _REPO / "ToxNatFilterPipeline/outputs/figure_tables"
TRAIN = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611"
SENS = _REPO / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity"
UNTESTED = _REPO / "ToxNatFilterPipeline/outputs/untested_{name}/predictions_per_seed.csv"
SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
SETS = ["BindCraft", "BoltzGen", "RFdiffusion3"]
TREE = "outputs_03_threshnat_p75"          # canonical
LEAH_DIR = "outputs_04b_LEAH_canonical_natrelaxed"


def _say(p, before=None):
    kb = p.stat().st_size / 1024
    extra = f"  (from {before/1024:,.0f} KB)" if before else ""
    print(f"  wrote {p.relative_to(_REPO)}  {kb:,.0f} KB{extra}")


def export_3e(dest):
    """Fig 3e reads 4 of 14 columns; `sequence` is ~95% of the file."""
    cols = ["source_class", "label", "pred_tox_bcmodel", "natfilter_pass"]
    for s in SEEDS:
        src = TRAIN / f"seed_{s}/{TREE}/test_combined_all_predictions.csv"
        if not src.exists():
            raise SystemExit(f"missing {src}\nRun stage 03 under the canonical rule first.")
        have = pd.read_csv(src, nrows=0).columns
        use = [c for c in cols if c in have]
        if "natfilter_pass" not in use:
            use.append("pred_nat_str")      # older trees; the panel derives the flag itself
        d = pd.read_csv(src, usecols=use)
        p = dest / f"funnel_seed_{s}.csv"
        d.to_csv(p, index=False)
        _say(p, src.stat().st_size)


def export_untested(dest):
    """Supplemental untested_score_dist needs per-seed naturalness probabilities
    plus tox scores/calls."""
    src = SENS / "joint_untested_per_seed.csv.gz"
    if not src.exists():
        raise SystemExit(f"missing {src}\nRun tools/natfilter_rule_sensitivity.py first.")
    keep = ["dataset", "tag", "seed", "id", "pred_base", "p_bc", "p_meta", "p_uniref"]
    d = pd.read_csv(src)
    p = dest / "untested_probs.csv.gz"
    d[[c for c in keep if c in d.columns]].to_csv(p, index=False, compression="gzip")
    _say(p, src.stat().st_size)

    for name in SETS:
        s2 = Path(str(UNTESTED).format(name=name))
        if not s2.exists():
            raise SystemExit(f"missing {s2}\nRun stage 05 for the untested sets first.")
        have = pd.read_csv(s2, nrows=0).columns
        use = ["design_id"] + [c for c in have
                               if c.startswith(("bc_score__", "pred_tox__", "double_pass__"))]
        d2 = pd.read_csv(s2, usecols=use)
        p2 = dest / f"untested_preds_{name}.csv"
        d2.to_csv(p2, index=False)
        _say(p2, s2.stat().st_size)


def export_4e(dest):
    """Fig 4e needs 4 columns plus the CAR-T `team` label its cluster bootstrap resamples on.

    `team` lives in LEAH_RESULTS, a 5.4 MB third-party table outside the repo. Only the
    id -> team key is folded in here, so the tracked file is self-contained; without it the
    scripts fall back to singleton teams and the CIs change.
    """
    src = TRAIN / f"seed_5132030/{LEAH_DIR}/predictions.csv"
    if not src.exists():
        raise SystemExit(f"missing {src}\nRun stage 04b under the canonical rule first.")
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
    ap.add_argument("--panel", choices=["3e", "untested", "4e", "all"], default="all")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for key, fn in (("3e", export_3e), ("untested", export_untested), ("4e", export_4e)):
        if a.panel in (key, "all"):
            print(f"[{key}]")
            fn(a.out_dir)
    total = sum(f.stat().st_size for f in a.out_dir.rglob("*") if f.is_file())
    print(f"\ntotal tracked: {total/1048576:.1f} MB")


if __name__ == "__main__":
    main()
