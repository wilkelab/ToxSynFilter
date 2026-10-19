#!/usr/bin/env python
"""Write the NatFilter confusion-matrix input tables for Fig 3d (nattest) and Fig 4b (natgen).

Both panels used to have a UniRef50 column frozen at its base-rule value under every
threshold, for two different reasons that are both fixed here:

  Fig 4b  the override labelled every admitted row METAGENOMIC regardless of which natural
          class the model preferred. `rescue_lib.apply_nat_ratio` now routes the canonical
          arm to argmax(metagenomic, uniref), so this table simply reflects that.
  Fig 3d  its counts were a literal array in render_confusion_matrices.py, so they could not
          respond to anything at all. This writes the table that replaces them.

The rule is NOT reimplemented here -- it is imported from rescue_lib, which is the single
source of truth. Three copies of it existed before 2026-10-14; do not add a fourth.

    python tools/natfilter_cm_tables.py --arm natural          # canonical, both tables
    python tools/natfilter_cm_tables.py --arm none --check     # verify vs shipped panels
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "ToxNatFilterPipeline" / "bindcraft_rescue_pipeline"))
import rescue_lib as RL  # noqa: E402
from data_paths import splits_dir  # noqa: E402

SENS = _REPO / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity"
NATGEN_DIR = _REPO / "ToxNatFilterPipeline/outputs/eval_natfilter_3class_on_generated"
NATTEST_DIR = _REPO / "ToxNatFilterPipeline/outputs/natfilter_test_cm"
# No artifact records which rule produced it -- the columns are identical under all three --
# so the filename is the only marker. Same reasoning as rescue_lib.nat_out_suffix. The
# unsuffixed natgen name is the shipped base-rule table and is never written by this script.
ARM_SUFFIX = {"none": "_base", "meta": "_meta", "natural": "_canonical"}
# Resolved through data_paths so this works on a clone+bundle machine too; it was a
# literal /stor/home/dhc837/... until 2026-10-18, which broke the 3d/4b regenerator
# everywhere but this lab even when every input file was present.
def _splits(seed):
    return splits_dir(seed) / "Test_combined.csv"
NATTEST_SEED = 5132030           # Fig 3d is a single seed, not a 5-seed mean

PRED_ORDER = ["BindCraft", "Metagenomic", "UniRef50"]
IDX2PRED = {RL.BC_IDX: "BindCraft", RL.META_IDX: "Metagenomic", RL.UNIREF_IDX: "UniRef50"}
GEN_ROWS = ["BindCraft", "RFdiffusion3", "BoltzGen"]
GEN_TAGS = {"bindcraft": "BindCraft", "rfdiffusion3": "RFdiffusion3", "boltzgen": "BoltzGen"}
TEST_ROWS = ["bindcraft", "metagenomic", "uniref"]


def predict(d, arm, dest, threshold):
    """Apply the rule via rescue_lib. `proba` column order must match the class indices."""
    proba = np.column_stack([d.p_bc.to_numpy(), d.p_meta.to_numpy(), d.p_uniref.to_numpy()])
    base = d.pred_base.to_numpy()
    if arm == "none":
        return base
    return RL.apply_nat_ratio(proba, base, threshold, arm=arm, dest=dest)


def natgen_table(arm, dest, threshold):
    d = pd.read_csv(SENS / "joint_untested_per_seed.csv.gz")
    d["_pred"] = predict(d, arm, dest, threshold)
    rows = []
    for tag, actual in GEN_TAGS.items():
        g = d[d.tag == tag]
        for pred_name in PRED_ORDER:
            k = [i for i, n in IDX2PRED.items() if n == pred_name][0]
            per_seed = g.groupby("seed")._pred.agg([("c", lambda s, k=k: (s == k).sum()),
                                                    ("r", lambda s, k=k: 100 * (s == k).mean())])
            rows.append({"actual": actual, "predicted": pred_name,
                         "mean_count": round(per_seed.c.mean(), 1),
                         "std_count": round(per_seed.c.std(ddof=1), 2),
                         "mean_recall_pct": round(per_seed.r.mean(), 2),
                         "std_recall_pct": round(per_seed.r.std(ddof=1), 2)})
    out = pd.DataFrame(rows)
    out["actual"] = pd.Categorical(out.actual, categories=GEN_ROWS, ordered=True)
    return out.sort_values(["actual", "predicted"],
                           key=lambda s: s if s.name == "actual"
                           else s.map({p: i for i, p in enumerate(PRED_ORDER)}))


def nattest_table(arm, dest, threshold):
    t = pd.read_csv(_splits(NATTEST_SEED),
                    usecols=["ID", "source_class"])
    t["ID"] = t.ID.astype(str)
    d = pd.read_csv(SENS / "testsplits_per_seed.csv.gz")
    d = d[d.seed == NATTEST_SEED].copy()
    d["id"] = d.id.astype(str)
    j = d.merge(t, left_on="id", right_on="ID", how="inner")
    if len(j) != len(t):
        raise SystemExit(f"join lost rows: {len(j)} joined vs {len(t)} in the split")
    j["_pred"] = predict(j, arm, dest, threshold)
    rows = [{"actual": a, "predicted": p,
             "count": int(((j.source_class.str.strip() == a) &
                           (j._pred == k)).sum())}
            for a in TEST_ROWS for k, p in sorted(IDX2PRED.items())]
    return pd.DataFrame(rows), len(j)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["none", "meta", "natural"], default="natural")
    ap.add_argument("--dest", choices=["auto", "meta", "argmax"], default="auto")
    ap.add_argument("--threshold", type=float, default=RL.NAT_RATIO_DEFAULT)
    ap.add_argument("--natgen-out", type=Path, default=None)
    ap.add_argument("--nattest-out", type=Path, default=None)
    ap.add_argument("--check", action="store_true",
                    help="Compare against the shipped panels instead of writing.")
    args = ap.parse_args()

    gen = natgen_table(args.arm, args.dest, args.threshold)
    test, n = nattest_table(args.arm, args.dest, args.threshold)
    mat = test.pivot(index="actual", columns="predicted",
                     values="count").reindex(index=TEST_ROWS, columns=PRED_ORDER)

    print(f"arm={args.arm} dest={args.dest} threshold={args.threshold}")
    print(f"\nFig 4b (natgen, mean per seed over 5 seeds):")
    print(gen.pivot(index="actual", columns="predicted", values="mean_count")
          .reindex(index=GEN_ROWS, columns=PRED_ORDER).to_string())
    print(f"\nFig 3d (nattest, seed {NATTEST_SEED}, n={n}):")
    print(mat.to_string())

    if args.check:
        # Compare against the table actually shipped for THIS arm, not a literal.
        # It was pinned to the retired meta-arm matrix
        # [[1322,22,0],[27,4678,905],[10,2360,7614]], so under the canonical arm every
        # cell differed and --check could never pass -- a check that always fails is
        # one people learn to ignore.
        sfx_c = ARM_SUFFIX[args.arm] + ("" if args.dest == "auto" else f"_dest{args.dest}")
        ref = NATTEST_DIR / f"nattest_cm_counts{sfx_c}.csv"
        if not ref.exists():
            print(f"\nnattest --check: no shipped table at {ref}; nothing to compare")
            return
        shipped = (pd.read_csv(ref).pivot(index="actual", columns="predicted",
                                          values="count")
                   .reindex(index=TEST_ROWS, columns=PRED_ORDER))
        same = np.array_equal(mat.to_numpy(), shipped.to_numpy())
        print(f"\nnattest vs shipped {ref.name}: {'MATCH' if same else 'DIFFERS'}")
        if not same:
            print("rebuilt:\n" + mat.to_string())
            print("shipped:\n" + shipped.to_string())
        return

    sfx = ARM_SUFFIX[args.arm] + ("" if args.dest == "auto" else f"_dest{args.dest}")
    natgen_out = args.natgen_out or NATGEN_DIR / f"confusion_matrix_summary{sfx}.csv"
    nattest_out = args.nattest_out or NATTEST_DIR / f"nattest_cm_counts{sfx}.csv"
    for p, df in [(natgen_out, gen), (nattest_out, test)]:
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        print(f"wrote {p.relative_to(_REPO)}")


if __name__ == "__main__":
    main()
