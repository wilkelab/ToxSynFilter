#!/usr/bin/env python3
"""Rebuild the Fig 6c rescue funnel WITH a real Tier-2 column, under a chosen naturalness arm.

Why this exists. `06_summarize_rescue_funnel.py` already computes `n_tier2_allfilters_pass`,
but only when it is handed `--tier2-csv`. The ad-hoc rule-comparison funnels in
`bindcraft_rescue_relaxed_af2/` (2026-10-13) were built without it, so their Tier-2 column is
0 everywhere and a Tier-2 bar drawn from them is a flat zero. The verdicts themselves exist;
they are just spread over six run trees. This pools them.

What it does NOT re-score:
  * Naturalness is read from `outputs_natfilter_rule_sensitivity/rescue_per_seed.csv.gz` --
    the same scored matrix NATFILTER_RELAXED_SENSITIVITY.md was written from. The canonical
    arm is derived there rather than re-run, because `apply_nat_ratio(arm="natural")` reduces
    to P(bindcraft) <= 1 - t (see rescue_lib.py), which the stored `p_bc` already gives.
  * Toxicity comes from the STORED per-seed counts. Run-1's embedding cache does not reproduce
    its stored predictions, so re-scoring the tox head here would silently move the baseline.

Self-gate: the base arm must reproduce NATFILTER_RELAXED_SENSITIVITY.md section 9 exactly
(68 Tier-2 passes; T01A1011 1/16/29/2, T01A1470 0/3/14/3) or this exits nonzero. The meta arm
is checked against section 8's relaxed AF2 column for the same reason.

Output is a funnel CSV in the layout `09_plot_rescue_temperature_panels.py --funnels` reads.

    python tools/rescue_tier2_counts.py --arm canonical --out <dir>/funnel_canonical_tier2.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd


def _find_repo_root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError("repo root not found (needs data_paths.py + colors.py)")


_REPO = _find_repo_root()
sys.path.insert(0, str(_REPO))
from data_paths import DATA_ROOT  # noqa: E402

DATA = DATA_ROOT
SENS = _REPO / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity/rescue_per_seed.csv.gz"
# The combined_final table is the superset: both parents, all six rungs, 1,000 variants each.
PRED = DATA / "bindcraft_rescue_mfix_T10/combined_final/doublefilter_predictions.csv"

PARENTS = ["T01A1011", "T01A1470"]
TEMPS = ["0.3", "0.5", "0.7", "1.0", "10.0", "100.0"]
N_SEEDS = 5
RATIO = 0.2          # the NatFilter override operating point
ARMS = ["base", "relaxed", "canonical"]

# Every tree that holds AF2 (Tier-1) or Tier-2 verdicts for these two parents. The last two are
# the 2026-10-12/13 top-up runs that closed the relaxed and canonical coverage gaps.
AF2_TREES = ["bindcraft_rescue_mfix/af2_validation",
             "bindcraft_rescue_mfix_T01A1011/af2_validation",
             "bindcraft_rescue_mfix_T10/af2_validation",
             "bindcraft_rescue_mfix_T10/combined_final",
             "bindcraft_rescue_relaxed_af2/af2_validation",
             "bindcraft_rescue_canonical_af2/af2_validation"]

# NATFILTER_RELAXED_SENSITIVITY.md section 9, base rule: Tier-2 pool per (parent, temperature).
DOC_BASE_TIER2 = {("T01A1011", "0.3"): 1, ("T01A1011", "0.5"): 16, ("T01A1011", "0.7"): 29,
                  ("T01A1011", "1.0"): 2, ("T01A1470", "0.5"): 3, ("T01A1470", "0.7"): 14,
                  ("T01A1470", "1.0"): 3}
# section 8, relaxed (meta-arm) AF2 column: mean % of generated across the two parents.
DOC_META_AF2 = {"0.3": 0.90, "0.5": 12.45, "0.7": 41.70, "1.0": 28.30}


def pooled(pattern, dedupe_col, prefer):
    """Concat every `pattern` under AF2_TREES, deduped on dedupe_col.

    A run dir accumulates re-runs and resumed parts, so the same design appears more than once
    and an unfiltered concat fans the join out. `prefer` is the verdict column whose True rows
    win a tie -- the same pass-rank rule 06 uses.
    """
    frames = []
    for tree in AF2_TREES:
        for path in sorted((DATA / tree).rglob(pattern)):
            frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        sys.exit(f"ERROR: no {pattern} found under any of {len(AF2_TREES)} trees")
    df = pd.concat(frames, ignore_index=True)
    df = df[df[dedupe_col].notna()]
    n0 = len(df)
    if prefer in df.columns:
        df = df.assign(_rank=(df[prefer] == True).astype(int))      # noqa: E712
        df = (df.sort_values("_rank", ascending=False, kind="mergesort")
                .drop_duplicates(dedupe_col, keep="first")
                .drop(columns="_rank"))
    else:
        df = df.drop_duplicates(dedupe_col, keep="first")
    print(f"  pooled {pattern}: {n0:,} rows -> {len(df):,} unique {dedupe_col}")
    return df


def build():
    """Per-variant table carrying the tox gate, all three naturalness arms, AF2 and Tier-2."""
    pred = pd.read_csv(PRED, low_memory=False,
                       usecols=["seq_id", "parent_identifier", "temperature", "n_nontoxic_seeds"])
    pred["seq_id"] = pred["seq_id"].astype(str)
    pred["temperature"] = pred["temperature"].astype(str)
    pred = pred[pred.parent_identifier.isin(PARENTS) & pred.temperature.isin(TEMPS)].copy()
    print(f"  predictions: {len(pred):,} variants")

    if not SENS.exists():
        sys.exit(f"ERROR: {SENS} not found -- run tools/natfilter_rule_sensitivity.py first")
    ps = pd.read_csv(SENS, low_memory=False,
                     usecols=["seed", "id", "natpass_base", "natpass_relaxed", "p_bc"])
    ps["id"] = ps["id"].astype(str)
    ps = ps.drop_duplicates(["id", "seed"], keep="first")
    # arm="natural": override fires on [P(meta)+P(uniref)] vs P(bc), i.e. P(bc) <= 1 - t.
    ps["natpass_canonical"] = ps.natpass_base | (ps.p_bc <= 1 - RATIO)
    # The override is monotone under every arm and the canonical numerator contains the meta one.
    assert (ps.natpass_canonical | ~ps.natpass_base).all(), "canonical must contain base"
    assert (ps.natpass_canonical | ~ps.natpass_relaxed).all(), "canonical must contain meta arm"

    cols = [f"natpass_{a}" for a in ARMS]
    nat = ps.groupby("id")[cols].sum()
    nat = nat[ps.groupby("id").size() == N_SEEDS]        # only fully-scored ids
    for a in ARMS:
        nat[f"nat5_{a}"] = nat[f"natpass_{a}"] == N_SEEDS

    d = pred.merge(nat[[f"nat5_{a}" for a in ARMS]], left_on="seq_id", right_index=True, how="left")
    gap = d[[f"nat5_{a}" for a in ARMS]].isna().any(axis=1).sum()
    if gap:
        print(f"  WARNING: {gap:,} variants carry no naturalness score; counted as fail")
    for a in ARMS:
        d[f"nat5_{a}"] = d[f"nat5_{a}"].fillna(False).astype(bool)
    d["tox5"] = d.n_nontoxic_seeds == N_SEEDS

    af2 = pooled("final_design_stats.csv", "seq_id", prefer="pass_af2_filters")
    af2["seq_id"] = af2["seq_id"].astype(str)
    t2 = pooled("tier2_interface_stats.csv", "safe_name", prefer="pass_all_filters")

    d = d.merge(af2[["seq_id", "safe_name", "pass_af2_filters"]], on="seq_id", how="left")
    d = d.merge(t2[["safe_name", "pass_all_filters"]], on="safe_name", how="left")
    d["af2_ok"] = d.pass_af2_filters == True             # noqa: E712
    d["t2_ok"] = d.pass_all_filters == True              # noqa: E712

    # Coverage is what makes a stage comparable across arms: a stage-2 survivor with no AF2
    # verdict is indistinguishable from one that failed, and silently deflates the bar.
    for a in ARMS:
        s2 = d.tox5 & d[f"nat5_{a}"]
        miss_af2 = int((s2 & d.pass_af2_filters.isna()).sum())
        miss_t2 = int((s2 & d.af2_ok & d.pass_all_filters.isna()).sum())
        print(f"  arm={a:10s} stage2={int(s2.sum()):6,}  AF2 pass={int((s2 & d.af2_ok).sum()):5,}"
              f"  missing AF2={miss_af2}  missing Tier-2={miss_t2}")
        if miss_af2 or miss_t2:
            print(f"    WARNING: arm '{a}' has a coverage gap; its bars understate survival")
    return d


def funnel(d, arm):
    s2 = d.tox5 & d[f"nat5_{arm}"]
    g = d.assign(_s2=s2, _af2=s2 & d.af2_ok, _t2=s2 & d.af2_ok & d.t2_ok)
    return g.groupby(["parent_identifier", "temperature"], as_index=False).agg(
        n_generated=("seq_id", "size"),
        n_toxfilter_pass=("tox5", "sum"),
        n_doublefilter_pass=("_s2", "sum"),
        n_af2_pass=("_af2", "sum"),
        n_tier2_allfilters_pass=("_t2", "sum"))


def gate(d):
    """Refuse to emit numbers unless the two published arms reproduce exactly."""
    bad = []
    base = funnel(d, "base")
    for (p, t), want in DOC_BASE_TIER2.items():
        got = int(base[(base.parent_identifier == p) & (base.temperature == t)]
                  .n_tier2_allfilters_pass.sum())
        if got != want:
            bad.append(f"  base Tier-2 {p} T={t}: got {got}, section 9 says {want}")
    total = int(base.n_tier2_allfilters_pass.sum())
    if total != 68:
        bad.append(f"  base Tier-2 total: got {total}, section 9 says 68")

    meta = funnel(d, "relaxed")
    meta["pct"] = meta.n_af2_pass / meta.n_generated * 100
    for t, want in DOC_META_AF2.items():
        got = meta[meta.temperature == t].pct.mean()
        if abs(got - want) > 0.01:
            bad.append(f"  meta AF2 T={t}: got {got:.2f}%, section 8 says {want:.2f}%")

    if bad:
        sys.exit("GATE FAILED -- published arms not reproduced:\n" + "\n".join(bad))
    print(f"  GATE PASSED: base Tier-2 = {total} and meta AF2 match the sensitivity report")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, default="canonical",
                    help="Naturalness rule. base = plain argmax; relaxed = legacy meta-only "
                         "ratio override; canonical = override over metagenomic OR uniref "
                         "(default, matches rescue_lib.apply_nat_ratio arm='natural').")
    ap.add_argument("--out", type=Path, required=True, help="Destination funnel CSV.")
    args = ap.parse_args()

    d = build()
    gate(d)
    out = funnel(d, args.arm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    pct = out.copy()
    for name, col in [("Tox", "n_toxfilter_pass"), ("Tox+Nat", "n_doublefilter_pass"),
                      ("+AF2", "n_af2_pass"), ("+Tier2", "n_tier2_allfilters_pass")]:
        pct[name] = pct[col] / pct.n_generated * 100
    print(f"\narm={args.arm}: mean % of generated across the two parents")
    print(pct.groupby("temperature")[["Tox", "Tox+Nat", "+AF2", "+Tier2"]].mean().round(2).to_string())
    print(f"\n  Tier-2 pool: {int(out.n_tier2_allfilters_pass.sum())} variants")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
