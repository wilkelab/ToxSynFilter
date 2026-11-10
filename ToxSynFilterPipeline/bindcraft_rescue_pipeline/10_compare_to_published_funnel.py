#!/usr/bin/env python3
"""Compare your rescue funnel against the published one, one temperature at a time.

The filter columns are a reproduction: the double filter is deterministic given the same
sequences, so they compare as counts within --tolerance. The AF2 and Tier-2 columns depend on
how many survivors you folded, so they compare as counts when you folded them all and as rates
otherwise; the printed note says which. Rates from a partial budget are indicative only --
stage 05 ranks by toxicity, so a truncated set is the cleanest end of the distribution and its
pass rate is biased upward. Read agreement there as "the GPU path works", not as a reproduction.

Exit status is 1 when a filter column is outside --tolerance, or when a parent in the published
table is missing from yours, so this works as a check in a script. The AF2 and Tier-2 blocks
never fail the run.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from data_paths import RESCUE_OUT  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_YOURS = RESCUE_OUT / "summary/funnel_per_temperature.csv"
DEFAULT_PUBLISHED = _REPO / "paper/data/figure_inputs/rescue_funnel/funnel_per_temperature_canonical.csv"

# The double filter is deterministic, so these are compared as counts and can fail the run.
FILTER_COLS = ["n_generated", "n_unique", "n_toxfilter_pass", "n_naturalness_pass",
               "n_doublefilter_pass"]
# These depend on your GPU budget, so they are compared as counts or rates and never fail.
GPU_COLS = ["n_af2_submitted", "n_af2_pass", "n_tier2_scored", "n_tier2_allfilters_pass"]


def parse_args():
    p = argparse.ArgumentParser(description="Compare your funnel to the published funnel.")
    p.add_argument("--yours", type=Path, default=DEFAULT_YOURS,
                   help="Your funnel_per_temperature.csv (stage 06 --out-dir).")
    p.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED,
                   help="Tracked published funnel. Defaults to the canonical table Figure 5c draws.")
    p.add_argument("--temperature", default="0.7",
                   help="Temperature to compare. 'all' compares every temperature you have.")
    p.add_argument("--tolerance", type=int, default=5,
                   help="Allowed absolute difference on a filter column before it counts as a "
                        "mismatch. A few sequences is threshold noise; tens is a real problem.")
    return p.parse_args()


def norm_temp(s):
    """Join key for temperature: stage 06 writes it as a string column that also carries the
    'control' rows, the published table as a float, so coerce both and let 'control' land as NA
    and drop out of the join rather than matching by accident."""
    return pd.to_numeric(pd.Series(s).astype(str).str.strip(), errors="coerce")


def compare_row(yours, published, cols, tolerance):
    """One line per column: your value, the published value, the difference, a verdict."""
    rows, worst_ok = [], True
    for c in cols:
        y = yours.get(c)
        p = published.get(c)
        if pd.isna(y) and pd.isna(p):
            continue
        if pd.isna(y) or pd.isna(p):
            rows.append((c, y, p, None, "n/a"))
            continue
        diff = float(y) - float(p)
        ok = abs(diff) <= tolerance
        worst_ok = worst_ok and ok
        rows.append((c, float(y), float(p), diff, "OK" if ok else "MISMATCH"))
    return rows, worst_ok


def print_block(title, rows, note=None):
    print(f"\n  {title}")
    if note:
        print(f"    {note}")
    if not rows:
        print("    (nothing to compare)")
        return
    print(f"    {'column':<26}{'yours':>10}{'published':>12}{'diff':>11}   verdict")
    for c, y, p, d, verdict in rows:
        ys = "NA" if y is None or pd.isna(y) else f"{y:g}"
        ps = "NA" if p is None or pd.isna(p) else f"{p:g}"
        ds = "" if d is None else f"{d:+g}"
        print(f"    {c:<26}{ys:>10}{ps:>12}{ds:>11}   {verdict}")


def rate(num, den):  # percentage, rounded; None when the denominator is missing or zero
    if pd.isna(num) or pd.isna(den) or float(den) == 0:
        return None
    return round(100.0 * float(num) / float(den), 2)


def compare_gpu(yours, published, tolerance):
    """Counts when you submitted every survivor, rates when you did not. Never fails the run."""
    y_sub, p_sub = yours.get("n_af2_submitted"), published.get("n_af2_submitted")
    if pd.isna(y_sub) or float(y_sub) == 0:
        return [], ("no AF2 rows yet -- run stage 05 with --run, then 05b, then re-run stage 06. "
                    "Stage 06 counts a missing input as 0.")

    # "Full" means you folded your own survivors. Your survivor count may differ from the
    # published one by a sequence, so the published total cannot be the reference here.
    y_surv = yours.get("n_doublefilter_pass")
    full = not pd.isna(y_surv) and float(y_sub) >= float(y_surv) - tolerance
    if full:
        rows, _ = compare_row(yours, published, GPU_COLS, tolerance)
        return rows, ("you submitted every survivor, so these compare as counts "
                      "(AF2 is not bit-reproducible, so read small diffs as noise)")

    rows = []
    for label, num, den in [("af2_pass_rate_%", "n_af2_pass", "n_af2_submitted"),
                            ("tier2_pass_rate_%", "n_tier2_allfilters_pass", "n_tier2_scored")]:
        y, p = rate(yours.get(num), yours.get(den)), rate(published.get(num), published.get(den))
        diff = None if y is None or p is None else y - p
        rows.append((label, y, p, diff, "indicative"))
    rows.append(("n_af2_submitted", float(y_sub),
                 None if pd.isna(p_sub) else float(p_sub), None, "budget differs"))
    return rows, (f"you folded {int(float(y_sub))} of the survivors, the published run folded "
                  f"{'?' if pd.isna(p_sub) else int(float(p_sub))}, so these are rates. Stage 05 "
                  "picks the lowest-toxicity survivors, which biases your rate upward -- treat "
                  "agreement as a working GPU path, not as a reproduction.")


def main():
    args = parse_args()
    for pth, what in [(args.yours, "your funnel"), (args.published, "published funnel")]:
        if not pth.exists():
            sys.exit(f"ERROR: {what} not found: {pth}"
                     + ("\n  Run stage 06 first." if what == "your funnel" else ""))

    yours = pd.read_csv(args.yours)
    published = pd.read_csv(args.published)
    for df in (yours, published):
        df["_t"] = norm_temp(df["temperature"])

    if args.temperature == "all":
        temps = sorted(set(yours["_t"].dropna()))
    else:
        temps = [float(args.temperature)]

    print(f"yours:     {args.yours}")
    print(f"published: {args.published}")
    print(f"tolerance: +/-{args.tolerance} sequences on the filter columns")

    all_ok, compared = True, 0
    for t in temps:
        ysub, psub = yours[yours["_t"] == t], published[published["_t"] == t]
        if ysub.empty:
            print(f"\nT={t:g}: not in your funnel — skipping")
            continue
        if psub.empty:
            print(f"\nT={t:g}: not in the published funnel — skipping")
            continue
        # A published parent missing from your funnel has to fail the check, or half of
        # Figure 5c's row goes unexamined while the script still reports PASS.
        for pid in sorted(set(ysub["parent_identifier"]) | set(psub["parent_identifier"])):
            yr = ysub[ysub["parent_identifier"] == pid]
            pr = psub[psub["parent_identifier"] == pid]
            if yr.empty or pr.empty:
                side = "your" if yr.empty else "the published"
                print(f"\n=== {pid}  T={t:g} ===\n  not in {side} funnel")
                all_ok = all_ok and not yr.empty
                continue
            yr, pr = yr.iloc[0], pr.iloc[0]
            print(f"\n=== {pid}  T={t:g} ===")
            rows, ok = compare_row(yr, pr, FILTER_COLS, args.tolerance)
            print_block("filter columns (reproduction — these can fail the run)", rows)
            gpu_rows, note = compare_gpu(yr, pr, args.tolerance)
            print_block("AF2 / Tier-2 columns (never fail the run)", gpu_rows, note)
            all_ok = all_ok and ok
            compared += 1

    if not compared:
        sys.exit("\nERROR: nothing compared. Check --temperature against your funnel's rows.")
    print(f"\n{'PASS' if all_ok else 'FAIL'}: {compared} parent-temperature pair(s) compared, "
          f"tolerance +/-{args.tolerance} on the filter columns.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
