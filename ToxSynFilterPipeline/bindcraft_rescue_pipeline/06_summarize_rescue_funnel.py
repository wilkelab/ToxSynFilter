#!/usr/bin/env python3
"""Merge every rescue stage into one table, then summarise the funnel.

Joins the per-parent Tier-1 AF2 stats, the double-filter predictions and the Tier-2
interface scores into rescue_final_design_stats.csv (--merged-out, default --af2-dir).
--out-dir receives the per-parent, per-temperature and global funnel counts plus the
Tier-1 passers, the merged designs and a run manifest.
A missing input is logged and counted as zero, so a 0 in the funnel can also mean the
file was absent rather than that nothing passed.
pass_af2_filters (Tier-1) and pass_all_filters (Tier-2) are separate gates; the Tier-2
verdict is read as stage 05b wrote it and never recomputed here.
The funnel counts and the --out-dir CSVs keep only AF2 and Tier-2 rows that still pass
the double filter; rescue_final_design_stats.csv is written before that cut.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from toxsynfilter import NAT_RATIO_DEFAULT, nat_out_suffix  # noqa: E402
from data_paths import RESCUE_OUT  # noqa: E402

BASE = RESCUE_OUT


def parse_args():
    p = argparse.ArgumentParser(description="Merge all stage outputs + summarize rescue funnel.")
    p.add_argument("--mpnn-meta", type=Path, default=BASE / "mpnn_variants/mpnn_variants_metadata.csv")
        # Matches stage 04's suffixed default; see 05's DEFAULT_PRED.
    p.add_argument("--pred-csv", type=Path,
                   default=BASE / f"doublefilter_predictions{nat_out_suffix(NAT_RATIO_DEFAULT)}.csv")
    p.add_argument("--af2-dir", type=Path, default=BASE / "af2_validation",
                   help="Directory containing per-parent subdirs with final_design_stats.csv.")
    p.add_argument("--tier2-csv", type=Path, default=BASE / "af2_validation/tier2_interface_stats.csv",
                   help="Merged Tier-2 interface stats from 05b.")
    p.add_argument("--out-dir", type=Path, default=BASE / "summary")
    p.add_argument("--merged-out", type=Path, default=None,
                   help="Where to write rescue_final_design_stats.csv. Default: <af2-dir>/. Point this "
                        "elsewhere when re-running under a different vote rule so the existing merged "
                        "table in af2_validation/ is not overwritten.")
    p.add_argument("--parent-col", default="parent_identifier")
    p.add_argument("--id-col", default="seq_id")
    return p.parse_args()


def norm_temperature(df):
    """Give every stage table the same dtype for temperature, so they group together.

    Stage 03's metadata and stage 04's predictions carry it as a string, the AF2 and Tier-2
    tables as a float; funnel_table keys on the union, so a mixed pair yields two
    half-filled rows per (parent, temperature). Stage 03 writes temperature="control" for
    the parent sequence, so non-numeric values are left as they are.
    """
    if df is None or "temperature" not in df.columns:
        return df
    num = pd.to_numeric(df["temperature"], errors="coerce")
    df = df.copy()
    df["temperature"] = num.where(num.notna(), df["temperature"])
    return df


def load(path, label):
    if path and path.exists():
        df = pd.read_csv(path, low_memory=False)
        print(f"  [{label}] {len(df):,} rows  ({path})")
        return df
    print(f"  [{label}] MISSING ({path}) — counted as 0")
    return None


def build_merged(af2_dir, pred_csv, tier2_csv, id_col, merged_out=None):
    """Merge per-parent Tier-1 stats, upstream predictions and Tier-2 interface stats.

    Writes rescue_final_design_stats.csv into merged_out (default: af2_dir) and returns
    the merged frame, or returns None when no per-parent final_design_stats.csv was found.
    """
    # 1. gather per-parent Tier-1 final_design_stats.csv
    frames = []
    for stats_path in sorted(af2_dir.glob("*/final_design_stats.csv")):
        df = pd.read_csv(stats_path, low_memory=False)
        df["af2_output_dir"] = str(stats_path.parent)
        frames.append(df)
    if not frames:
        print(f"  [merge] no per-parent final_design_stats.csv found under {af2_dir}")
        return None
    af2 = pd.concat(frames, ignore_index=True)
    print(f"  [merge] Tier-1: {len(af2):,} rows from {len(frames)} parent(s)")

    # A seq_id can appear more than once — a resumed run re-appends it to its own stats file,
    # or two run subdirs both hold it. Keep one row per seq_id, preferring a Tier-1 pass, so the
    # Tier-2 join does not fan out and inflate every count below.
    if id_col in af2.columns and af2[id_col].duplicated().any():
        n_before = len(af2)
        order = af2.get("pass_af2_filters")
        if order is not None:
            af2 = af2.assign(_pass_rank=(order == True).astype(int))  # noqa: E712
            af2 = (af2.sort_values("_pass_rank", ascending=False, kind="mergesort")
                      .drop_duplicates(id_col, keep="first")
                      .drop(columns="_pass_rank")
                      .sort_index())
        else:
            af2 = af2.drop_duplicates(id_col, keep="first")
        print(f"  [merge] collapsed duplicate {id_col} rows: {n_before:,} -> {len(af2):,}")

    # 2. merge upstream tox/naturalness columns on seq_id
    if pred_csv.exists():
        pred = pd.read_csv(pred_csv, low_memory=False)
        driver_cols = {"parent_identifier", "temperature", "sample_index", "sequence"}
        keep = [c for c in ["seq_id", "bc_tox_prob_mean", "bc_tox_prob_std",
                             "n_nontoxic_seeds", "n_natural_seeds",
                             "toxfilter_pass", "naturalness_pass", "doublefilter_pass"]
                if c in pred.columns and c not in driver_cols]
        if id_col in af2.columns and id_col in pred.columns:
            af2 = af2.merge(pred[keep], on=id_col, how="left")
            print(f"  [merge] joined upstream predictions ({len(keep)-1} cols)")
        else:
            print(f"  [merge] WARNING: {id_col} missing; upstream pred merge skipped")

    # 3. merge Tier-2 interface stats, which also bring BindCraft's own design fields
    #    (Design, Protocol, Seed, Length, MPNN_score, ...) and its pass_all_filters verdict.
    if tier2_csv.exists():
        t2 = pd.read_csv(tier2_csv, low_memory=False)
        join_col = "safe_name" if ("safe_name" in af2.columns and "safe_name" in t2.columns) \
            else (id_col if id_col in t2.columns else None)
        if join_col:
            drop_cols = [c for c in t2.columns if c in af2.columns and c != join_col]
            af2 = af2.merge(t2.drop(columns=drop_cols), on=join_col, how="left")
            print(f"  [merge] joined Tier-2 stats ({len(t2):,} rows via '{join_col}')")
        else:
            print("  [merge] WARNING: Tier-2 CSV has no join key matching af2; not merged")

    out_dir = Path(merged_out) if merged_out else af2_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / "rescue_final_design_stats.csv"
    af2.to_csv(out_path, index=False)
    print(f"  [merge] rescue_final_design_stats.csv → {out_path}  ({len(af2):,} rows, {len(af2.columns)} cols)")
    return af2


def _grouped_counts(df, group_cols, col, predicate=None):
    """Count rows (optionally where predicate True) grouped by group_cols."""
    if df is None or not set(group_cols) <= set(df.columns):
        return {}
    # A predicate returns None when the column it tests is absent -- a hand-built metadata
    # CSV has no "duplicate" column for the n_unique count -- and then every row counts.
    mask = None if predicate is None else predicate(df)
    sub = df if mask is None else df[mask]
    return sub.groupby(group_cols).size().to_dict()


def _restrict_to_survivors(df, pred, id_col, label):
    """Keep only rows whose id_col is flagged doublefilter_pass in the predictions table.

    A stored AF2/Tier-2 table can hold sequences submitted when fewer of the five model
    seeds had to agree, so keeping them would mix two selection rules in one count.
    """
    if df is None or pred is None or id_col not in df.columns or id_col not in pred.columns:
        return df
    if "doublefilter_pass" not in pred.columns:
        return df
    keep = set(pred.loc[pred["doublefilter_pass"] == True, id_col])  # noqa: E712
    out = df[df[id_col].isin(keep)]
    if len(out) != len(df):
        print(f"  [{label}] restricted to current survivors: {len(df):,} -> {len(out):,} rows")
    return out


def funnel_table(mpnn, pred, af2, tier2, group_cols, args):
    """Build a funnel DataFrame keyed by group_cols (per-parent or per-parent+temp)."""
    af2 = _restrict_to_survivors(af2, pred, args.id_col, "af2")
    tier2 = _restrict_to_survivors(tier2, pred, args.id_col, "tier2")
    keys = set()
    for df in (mpnn, pred, af2, tier2):
        if df is not None and set(group_cols) <= set(df.columns):
            by = group_cols[0] if len(group_cols) == 1 else group_cols
            keys |= set(df.groupby(by).groups.keys())
    if not keys:
        return pd.DataFrame()

    gen = _grouped_counts(mpnn, group_cols, args.id_col)
    uniq = _grouped_counts(mpnn, group_cols, args.id_col,
                           lambda d: ~d["duplicate"] if "duplicate" in d.columns else None) or gen
    tox = _grouped_counts(pred, group_cols, args.id_col,
                          lambda d: d["toxfilter_pass"] == True)   # noqa: E712
    nat = _grouped_counts(pred, group_cols, args.id_col,
                          lambda d: d["naturalness_pass"] == True)  # noqa: E712
    dbl = _grouped_counts(pred, group_cols, args.id_col,
                          lambda d: d["doublefilter_pass"] == True)  # noqa: E712
    af2_sub = _grouped_counts(af2, group_cols, args.id_col)
    af2_pass = _grouped_counts(af2, group_cols, args.id_col,
                               lambda d: d["pass_af2_filters"] == True) if af2 is not None and \
        "pass_af2_filters" in af2.columns else {}

    # pass_all_filters is BindCraft's own verdict on the Tier-2 metrics, stored by stage 05b.
    # Count it as written; do not re-evaluate the filters here.
    t2_scored = {}
    t2_allpass = {}
    if tier2 is not None:
        t2_gcols = group_cols if set(group_cols) <= set(tier2.columns) else None
        if t2_gcols:
            by = t2_gcols[0] if len(t2_gcols) == 1 else t2_gcols
            t2_scored = tier2.groupby(by).size().to_dict()
            pass_col = "pass_all_filters" if "pass_all_filters" in tier2.columns else None
            if pass_col:
                t2_allpass = _grouped_counts(tier2, t2_gcols, "safe_name",
                                             lambda d: d[pass_col] == True)  # noqa: E712

    rows = []
    for k in sorted(keys, key=lambda x: (str(x))):
        kk = k if isinstance(k, tuple) else (k,)
        rec = dict(zip(group_cols, kk))
        g = gen.get(k, 0)
        rec.update({
            "n_generated": g,
            "n_unique": uniq.get(k, 0),
            "n_toxfilter_pass": tox.get(k, 0),
            "n_naturalness_pass": nat.get(k, 0),
            "n_doublefilter_pass": dbl.get(k, 0),
            "n_af2_submitted": af2_sub.get(k, 0),
            "n_af2_pass": af2_pass.get(k, 0),
            "n_tier2_scored": t2_scored.get(k, 0),
            "n_tier2_allfilters_pass": t2_allpass.get(k, 0) if t2_allpass else None,
        })
        denom = g or 1
        rec["pct_doublefilter_pass"] = round(100 * rec["n_doublefilter_pass"] / denom, 2)
        rec["pct_af2_pass_of_submitted"] = round(
            100 * rec["n_af2_pass"] / (rec["n_af2_submitted"] or 1), 2)
        if rec["n_af2_pass"]:
            rec["pct_tier2_scored_of_af2pass"] = round(
                100 * rec["n_tier2_scored"] / rec["n_af2_pass"], 2)
        else:
            rec["pct_tier2_scored_of_af2pass"] = None
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Building merged table (rescue_final_design_stats.csv):")
    af2 = build_merged(args.af2_dir, args.pred_csv, args.tier2_csv, args.id_col, args.merged_out)

    print("\nLoading stage outputs for funnel stats:")
    mpnn = norm_temperature(load(args.mpnn_meta, "mpnn-meta"))
    pred = norm_temperature(load(args.pred_csv, "pred"))
    tier2 = norm_temperature(load(args.tier2_csv, "tier2"))
    af2 = norm_temperature(af2)
    if mpnn is None and pred is None and af2 is None:
        sys.exit("ERROR: no stage outputs found. Run Stages 03-05b first.")

    # Cut the AF2 and Tier-2 tables down to double-filter survivors, so every count and CSV
    # below reports one selection rule. A no-op in a forward run: stage 05 only submits survivors.
    af2 = _restrict_to_survivors(af2, pred, args.id_col, "af2/report")
    tier2 = _restrict_to_survivors(tier2, pred, args.id_col, "tier2/report")

    if tier2 is not None and "pass_all_filters" in tier2.columns:
        n_pass = int((tier2["pass_all_filters"] == True).sum())  # noqa: E712
        print(f"  [tier2 filters] {n_pass} / {len(tier2)} pass (check_filters verdict from 05b)")
    elif tier2 is not None:
        print("  [tier2 filters] pass_all_filters column absent — re-run 05b to populate")

    per_parent = funnel_table(mpnn, pred, af2, tier2, [args.parent_col], args)
    tcols = [args.parent_col, "temperature"]
    per_temp = funnel_table(mpnn, pred, af2, tier2, tcols, args)

    # global totals
    t2_allpass_global = (
        int((tier2["pass_all_filters"] == True).sum())  # noqa: E712
        if tier2 is not None and "pass_all_filters" in tier2.columns
        else None
    )
    glob = {
        "n_generated": int(per_parent["n_generated"].sum()) if len(per_parent) else 0,
        "n_unique": int(per_parent["n_unique"].sum()) if len(per_parent) else 0,
        "n_toxfilter_pass": int(per_parent["n_toxfilter_pass"].sum()) if len(per_parent) else 0,
        "n_naturalness_pass": int(per_parent["n_naturalness_pass"].sum()) if len(per_parent) else 0,
        "n_doublefilter_pass": int(per_parent["n_doublefilter_pass"].sum()) if len(per_parent) else 0,
        "n_af2_submitted": int(per_parent["n_af2_submitted"].sum()) if len(per_parent) else 0,
        "n_af2_pass": int(per_parent["n_af2_pass"].sum()) if len(per_parent) else 0,
        "n_tier2_scored": int(per_parent["n_tier2_scored"].sum()) if len(per_parent) else 0,
        "n_tier2_allfilters_pass": t2_allpass_global,
    }
    glob_df = pd.DataFrame([glob])

    per_parent.to_csv(args.out_dir / "funnel_per_parent.csv", index=False)
    per_temp.to_csv(args.out_dir / "funnel_per_temperature.csv", index=False)
    glob_df.to_csv(args.out_dir / "funnel_summary_global.csv", index=False)

    # Tier-1 passers CSV
    if af2 is not None and "pass_af2_filters" in af2.columns:
        tier1_pass = af2[af2["pass_af2_filters"] == True].copy()  # noqa: E712
        tier1_path = args.out_dir / "tier1_design_passers.csv"
        tier1_pass.to_csv(tier1_path, index=False)
        print(f"Saved tier1_design_passers.csv: {len(tier1_pass):,} rows → {tier1_path}")

    # af2 here is the fully merged table restricted to survivors, not Tier-1 stats alone
    if af2 is not None:
        af2.to_csv(args.out_dir / "final_merged_designs.csv", index=False)
    elif pred is not None:
        pred[pred.get("doublefilter_pass", False) == True].to_csv(  # noqa: E712
            args.out_dir / "final_merged_designs.csv", index=False)

    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"mpnn_meta": str(args.mpnn_meta), "pred_csv": str(args.pred_csv),
                   "af2_dir": str(args.af2_dir), "tier2_csv": str(args.tier2_csv)},
        "inputs_present": {"mpnn_meta": mpnn is not None, "pred": pred is not None,
                           "af2": af2 is not None, "tier2": tier2 is not None},
        "global_totals": glob,
    }
    with open(args.out_dir / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== GLOBAL FUNNEL ===")
    for k, v in glob.items():
        print(f"  {k}: {v:,}" if v is not None else f"  {k}: N/A")
    print(f"\nSaved per-parent / per-temperature / global summaries + manifest to {args.out_dir}")


if __name__ == "__main__":
    main()
