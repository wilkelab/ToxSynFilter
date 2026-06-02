#!/usr/bin/env python3
"""
02_select_parent_designs.py

Stage 3 of the BindCraft toxic-design rescue pipeline.

Select parent designs for redesign: those that are BOTH predicted toxic (model /
double-filter) AND actually toxic (NGS depletion), restricted to designs that
resolve to an Accepted structure in the Stage 2 index, then ranked by experimental
toxicity (most-negative log2FoldChange).

Column names are NOT hardcoded — predicted-toxic and actual-toxic columns are
auto-detected from the input and printed; both can be overridden on the CLI.

The default input (removed_unanimous_toxic_filtered.csv) is ALREADY the predicted-AND-
actual-toxic intersection and is cluster-rep de-duplicated, so by default selection
reduces to: join to the structure index, rank by log2FoldChange, take --top-n.

Output (to --out-csv): selected_parent_designs.csv — keeps BOTH experimental and
predicted toxicity columns plus PDB path, sequence, and fixed/redesignable positions.

Usage:
  python 02_select_parent_designs.py
  python 02_select_parent_designs.py --top-n 8 --diversity
  python 02_select_parent_designs.py --toxic-csv PATH --predicted-tox-col unanimous_toxic --use-deseq
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_TOXIC = Path("/stor/home/dhc837/ToxicityFilter/ToxNatFilterPipeline/"
                     "outputs_unanimous_toxic_bindcraft/removed_unanimous_toxic_filtered.csv")
DEFAULT_INDEX = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/"
                     "bindcraft_accepted_design_index.csv")
DEFAULT_OUT = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/selected_parent_designs.csv")

PREDICTED_CANDIDATES = ["removed_unanimous_toxic", "unanimous_toxic", "doublefilter_toxic"]
ACTUAL_LABEL_CANDIDATES = ["label", "actually_toxic", "toxic"]


def parse_args():
    p = argparse.ArgumentParser(description="Select predicted-AND-actual toxic parents with structures (Stage 3).")
    p.add_argument("--toxic-csv", type=Path, default=DEFAULT_TOXIC)
    p.add_argument("--index-csv", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    p.add_argument("--id-col", default="ID", help="ID column in toxic CSV (joins to index 'identifier').")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--predicted-tox-col", default=None, help="Override predicted-toxic boolean column.")
    p.add_argument("--use-deseq", action="store_true",
                   help="Define actual-toxic from DESeq2 (padj<thr & log2FC<lfc) instead of a label column.")
    p.add_argument("--padj-thr", type=float, default=0.05)
    p.add_argument("--lfc-thr", type=float, default=-1.0)
    p.add_argument("--no-require-structure", action="store_true",
                   help="Do not restrict to designs present in the structure index.")
    p.add_argument("--diversity", action="store_true",
                   help="Spread the selection across distinct nuclease/binder_length when ranks are redundant.")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def pick_col(df, candidates, override, what):
    if override:
        if override not in df.columns:
            sys.exit(f"ERROR: --{what} '{override}' not in toxic CSV columns.")
        return override
    found = [c for c in candidates if c in df.columns]
    if not found:
        return None
    print(f"  [{what}] auto-detected '{found[0]}' (candidates present: {found})")
    return found[0]


def main():
    args = parse_args()
    if args.out_csv.exists() and not args.force:
        sys.exit(f"ERROR: {args.out_csv} exists. Use --force to overwrite.")
    for pth, name in [(args.toxic_csv, "toxic CSV"), (args.index_csv, "index CSV")]:
        if not pth.exists():
            sys.exit(f"ERROR: {name} not found: {pth}")

    tox = pd.read_csv(args.toxic_csv, low_memory=False)
    idx = pd.read_csv(args.index_csv, low_memory=False)
    print(f"toxic rows: {len(tox):,} | index rows: {len(idx):,}")
    if args.id_col not in tox.columns:
        sys.exit(f"ERROR: id col '{args.id_col}' not in toxic CSV. Columns: {list(tox.columns[:12])}")

    # ---- predicted-toxic mask ----
    pred_col = pick_col(tox, PREDICTED_CANDIDATES, args.predicted_tox_col, "predicted-tox-col")
    if pred_col is None:
        print("  WARNING: no predicted-toxic column found; treating all rows as predicted-toxic.")
        pred_mask = pd.Series(True, index=tox.index)
    else:
        pred_mask = tox[pred_col].astype(bool)

    # ---- actual-toxic mask ----
    label_col = next((c for c in ACTUAL_LABEL_CANDIDATES if c in tox.columns), None)
    if args.use_deseq or label_col is None:
        if not {"padj", "log2FoldChange"} <= set(tox.columns):
            sys.exit("ERROR: need padj & log2FoldChange for DESeq2-based actual-toxic, or a label column.")
        actual_mask = (tox["padj"] < args.padj_thr) & (tox["log2FoldChange"] < args.lfc_thr)
        actual_desc = f"DESeq2 (padj<{args.padj_thr} & log2FC<{args.lfc_thr})"
    else:
        actual_mask = tox[label_col].astype(int) == 1
        actual_desc = f"{label_col}==1"
    print(f"  actual-toxic rule: {actual_desc}")

    sel = tox[pred_mask & actual_mask].copy()
    print(f"  predicted AND actual toxic: {len(sel):,} rows")

    # ---- join to structure index ----
    idx_join = idx.rename(columns={"identifier": "_idx_identifier"})
    merged = sel.merge(idx_join, left_on=args.id_col, right_on="_idx_identifier",
                       how="left", suffixes=("", "_idx"))
    has_struct = merged["accepted_pdb_path"].notna()
    print(f"  with a resolvable structure: {int(has_struct.sum()):,} / {len(merged):,}")
    if not args.no_require_structure:
        merged = merged[has_struct].copy()
    if merged.empty:
        sys.exit("ERROR: no candidate designs with structures. Use --no-require-structure to inspect.")

    # ---- rank by experimental toxicity (most negative log2FC first) ----
    if "log2FoldChange" in merged.columns:
        merged = merged.sort_values(["log2FoldChange", "padj"], ascending=[True, True])
    else:
        print("  WARNING: no log2FoldChange to rank by; keeping input order.")

    # ---- select top-n (optionally diversity-aware) ----
    if args.diversity and "targeted_nuclease" in merged.columns:
        picked, seen_keys = [], set()
        key_cols = [c for c in ["targeted_nuclease", "binder_length"] if c in merged.columns]
        for _, row in merged.iterrows():
            k = tuple(row[c] for c in key_cols)
            if k not in seen_keys:
                picked.append(row); seen_keys.add(k)
            if len(picked) >= args.top_n:
                break
        # backfill from the ranked remainder if diversity didn't reach top_n
        if len(picked) < args.top_n:
            picked_ids = {r[args.id_col] for r in picked}
            for _, row in merged.iterrows():
                if row[args.id_col] not in picked_ids:
                    picked.append(row)
                if len(picked) >= args.top_n:
                    break
        selected = pd.DataFrame(picked)
        print(f"  diversity-aware selection across {key_cols}")
    else:
        selected = merged.head(args.top_n).copy()

    selected = selected.reset_index(drop=True)
    selected.insert(0, "rescue_rank", range(1, len(selected) + 1))
    print(f"\nSelected {len(selected)} parent design(s) (top-n={args.top_n}):")
    show = [c for c in ["rescue_rank", args.id_col, "Design", "targeted_nuclease",
                        "log2FoldChange", "padj", "binder_length", "accepted_pdb_basename"]
            if c in selected.columns]
    print(selected[show].to_string(index=False))

    import os
    os.makedirs(args.out_csv.parent, exist_ok=True)
    selected.to_csv(args.out_csv, index=False)
    print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()
