#!/usr/bin/env python3
"""Select predicted-toxic, experimentally depleted parents with indexed structures.

Ranks candidates by increasingly negative DESeq2 log2FoldChange.
Use --top-n and --diversity to control parent selection; see --help for inputs.
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, str(_REPO / "src"))
from data_paths import RESCUE_DESIGN_INDEX, RESCUE_OUT  # noqa: E402

DEFAULT_TOXIC = Path(str(_REPO / "paper/data/figure_inputs/unanimous_tox_BC_GSAF/removed_unanimous_toxic.csv"))
DEFAULT_INDEX = RESCUE_DESIGN_INDEX
DEFAULT_OUT = RESCUE_OUT / "selected_parent_designs.csv"
DEFAULT_DESEQ = Path(str(_REPO / "paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"))
# Per-seed toxicity calls for the candidate parents, tracked so the toxic_calls column needs
# no ESM-C encode inside this pandas-only selection script.
DEFAULT_TOXCALLS = Path(str(_REPO / "paper/data/figure_inputs/unanimous_tox_BC_GSAF/parent_toxic_calls.csv"))
PUBLISHED_PARENT_IDS = ["T01A1011", "T01A1470"]

PREDICTED_CANDIDATES = ["removed_unanimous_toxic", "unanimous_toxic", "doublefilter_toxic"]
ACTUAL_LABEL_CANDIDATES = ["label", "actually_toxic", "toxic"]


def parse_args():
    p = argparse.ArgumentParser(description="Select predicted-AND-actual toxic parents with structures.")
    p.add_argument("--toxic-csv", type=Path, default=DEFAULT_TOXIC)
    p.add_argument("--index-csv", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    p.add_argument("--id-col", default="ID", help="ID column in toxic CSV (joins to index 'identifier').")
    p.add_argument("--toxcalls-csv", type=Path, default=DEFAULT_TOXCALLS,
                   help="Per-seed toxicity calls (ID,n_toxic_seeds,n_seeds), for toxic_calls.")
    p.add_argument("--top-n", type=int, default=None,
                   help="Run the automatic rule and keep this many parents, instead of --parent-ids.")
    p.add_argument("--predicted-tox-col", default=None, help="Override predicted-toxic boolean column.")
    p.add_argument("--use-deseq", action="store_true",
                   help="Define actual-toxic from DESeq2 (padj<thr & log2FC<lfc) instead of a label column.")
    p.add_argument("--padj-thr", type=float, default=0.05)
    p.add_argument("--lfc-thr", type=float, default=-1.0)
    p.add_argument("--no-require-structure", action="store_true",
                   help="Do not restrict to designs present in the structure index.")
    p.add_argument("--diversity", action="store_true",
                   help="Spread the selection across distinct nuclease/binder_length when ranks are redundant.")
    p.add_argument("--parent-ids", nargs="+", default=PUBLISHED_PARENT_IDS,
                   help="Take exactly these design IDs from the index instead of ranking the "
                        "toxic CSV. Defaults to the published Figure 5 pair "
                        f"({' '.join(PUBLISHED_PARENT_IDS)}); see the README.")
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


def select_by_id(tox, idx, args):
    """Build parent rows for exactly --parent-ids, pulling structure columns from the index.

    A parent the toxic CSV omits still yields a row stage 03 can use: its measured depletion
    comes from the DESeq2 table rather than being left blank.
    """
    missing = [i for i in args.parent_ids if i not in set(idx["identifier"])]
    if missing:
        sys.exit(f"ERROR: --parent-ids not in the index: {missing}")

    deseq = pd.read_csv(DEFAULT_DESEQ) if DEFAULT_DESEQ.exists() else None

    rows = []
    for pid in args.parent_ids:
        row = idx[idx["identifier"] == pid].iloc[0].to_dict()
        row[args.id_col] = pid
        hit = tox[tox[args.id_col] == pid]
        row.update(hit.iloc[0].to_dict() if len(hit) else {})
        row["in_unanimous_toxic_list"] = bool(len(hit))
        if not len(hit) and deseq is not None:
            dhit = deseq[deseq[deseq.columns[0]].astype(str).str.upper() == pid.upper()]
            if len(dhit):
                row.update({c: dhit.iloc[0][c] for c in ("baseMean", "log2FoldChange",
                                                         "lfcSE", "pvalue", "padj")
                            if c in deseq.columns})
        rows.append(row)

    selected = pd.DataFrame(rows)
    selected.insert(0, "rescue_rank", range(1, len(selected) + 1))
    off_rule = [r[args.id_col] for r in rows if not r["in_unanimous_toxic_list"]]
    print(f"  --parent-ids: {len(rows)} parent(s)")
    if off_rule:
        print(f"  below the unanimous cut, so absent from the toxic list: {off_rule}")
    return selected


def add_toxic_calls(selected, args):
    """Attach toxic_calls, "<seeds calling toxic>/<seeds scored>", from the tracked call table.

    No later stage reads this column, so a parent with no row gets NA and a missing table is
    a warning rather than an error.
    """
    if not args.toxcalls_csv.exists():
        print(f"  WARNING: no toxic-call table at {args.toxcalls_csv}; toxic_calls left NA.")
        selected["toxic_calls"] = pd.NA
        return selected

    # drop_duplicates because --toxcalls-csv may be a reproducer's own table, and a repeated
    # ID would make the map below raise instead of picking a row.
    calls = pd.read_csv(args.toxcalls_csv).drop_duplicates("ID").set_index("ID")
    fraction = calls["n_toxic_seeds"].astype(str) + "/" + calls["n_seeds"].astype(str)
    selected["toxic_calls"] = selected[args.id_col].map(fraction)
    for pid in selected.loc[selected["toxic_calls"].isna(), args.id_col]:
        print(f"  note: {pid} has no row in {args.toxcalls_csv.name}; toxic_calls NA.")
    return selected


def write_selection(selected, args):
    selected = add_toxic_calls(selected, args)
    show = [c for c in ["rescue_rank", args.id_col, "Design", "targeted_nuclease",
                        "log2FoldChange", "padj", "binder_length", "accepted_pdb_basename",
                        "toxic_calls", "in_unanimous_toxic_list"]
            if c in selected.columns]
    print(f"\nSelected {len(selected)} parent design(s):")
    print(selected[show].to_string(index=False))
    selected.to_csv(args.out_csv, index=False)
    print(f"\nSaved: {args.out_csv}")


def main():
    args = parse_args()
    os.makedirs(args.out_csv.parent, exist_ok=True)
    if args.out_csv.exists() and not args.force:
        sys.exit(f"ERROR: {args.out_csv} exists. Use --force to overwrite.")
    for pth, name in [(args.toxic_csv, "toxic CSV"), (args.index_csv, "index CSV")]:
        if not pth.exists():
            sys.exit(f"ERROR: {name} not found: {pth}")

    tox = pd.read_csv(args.toxic_csv, low_memory=False)
    idx = pd.read_csv(args.index_csv, low_memory=False)
    print(f"toxic rows: {len(tox):,} | index rows: {len(idx):,}")

    # --top-n opts into the automatic rule; without it PUBLISHED_PARENT_IDS wins.
    if args.top_n is None:
        selected = select_by_id(tox, idx, args)
        write_selection(selected, args)
        return
    top_n = args.top_n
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
            if len(picked) >= top_n:
                break
        # backfill from the ranked remainder if diversity didn't reach top_n
        if len(picked) < top_n:
            picked_ids = {r[args.id_col] for r in picked}
            for _, row in merged.iterrows():
                if row[args.id_col] not in picked_ids:
                    picked.append(row)
                if len(picked) >= top_n:
                    break
        selected = pd.DataFrame(picked)
        print(f"  diversity-aware selection across {key_cols}")
    else:
        selected = merged.head(top_n).copy()

    selected = selected.reset_index(drop=True)
    selected.insert(0, "rescue_rank", range(1, len(selected) + 1))
    selected["in_unanimous_toxic_list"] = True
    write_selection(selected, args)


if __name__ == "__main__":
    main()
