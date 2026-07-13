"""
Collate BindCraft per-design metrics for DESeq2 7k IDs.

1. Read DESeq2 IDs from data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv
2. Filter the BindCraft index xlsx to those IDs
3. For each kept row, look up its `file` (per-run final_design_stats.csv)
   and pull the row matching `Design`, joining all per-design columns.
4. Write a single mega-CSV next to this script.

Overlap rule: per-design CSV wins over xlsx for shared columns.
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]


import pandas as pd

DESEQ_CSV = Path(str(_REPO / "data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"))
XLSX = Path("/stor/home/dhc837/ToxFilter_data/BindCraft/bindcraft_designs_as_of_2025-08-10.xlsx")
BINDCRAFT_BASE = Path("/stor/home/dhc837/ToxFilter_data/BindCraft")
OUT_CSV = Path(__file__).resolve().parent / "aux_collate_BindCraft_metrics.csv"


def resolve_ci(rel: str, base: Path) -> Path | None:
    """Walk segments under `base`, matching each segment case-insensitively."""
    parts = Path(rel).parts
    if parts and parts[0] == ".":
        parts = parts[1:]
    cur = base
    for part in parts:
        if not cur.is_dir():
            return None
        matches = [c for c in cur.iterdir() if c.name.lower() == part.lower()]
        if not matches:
            return None
        cur = matches[0]
    return cur if cur.exists() else None


def main() -> None:
    # 1. DESeq2 IDs
    deseq = pd.read_csv(DESEQ_CSV, usecols=["ID"])
    deseq_ids = set(deseq["ID"].astype(str))
    print(f"DESeq2 IDs: {len(deseq_ids)}")

    # 2. xlsx
    xl = pd.read_excel(XLSX)
    print(f"xlsx shape: {xl.shape}")

    # 3. filter to overlap
    kept = xl[xl["identifier"].astype(str).isin(deseq_ids)].copy().reset_index(drop=True)
    n_missing_from_xlsx = len(deseq_ids) - kept["identifier"].nunique()
    print(f"kept rows: {len(kept)}")
    if n_missing_from_xlsx > 0:
        print(
            f"WARNING: {n_missing_from_xlsx} / {len(deseq_ids)} "
            f"DESeq2 IDs not found in xlsx"
        )

    # 4 + 5. resolve unique file paths, load per-design CSVs once each
    unique_files = kept["file"].dropna().unique()
    resolved: dict[str, Path] = {}
    unresolved: list[str] = []
    for rel in unique_files:
        p = resolve_ci(rel, BINDCRAFT_BASE)
        if p is not None and p.exists():
            resolved[rel] = p
        else:
            unresolved.append(rel)
    print(f"file paths resolved: {len(resolved)}/{len(unique_files)}")

    per_design_cache: dict[str, pd.DataFrame] = {}
    for rel, path in resolved.items():
        try:
            per_design_cache[rel] = pd.read_csv(path)
        except Exception as e:
            print(f"WARNING: failed to read {path}: {e}")
            unresolved.append(rel)

    # 6. per-row merge
    records: list[dict] = []
    extra_cols_order: list[str] = []  # per-design CSV columns, in first-seen order
    seen_extra: set[str] = set()
    n_file_missing = 0
    n_design_missing = 0
    design_miss_examples: list[tuple[str, str, str]] = []

    xlsx_cols = list(kept.columns)

    for row in kept.itertuples(index=False):
        row_dict = row._asdict()
        rel = row_dict.get("file")
        design = row_dict.get("Design")

        per_df = per_design_cache.get(rel) if rel is not None else None
        if per_df is None:
            n_file_missing += 1
            records.append(row_dict)
            continue

        match = per_df[per_df["Design"] == design]
        if match.empty:
            n_design_missing += 1
            if len(design_miss_examples) < 10:
                design_miss_examples.append(
                    (str(row_dict.get("identifier")), str(design), str(rel))
                )
            records.append(row_dict)
            continue

        # per-design CSV wins on overlap
        per_row = match.iloc[0].to_dict()
        merged = {**row_dict, **per_row}
        records.append(merged)

        for c in per_df.columns:
            if c not in seen_extra:
                seen_extra.add(c)
                extra_cols_order.append(c)

    # 7. warnings
    if n_file_missing > 0:
        print(
            f"WARNING: {n_file_missing} / {len(kept)} rows had unresolved file paths"
        )
        for u in unresolved[:10]:
            print(f"  unresolved: {u}")
    if n_design_missing > 0:
        print(
            f"WARNING: {n_design_missing} / {len(kept)} rows had no Design match "
            f"inside their per-design CSV"
        )
        for ident, des, rel in design_miss_examples:
            print(f"  no Design match: identifier={ident} Design={des} file={rel}")
    if n_missing_from_xlsx > 0:
        print(
            f"WARNING: {n_missing_from_xlsx} / {len(deseq_ids)} "
            f"DESeq2 IDs not found in xlsx"
        )

    # 8. write
    # column order: identifier, remaining xlsx cols, then per-design cols not in xlsx
    final_cols: list[str] = []
    seen: set[str] = set()
    for c in ["identifier", *[c for c in xlsx_cols if c != "identifier"]]:
        if c not in seen:
            final_cols.append(c)
            seen.add(c)
    for c in extra_cols_order:
        if c not in seen:
            final_cols.append(c)
            seen.add(c)

    out = pd.DataFrame.from_records(records)
    # ensure every final column exists (some rows are xlsx-only)
    for c in final_cols:
        if c not in out.columns:
            out[c] = pd.NA
    out = out[final_cols]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote: {OUT_CSV}  shape={out.shape}")


if __name__ == "__main__":
    main()
