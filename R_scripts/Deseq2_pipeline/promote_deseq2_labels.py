#!/usr/bin/env python3
"""
promote_deseq2_labels.py — turn a DESeq2 run into THE labels, with a record of which run.

The DESeq2 scripts write into a timestamped directory:

    deseq2_results_GSAF_7k/20260804_204748/T2_M1_vs_M2_DESeq2_shrunken.csv

but every model in this project trains on the stable filenames:

    data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv
    data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv

That copy-and-rename used to be done by hand, so nothing recorded which run produced the
labels. This script does it and writes `data/LABELS_PROVENANCE.json` alongside: source run
directory, mtime, md5, row count and toxic-call count for each library.

By default it refuses to overwrite existing labels. --force permits copying when the
comparator detects a change. That comparator uses the toxic-ID sets; row counts are reported
but do not change its result. It does not compare all nontoxic identities or numerical
DESeq2 values. If it reports matching labels, the
script returns before copying or writing provenance, even with --force; it therefore
does not backfill a missing LABELS_PROVENANCE.json in that case.

Usage
-----
    python promote_deseq2_labels.py                 # newest run of each library, dry compare
    python promote_deseq2_labels.py --force         # actually replace data/*.csv
    python promote_deseq2_labels.py --run-7k  deseq2_results_GSAF_7k/20260804_204748 \\
                                    --run-30k deseq2_results_GSAF_30k/20260804_205446 --force
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent          # R_scripts/Deseq2_pipeline
REPO = HERE.parents[1]                          # repo root
DATA = REPO / "data"

CONTRAST = "T2_M1_vs_M2_DESeq2_shrunken.csv"    # the induction contrast at the final timepoint
LIBS = {
    "7k":  {"results": HERE / "deseq2_results_GSAF_7k",  "target": DATA / "T2_M1_vs_M2_DESeq2_shrunken_7k.csv"},
    "30k": {"results": HERE / "deseq2_results_GSAF_30k", "target": DATA / "T2_M1_vs_M2_DESeq2_shrunken_30k.csv"},
}
# The toxic label used downstream. Kept here so the promotion record states the rule that
# was in force, rather than leaving it implicit.
TOXIC_RULE = "padj < 0.05 and log2FoldChange < -1"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarise(path: Path, want_ids: bool = False) -> dict:
    """Row count, toxic-call count, and optionally the set of toxic IDs.

    Streamed rather than loaded — the 30k table is 2.4 MB but this keeps the script
    dependency-free (no pandas), so it runs in any env that can run the DESeq2 pipeline.
    """
    import csv
    n = n_tox = 0
    tox_ids = set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            n += 1
            try:
                if float(row["padj"]) < 0.05 and float(row["log2FoldChange"]) < -1:
                    n_tox += 1
                    if want_ids:
                        tox_ids.add(row["ID"])
            except (ValueError, TypeError, KeyError):
                pass            # NA padj — DESeq2 independent filtering; not a toxic call
    out = {"n_rows": n, "n_toxic": n_tox}
    if want_ids:
        out["_tox_ids"] = tox_ids
    return out


def compare_labels(src: Path, tgt: Path) -> tuple[str, bool]:
    """Compare toxic-ID sets; this is not full equality of the labeled populations.

    Nontoxic identities, row counts and numerical DESeq2 values are not part of
    labels_changed. The byte check supplies extra reporting only. A matching toxic-ID
    set therefore does not establish equal training inputs or numeric results.

    Returns (human summary, labels_changed).
    """
    a = summarise(src, want_ids=True)
    b = summarise(tgt, want_ids=True)
    gained = a["_tox_ids"] - b["_tox_ids"]
    lost = b["_tox_ids"] - a["_tox_ids"]
    if not gained and not lost:
        byte_same = md5(src) == md5(tgt)
        return ("identical" if byte_same
                else "same labels (bytes differ — float formatting only)"), False
    return (f"LABELS CHANGE: +{len(gained)} toxic, -{len(lost)} toxic"), True


def newest_run(results_dir: Path) -> Path | None:
    if not results_dir.is_dir():
        return None
    runs = sorted((d for d in results_dir.iterdir() if d.is_dir() and (d / CONTRAST).exists()),
                  key=lambda d: d.name)
    return runs[-1] if runs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-7k", type=Path, default=None, help="specific run dir (default: newest)")
    ap.add_argument("--run-30k", type=Path, default=None)
    ap.add_argument("--force", action="store_true", help="replace existing data/*.csv")
    args = ap.parse_args()

    chosen, record = {}, {}
    for lib, cfg in LIBS.items():
        run = getattr(args, f"run_{lib}") or newest_run(cfg["results"])
        if run is None:
            print(f"ERROR: no completed run with {CONTRAST} under {cfg['results']}", file=sys.stderr)
            return 2
        run = run if run.is_absolute() else (HERE / run)
        src = run / CONTRAST
        if not src.exists():
            print(f"ERROR: {src} does not exist", file=sys.stderr)
            return 2
        chosen[lib] = (run, src, cfg["target"])

    # ---- compare before touching anything -----------------------------------
    print(f"{'lib':5s} {'source run':22s} {'rows':>7s} {'toxic':>6s}   current labels")
    changes = False
    for lib, (run, src, tgt) in chosen.items():
        s = summarise(src)
        if tgt.exists():
            state, labels_changed = compare_labels(src, tgt)
            # Only a real label movement counts as a change worth forcing. Byte drift from
            # re-running DESeq2 does not, or every re-run would look like it needs promoting.
            changes |= labels_changed
        else:
            state, changes = "absent — would be created", True
        print(f"{lib:5s} {run.name:22s} {s['n_rows']:7d} {s['n_toxic']:6d}   {state}")
        record[lib] = {
            "source_run_dir": str(run),
            "source_file": str(src),
            "source_mtime_utc": datetime.fromtimestamp(src.stat().st_mtime, timezone.utc).isoformat(),
            "md5": md5(src),
            "target": str(tgt),
            **s,
        }

    if not changes:
        print("\nLabels already match the selected runs. Nothing to do.")
        return 0
    if not args.force:
        print("\nDry run — nothing written. Re-run with --force to promote these runs.")
        return 1

    # ---- promote ------------------------------------------------------------
    DATA.mkdir(parents=True, exist_ok=True)
    for lib, (run, src, tgt) in chosen.items():
        shutil.copy2(src, tgt)
        print(f"  wrote {tgt.relative_to(REPO)}  <- {run.name}/{CONTRAST}")

    prov = DATA / "LABELS_PROVENANCE.json"
    prov.write_text(json.dumps({
        "promoted_utc": datetime.now(timezone.utc).isoformat(),
        "promoted_by": "R_scripts/Deseq2_pipeline/promote_deseq2_labels.py",
        "contrast": CONTRAST,
        "toxic_rule": TOXIC_RULE,
        "libraries": record,
    }, indent=2) + "\n")
    print(f"  wrote {prov.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
