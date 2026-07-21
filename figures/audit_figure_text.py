"""Enforcement gate for the manuscript-figure typography convention.

Scans every `*.audit.json` sidecar (written by figures.figure_style.emit_audit when a
figure is saved under FIG_AUDIT=1) and checks two rules:
  1. every visible text element is within [6, 12] pt at final physical size;
  2. within each figure, body text spans <= 2 pt (panel letters excluded).

Prints a per-figure report and, with --strict, exits non-zero if anything violates — so it
can be used as a pre-commit hook or CI gate.

Usage:
    python figures/audit_figure_text.py                 # report on the standardized trees
    python figures/audit_figure_text.py --strict        # non-zero exit on any violation
    python figures/audit_figure_text.py --root PATH ...  # audit other tree(s)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from figures.figure_style import FONT_MIN, FONT_MAX, MAX_SPREAD_PT, spread_violation  # noqa: E402


def audit_tree(roots):
    rows = []
    for root in roots:
        for aj in sorted(Path(root).rglob("*.audit.json")):
            a = json.loads(aj.read_text())
            entries = a.get("all", [])
            rng = [e for e in entries if not (FONT_MIN <= e["fontsize_pt"] <= FONT_MAX)]
            spread, spread_bad = spread_violation(entries)
            rows.append({"name": Path(a["stem"]).name, "path": aj,
                         "size_in": a.get("size_in"), "range_bad": rng,
                         "spread": spread, "spread_bad": spread_bad})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=None,
                    help="tree(s) to scan (default: figures/standardized[_heavy])")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any violation")
    args = ap.parse_args(argv)
    roots = args.root or [REPO / "figures" / "standardized", REPO / "figures" / "standardized_heavy"]

    rows = audit_tree(roots)
    if not rows:
        print("no *.audit.json found — render figures with FIG_AUDIT=1 first")
        return 0

    n_bad = 0
    print(f"{'figure':40s} {'W x H in':>12s}  range  spread  status")
    for r in sorted(rows, key=lambda r: (not (r["range_bad"] or r["spread_bad"]), r["name"])):
        bad = bool(r["range_bad"] or r["spread_bad"])
        n_bad += bad
        wh = f"{r['size_in'][0]:.2f}x{r['size_in'][1]:.2f}" if r["size_in"] else "?"
        print(f"{r['name'][:40]:40s} {wh:>12s}  {len(r['range_bad']):>5d}  {r['spread']:>5}   "
              f"{'OK' if not bad else 'VIOLATION'}")
        for e in r["range_bad"][:4]:
            print(f"    range: {e['text']!r} = {e['fontsize_pt']} pt (allowed {FONT_MIN}-{FONT_MAX})")
        for e in r["spread_bad"][:4]:
            print(f"    spread: {e['text']!r} = {e['fontsize_pt']} pt (>{MAX_SPREAD_PT} pt below the figure's max)")

    print(f"\n{len(rows)} figures scanned, {len(rows)-n_bad} clean, {n_bad} with violations")
    if n_bad and args.strict:
        print("FAIL: typography convention violated (see above).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
