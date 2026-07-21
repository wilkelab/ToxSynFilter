"""Contact sheet of every standardized figure, placed at its TRUE physical size (inches),
shelf-packed onto a fixed-width canvas. Because 1 inch on the sheet == 1 inch of the real
figure, a one-column (3.42 in) panel is literally ~half the width of a two-column (7.01 in)
panel, and the embedded text therefore appears at its real relative size — so you can judge
typography consistency across figures at a glance. Saves PDF + PNG.

Usage:
    python figures/make_contact_sheet.py [--std-root ...] [--canvas-w 15]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

REPO = Path(__file__).resolve().parents[1]
GAP = 0.20      # inches between figures
CAP_H = 0.26    # inches reserved under each figure for its caption
CAP_PT = 6      # caption font (meta text, not part of any figure)
HEADER_H = 0.55  # inches reserved at the top for the sheet header


def collect(std_roots):
    items = []
    for root in std_roots:
        for aj in sorted(Path(root).rglob("*.audit.json")):
            png = aj.with_name(aj.name[:-len(".audit.json")] + ".png")
            if not png.exists():
                continue
            a = json.loads(aj.read_text())
            sizes = sorted({e["fontsize_pt"] for e in a["all"]})
            spread = a.get("spread_pt")
            nviol = len(a.get("violations", [])) + len(a.get("spread_violations", []))
            items.append({"png": png, "name": png.stem, "w": float(a["size_in"][0]),
                          "h": float(a["size_in"][1]), "nviol": nviol,
                          "fs": f"{min(sizes):g}-{max(sizes):g}pt" if sizes else "-",
                          "spread": spread})
    # widest first packs more tightly
    return sorted(items, key=lambda it: -it["w"])


def build(items, out_stem, canvas_w=15.0):
    if not items:
        print("no standardized figures found"); return
    # shelf-pack at true inches (y grows downward; leave a header band on top)
    placed, x, y, row_h = [], 0.0, HEADER_H, 0.0
    for it in items:
        w, h = it["w"], it["h"]
        if x > 0 and x + w > canvas_w:
            y += row_h + CAP_H + GAP
            x, row_h = 0.0, 0.0
        placed.append((it, x, y, w, h))
        x += w + GAP
        row_h = max(row_h, h)
    total_h = y + row_h + CAP_H + GAP

    fig = plt.figure(figsize=(canvas_w, total_h))  # 1 axes-inch == 1 real inch
    for it, px, py, w, h in placed:
        left = px / canvas_w
        bottom = 1.0 - (py + h) / total_h
        ax = fig.add_axes([left, bottom, w / canvas_w, h / total_h])
        ax.imshow(mpimg.imread(it["png"]), aspect="auto")  # box==true inches, PNG aspect matches
        ax.set_xticks([]); ax.set_yticks([])
        ok = it["nviol"] == 0
        for s in ax.spines.values():
            s.set_edgecolor("#28a745" if ok else "#d73a49")
            s.set_linewidth(1.0)
        sp = f" | spread {it['spread']:g}pt" if it["spread"] is not None else ""
        flag = "" if ok else f"  !{it['nviol']}"
        fig.text(left, bottom - 0.004,
                 f"{it['name']}  {w:.2f}x{h:.2f}in | {it['fs']}{sp}{flag}",
                 fontsize=CAP_PT, va="top", ha="left")
    n_ok = sum(1 for it in items if it["nviol"] == 0)
    fig.text(0.5, 1 - 0.22 / total_h,
             f"Standardized figures at TRUE physical size — {len(items)} figures, {n_ok} clean "
             f"(1 in on sheet = 1 in of real figure)", fontsize=9, ha="center", va="top")
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"contact sheet (true scale): {len(items)} figures, canvas {canvas_w:.1f}x{total_h:.1f}in "
          f"-> {out_stem}.pdf / .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--std-root", default=str(REPO / "figures" / "standardized"))
    ap.add_argument("--heavy-root", default=str(REPO / "figures" / "standardized_heavy"))
    ap.add_argument("--canvas-w", type=float, default=15.0)
    args = ap.parse_args()
    items = collect([args.std_root, args.heavy_root])
    build(items, REPO / "figures" / "audit" / "contact_sheet", canvas_w=args.canvas_w)
