#!/usr/bin/env python3
"""
07d_plot_temp_panels_viridis_variants.py

Colour variants of the Fig-6b temperature-panel UMAP: viridis instead of plasma, no black
outline on the temperature points, and a paler Designed/Natural backdrop.

Renders THREE colour variants of every figure 07c makes, into a `viridis/` subdirectory
beside the plasma originals:

  umap_temp_grid_grouped_viridis*.png          full viridis ladder
  umap_temp_grid_grouped_viridis_damped*.png   T=10 / T=100 darkened, hues kept
  umap_temp_grid_grouped_viridis_graytop*.png  T=10 / T=100 recoloured gray

WHY THIS EXISTS INSTEAD OF FLAGS ON 07c
---------------------------------------
07c_plot_temp_panels_umap_grouped.py is the registered producer of main panel 6b
(see FIGURES.md), and the knobs these variants need -- fg_edge_color, group_colors,
temp_colors -- live in its CONFIG with no CLI exposure. Rather than edit a manuscript
figure's producer, this imports it and overrides CONFIG in memory. Importing does not run
07c's main(), so its own behaviour and its plasma outputs are untouched. If these variants
are ever adopted for the paper, the right move is to fold the settings into 07c's CONFIG
and retire this script.

WHY THE TWO VARIANTS
--------------------
Neither variant outlines its points. That is fine for the four low rungs, whose viridis
colours are dark against the pale backdrop (11.8:1 down to 2.3:1 contrast against
Natural). It is NOT fine at the top of the ramp: viridis ends yellow-green/yellow, and
T=100 (#fde725) sits at 1.02:1 against Natural -- effectively invisible without a ring.
The graytop variant replaces just those two rungs with grays at 4.44:1 and 2.47:1, kept
ordered lighter-as-T-rises like the ramp they stand in for, so no outline is needed.
Compare the two before choosing; the pure-viridis set is only fully legible for T<=1.0.

Usage:
    python 07d_plot_temp_panels_viridis_variants.py
    python 07d_plot_temp_panels_viridis_variants.py --designed-color '#DFBEED' \
        --natural-color '#A0D6AD'          # repo-default backdrop instead of the pale one
    python 07d_plot_temp_panels_viridis_variants.py --variants graytop --parent all
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError("repo root not found (no data_paths.py + colors.py above this file)")


REPO = _find_repo_root()
sys.path.insert(0, str(REPO))
from data_paths import RESCUE_UMAP_CACHE  # noqa: E402

SRC = Path(__file__).resolve().parent / "07c_plot_temp_panels_umap_grouped.py"
DEFAULT_OUT = RESCUE_UMAP_CACHE.parent / "temp_panels_grouped" / "viridis"

# Paler than colors.py's UMAP_GROUP_DESIGNED / UMAP_GROUP_NATURAL (#DFBEED / #A0D6AD), so
# the temperature points carry the figure. Contrast against a white page: 1.40:1 and
# 1.29:1; against each other only 1.08:1, which is this figure's weakest point -- the two
# backdrop groups separate by hue, not lightness. Check on the real output medium.
DESIGNED = "#ECD1F6"
NATURAL = "#C1EDCC"

# One hex per rung of 07c's BINS (T=0.3, 0.5, 0.7, 1.0, 10, 100). In both overrides the
# four low rungs are viridis unchanged; only the top two differ.
GRAYTOP = ["#440154", "#414487", "#2a788e", "#22a884", "#666666", "#909090"]

# DAMPED: keeps the ramp's hues but drops the luminance of the top two rungs so they read
# unaided. Viridis ends near-white in luminance terms -- #fde725 is 1.02:1 against the
# Natural backdrop and #7ad151 is 1.47:1, i.e. the two brightest rungs are the two least
# visible. A yellow cannot be both bright and legible on a light ground, so T=100 becomes
# a dark gold; T=10 follows it down to stay ordered. Both now clear 2:1 on both backdrops,
# comparable to the T=1.0 green (2.32:1) they sit above, and stay >45 dE apart from each
# other so the rungs remain tellable apart.
DAMPED = ["#440154", "#414487", "#2a788e", "#22a884", "#4FA32F", "#B8960C"]

VARIANTS = {"viridis": None, "damped": DAMPED, "graytop": GRAYTOP}

# Parent binder marker: 07c's own white-on-black star, kept as the default. A tinted fill
# was tried and reverted -- with a near-white fill the outline ends up defining the whole
# marker, and a thin coloured edge reads weaker on the pale backdrop than white-on-black.
# Override per run with --parent-color / --parent-edge-color.
PARENT_COLOR = "white"
PARENT_EDGE = "black"

# Outline on the Designed / Natural chips in the GROUP legend only. The backdrop points
# themselves stay unoutlined -- at 1.5 px and ~12k per group an outline would fill the
# cloud solid. The chips are large and sit on white, where the pale fills (1.29:1 and
# 1.40:1 against the page) need an edge to have a definite boundary.
LEGEND_GROUP_EDGE = "black"
LEGEND_GROUP_EDGE_WIDTH = 0.5


def patch_hardcoded(m, parent_color, parent_edge, legend_edge, legend_edge_width):
    """Override the two things 07c hardcodes in render() rather than reading from CONFIG:
    the white parent star, and the edgeless Designed/Natural legend chips.

    Both are literals inside render(), so cfg cannot reach them. The star is patched at
    Axes.scatter (keyed on marker="*", which nothing else uses) and the chips at the
    module's own Line2D reference -- 07c did `from matplotlib.lines import Line2D`, so
    the name must be rebound on the module, not on matplotlib. Neither patch touches
    07c on disk; both die with this process.
    """
    import matplotlib.axes as maxes

    orig_scatter = maxes.Axes.scatter

    def scatter(self, x, y, *a, **kw):
        if kw.get("marker") == "*":                 # only the parent star uses "*"
            kw["color"] = parent_color
            kw["edgecolors"] = parent_edge
        return orig_scatter(self, x, y, *a, **kw)

    maxes.Axes.scatter = scatter

    orig_line2d = m.Line2D

    def line2d(*a, **kw):
        # group chips: the only Line2D 07c builds with no edge
        if kw.get("marker") == "o" and kw.get("markeredgecolor") == "none":
            kw["markeredgecolor"] = legend_edge
            kw["markeredgewidth"] = legend_edge_width
        # the parent key in that same legend, so it matches the star on the panels
        if kw.get("marker") == "*":
            kw["markerfacecolor"] = parent_color
            kw["markeredgecolor"] = parent_edge
        return orig_line2d(*a, **kw)

    m.Line2D = line2d


def load_07c():
    if not SRC.exists():
        sys.exit(f"missing {SRC} -- this script drives 07c and cannot run without it")
    spec = importlib.util.spec_from_file_location("m07c", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # module level only; does NOT call its main()
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--designed-color", default=DESIGNED, metavar="HEX")
    ap.add_argument("--natural-color", default=NATURAL, metavar="HEX")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS),
                    help="which colour variants to render (default: both)")
    ap.add_argument("--parent", nargs="+", default=["all", "T01A1011", "T01A1470"],
                    metavar="ID", help="'all' pools both parents; an ID renders just that "
                                       "one. Default renders all three figures")
    ap.add_argument("--edge-color", default="none",
                    help="outline on the temperature points; 'none' (default) removes it. "
                         "07c's own default is 'black'")
    ap.add_argument("--edge-width", type=float, default=0.0)
    ap.add_argument("--parent-color", default=PARENT_COLOR, metavar="HEX",
                    help=f"fill for the parent stars (default {PARENT_COLOR}); "
                         f"07c's own default is white")
    ap.add_argument("--parent-edge-color", default=PARENT_EDGE, metavar="HEX",
                    help=f"outline for the parent stars (default {PARENT_EDGE}); "
                         f"07c's own default is black")
    ap.add_argument("--parent-edge-width", type=float, default=None, metavar="PT",
                    help="parent star outline width; default keeps 07c's CONFIG value")
    ap.add_argument("--legend-group-edge", default=LEGEND_GROUP_EDGE, metavar="COLOR",
                    help="outline on the Designed/Natural LEGEND chips only; 'none' "
                         "restores 07c's edgeless chips")
    ap.add_argument("--legend-group-edge-width", type=float,
                    default=LEGEND_GROUP_EDGE_WIDTH)
    args = ap.parse_args()

    m = load_07c()
    patch_hardcoded(m, args.parent_color, args.parent_edge_color,
                    args.legend_group_edge, args.legend_group_edge_width)
    print(f"parent stars: fill {args.parent_color} / edge {args.parent_edge_color} | "
          f"group legend chip edge: {args.legend_group_edge} @ "
          f"{args.legend_group_edge_width}pt")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    m.apply_style()

    base = dict(m.CONFIG)
    base.update(cmap="viridis", out_dir=str(args.out_dir),
                fg_edge_color=args.edge_color, fg_edge_width=args.edge_width)
    base["group_colors"] = {"Designed": args.designed_color,
                            "Natural": args.natural_color}
    if args.parent_edge_width is not None:
        base["parent_edge_width"] = args.parent_edge_width

    bg_emb, bg_ds, m_emb, mg, mpar = m.load_cache()
    avail = sorted(set(mpar.tolist()))

    for name in args.variants:
        cfg = dict(base)
        temp_colors = VARIANTS[name]
        if temp_colors:
            if len(temp_colors) != len(m.BINS):
                sys.exit(f"variant '{name}' has {len(temp_colors)} colours but 07c has "
                         f"{len(m.BINS)} rungs")
            cfg["temp_colors"] = temp_colors
        label = "viridis" if temp_colors is None else f"viridis_{name}"
        print(f"\n== variant '{label}' ==")
        for parent in args.parent:
            if parent != "all" and parent not in avail:
                sys.exit(f"parent '{parent}' not in the cache. Available: {avail} or 'all'")
            bins, parents_xy = m.split_by_parent(m_emb, mg, mpar, parent)
            suffix = "" if parent == "all" else f"_{parent}"
            m.render((bg_emb, bg_ds, bins, parents_xy), cfg, "viridis", suffix)
            # 07c tags the filename "custom" whenever temp_colors is set; rename so the
            # variant is named for what it is rather than for how it was configured.
            if temp_colors:
                src = args.out_dir / f"{cfg['out_stem']}_custom{suffix}.png"
                src.rename(args.out_dir / f"{cfg['out_stem']}_{label}{suffix}.png")
    print("\nDONE.")


if __name__ == "__main__":
    main()
