"""
figures/scripts/aux_replot_pr_overlay_matched.py

Standalone replot of `pr_overlay_matched_tests` (matched-test PR overlay) from the
cached `pr_curves_crosscheck.csv` written by 01b_crosscheck_toxfilter.py. No models,
embeddings, or re-scoring required — the curve points are already on disk.

This is the AUTHORITATIVE render of Figure 3b (see FIGURES.md). Plot spec mirrors
plot_matched_model_overlay() in 01b_crosscheck_toxfilter.py, and it is also the
reference implementation for the repo's PR/ROC convention: theme_bw() + paper_theme(),
no title, geom_line(size=1.1), legend_inside(), save_plotnine(width_in=2.56,
aspect=0.875).

Moved here from ToxNatFilterPipeline/ on 2026-08-08: it renders a manuscript panel
from cached numbers, which is what figures/ is for, and it runs no inference. The move
is depth-neutral — both directories sit one level below the repo root, so the
`parents[1]` hop below is unchanged, and its default input path is built from _REPO.

KNOWN PALETTE DIVERGENCE (unresolved, deliberate): MODEL_COLORS below overrides the
repo palette with darker literals (#6D2C81 / #3C611A) instead of colors.py's
GENERATED / NATURAL (#9a4cb2 / #547D31), which 01b_crosscheck_toxfilter.py:89 uses for
the same curves. So the shipped Fig 3b is drawn in colours the palette module does not
declare. Left as-is rather than silently recolouring a published panel — pick one and
delete the other before submission.
"""
from pathlib import Path


def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and ship in the release bundle, so this
    keeps resolving correctly if the script moves between directory levels. The old
    fixed-hop form silently retargeted every path it built, with no error.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")

_REPO = _find_repo_root()

import argparse
import sys

sys.path.insert(0, str(_REPO))
from colors import GENERATED, NATURAL
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside

import pandas as pd
import plotnine as pln

#MODEL_COLORS = {"BC": "#593f63", "META": "#4a5c3f"}
MODEL_COLORS = {"BC": "#6D2C81", "META": "#3C611A"}



MODEL_DISPLAY = {"BC": "BindCraft", "META": "Metagenomic"}

DEFAULT_DIR = str(
    _REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_01b_crosscheck_toxfilters"
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--curves-dir", default=DEFAULT_DIR,
                    help="Directory holding pr_curves_crosscheck.csv (also the default output dir)")
parser.add_argument("--curves-csv", default=None, help="Explicit path to pr_curves_crosscheck.csv")
parser.add_argument("--output-dir", default=None, help="Where to write the figure (default: --curves-dir)")
parser.add_argument("--stem", default="pr_overlay_matched_tests", help="Output filename stem (no extension)")
parser.add_argument("--width-in", type=float, default=2.56)
parser.add_argument("--aspect", type=float, default=0.875)
args = parser.parse_args()

curves_csv = Path(args.curves_csv) if args.curves_csv else Path(args.curves_dir) / "pr_curves_crosscheck.csv"
out_dir = Path(args.output_dir) if args.output_dir else Path(args.curves_dir)
out_dir.mkdir(parents=True, exist_ok=True)

curve_df = pd.read_csv(curves_csv)
matched = curve_df[curve_df["matched"]]
if matched.empty:
    raise SystemExit(f"No rows with matched=True in {curves_csv}")

p = (
    pln.ggplot(matched, pln.aes(x="recall", y="precision", color="model_label"))
    + pln.geom_line(size=1.1)
    + pln.scale_color_manual(values=MODEL_COLORS, labels=MODEL_DISPLAY)
    + pln.labs(x="Recall", y="Precision", color="Toxicity Classifier Model")
    + pln.theme_bw()
    + paper_theme()
    + legend_inside()
)
save_plotnine(p, str(out_dir / args.stem), width_in=args.width_in, aspect=args.aspect)
print(f"Saved: {out_dir / args.stem}.png  (from {curves_csv})")
