"""Restyle matched-test PR curves from cached pr_curves_crosscheck.csv.

Uses a darker palette than the shipped Figure 3b, whose producer is
01b_crosscheck_toxfilter.py. Numerical curves are reused without inference.
"""
from pathlib import Path


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import sys

sys.path.insert(0, str(_REPO))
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
