"""Draw the leading metrics as group densities, one observation per design.

One panel per metric with the two consensus groups overlaid, so the result reads as a shift
between distributions rather than as a pair of summary numbers. Which metrics appear is
taken from 02_compare_groups.py's ranking, not fixed here.

    python 03_plot_distributions.py                               # the argmax rule
    python 03_plot_distributions.py --rule canonical --rank-by d  # the shipped panel
"""
import argparse
from pathlib import Path

import pandas as pd
import plotnine as p9

import colors  # noqa: E402
from data_paths import REPO  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

IO_DIR = Path(__file__).resolve().parent.parent / "outputs_natpred_contrast"
FI_DIR = REPO / "paper/data/figure_inputs/natpred_contrast"
N_PANELS = 6

RULE_GROUP = {"stringent": "group_stringent", "canonical": "group_canonical"}

# Axis wording for the metrics that reach the top of the ranking; anything else falls back
# to its column name with the underscores opened up.
PRETTY = {
    "ratio_KE": "Lys + Glu fraction",
    "ratio_E": "Glu fraction",
    "ratio_K": "Lys fraction",
    "ratio_G": "Gly fraction",
    "ratio_positive": "Positive-residue fraction",
    "ratio_polar": "Polar-residue fraction",
    "ratio_hydrophobic": "Hydrophobic-residue fraction",
    "turn_fraction": "Turn fraction",
    "helix_fraction": "Helix fraction",
    "sheet_fraction": "Sheet fraction",
    "gravy_score": "GRAVY (mean hydropathy)",
    "hydrophobic_moment": "Hydrophobic moment",
    "instability_index": "Instability index",
    "num_E_repeats_aa": "Glu repeats",
    "aa_sequence_entropy": "Residue entropy",
    "aromaticity": "Aromaticity",
    "aliphatic_index": "Aliphatic index",
    "seq_length": "Length (residues)",
}


AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY",
               ["Ala", "Cys", "Asp", "Glu", "Phe", "Gly", "His", "Ile", "Lys", "Leu",
                "Met", "Asn", "Pro", "Gln", "Arg", "Ser", "Thr", "Val", "Trp", "Tyr"]))


def label(metric):
    """Axis wording for a metric; any single-residue ratio is named from its amino acid."""
    if metric in PRETTY:
        return PRETTY[metric]
    aa = metric[len("ratio_"):] if metric.startswith("ratio_") else ""
    return f"{AA3[aa]} fraction" if aa in AA3 else metric.replace("_", " ")


# Which effect size orders the panels. "separation" is rank-based and survives skew;
# "d" is the standardised mean difference, which rewards a metric with a narrow spread.
RANK_COL = {"separation": "separation", "d": "abs_d"}


def _table(stem):
    """A re-run of 01/02 wins, so a fresh analysis plots itself; the tracked copy under
    paper/data/figure_inputs/ is the fallback that lets a bare clone draw the panel."""
    for path in (IO_DIR / f"{stem}.csv", FI_DIR / f"{stem}.csv", FI_DIR / f"{stem}.csv.gz"):
        if path.exists():
            return path
    raise SystemExit(f"no {stem} table; run 01_build_metrics.py and 02_compare_groups.py")


def leading_metrics(rule, n, rank_by):
    """The n metrics that separate the groups most under this rule, best first."""
    top = pd.read_csv(_table("top_metrics"))
    top = top[(top["rule"] == rule) & (top["scope"] == "pooled")]
    return top.sort_values(RANK_COL[rank_by], ascending=False)["metric"].head(n).tolist()


def plot_distributions(df, rule, metrics, out_stem):
    group_col = RULE_GROUP[rule]
    sub = df[df[group_col].isin(["natural", "nonnatural"])]
    counts = sub[group_col].value_counts()
    names = {"natural": f"Natural-predicted (n={counts['natural']:,})",
             "nonnatural": f"BindCraft-like (n={counts['nonnatural']:,})"}

    long = sub.melt(id_vars=[group_col], value_vars=metrics,
                    var_name="metric", value_name="value").dropna(subset=["value"])
    long["metric"] = pd.Categorical(long["metric"].map(label),
                                    categories=[label(m) for m in metrics], ordered=True)
    long["Group"] = pd.Categorical(long[group_col].map(names),
                                   categories=list(names.values()), ordered=True)

    plot = (
        p9.ggplot(long, p9.aes("value", fill="Group"))
        + p9.geom_density(alpha=0.55, size=0.3)
        + p9.facet_wrap("~metric", scales="free", nrow=2)
        + p9.scale_fill_manual(values={names["natural"]: colors.NATURAL,
                                       names["nonnatural"]: colors.GENERATED})
        + p9.scale_y_continuous(expand=(0, 0, 0.05, 0))
        + p9.labs(x="Metric value", y="Density")
        + paper_theme()
        + p9.theme(legend_position="top", legend_title=p9.element_blank(),
                   panel_spacing=0.06)
    )
    return save_plotnine(plot, str(out_stem), width_class="two_col", aspect=0.55)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=sorted(RULE_GROUP), default="stringent",
                    help="which naturalness rule defines the groups (default: argmax)")
    ap.add_argument("--n-panels", type=int, default=N_PANELS)
    ap.add_argument("--rank-by", choices=sorted(RANK_COL), default="separation",
                    help="effect size that picks and orders the panels (default: separation)")
    args = ap.parse_args()

    df = pd.read_csv(_table("natpred_metrics"))
    metrics = leading_metrics(args.rule, args.n_panels, args.rank_by)
    print(f"{args.rule} ranked by {args.rank_by}: {', '.join(metrics)}")
    suffix = "" if args.rank_by == "separation" else f"_by{args.rank_by}"
    stem = IO_DIR / f"natpred_distributions_{args.rule}{suffix}"
    print(f"  -> {stem}.png  {plot_distributions(df, args.rule, metrics, stem)}")


if __name__ == "__main__":
    main()
