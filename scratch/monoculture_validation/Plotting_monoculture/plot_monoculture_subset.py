#!/usr/bin/env python3
"""
Sibling-family version of the toxicity-coloured growth figure.

Two panels, one per family of consecutively-numbered constructs. Each family contains
one construct the NGS assay calls toxic and one it calls nontoxic, so each panel is a
matched within-family comparison rather than a pool of unrelated designs. Induced arm
only; lines coloured by the binary NGS toxicity call; GFP and the media Blank are drawn
in BOTH panels as a shared reference.

Plotting machinery (replicate averaging, blank handling, control layers, palette, paper
theme) is imported from plot_monoculture_growth rather than copied, so the figures cannot
drift apart. Only the family grouping and the CLI differ.

Usage:
    python plot_monoculture_subset.py
    python plot_monoculture_subset.py --error sem --width-class two_col
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import plotnine as p9

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import plot_monoculture_growth as G  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402
from colors import TOXIC, NONTOXIC  # noqa: E402

# Panel -> members. Dict order is panel order (left to right). Each family is expected
# to contain one toxic and one nontoxic member; that is checked at runtime, not assumed.
FAMILIES = {
    "T08A0445 family": ["T08A0444", "T08A0445"],
    "T08A0152 family": ["T08A0152", "T08A0153"],
}
FAMILY_ORDER = list(FAMILIES)
MEMBER_OF = {cid: fam for fam, ids in FAMILIES.items() for cid in ids}


def panel_families(constructs, controls, args, ew, ylim, ylab) -> p9.ggplot:
    """Induced arm, faceted by family, coloured by the binary NGS toxicity call.

    Controls carry no family of their own, so they are replicated into every facet --
    otherwise GFP and the Blank would appear in only one panel and the two comparisons
    would not share a visible reference.
    """
    induced = G.CONDITION_LABEL["M2"]
    con = constructs[constructs["condition"] == induced].copy()
    con["family"] = pd.Categorical(
        con["construct_id"].map(MEMBER_OF), FAMILY_ORDER, ordered=True)

    ctl = controls[controls["condition"] == induced]
    ctl = pd.concat([ctl.assign(family=f) for f in FAMILY_ORDER], ignore_index=True)
    ctl["family"] = pd.Categorical(ctl["family"], FAMILY_ORDER, ordered=True)
    ctl["display"] = pd.Categorical(ctl["display"], G.CTRL_ORDER, ordered=True)

    p = p9.ggplot()
    if args.errorbars:
        p += p9.geom_errorbar(
            G.thin(con, args),
            p9.aes("time_h", ymin="ymin", ymax="ymax", color="tox"),
            width=ew, size=args.line_size * 0.45, alpha=0.75, show_legend=False,
        )
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="tox", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(
        values={"Toxic": TOXIC, "Nontoxic": NONTOXIC},
        limits=G.TOX_ORDER, name="NGS toxicity",
    )
    if args.logy:
        p += p9.scale_y_log10()
    p += p9.facet_wrap("~family", nrow=1)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", type=Path, default=G.DEFAULT_TIDY)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--stem", default="monoculture_subset_toxicity")
    ap.add_argument("--value", default="OD600", choices=["OD600", "OD600_corr"])
    ap.add_argument("--error", default="sd", choices=["sd", "sem"])
    ap.add_argument("--errorbar-every", type=int, default=4)
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--aspect", type=float, default=0.45)
    args = ap.parse_args()

    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run tidy_monoculture_od.py first")

    tidy = pd.read_csv(args.tidy)
    tidy["condition"] = pd.Categorical(
        tidy["treatment"].map(G.CONDITION_LABEL), G.CONDITION_ORDER, ordered=True)

    absent = sorted(set(MEMBER_OF) - set(tidy["construct_id"]))
    if absent:
        sys.exit(f"construct(s) not in the tidy table: {absent}")

    # keep the family members plus both controls (GFP + Blank)
    tidy = tidy[tidy["construct_id"].isin(MEMBER_OF)
                | (tidy["sample_type"] != "construct")]

    g = G.build_means(tidy, args.value, args.error)
    constructs, controls = G.split_series(g)

    calls = (constructs.groupby("construct_id", observed=True)
             .agg(tox=("tox", "first"), lfc=("NGS_lfc", "first")))
    for fam in FAMILY_ORDER:
        print(f"  {fam}")
        for cid in FAMILIES[fam]:
            row = calls.loc[cid]
            print(f"    {cid}  log2FC {row['lfc']:+.2f}  ->  {row['tox']}")
        labels = {calls.loc[c, "tox"] for c in FAMILIES[fam]}
        if labels != set(G.TOX_ORDER):
            print(f"    NOTE: not a toxic/nontoxic pair -- labels present: {sorted(labels)}")

    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    p = panel_families(constructs, controls, args, ew, ylim, ylab)
    args.outdir.mkdir(parents=True, exist_ok=True)
    w, h = save_plotnine(p, args.outdir / args.stem,
                         width_class=args.width_class, aspect=args.aspect)
    print(f"wrote {args.outdir / args.stem}.[pdf|png]  ({w} x {h} in)")


if __name__ == "__main__":
    main()
