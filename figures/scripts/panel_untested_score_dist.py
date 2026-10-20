#!/usr/bin/env python
"""Supplemental untested_score_dist: mean predicted toxicity by unanimous 5-seed
verdict, all three untested design sets.

Replaces the three separate single-dataset densities that 05b_venn_unanimous_per_seed.py used
to emit (one single-library panel per run), retired 2026-10-15.

The shipped panel (05b_venn_unanimous_per_seed.py) splits designs into two groups by
unanimous 5-seed verdict and plots their mean BC toxicity score:

  "Nontoxic + Natural" -- intersection of per-seed `double_pass` (nontoxic AND natural)
  "Toxic"              -- intersection of per-seed `pred_tox == 1`

Only the first group depends on the naturalness rule, so the Toxic curve is identical
under every rule and is drawn once. The relaxed rule can only move designs INTO the
natural class (it promotes bindcraft toward metagenomic or uniref and never the reverse),
so the green group can only grow.

Naturalness is recomputed from the stored per-seed probabilities rather than re-running
inference; the base rule is reproduced from the same table and asserted against the
shipped `double_pass__<seed>` columns before anything is plotted.

Run from the repo root:
    python figures/scripts/panel_untested_score_dist.py
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")

import argparse  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(_REPO))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
import plotnine as pln  # noqa: E402

from colors import TOXIC, NATURAL, GENERATED  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402
from toxsynfilter import BC_IDX, NAT_RATIO_DEFAULT, apply_nat_ratio  # noqa: E402

SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
# Tracked slim copies first, so a clean clone can render this without the gitignored
# inference trees. Regenerate with tools/export_figure_tables.py --panel untested.
_TRACKED = _REPO / "ToxNatFilterPipeline/outputs/figure_tables"
_FULL_PROBS = _REPO / ("ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity"
                       "/joint_untested_per_seed.csv.gz")
PROBS = _TRACKED / "untested_probs.csv.gz"
if not PROBS.exists():
    PROBS = _FULL_PROBS
PRED = (str(_TRACKED / "untested_preds_{name}.csv")
        if (_TRACKED / "untested_preds_BoltzGen.csv").exists()
        else str(_REPO / "ToxNatFilterPipeline/outputs/untested_{name}/predictions_per_seed.csv"))
OUT_DIR = _REPO / "figures/_renders"
STEM = "untested_score_dist"
SETS = {"BindCraft": "bindcraft", "BoltzGen": "boltzgen", "RFdiffusion3": "rfdiffusion3"}
NAT_T = NAT_RATIO_DEFAULT

G_TOX = "Toxic"
G_BASE = "Nontoxic + Natural (base)"
G_CANON = "Nontoxic + Natural"
G_ADD = "Newly admitted (canonical only)"
# Only these two are drawn. Base and newly-admitted are still computed for the counts
# table -- they are what the KS test compares -- but the panel shows the canonical
# group alone, in the original green, against the (rule-independent) toxic group.
PLOTTED = [G_TOX, G_CANON]
PALETTE = {G_TOX: TOXIC, G_CANON: NATURAL}


def to_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def natural_flags(probs, threshold):
    """Per-(id, seed) naturalness under the base rule and the relaxed override.

    The override comes from toxsynfilter rather than being reimplemented here; the stored
    columns supply the probability matrix in the class order the shared rule expects.
    """
    p = probs.copy()
    p["nat_base"] = p.pred_base != BC_IDX
    proba = np.column_stack([p.p_bc.to_numpy(), p.p_meta.to_numpy(), p.p_uniref.to_numpy()])
    relaxed = apply_nat_ratio(proba, p.pred_base.to_numpy(), threshold)
    p["nat_canon"] = relaxed != BC_IDX
    return p


def unanimous(df, probs, natcol):
    """design_ids nontoxic in all 5 seeds AND natural in all 5 seeds under `natcol`."""
    nat = probs.pivot_table(index="id", columns="seed", values=natcol, aggfunc="first")
    nat = nat.reindex(columns=SEEDS)
    all_nat = set(nat.index[nat.fillna(False).all(axis=1)].astype(str))
    nontox = set.intersection(*[
        set(df.loc[df[f"pred_tox__{s}"] == 0, "design_id"].astype(str)) for s in SEEDS])
    return all_nat & nontox


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nat-threshold", type=float, default=NAT_T)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    allp = natural_flags(pd.read_csv(PROBS), args.nat_threshold)
    allp["id"] = allp.id.astype(str)

    frames, counts = [], []
    for nice, tag in SETS.items():
        df = pd.read_csv(str(PRED).format(name=nice))
        df["design_id"] = df.design_id.astype(str)
        df["mean_bc_score"] = df[[f"bc_score__{s}" for s in SEEDS]].mean(axis=1)
        probs = allp[allp.tag == tag]

        # Self-check: the base rule must reproduce the shipped double_pass columns.
        shipped = set.intersection(*[
            set(df.loc[to_bool(df[f"double_pass__{s}"]), "design_id"]) for s in SEEDS])
        rebuilt = unanimous(df, probs, "nat_base")
        if shipped != rebuilt:
            raise SystemExit(f"{nice}: base rule does not reproduce the shipped panel "
                             f"({len(shipped)} shipped vs {len(rebuilt)} rebuilt, "
                             f"{len(shipped ^ rebuilt)} differing ids)")

        canon = unanimous(df, probs, "nat_canon")
        toxic = set.intersection(*[
            set(df.loc[df[f"pred_tox__{s}"] == 1, "design_id"]) for s in SEEDS])
        assert shipped <= canon, f"{nice}: canonical lost a base passer (not monotone)"

        added = canon - shipped
        for grp, ids in [(G_TOX, toxic), (G_CANON, canon)]:
            sub = df[df.design_id.isin(ids)]
            if len(sub) < 10:
                # Drawn because it was asked for; a KDE over this few points is a shape,
                # not a distribution. The count is reported in the table above.
                print(f"  [small n] {nice} / {grp}: n={len(sub)} -- KDE is indicative only")
            frames.append(sub[["mean_bc_score"]].assign(group=grp, dataset=nice))
        # Are the newly admitted designs more toxic than the ones base already kept?
        s_base = df.loc[df.design_id.isin(shipped), "mean_bc_score"]
        s_add = df.loc[df.design_id.isin(added), "mean_bc_score"]
        ks_p = ks_2samp(s_base, s_add).pvalue if min(len(s_base), len(s_add)) > 2 else float("nan")
        counts.append({"dataset": nice, "n_designs": len(df), "toxic": len(toxic),
                       "base": len(shipped), "canonical": len(canon), "added": len(added),
                       "pct_of_set_base": round(100 * len(shipped) / len(df), 2),
                       "pct_of_set_canon": round(100 * len(canon) / len(df), 2),
                       "median_tox_base": round(s_base.median(), 4),
                       "median_tox_added": round(s_add.median(), 4),
                       "ks_p_base_vs_added": round(ks_p, 4)})

    tab = pd.DataFrame(counts)
    print(tab.to_string(index=False))
    tab.to_csv(args.out_dir / f"{STEM}_counts.csv", index=False)

    long = pd.concat(frames, ignore_index=True)
    long["dataset"] = pd.Categorical(long.dataset, categories=list(SETS), ordered=True)
    long["group"] = pd.Categorical(long.group, categories=PLOTTED, ordered=True)
    long.to_csv(args.out_dir / f"{STEM}.csv", index=False)

    p = (
        pln.ggplot(long, pln.aes(x="mean_bc_score", fill="group", color="group"))
        + pln.geom_density(alpha=0.32, size=0.8)
        # Free y: RFdiffusion3's toxic group is n=3 and peaks ~45, which on a shared
        # scale squeezes 7,744 designs' curves into the bottom ~7% of the panel.
        + pln.facet_wrap("~dataset", nrow=1, scales="free_y")
        + pln.scale_fill_manual(values=PALETTE, limits=PLOTTED)
        + pln.scale_color_manual(values=PALETTE, limits=PLOTTED)
        + pln.labs(x="Mean predicted toxicity (over 5 training seeds)",
                   y="Relative density", fill="", color="")
        + pln.theme_bw() + paper_theme()
        + pln.theme(legend_position="bottom")
    )
    w, h = save_plotnine(p, args.out_dir / STEM, width_class="two_col", aspect=0.46)
    print(f"\n  wrote {args.out_dir / STEM}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
