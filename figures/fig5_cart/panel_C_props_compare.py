"""
Fig 5 (CAR-T transfer) — alternative Panel C: physicochemical properties of the sequences
the BC ToxFilter predicts toxic vs nontoxic, on the MPNN CAR-T set.

Six prespecified properties (Arg, Glu, helix fraction, net charge/residue, K+E, Lys) compared
between predicted-toxic and predicted-nontoxic MPNN CAR-T sequences. Produces two views:

  * panel_C_props_violins    — faceted violins (predicted-toxic vs -nontoxic), raw values,
                               facets ordered by |Cohen's d|.
  * panel_C_props_effectsize — the same scaffold as panel_C_convergence's right lollipop:
                               standardized difference (Cohen's d = nontoxic - toxic) per
                               property, ordered by magnitude, sign-colored, team-clustered CI.

Motivation: show the compositional signature of the flagged sequences (high K / K+E, low R)
to justify the higher-temperature MPNN experiment in the next figure.

CAVEAT (kept explicit in the printout): predicted groups differ in K/R/K+E partly BECAUSE the
model keys on those features, so this is a descriptive/motivational panel, not an independent
finding. Properties are computed with the same BioPython calls as PropertyAnalysis/_metrics_lib.

Reads predictions.csv from a 04_predict_leah output dir (default m_conditional). No re-inference.
Metric computation is cached to --cache so re-renders are instant.
"""
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.SeqUtils.ProtParam import ProteinAnalysis

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from colors import TOXIC

DEF_IN = _REPO / "ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04_LEAH_mpnn"
DEF_RESULTS = "/home/dhc837/bits-to-binders/data/12k_all_results.csv"
DEF_OUT = _REPO / "figures/fig5_cart/panels"
DEF_CACHE = _REPO / "figures/fig5_cart/panels/_cart_mpnn_props_cache.csv"

# prespecified, a priori (not chosen after ranking effects)
PROPS = ["ratio_R", "ratio_E", "helix_fraction", "net_charge_per_res", "ratio_KE", "ratio_K"]
PLABEL = {
    "ratio_R": "Arg (R)", "ratio_E": "Glu (E)", "helix_fraction": "helix frac",
    "net_charge_per_res": "net charge/res", "ratio_KE": "K+E", "ratio_K": "Lys (K)",
}
NONTOX_COL = "#9E9E9E"   # predicted-nontoxic (gray)
POS_COLOR = "#4C72B0"    # higher in nontoxic (blue)
NEG_COLOR = TOXIC        # higher in toxic (red)
AA = set("ACDEFGHIKLMNPQRSTVWY")
N_BOOT = 1000
RNG_SEED = 0


def props_for_seq(seq):
    s = "".join(c for c in str(seq).upper() if c in AA)
    L = len(s) or 1
    pa = ProteinAnalysis(s) if s else None
    helix = pa.secondary_structure_fraction()[0] if s else 0.0
    charge = pa.charge_at_pH(7.0) if s else 0.0
    return {
        "ratio_R": s.count("R") / L,
        "ratio_E": s.count("E") / L,
        "ratio_K": s.count("K") / L,
        "ratio_KE": (s.count("K") + s.count("E")) / L,
        "helix_fraction": helix,
        "net_charge_per_res": charge / L,
    }


def load_or_build_cache(input_dir, results_csv, id_col, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"  Loading cached properties: {cache_path}")
        return pd.read_csv(cache_path)
    preds = pd.read_csv(Path(input_dir) / "predictions.csv")
    print(f"  Computing {len(PROPS)} properties for {len(preds):,} sequences ...")
    pr = pd.DataFrame([props_for_seq(s) for s in preds["sequence"]])
    df = pd.concat([preds[[id_col, "label", "pred_BC"]].reset_index(drop=True), pr], axis=1)
    try:
        teams = pd.read_csv(results_csv, usecols=[id_col, "team"])
        df = df.merge(teams, on=id_col, how="left")
    except Exception as e:  # noqa: BLE001
        print(f"  WARNING: team join failed ({e}); no team column.")
        df["team"] = np.nan
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"  Cached -> {cache_path}")
    return df


def cohens_d(a, b):
    """d = (mean_a - mean_b) / pooled_sd  (a = nontoxic, b = toxic)."""
    pooled = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2) or 1e-9
    return (a.mean() - b.mean()) / pooled


def team_clustered_d_ci(df, prop, teamcol, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    teams = df[teamcol].dropna().unique()
    by_team = {t: df[df[teamcol] == t] for t in teams}
    ds = []
    for _ in range(n_boot):
        sample = pd.concat([by_team[t] for t in rng.choice(teams, size=len(teams), replace=True)])
        a = sample.loc[sample["pred_BC"] == 0, prop].values
        b = sample.loc[sample["pred_BC"] == 1, prop].values
        if len(a) > 1 and len(b) > 1:
            ds.append(cohens_d(pd.Series(a), pd.Series(b)))
    return (np.percentile(ds, 2.5), np.percentile(ds, 97.5)) if ds else (np.nan, np.nan)


def compute_effects(df, teamcol):
    rows = []
    for p in PROPS:
        a = df.loc[df["pred_BC"] == 0, p]   # nontoxic
        b = df.loc[df["pred_BC"] == 1, p]   # toxic
        d = cohens_d(a, b)
        lo, hi = team_clustered_d_ci(df, p, teamcol) if df[teamcol].notna().any() else (np.nan, np.nan)
        rows.append({"prop": p, "mean_nontox": a.mean(), "mean_tox": b.mean(),
                     "d_nontox_minus_tox": d, "abs_d": abs(d), "ci_lo": lo, "ci_hi": hi,
                     "n_nontox": len(a), "n_tox": len(b)})
    return pd.DataFrame(rows).sort_values("abs_d", ascending=False).reset_index(drop=True)


def plot_violins(df, eff, out, width_class):
    order = eff["prop"].tolist()  # by |d|, largest first
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.6))
    axes = axes.ravel()
    for ax, p in zip(axes, order):
        tox = df.loc[df["pred_BC"] == 1, p].dropna().values
        non = df.loc[df["pred_BC"] == 0, p].dropna().values
        parts = ax.violinplot([tox, non], positions=[1, 2], showmedians=True, widths=0.8)
        for body, c in zip(parts["bodies"], [TOXIC, NONTOX_COL]):
            body.set_facecolor(c)
            body.set_alpha(0.65)
            body.set_edgecolor("#555555")
            body.set_linewidth(0.5)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            parts[key].set_color("#333333")
            parts[key].set_linewidth(0.7)
        d = float(eff.loc[eff["prop"] == p, "d_nontox_minus_tox"].iloc[0])
        ax.set_title(f"{PLABEL[p]}  (d={d:+.2f})", fontsize=FS["subtitle"])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["toxic", "nontoxic"])
        ax.tick_params(axis="x", labelsize=FS["tick"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.supylabel("property value", fontsize=FS["axis"])
    fig.tight_layout()
    size = save_figure(fig, str(out), width_class=width_class)
    plt.close(fig)
    return size


def plot_effectsize(eff, out, width_class):
    e = eff.iloc[::-1]  # largest |d| at top after barh/hlines
    y = np.arange(len(e))
    d = e["d_nontox_minus_tox"].values
    colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in d]
    apply_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.4), layout="constrained")
    has_ci = e["ci_lo"].notna().any()
    if has_ci:
        ax.hlines(y, e["ci_lo"], e["ci_hi"], color="#888888", lw=0.8, zorder=1)
    ax.hlines(y, 0, d, color=colors, lw=1.4, zorder=2)
    ax.scatter(d, y, color=colors, s=24, zorder=3)
    ax.axvline(0, color="#888888", lw=0.6, zorder=1)
    for yi, v in zip(y, d):
        ax.text(v + (0.05 if v >= 0 else -0.05), yi + 0.28, f"{v:+.2f}",
                va="bottom", ha="center", fontsize=FS["annot"])
    ax.set_yticks(y)
    ax.set_yticklabels([PLABEL[p] for p in e["prop"]])
    lim = max(1.0, np.nanmax(np.abs(np.r_[d, e["ci_lo"].values, e["ci_hi"].values])) * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.6, len(y) - 1 + 0.85)
    ax.set_xlabel("Cohen's d  (nontoxic − toxic)")
    ax.set_title("Predicted-toxic vs -nontoxic")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    size = save_figure(fig, str(out), width_class=width_class)
    plt.close(fig)
    return size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=str(DEF_IN))
    ap.add_argument("--results-csv", default=DEF_RESULTS)
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--cache", default=str(DEF_CACHE))
    ap.add_argument("--id-col", default="global_id")
    ap.add_argument("--which", default="both", choices=["both", "violins", "effectsize"])
    ap.add_argument("--violin-width", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--effect-width", default="one_col",
                    choices=["one_col", "intermediate", "two_col"])
    args = ap.parse_args()

    df = load_or_build_cache(args.input_dir, args.results_csv, args.id_col, args.cache)
    teamcol = "team"
    eff = compute_effects(df, teamcol)

    print("[panel C props] predicted-toxic vs -nontoxic (MPNN CAR-T), ordered by |Cohen's d|:")
    for _, r in eff.iterrows():
        print(f"  {PLABEL[r['prop']]:16s} d(nontox-tox)={r['d_nontox_minus_tox']:+.3f}  "
              f"CI=[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}]  "
              f"mean_tox={r['mean_tox']:.4f}  mean_nontox={r['mean_nontox']:.4f}")
    print(f"  (n predicted-toxic={int(eff['n_tox'].iloc[0])}, "
          f"nontoxic={int(eff['n_nontox'].iloc[0])})")

    if args.which in ("both", "violins"):
        s = plot_violins(df, eff, Path(args.output_dir) / "panel_C_props_violins", args.violin_width)
        print(f"  saved panel_C_props_violins at {s} in")
    if args.which in ("both", "effectsize"):
        s = plot_effectsize(eff, Path(args.output_dir) / "panel_C_props_effectsize", args.effect_width)
        print(f"  saved panel_C_props_effectsize at {s} in")


if __name__ == "__main__":
    main()
