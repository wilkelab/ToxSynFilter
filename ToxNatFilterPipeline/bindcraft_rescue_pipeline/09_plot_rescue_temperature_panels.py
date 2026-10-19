#!/usr/bin/env python3
"""Render rescue temperature panels for parents T01A1011 and T01A1470.

--panel violin plots five-seed toxicity and P(natural)=P(meta)+P(uniref); stored
toxicity is diagnostic only. It reads the tracked tables in
ToxNatFilterPipeline/outputs/figure_tables/ when they exist and otherwise recomputes
from the unshipped 960-d embeddings with models/mfix0611 -- see --export-slim.
--panel aa shows amino-acid composition for selected temperatures.
--panel bars (Figure 5c) reads the tracked canonical funnel in
ToxNatFilterPipeline/outputs/rescue_funnel/ (override with --funnels): unanimous
double-filter survival followed by Tier-1 AF2 confidence. Bars show parent means +/- SD.
--with-tier2 adds a 4th bar for BindCraft's Tier-2 filters, labelled
"Tox+Nat+AF2+Energetics" (see --help for what that gate actually covers).

Writes panels and rescue_panel_stats.csv to outputs_rescue_figure/.
Violin tests: Kruskal-Wallis and BH-adjusted Mann-Whitney versus T=0.3, with
Cliff's delta. Bar tests: trend and Fisher tests on pooled counts, not parent means.
Run from this directory; --panel all renders all panels.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from plotnine import (ggplot, aes, geom_violin, geom_boxplot, geom_col, geom_errorbar,
                      geom_point, facet_wrap, labs, theme, theme_bw,
                      element_text, scale_fill_manual, scale_color_manual,
                      scale_y_continuous, position_dodge, coord_cartesian)

import rescue_lib as RL

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
import colors as C  # noqa: E402
# Shared manuscript-figure convention (single source of truth).
from figures.figure_style import FS  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

# ----------------------------------------------------------------------------- paths
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import (DATA_ROOT, RESCUE_T10_PRED, RESCUE_T10_EMB,  # noqa: E402
                        RESCUE_NOFIX_META, RESCUE_NOFIX_EMB)

DATA = DATA_ROOT
# Slim tracked tables, written by --export-slim and preferred when present, so a clean clone
# rebuilds panels 1/2 without the 190 MiB of 960-d embeddings and without a model pass. The
# full tree is the fallback and the only way to regenerate them.
FIG_TABLES = REPO_ROOT / "ToxNatFilterPipeline/outputs/figure_tables"
SLIM_T10_META = FIG_TABLES / "rescue_T10_meta.csv.gz"
SLIM_T10_PROBS = FIG_TABLES / "rescue_T10_probs.csv"
SLIM_NOFIX_META = FIG_TABLES / "rescue_nofix_meta.csv.gz"
SLIM_NOFIX_PROBS = FIG_TABLES / "rescue_nofix_probs.csv"
# Columns the panels read: the violin needs seq_id/bc_tox_prob_mean, the AA panels need
# `sequence`; both filter to PARENTS. Everything else in the source tables is unused.
T10_META_COLS = ["seq_id", "parent_identifier", "temperature", "is_control",
                 "bc_tox_prob_mean", "sequence"]
NOFIX_META_COLS = ["seq_id", "parent_identifier", "temperature", "is_control", "sequence"]

COMBINED_PRED = SLIM_T10_META if SLIM_T10_META.exists() else RESCUE_T10_PRED
NOFIX_META = SLIM_NOFIX_META if SLIM_NOFIX_META.exists() else RESCUE_NOFIX_META
COMBINED_EMB = RESCUE_T10_EMB
NOFIX_EMB = RESCUE_NOFIX_EMB
# Figure 5c input, TRACKED in the repo as of 2026-10-18 so the shipped panel is reproducible
# from a clean clone. It used to default to the three ToxFilter_data summary_unan5 dirs
# (bindcraft_rescue_mfix{_T01A1011,,_T10}/summary_unan5/funnel_per_temperature.csv), which are
# dated 2026-08 and predate BOTH the 2026-09-03 naturalness fix and the 2026-10-15 canonical
# switch -- running the documented command rebuilt a figure that matched nothing shipped.
# Pass --funnels to render another rule; _base and _relaxed_meta sit alongside this file for
# the three-way comparison.
FUNNELS = [REPO_ROOT / "ToxNatFilterPipeline/outputs/rescue_funnel/funnel_per_temperature_canonical.csv"]
OUTDIR = HERE / "outputs_rescue_figure"
STATS_CSV = OUTDIR / "rescue_panel_stats.csv"

PARENTS = ["T01A1011", "T01A1470"]
FEATURE_COLS = [f"column_{i}" for i in range(RL.N_EMBED_DIMS)]

# temperature label + ordering (nofix carried as sentinel "100nofix" internally)
NOFIX_SENTINEL = "100nofix"
NOFIX_LABEL = "random\ncontrol"  # the no-interface-fix rung is shown as the random control
TEMP_LABEL = {"0.3": "0.3", "0.5": "0.5", "0.7": "0.7", "1.0": "1.0", "10.0": "10", "100.0": "100"}
VIOLIN_ORDER = ["0.3", "0.5", "0.7", "1.0", "10", "100", NOFIX_LABEL]
BAR_ORDER = ["0.3", "0.5", "0.7", "1.0", "10", "100"]
REF_TEMP = "0.3"  # reference rung for pairwise tests

STAGES = ["ToxFilter", "Tox+Nat", "Tox+Nat+AF2"]
# Optional 4th stage (--with-tier2): BindCraft's own Tier-2 filters, applied to the AF2 passers.
# Near-black rather than a darker navy, because Tox+Nat+AF2 already owns #1F4E79. Off by default
# so the shipped Fig 5c keeps rendering as three bars.
#
# "Energetics" is the headline, not the whole gate. Tier-1 already spent the AF2 *complex*
# confidence filters (pLDDT/pTM/i_pTM/i_pAE), so what Tier-2 adds on top is 54 active filters from
# default_filters.json: PyRosetta interface energetics (dG, Binder_Energy_Score), interface packing
# (ShapeComplementarity, dSASA, InterfaceHbonds/UnsatHbonds/Residues), surface hydrophobicity, and
# binder-alone refold agreement (Binder_pLDDT, Binder_RMSD, Hotspot_RMSD). Energetics is the
# largest conceptual addition but the label does NOT mean "a dG cut" -- do not describe it that way
# in the caption.
TIER2_STAGE = "Tox+Nat+AF2+Energetics"
# Tox+Nat fill is hardcoded to the original teal, not C.NATURAL (which is now green).
STAGE_FILL = {"ToxFilter": "#B7C9DE", "Tox+Nat": "#00BFC4", "Tox+Nat+AF2": "#1F4E79",
              TIER2_STAGE: "#0D1B2A"}

# 20 AAs grouped hydrophobic -> polar -> positive -> negative (K/E adjacent). C dropped
# (SolubleMPNN never samples it -> constant 0).
AA_ORDER = list("AVLIMFWPGSTCYNQKRHDE")
AA_SET = set(AA_ORDER)

# AA-panel temperature colors = the EXACT plasma_full samples used in the UMAP
# combined_final/temp_panels/umap_temp_panels_plasma_full.png (plt.get_cmap("plasma") at
# linspace(0,1,7) over the 7 rungs 0.3/0.5/0.7/1.0/10/100fix/100nofix). AA panel uses
# rungs 0 (0.3), 3 (1.0), 6 (100 no-fix).
_PLASMA = plt.get_cmap("plasma")
_PLASMA_XS = np.linspace(0, 1, 7)
AA_TEMP_LABELS = {"0.3": "T = 0.3", "1.0": "T = 1.0", NOFIX_SENTINEL: "T = 100 (no fix)"}
AA_TEMP_COLORS = {"T = 0.3": mcolors.to_hex(_PLASMA(_PLASMA_XS[0])),          # #0d0887
                  "T = 1.0": mcolors.to_hex(_PLASMA(_PLASMA_XS[3])),          # #cc4778
                  "T = 100 (no fix)": mcolors.to_hex(_PLASMA(_PLASMA_XS[6]))}  # #f0f921

# caption styling the shared paper_theme does not set
CAPTION_THEME = theme(plot_caption=element_text(size=FS["tick"], color="#555555"))


# ------------------------------------------------------------ probability recomputation
def predict_natural_prob(nat_bundle, X):
    """P(natural) = P(metagenomic) + P(uniref) = 1 - P(bindcraft), per variant."""
    clf = nat_bundle["clf"]
    pca = nat_bundle.get("pca")
    Xt = pca.transform(X) if pca is not None else X
    proba = clf.predict_proba(Xt)
    classes = list(clf.classes_)
    cols = [classes.index(RL.META_IDX), classes.index(RL.UNIREF_IDX)]
    return proba[:, cols].sum(axis=1)


def recompute_probs(emb_csv, id_col="seq_id"):
    """From an embeddings CSV -> DataFrame(seq_id, tox_prob_mean, nat_prob_mean) over 5 seeds."""
    df = pd.read_csv(emb_csv, low_memory=False)
    miss = [c for c in FEATURE_COLS if c not in df.columns]
    if miss:
        sys.exit(f"ERROR: {emb_csv} missing {miss[0]} ...")
    ids = df[id_col].astype(str).to_numpy()
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        sys.exit(f"ERROR: non-finite embeddings in {emb_csv}")
    tox = np.zeros((len(ids), len(RL.ALL_SEEDS)))
    nat = np.zeros((len(ids), len(RL.ALL_SEEDS)))
    for j, seed in enumerate(RL.ALL_SEEDS):
        bc_path, nat_path = RL.resolve_seed_paths(seed, RL.MODELS_ROOT_DEFAULT)
        tox[:, j] = RL.predict_scores(RL.load_bundle(bc_path), X)
        nat[:, j] = predict_natural_prob(RL.load_bundle(nat_path), X)
    return pd.DataFrame({id_col: ids, "tox_prob_mean": tox.mean(1), "nat_prob_mean": nat.mean(1)})


def load_probs(slim, emb_csv, id_col="seq_id"):
    """Slim tracked table if present, else recompute from the full 960-d embeddings."""
    if slim.exists():
        return pd.read_csv(slim)
    return recompute_probs(emb_csv, id_col)


def export_slim():
    """Write the four tracked tables the violin and AA panels read.

    Needs the full rescue tree. The metadata tables are plain column subsets; the two
    probability tables are DERIVED -- one models/mfix0611 pass over the embeddings, the
    same one build_prob_df() used to do on every render. Re-run after re-embedding or a
    model change; nothing else can regenerate them.
    """
    FIG_TABLES.mkdir(parents=True, exist_ok=True)
    for slim, src, cols in ((SLIM_T10_META, RESCUE_T10_PRED, T10_META_COLS),
                            (SLIM_NOFIX_META, RESCUE_NOFIX_META, NOFIX_META_COLS)):
        d = pd.read_csv(src, low_memory=False, usecols=cols)
        d = d[d["parent_identifier"].isin(PARENTS)]
        d[cols].to_csv(slim, index=False)
        print(f"  wrote {slim.name}  {slim.stat().st_size/1048576:.1f} MB  "
              f"({len(d):,} rows, from {src.stat().st_size/1048576:.0f} MB)")
    for slim, emb, meta in ((SLIM_T10_PROBS, RESCUE_T10_EMB, SLIM_T10_META),
                            (SLIM_NOFIX_PROBS, RESCUE_NOFIX_EMB, SLIM_NOFIX_META)):
        keep = set(pd.read_csv(meta, usecols=["seq_id"])["seq_id"].astype(str))
        p = recompute_probs(emb)
        p = p[p["seq_id"].isin(keep)]            # the rest are dropped by the PARENTS filter
        p.to_csv(slim, index=False)
        print(f"  wrote {slim.name}  {slim.stat().st_size/1024:.0f} KB  ({len(p):,} rows, "
              f"from {emb.stat().st_size/1048576:.0f} MB)")


# --------------------------------------------------------------------------- stat helpers
def cliffs_delta(x, y):
    """Cliff's delta via the Mann-Whitney U1: 2*U1/(n1*n2) - 1, in [-1, 1]."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    u1, _ = sps.mannwhitneyu(x, y, alternative="two-sided")
    return 2.0 * u1 / (len(x) * len(y)) - 1.0


def cochran_armitage(passes, totals, scores):
    """Cochran-Armitage trend z, two-sided p. scores = ordinal rung index."""
    passes = np.asarray(passes, float)
    totals = np.asarray(totals, float)
    t = np.asarray(scores, float)
    N = totals.sum()
    P = passes.sum()
    pbar = P / N
    num = np.sum(passes * t) - pbar * np.sum(totals * t)
    var = pbar * (1 - pbar) * (np.sum(totals * t ** 2) - (np.sum(totals * t) ** 2) / N)
    if var <= 0:
        return np.nan, np.nan
    z = num / np.sqrt(var)
    return z, 2 * sps.norm.sf(abs(z))


# ---------------------------------------------------------------- violin color helpers
def _darken(hex_color, factor=0.6):
    """Deep violin/box BORDER: a lower-luminance, same-hue shade of the fill
    (RGB * factor). Matches the Leah K+E violin styling (04_predict_leah.py)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return mcolors.to_hex((r * factor, g * factor, b * factor))


# ------------------------------------------------------------------ panel 1 data + plot
def build_prob_df():
    comb = load_probs(SLIM_T10_PROBS, COMBINED_EMB)
    comb["seq_id"] = comb["seq_id"].astype(str)
    meta = pd.read_csv(COMBINED_PRED, low_memory=False,
                       usecols=["seq_id", "parent_identifier", "temperature", "is_control",
                                "bc_tox_prob_mean"])
    meta["seq_id"] = meta["seq_id"].astype(str)
    comb = comb.merge(meta, on="seq_id", how="left")

    nofix = load_probs(SLIM_NOFIX_PROBS, NOFIX_EMB)
    nofix["seq_id"] = nofix["seq_id"].astype(str)
    nmeta = pd.read_csv(NOFIX_META, low_memory=False,
                        usecols=["seq_id", "parent_identifier", "temperature", "is_control"])
    nmeta["seq_id"] = nmeta["seq_id"].astype(str)
    nofix = nofix.merge(nmeta, on="seq_id", how="left")
    nofix["bc_tox_prob_mean"] = np.nan
    nofix["temperature"] = NOFIX_SENTINEL

    df = pd.concat([comb, nofix], ignore_index=True)
    df = df[df["parent_identifier"].isin(PARENTS)].copy()
    df["temperature"] = df["temperature"].astype(str)

    # Diagnostic comparison with historical stored means; equality is not asserted.
    # The plotted violin uses the recomputed values, not these stored means.
    chk = df[df["bc_tox_prob_mean"].notna()]
    if len(chk):
        d = float(np.nanmax(np.abs(chk["tox_prob_mean"] - chk["bc_tox_prob_mean"])))
        print(f"  [sanity] max|recomputed tox - stored bc_tox_prob_mean| = {d:.2e}  (n={len(chk):,})")

    ctrl = df["is_control"].astype(str).str.lower().isin(["true", "1", "1.0"])
    refs = df[ctrl].drop_duplicates("parent_identifier")
    variants = df[~ctrl].copy()

    def lab(t):
        return NOFIX_LABEL if t == NOFIX_SENTINEL else TEMP_LABEL.get(t, t)

    variants["temp_label"] = variants["temperature"].map(lab)
    return variants, refs


def plot_panel1(variants):
    """Separated (faceted) P(toxic) / P(natural) violins vs temperature. Compact single
    figure: no asterisks, no reference lines, no caption; fonts sit at the top of the
    manuscript band (9 pt). Stats (KW omnibus + Mann-Whitney vs T=0.3) go to the CSV only."""
    metric_map = {"tox_prob_mean": "Toxic Probability", "nat_prob_mean": "Naturalness Probability"}
    # Toxic panel = palette red (colors.py TOXIC), matching the Leah K+E violin.
    # Naturalness panel = palette teal (colors.py NATURAL).
    # Translucent fill (alpha 0.6) + a lower-luminance same-hue border per metric.
    fill_map = {"Toxic Probability": C.TOXIC, "Naturalness Probability": C.NATURAL}
    border_map = {"Toxic Probability": _darken(C.TOXIC), "Naturalness Probability": _darken(C.NATURAL)}
    long = variants.melt(id_vars=["temp_label"], value_vars=list(metric_map),
                         var_name="metric", value_name="value")
    long["metric"] = long["metric"].map(metric_map)
    long["temp_label"] = pd.Categorical(long["temp_label"], categories=VIOLIN_ORDER, ordered=True)
    long["metric"] = pd.Categorical(long["metric"], categories=["Toxic Probability", "Naturalness Probability"], ordered=True)

    stats_rows = []
    for mcol, mname in metric_map.items():
        by = {t: variants.loc[variants["temp_label"] == t, mcol].dropna().values for t in VIOLIN_ORDER}
        by = {t: v for t, v in by.items() if len(v)}
        kw_h, kw_p = sps.kruskal(*by.values())
        stats_rows.append(dict(panel="violin", metric_or_stage=mname, test="kruskal_wallis",
                               comparison="all rungs", statistic=kw_h, p_raw=kw_p, p_bh=np.nan,
                               effect_size=np.nan, n1=sum(len(v) for v in by.values()), n2=np.nan))
        others = [t for t in VIOLIN_ORDER if t != TEMP_LABEL[REF_TEMP] and t in by]
        pr = []
        for t in others:
            u, p = sps.mannwhitneyu(by[t], by[TEMP_LABEL[REF_TEMP]], alternative="two-sided")
            pr.append((t, u, p, cliffs_delta(by[t], by[TEMP_LABEL[REF_TEMP]])))
        p_bh = multipletests([x[2] for x in pr], method="fdr_bh")[1] if pr else []
        for (t, u, p, dlt), pb in zip(pr, p_bh):
            stats_rows.append(dict(panel="violin", metric_or_stage=mname, test="mannwhitney_vs_ref",
                                   comparison=f"{t} vs {TEMP_LABEL[REF_TEMP]}", statistic=u,
                                   p_raw=p, p_bh=pb, effect_size=dlt,
                                   n1=len(by[t]), n2=len(by[TEMP_LABEL[REF_TEMP]])))

    p = (ggplot(long, aes("temp_label", "value", fill="metric", color="metric"))
         + geom_violin(alpha=0.6, scale="width", width=0.85, size=0.3)
         + geom_boxplot(width=0.12, fill="white", outlier_alpha=0, size=0.3)
         + facet_wrap("~metric", ncol=1)
         + scale_fill_manual(values=fill_map)
         + scale_color_manual(values=border_map)
         + coord_cartesian(ylim=(0, 1.0))
         + labs(x="MPNN sampling temperature", y="Mean-predicted probability (5 model seeds)")
         + theme_bw() + paper_theme()
         + theme(legend_position="none",
                 plot_title=element_text(size=9), axis_title=element_text(size=9),
                 axis_text=element_text(size=9), strip_text=element_text(size=9)))
    save_plotnine(p, OUTDIR / "panel1_prob_shift_violin", width_in=4.3, aspect=4.0 / 4.3)
    return stats_rows


# ------------------------------------------------------------------ panel 2 data + plot
def aa_long(seqs, temp_label):
    recs = []
    for s in seqs:
        s = str(s).upper()
        L = sum(1 for ch in s if ch in AA_SET)
        if L == 0:
            continue
        c = Counter(ch for ch in s if ch in AA_SET)
        for a in AA_ORDER:
            recs.append((a, c.get(a, 0) / L, temp_label))
    return recs


def aa_composition_summary():
    """Per-(temperature, AA) mean/SD of per-sequence fraction for the 3 AA-panel rungs
    (0.3, 1.0, 100 no-fix), both parents pooled, controls & Cys dropped. Shared by the
    faceted and grouped AA bar layouts. Returns (summ, n_per, temp_order)."""
    d = pd.read_csv(COMBINED_PRED, low_memory=False,
                    usecols=["sequence", "parent_identifier", "temperature", "is_control"])
    d = d[d["parent_identifier"].isin(PARENTS) & d["temperature"].astype(str).isin(["0.3", "1.0"])]
    n = pd.read_csv(NOFIX_META, low_memory=False,
                    usecols=["sequence", "parent_identifier", "temperature", "is_control"])
    n = n[n["parent_identifier"].isin(PARENTS) & (n["temperature"].astype(str) == "100.0")].copy()
    n["temperature"] = NOFIX_SENTINEL
    d = pd.concat([d, n], ignore_index=True)
    ctrl = d["is_control"].astype(str).str.lower().isin(["true", "1", "1.0"])
    d = d[~ctrl]

    temp_order = [AA_TEMP_LABELS[k] for k in ["0.3", "1.0", NOFIX_SENTINEL]]
    rows, n_per = [], {}
    for raw, lab in AA_TEMP_LABELS.items():
        seqs = d.loc[d["temperature"].astype(str) == raw, "sequence"]
        n_per[lab] = len(seqs)
        rows.extend(aa_long(seqs, lab))
    long = pd.DataFrame(rows, columns=["aa", "frac", "temperature"])
    long = long[long["aa"] != "C"].copy()
    aa_cats = [a for a in AA_ORDER if a != "C"]
    summ = (long.groupby(["temperature", "aa"], observed=True)["frac"]
            .agg(mean="mean", sd="std").reset_index())
    summ["sd"] = summ["sd"].fillna(0.0)
    summ["ymin"] = (summ["mean"] - summ["sd"]).clip(lower=0)   # fractions can't be negative
    summ["ymax"] = summ["mean"] + summ["sd"]
    summ["aa"] = pd.Categorical(summ["aa"], categories=aa_cats, ordered=True)
    summ["temperature"] = pd.Categorical(summ["temperature"], categories=temp_order, ordered=True)
    return summ, n_per, temp_order


def _aa_caption(n_per):
    vals = set(n_per.values())
    nstr = (f"{next(iter(vals)):,} per temperature" if len(vals) == 1
            else ", ".join(f"{k.replace('T = ', '')}: {v:,}" for k, v in n_per.items()))
    return f"bars = mean per-sequence fraction; whiskers = SD (lower clipped at 0); n = {nstr}, both parents pooled"


def plot_panel2():
    summ, n_per, _ = aa_composition_summary()
    p = (ggplot(summ, aes("aa", "mean"))
         + geom_col(fill="#4C72B0", color="black", size=0.25, width=0.72)
         + geom_errorbar(aes(ymin="ymin", ymax="ymax"), width=0.35, size=0.3)
         + facet_wrap("~temperature", ncol=3)
         + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l],
                              expand=(0, 0, 0.05, 0))   # bars flush on the x axis
         + labs(x="amino acid", y="mean fraction of residues (+/-SD)",
                caption=_aa_caption(n_per))
         + theme_bw() + paper_theme() + CAPTION_THEME)
    save_plotnine(p, OUTDIR / "panel2_aa_composition", width_in=7.0, aspect=3.0 / 7.0)
    return []


def plot_panel2_grouped():
    """Grouped bars: x = amino acid, 3 dodged temperature bars per group, colored with the
    UMAP plasma_full palette (0.3=indigo, 1.0=magenta, 100 no-fix=yellow)."""
    summ, n_per, temp_order = aa_composition_summary()
    rename = {"T = 100 (no fix)": "T = 100 (random control)"}
    new_order = [rename.get(t, t) for t in temp_order]
    summ = summ.copy()
    summ["temperature"] = pd.Categorical(
        summ["temperature"].astype(str).map(lambda t: rename.get(t, t)),
        categories=new_order, ordered=True)
    colors = {rename.get(k, k): v for k, v in AA_TEMP_COLORS.items()}
    dodge = position_dodge(width=0.8)
    p = (ggplot(summ, aes("aa", "mean", fill="temperature"))
         + geom_col(position=dodge, width=0.72, color="black", size=0.2)
         + geom_errorbar(aes(ymin="ymin", ymax="ymax"), position=dodge, width=0.6, size=0.25,
                         color="black")
         + scale_fill_manual(values=colors, name="temperature")
         + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l],
                              expand=(0, 0, 0.05, 0))   # bars flush on the x axis
         + labs(x="amino acid", y="mean fraction of residues (+/-SD)",
                caption=_aa_caption(n_per))
         + theme_bw() + paper_theme() + CAPTION_THEME + theme(legend_position="bottom"))
    save_plotnine(p, OUTDIR / "panel2b_aa_composition_grouped", width_in=7.6, aspect=3.6 / 7.6)
    return []


# ------------------------------------------------------------------ panel 3 data + plot
def build_funnel(with_tier2=False):
    frames = [pd.read_csv(f) for f in FUNNELS]
    d = pd.concat(frames, ignore_index=True)
    d = d[d["parent_identifier"].isin(PARENTS)].copy()
    d["temperature"] = d["temperature"].astype(str)
    d = d[d["temperature"] != "control"]
    keep = ["n_generated", "n_toxfilter_pass", "n_doublefilter_pass", "n_af2_pass"]
    if with_tier2:
        # 06 writes this empty when it is handed no --tier2-csv, which draws a flat zero bar
        # rather than failing. tools/rescue_tier2_counts.py produces a funnel that fills it.
        if "n_tier2_allfilters_pass" not in d.columns:
            sys.exit("ERROR: --with-tier2 needs an 'n_tier2_allfilters_pass' column in the "
                     "funnel CSV; regenerate it with tools/rescue_tier2_counts.py")
        d["n_tier2_allfilters_pass"] = d["n_tier2_allfilters_pass"].fillna(0)
        if d["n_tier2_allfilters_pass"].sum() == 0:
            sys.exit("ERROR: 'n_tier2_allfilters_pass' is zero in every row -- this funnel was "
                     "built without --tier2-csv. Rebuild it with tools/rescue_tier2_counts.py")
        keep.append("n_tier2_allfilters_pass")
    agg = d.groupby(["parent_identifier", "temperature"], as_index=False)[keep].max()
    agg["ToxFilter"] = agg["n_toxfilter_pass"] / agg["n_generated"]
    agg["Tox+Nat"] = agg["n_doublefilter_pass"] / agg["n_generated"]
    agg["Tox+Nat+AF2"] = agg["n_af2_pass"] / agg["n_generated"]
    if with_tier2:
        agg[TIER2_STAGE] = agg["n_tier2_allfilters_pass"] / agg["n_generated"]
    agg["temp_label"] = agg["temperature"].map(TEMP_LABEL)
    return agg


def plot_panel3(agg, with_tier2=False):
    stages = STAGES + [TIER2_STAGE] if with_tier2 else STAGES
    long = agg.melt(id_vars=[c for c in agg.columns if c not in stages],
                    value_vars=stages, var_name="stage", value_name="frac")
    summ = long.groupby(["temp_label", "temperature", "stage"], as_index=False)["frac"].agg(
        mean="mean", sd="std")
    summ["sd"] = summ["sd"].fillna(0.0)
    for dd in (summ, long):
        dd["temp_label"] = pd.Categorical(dd["temp_label"], categories=BAR_ORDER, ordered=True)
        dd["stage"] = pd.Categorical(dd["stage"], categories=stages, ordered=True)

    dodge = position_dodge(width=0.8)
    p = (ggplot(summ, aes("temp_label", "mean", fill="stage"))
         + geom_col(position=dodge, width=0.72, color="black", size=0.25)
         + geom_errorbar(aes(ymin="mean-sd", ymax="mean+sd"), position=dodge, width=0.25, size=0.3)
         + geom_point(aes("temp_label", "frac", fill="stage"), data=long, inherit_aes=False,
                      position=position_dodge(width=0.8), size=1.1, stroke=0.3,
                      color="black", show_legend=False)
         + scale_fill_manual(values=STAGE_FILL, name="filter stage")
         + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l],
                              expand=(0, 0, 0.05, 0))
         + labs(x="MPNN sampling temperature", y="% of generated variants surviving")
         + theme_bw() + paper_theme()
         # legend swatch matched to the drawn bar width (6.7 pt incl. outline at 4.05 in)
         + theme(legend_key_width=7.5, legend_key_height=7.5))
    # Wider only for the 4-bar variant: "Tox+Nat+AF2+Energetics" is the longest label in the
    # figure and the legend is drawn inside the saved width, so at 4.05 in it eats the panel.
    # Separate stem so the shipped 3-bar PNG stands.
    stem, width = (("panel3_survival_bars_tier2", 5.2) if with_tier2
                   else ("panel3_survival_bars", 4.05))
    save_plotnine(p, OUTDIR / stem, width_in=width, aspect=2.475 / 4.05, bbox_inches="tight")

    # ---- stats: pooled counts across parents, per stage ----
    count_col = {"ToxFilter": "n_toxfilter_pass", "Tox+Nat": "n_doublefilter_pass",
                 "Tox+Nat+AF2": "n_af2_pass"}
    if with_tier2:
        count_col[TIER2_STAGE] = "n_tier2_allfilters_pass"
    pooled = agg.groupby("temperature", as_index=False)[
        ["n_generated"] + list(count_col.values())].sum()
    pooled = pooled[pooled["temperature"].isin(BAR_ORDER + ["10.0", "100.0"])]
    pooled["order"] = pooled["temperature"].map({t: i for i, t in enumerate(
        ["0.3", "0.5", "0.7", "1.0", "10.0", "100.0"])})
    pooled = pooled.sort_values("order")
    rows = []
    for stage, cc in count_col.items():
        passes = pooled[cc].values
        totals = pooled["n_generated"].values
        z, p = cochran_armitage(passes, totals, pooled["order"].values)
        rows.append(dict(panel="bars", metric_or_stage=stage, test="cochran_armitage_trend",
                         comparison="all rungs", statistic=z, p_raw=p, p_bh=np.nan,
                         effect_size=np.nan, n1=int(totals.sum()), n2=np.nan))
        ref = pooled[pooled["temperature"] == "0.3"].iloc[0]
        others = pooled[pooled["temperature"] != "0.3"]
        fp = []
        for _, r in others.iterrows():
            table = [[int(r[cc]), int(r["n_generated"] - r[cc])],
                     [int(ref[cc]), int(ref["n_generated"] - ref[cc])]]
            fp.append((r["temperature"], sps.fisher_exact(table)))
        p_bh = multipletests([x[1][1] for x in fp], method="fdr_bh")[1]
        for (t, (odr, praw)), pb in zip(fp, p_bh):
            rows.append(dict(panel="bars", metric_or_stage=stage, test="fisher_vs_ref",
                             comparison=f"{TEMP_LABEL.get(t,t)} vs 0.3", statistic=odr,
                             p_raw=praw, p_bh=pb, effect_size=np.nan,
                             n1=int(pooled.loc[pooled['temperature'] == t, 'n_generated'].iloc[0]),
                             n2=int(ref["n_generated"])))
    return rows


# --------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", choices=["violin", "aa", "aa_grouped", "bars", "all"], default="all")
    ap.add_argument("--funnels", type=Path, nargs="+", default=None,
                    help="Override the funnel_per_temperature.csv inputs for panel 3 (e.g. a re-run "
                         "under a different seed-vote rule). Default: the tracked canonical funnel in "
                         "ToxNatFilterPipeline/outputs/rescue_funnel/.")
    ap.add_argument("--pred-csv", type=Path, default=None,
                    help="Override the combined doublefilter_predictions.csv (panels 1 and 2).")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Override the output directory. Default: ./outputs_rescue_figure.")
    ap.add_argument("--with-tier2", action="store_true",
                    help="Add a 4th bar (legend: 'Tox+Nat+AF2+Energetics') for BindCraft's Tier-2 "
                         "filters applied to the AF2 passers -- PyRosetta interface energetics and "
                         "packing plus binder-alone refold agreement, not a dG cut alone. "
                         "Needs a populated 'n_tier2_allfilters_pass' column, which "
                         "06 only writes when given --tier2-csv; tools/rescue_tier2_counts.py "
                         "builds one. Writes panel3_survival_bars_tier2.png, leaving the shipped "
                         "3-bar panel alone.")
    ap.add_argument("--export-slim", action="store_true",
                    help="Write the four tracked tables panels 1 and 2 read into "
                         "ToxNatFilterPipeline/outputs/figure_tables/, then exit. Needs the full "
                         "rescue tree; the two 960-d embedding matrices are not shipped.")
    args = ap.parse_args()

    if args.export_slim:
        print(f"Exporting slim rescue figure tables -> {FIG_TABLES}")
        export_slim()
        return

    # Rebind the module-level path constants so the panel functions pick up the overrides.
    global FUNNELS, COMBINED_PRED, OUTDIR, STATS_CSV
    if args.funnels:
        FUNNELS = list(args.funnels)
    if args.pred_csv:
        COMBINED_PRED = args.pred_csv
    if args.out_dir:
        OUTDIR = args.out_dir
        STATS_CSV = OUTDIR / "rescue_panel_stats.csv"
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Render each panel independently. Until 2026-10-19 a bare `--panel all` died on the
    # violin's missing embeddings/slim tables and took the fully reproducible Fig 5c bars
    # with it. Report and continue instead, and exit non-zero so nothing is silently lost.
    all_stats, failed = [], []
    for key, label, fn in (
            ("violin", "Panel 1: probability-shift violins (5-seed tox+nat probs)",
             lambda: plot_panel1(build_prob_df()[0])),
            ("aa", "Panel 2: amino-acid composition, faceted bars (3 rungs)", plot_panel2),
            ("aa_grouped", "Panel 2b: amino-acid composition, grouped bars (plasma palette)",
             plot_panel2_grouped),
            ("bars", "Panel 3: filter-survival bars",
             lambda: plot_panel3(build_funnel(args.with_tier2), args.with_tier2))):
        if args.panel not in (key, "all"):
            continue
        print(f"{label}...")
        try:
            all_stats += fn() or []
        except FileNotFoundError as e:
            failed.append((key, e.filename or str(e)))
            print(f"  SKIPPED -- missing input: {e.filename or e}")

    if all_stats:
        cols = ["panel", "metric_or_stage", "test", "comparison", "statistic",
                "p_raw", "p_bh", "effect_size", "n1", "n2"]
        pd.DataFrame(all_stats)[cols].to_csv(STATS_CSV, index=False)
        print(f"  wrote {STATS_CSV}  ({len(all_stats)} rows)")

    if failed:
        print(f"\n{len(failed)} panel(s) skipped:")
        for key, src in failed:
            print(f"  {key:11s} needs {src}")
        print("Panels 1 and 2 read the tracked tables in "
              "ToxNatFilterPipeline/outputs/figure_tables/; regenerate them with "
              "--export-slim on a machine that has the full rescue tree.")
        sys.exit(1)


if __name__ == "__main__":
    main()
