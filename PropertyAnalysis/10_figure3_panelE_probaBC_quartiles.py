"""
PropertyAnalysis/10_figure3_panelE_probaBC_quartiles.py

Figure 3, Panel E — Residual toxicity across NatFilter proba_BC quartiles, AFTER
the frozen ToxFilter.

Scientific question
-------------------
Among experimentally measured, held-out BindCraft sequences that already pass the
frozen ToxFilter threshold (predicted nontoxic), does *measured* toxicity vary
across quartiles of the NatFilter BindCraft-class probability (proba_BC)?

What this script does NOT do (frozen NatFilter is preserved exactly)
-------------------------------------------------------------------
  - does NOT retrain or recalibrate NatFilter
  - does NOT change its strict decision threshold
  - does NOT combine metagenomic + uniref probabilities
  - does NOT compute a log-odds score
  - does NOT substitute (1 - proba_BC) for the score
proba_BC is the full-precision P(bindcraft) the frozen NatFilter already produces
internally (03_combined_inference.py computes it as `proba_nat[:, bc_idx]` but never
persists the column). We regenerate it from the exact seed-5132030 bundle and VERIFY
that its argmax reproduces the stored `natfilter_pass_strict` before using it.

Evaluation rule
---------------
Single representative held-out seed (5132030 for the mfix0611 run). No concatenation
of the five seed test sets; no averaging across models that may have trained on a
test sequence.

Outputs (OUTPUT_DIR)
--------------------
  Figure3_panelE_probaBC_quartiles.pdf
  Figure3_panelE_probaBC_quartiles.png            (600 dpi)
  Figure3_panelE_probaBC_quartiles_summary.csv
  Figure3_panelE_probaBC_quartiles_bootstrap.csv
  Figure3_panelE_model.txt
  10_figure3_panelE_probaBC_quartiles.py          (copy of this script)

Usage
-----
  python PropertyAnalysis/10_figure3_panelE_probaBC_quartiles.py
  python PropertyAnalysis/10_figure3_panelE_probaBC_quartiles.py --seed 5132030 --n-boot 5000
"""

import argparse
import pickle
import re
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
from colors import TOXIC, GENERATED, NATURAL  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration (frozen mfix0611 representative-seed paths)
# ---------------------------------------------------------------------------
DEFAULT_SEED = 5132030
SEED_OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline" / "outputs_mfix0611"
MODELS_ROOT = _REPO / "models" / "mfix0611"
# Frozen combined-inference output (re-locked 2026-07-10; identical threshold to the
# default/_p75 variants). Carries the 960-dim ESMC embeddings + all frozen columns.
PRED_SUBPATH = "outputs_03_DoubleFilter_relock_0710/test_combined_all_predictions.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_figure3_panelE"

N_EMBED_DIMS = 960
STRICT_SUFFICIENCY_N = 5   # report strict-pass toxicity fraction only when n >= this

QUARTILE_ASC = ["Q1", "Q2", "Q3", "Q4"]          # Q1 = lowest proba_BC (most natural-like)
QUARTILE_PLOT_ORDER = ["Q4", "Q3", "Q2", "Q1"]   # left->right: most BC-like -> most natural-like


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--pred-csv", default=None,
                   help="Frozen test_combined_all_predictions.csv (defaults to the "
                        "relock_0710 output for --seed).")
    p.add_argument("--nat-bundle", default=None,
                   help="Frozen NatFilter bundle (defaults to models/mfix0611/seed_<seed>/natfilter_pca20.pkl).")
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--random-seed", type=int, default=12345)
    return p.parse_args()


def _fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def load_frozen_data(pred_csv, nat_bundle_path):
    """Load the frozen prediction CSV + NatFilter bundle; regenerate + verify proba_BC."""
    if not pred_csv.exists():
        _fail(f"prediction CSV not found: {pred_csv}")
    if not nat_bundle_path.exists():
        _fail(f"NatFilter bundle not found: {nat_bundle_path}")

    df = pd.read_csv(pred_csv)
    required = ["ID", "sequence", "label", "source_class", "cluster_rep",
                "bc_tox_score", "pred_tox_bcmodel", "natfilter_pass_strict"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        _fail(f"prediction CSV missing required columns: {missing}")
    feat_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]
    if not all(c in df.columns for c in (feat_cols[0], feat_cols[-1])):
        _fail("prediction CSV does not carry the 960 ESMC embedding columns "
              "(column_0..column_959) needed to regenerate proba_BC.")

    with open(nat_bundle_path, "rb") as fh:
        nb = pickle.load(fh)
    for k in ("pca", "clf", "bc_idx", "meta_idx", "classes"):
        if k not in nb:
            _fail(f"NatFilter bundle missing key {k!r}; keys={list(nb.keys())}")
    bc_idx, meta_idx = int(nb["bc_idx"]), int(nb["meta_idx"])

    bc = df[df["source_class"] == "bindcraft"].copy()
    if bc.empty:
        _fail("no BindCraft rows in the prediction CSV.")

    X = bc[feat_cols].to_numpy()
    proba = nb["clf"].predict_proba(nb["pca"].transform(X))
    bc["proba_BC"] = proba[:, bc_idx]

    # VERIFY we are using the exact frozen NatFilter: its argmax must reproduce the
    # stored strict-pass column, otherwise proba_BC is not the model's own score.
    strict_repro = (proba.argmax(1) == meta_idx)
    strict_csv = bc["natfilter_pass_strict"].to_numpy().astype(bool)
    if not np.array_equal(strict_repro, strict_csv):
        n_mismatch = int((strict_repro != strict_csv).sum())
        _fail(f"regenerated NatFilter argmax does NOT match stored natfilter_pass_strict "
              f"({n_mismatch} rows differ) — bundle/CSV mismatch; refusing to proceed.")
    return bc, nb, {"bc_idx": bc_idx, "meta_idx": meta_idx, "classes": nb["classes"]}


def assign_quartiles(proba_bc):
    """Equal-frequency quartiles on full-precision proba_BC (Q1=lowest). Rank fallback
    on tie-induced duplicate edges; no jitter."""
    tie_note = "none"
    try:
        q, bins = pd.qcut(proba_bc, 4, labels=QUARTILE_ASC, retbins=True)
    except ValueError:
        tie_note = ("duplicate quartile edges from tied proba_BC -> deterministic "
                    "rank-based split via pd.qcut(rank(method='first'))")
        ranks = pd.Series(proba_bc).rank(method="first")
        q = pd.qcut(ranks, 4, labels=QUARTILE_ASC)
        bins = np.array([proba_bc.min()]
                        + [proba_bc[q == lab].max() for lab in QUARTILE_ASC[:-1]]
                        + [proba_bc.max()], dtype=float)
    return pd.Categorical(q, categories=QUARTILE_ASC, ordered=True), bins, tie_note


def per_quartile_summary(d):
    rows = []
    for lab in QUARTILE_ASC:
        g = d[d["quartile"] == lab]
        n = len(g)
        tox = int((g["label"] == 1).sum())
        sp = g[g["natfilter_pass_strict"]]
        sp_n = len(sp)
        sp_tox = int((sp["label"] == 1).sum())
        sp_frac = (sp_tox / sp_n) if sp_n >= STRICT_SUFFICIENCY_N else np.nan
        rows.append({
            "quartile": lab,
            "n": n,
            "toxic_n": tox,
            "toxicity_fraction": tox / n if n else np.nan,
            "proba_BC_median": g["proba_BC"].median(),
            "proba_BC_min": g["proba_BC"].min(),
            "proba_BC_max": g["proba_BC"].max(),
            "strict_pass_n": sp_n,
            "strict_pass_pct": 100.0 * sp_n / n if n else np.nan,
            "strict_pass_toxic_n": sp_tox,
            "strict_pass_toxicity_fraction": sp_frac,
            "strict_pass_sufficient": sp_n >= STRICT_SUFFICIENCY_N,
        })
    return pd.DataFrame(rows).set_index("quartile").loc[QUARTILE_ASC].reset_index()


def cluster_bootstrap_fractions(d, boot_cluster_idx, cluster_ids):
    """Per-quartile toxicity-fraction bootstrap over MMseqs2 clusters. Quartile
    membership is fixed by the original boundaries; only the resample changes."""
    n_clu = len(cluster_ids)
    q_index = {lab: i for i, lab in enumerate(QUARTILE_ASC)}
    clu_pos = {c: i for i, c in enumerate(cluster_ids)}
    # per-cluster x per-quartile totals
    clu_n = np.zeros((n_clu, 4))
    clu_tox = np.zeros((n_clu, 4))
    for _, r in d.iterrows():
        ci = clu_pos[r["cluster_rep"]]
        qi = q_index[r["quartile"]]
        clu_n[ci, qi] += 1
        clu_tox[ci, qi] += (r["label"] == 1)

    n_boot = boot_cluster_idx.shape[0]
    fracs = np.full((n_boot, 4), np.nan)
    for b in range(n_boot):
        idx = boot_cluster_idx[b]
        n_sum = clu_n[idx].sum(0)
        tox_sum = clu_tox[idx].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fracs[b] = np.where(n_sum > 0, tox_sum / n_sum, np.nan)
    lo = np.nanpercentile(fracs, 2.5, axis=0)
    hi = np.nanpercentile(fracs, 97.5, axis=0)
    return fracs, lo, hi


def adjusted_logit(d):
    """Logit: label ~ z(proba_BC) + z(bc_tox_score) + z(seq_len) + C(target).
    Returns fitted result, the design matrices, and the proba_BC design-column index."""
    d = d.copy()
    d["z_proba_BC"] = (d["proba_BC"] - d["proba_BC"].mean()) / d["proba_BC"].std(ddof=0)
    d["z_tox"] = (d["bc_tox_score"] - d["bc_tox_score"].mean()) / d["bc_tox_score"].std(ddof=0)
    d["z_len"] = (d["seq_len"] - d["seq_len"].mean()) / d["seq_len"].std(ddof=0)
    y, X = dmatrices("label ~ z_proba_BC + z_tox + z_len + C(target)",
                     data=d, return_type="dataframe")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(y, X).fit(disp=0, maxiter=200)
    col = list(X.columns).index("z_proba_BC")
    return res, y.to_numpy().ravel(), X.to_numpy(), list(X.columns), col, d


def cluster_bootstrap_or(y, X, cols, col_idx, cluster_rows, boot_cluster_idx):
    """Cluster-bootstrap the z(proba_BC) log-odds coefficient -> OR percentile CI.
    Drops all-zero (dropped-target) dummy columns per resample; skips non-converged
    / separated fits and reports how many succeeded."""
    n_boot = boot_cluster_idx.shape[0]
    coefs = []
    n_fail = 0
    for b in range(n_boot):
        rows = np.concatenate([cluster_rows[c] for c in boot_cluster_idx[b]])
        yb = y[rows]
        Xb = X[rows]
        keep = (Xb != 0).any(0)          # drop dummy columns that vanished in this resample
        keep[col_idx] = True             # always keep proba_BC
        keep[cols.index("Intercept")] = True
        Xb_k = Xb[:, keep]
        new_col = np.where(np.where(keep)[0] == col_idx)[0][0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                r = sm.Logit(yb, Xb_k).fit(disp=0, maxiter=200)
            beta = r.params[new_col]
            if not np.isfinite(beta):
                raise ValueError("non-finite coefficient")
            coefs.append(beta)
        except Exception:
            n_fail += 1
    coefs = np.asarray(coefs)
    or_lo, or_hi = np.exp(np.percentile(coefs, [2.5, 97.5]))
    return or_lo, or_hi, len(coefs), n_fail


def make_figure(summary, boot_lo, boot_hi, meta, out_dir):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    FS_LETTER, FS_TITLE, FS_AXIS, FS_TICK = 11, 9, 8, 7

    s = summary.set_index("quartile")
    y = np.array([s.loc[q, "toxicity_fraction"] * 100 for q in QUARTILE_PLOT_ORDER])
    lo = np.array([boot_lo[QUARTILE_ASC.index(q)] * 100 for q in QUARTILE_PLOT_ORDER])
    hi = np.array([boot_hi[QUARTILE_ASC.index(q)] * 100 for q in QUARTILE_PLOT_ORDER])
    yerr = np.vstack([y - lo, hi - y])
    x = np.arange(len(QUARTILE_PLOT_ORDER))

    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ax.plot(x, y, color="#555555", lw=1.2, zorder=2)
    ax.errorbar(x, y, yerr=yerr, fmt="o", ms=6, color=TOXIC,
                ecolor=TOXIC, elinewidth=1.0, capsize=2.5, capthick=1.0,
                mfc=TOXIC, mec="white", mew=0.6, zorder=3)

    ymax = float(np.nanmax(hi))
    ax.set_ylim(0, ymax * 1.30)
    ax.set_xlim(-0.5, len(x) - 0.5)
    pad = ymax * 0.05
    for xi, q in zip(x, QUARTILE_PLOT_ORDER):
        tox = int(s.loc[q, "toxic_n"]); n = int(s.loc[q, "n"])
        ax.annotate(f"{tox}/{n}", (xi, hi[list(x).index(xi)] + pad),
                    ha="center", va="bottom", fontsize=FS_TICK, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(QUARTILE_PLOT_ORDER, fontsize=FS_TICK)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylabel("Experimentally toxic sequences (%)", fontsize=FS_AXIS)
    ax.set_xlabel("BindCraft-class probability quartile among held-out\n"
                  "ToxFilter-pass BindCraft sequences", fontsize=FS_AXIS, labelpad=30)
    ax.set_title("Residual toxicity varies across the\nNatFilter score after ToxFilter",
                 fontsize=FS_TITLE, pad=6)

    # endpoint direction cues (meaningful: the proba_BC axis semantics), anchored so
    # they stay inside the axes width
    ax.annotate("Highest proba_BC\nmost BindCraft-like", xy=(0, 0),
                xytext=(0.0, -0.165), textcoords="axes fraction",
                ha="left", va="top", fontsize=FS_TICK, color=GENERATED,
                annotation_clip=False)
    ax.annotate("Lowest proba_BC\nmost natural-source-like", xy=(0, 0),
                xytext=(1.0, -0.165), textcoords="axes fraction",
                ha="right", va="top", fontsize=FS_TICK, color=NATURAL,
                annotation_clip=False)

    # compact annotation box (task-approved alternative to per-point strict labels);
    # placed in the empty lower band, below the error bars
    sp = {q: int(s.loc[q, "strict_pass_n"]) for q in QUARTILE_ASC}
    box_txt = (
        "Strict NatFilter threshold preserved; quartiles use continuous proba_BC only\n"
        f"Strict-NatFilter pass (predicted metagenomic): Q1 {sp['Q1']}/{int(s.loc['Q1','n'])}"
        f" · Q2–Q4 {sp['Q2']}/{int(s.loc['Q2','n'])}\n"
        "proba_BC saturates near 1.0 (Q2–Q4 median = 1.000)"
    )
    ax.text(0.5, 0.11, box_txt, transform=ax.transAxes, ha="center", va="center",
            fontsize=FS_TICK, color="#555555",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", lw=0.5))

    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.text(0.01, 0.98, "E", fontsize=FS_LETTER, fontweight="bold",
             ha="left", va="top")

    fig.subplots_adjust(left=0.135, right=0.965, top=0.83, bottom=0.28)
    pdf = out_dir / "Figure3_panelE_probaBC_quartiles.pdf"
    png = out_dir / "Figure3_panelE_probaBC_quartiles.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    plt.close(fig)
    return pdf, png


def main():
    args = parse_args()
    seed = args.seed
    pred_csv = Path(args.pred_csv) if args.pred_csv else \
        SEED_OUTPUTS_ROOT / f"seed_{seed}" / PRED_SUBPATH
    nat_bundle = Path(args.nat_bundle) if args.nat_bundle else \
        MODELS_ROOT / f"seed_{seed}" / "natfilter_pca20.pkl"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Figure 3, Panel E — proba_BC quartiles after frozen ToxFilter")
    print("=" * 72)
    print(f"  representative seed : {seed}")
    print(f"  prediction CSV      : {pred_csv}")
    print(f"  NatFilter bundle    : {nat_bundle}")

    bc, nb, ninfo = load_frozen_data(pred_csv, nat_bundle)
    print(f"  NatFilter classes   : {ninfo['classes']} (bc_idx={ninfo['bc_idx']}, "
          f"meta_idx={ninfo['meta_idx']})")
    print(f"  proba_BC verified against frozen natfilter_pass_strict: OK")

    # frozen ToxFilter threshold (for the printout only; the pass filter uses the
    # frozen pred_tox_bcmodel column directly)
    perf = pred_csv.parent / "toxfilter_performance.csv"
    thr_txt = "unknown"
    if perf.exists():
        pr = pd.read_csv(perf)
        thr_txt = f"{pr['Threshold'].iloc[0]:.6f} (precision target {pr['PrecisionTarget'].iloc[0]:.0%})"
    print(f"  frozen ToxFilter threshold: {thr_txt}")

    # ---- population ----
    n_start = len(bc)
    bc["target"] = bc["ID"].str.extract(r"^(T\d+)A")
    if bc["target"].isna().any():
        n_bad = int(bc["target"].isna().sum())
        print(f"  WARNING: {n_bad} BindCraft IDs did not match target prefix ^(T\\d+)A")
    bc["seq_len"] = bc["sequence"].str.len()

    d = bc[bc["pred_tox_bcmodel"] == 0].copy()   # ToxFilter-pass (predicted nontoxic)
    n_pass = len(d)
    n_unlabeled = int(d["label"].isna().sum())
    if n_unlabeled:
        print(f"  WARNING: dropping {n_unlabeled} ToxFilter-pass rows with no toxicity label")
        d = d[d["label"].notna()].copy()
    d["label"] = d["label"].astype(int)

    n_clusters = d["cluster_rep"].nunique()
    print(f"\n  Held-out BindCraft n           : {n_start}")
    print(f"  ToxFilter-pass n (pred==0)     : {n_pass}")
    print(f"  ... with toxicity label        : {len(d)}  "
          f"({int((d['label']==1).sum())} toxic / {int((d['label']==0).sum())} nontoxic)")
    print(f"  Unique MMseqs2 clusters        : {n_clusters}")

    # ---- quartiles ----
    q, bins, tie_note = assign_quartiles(d["proba_BC"].to_numpy())
    d["quartile"] = q
    print(f"  proba_BC quartile edges        : "
          f"[{bins[0]:.6f}, {bins[1]:.6f}, {bins[2]:.6f}, {bins[3]:.6f}, {bins[4]:.6f}]")
    print(f"  tie handling                   : {tie_note}")

    summary = per_quartile_summary(d)

    # ---- cluster bootstrap resamples (shared by fraction-CI and OR-CI) ----
    cluster_ids = sorted(d["cluster_rep"].unique())
    n_clu = len(cluster_ids)
    rng = np.random.default_rng(args.random_seed)
    boot_cluster_idx = rng.integers(0, n_clu, size=(args.n_boot, n_clu))
    print(f"\n  Cluster bootstrap: {args.n_boot} iters over {n_clu} clusters "
          f"(seed={args.random_seed})")

    fracs, boot_lo, boot_hi = cluster_bootstrap_fractions(d, boot_cluster_idx, cluster_ids)

    # attach CI to summary
    ci = pd.DataFrame({
        "quartile": QUARTILE_ASC,
        "toxicity_fraction_ci_lo": boot_lo,
        "toxicity_fraction_ci_hi": boot_hi,
    })
    summary = summary.merge(ci, on="quartile")

    # ---- adjusted continuous model ----
    res, yv, Xv, cols, col_idx, _ = adjusted_logit(d)
    beta = res.params.iloc[col_idx] if hasattr(res.params, "iloc") else res.params[col_idx]
    or_bc = float(np.exp(beta))            # per +1 SD proba_BC (more BindCraft-like)
    or_nat = float(np.exp(-beta))          # per -1 SD proba_BC (more natural-source-like)
    wald_lo, wald_hi = np.exp(res.conf_int().iloc[col_idx].to_numpy())

    # cluster-row map for the OR bootstrap
    pos = np.arange(len(d))
    cluster_rows = {c: pos[(d["cluster_rep"].to_numpy() == c)] for c in cluster_ids}
    cluster_rows = {i: cluster_rows[c] for i, c in enumerate(cluster_ids)}
    or_lo, or_hi, n_ok, n_fail = cluster_bootstrap_or(
        yv, Xv, cols, col_idx, cluster_rows, boot_cluster_idx)

    # ---- console report ----
    print("\n  Per-quartile (ascending proba_BC):")
    for _, r in summary.iterrows():
        sp_frac = ("n<5" if not r["strict_pass_sufficient"]
                   else f"{r['strict_pass_toxicity_fraction']:.3f}")
        print(f"    {r['quartile']}: toxic {int(r['toxic_n'])}/{int(r['n'])} "
              f"= {r['toxicity_fraction']:.3f} "
              f"[95% CI {r['toxicity_fraction_ci_lo']:.3f}, {r['toxicity_fraction_ci_hi']:.3f}] | "
              f"proba_BC med {r['proba_BC_median']:.3f} "
              f"[{r['proba_BC_min']:.3f},{r['proba_BC_max']:.3f}] | "
              f"strict pass {int(r['strict_pass_n'])}/{int(r['n'])} "
              f"(strict toxic {int(r['strict_pass_toxic_n'])}, frac {sp_frac})")

    print("\n  Adjusted logistic model "
          "(label ~ z(proba_BC) + z(bc_tox_score) + z(seq_len) + C(target)):")
    print(f"    OR per +1 SD proba_BC (more BindCraft-like)     : {or_bc:.3f} "
          f"[cluster-boot 95% CI {or_lo:.3f}, {or_hi:.3f}]  (Wald {wald_lo:.3f}-{wald_hi:.3f})")
    print(f"    OR per -1 SD proba_BC (more natural-source-like): {or_nat:.3f} "
          f"(= 1 / the above; sign flipped because lower proba_BC is the natural-like direction)")
    print(f"    bootstrap fits: {n_ok} ok / {n_fail} skipped (non-converged or separated)")

    # ---- write outputs ----
    summary_out = summary.copy()
    summary_out.insert(0, "seed", seed)
    summary_out.to_csv(out_dir / "Figure3_panelE_probaBC_quartiles_summary.csv", index=False)

    boot_long = pd.DataFrame(fracs, columns=QUARTILE_ASC)
    boot_long.insert(0, "iter", np.arange(args.n_boot))
    boot_long = boot_long.melt(id_vars="iter", var_name="quartile", value_name="toxicity_fraction")
    boot_long.to_csv(out_dir / "Figure3_panelE_probaBC_quartiles_bootstrap.csv", index=False)

    with open(out_dir / "Figure3_panelE_model.txt", "w") as fh:
        fh.write("Figure 3, Panel E — adjusted continuous model\n")
        fh.write("=" * 72 + "\n")
        fh.write(f"representative seed : {seed}\n")
        fh.write(f"prediction CSV      : {pred_csv}\n")
        fh.write(f"NatFilter bundle    : {nat_bundle}\n")
        fh.write(f"frozen ToxFilter thr: {thr_txt}\n")
        fh.write(f"population          : {len(d)} ToxFilter-pass held-out BindCraft "
                 f"({int((d['label']==1).sum())} toxic), {n_clusters} MMseqs2 clusters\n")
        fh.write("toxicity label      : padj < 0.05 AND log2FoldChange < -1.0 "
                 "(frozen `label`; code uses strict `<`, spec says `<=` — "
                 "measure-zero difference on continuous DESeq2 values)\n")
        fh.write(f"proba_BC quartile edges: {[round(float(b), 6) for b in bins]}\n")
        fh.write(f"tie handling        : {tie_note}\n\n")
        fh.write("Model: statsmodels Logit, "
                 "label ~ z(proba_BC) + z(bc_tox_score) + z(seq_len) + C(target)\n")
        fh.write("(z = standardized to mean 0 / SD 1; target = T## prefix of the design ID)\n\n")
        fh.write(f"OR per +1 SD proba_BC (more BindCraft-like)      : {or_bc:.4f}\n")
        fh.write(f"  cluster-bootstrap 95% CI                       : [{or_lo:.4f}, {or_hi:.4f}]\n")
        fh.write(f"  Wald 95% CI (reference)                        : [{wald_lo:.4f}, {wald_hi:.4f}]\n")
        fh.write(f"OR per -1 SD proba_BC (more natural-source-like) : {or_nat:.4f} "
                 f"(= 1 / OR above; sign flipped because lower proba_BC = more natural-like)\n")
        fh.write(f"bootstrap fits: {n_ok} ok / {n_fail} skipped "
                 f"(non-converged or perfectly separated resamples)\n\n")
        fh.write(res.summary().as_text() + "\n")

    pdf, png = make_figure(summary, boot_lo, boot_hi, ninfo, out_dir)

    # bundle a copy of this script for reproducibility
    shutil.copy(Path(__file__).resolve(), out_dir / Path(__file__).name)

    print("\n  Saved:")
    for f in ["Figure3_panelE_probaBC_quartiles.pdf",
              "Figure3_panelE_probaBC_quartiles.png",
              "Figure3_panelE_probaBC_quartiles_summary.csv",
              "Figure3_panelE_probaBC_quartiles_bootstrap.csv",
              "Figure3_panelE_model.txt",
              Path(__file__).name]:
        print(f"    {out_dir / f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
