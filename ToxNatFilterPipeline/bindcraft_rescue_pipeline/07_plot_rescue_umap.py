#!/usr/bin/env python3
"""
07_plot_rescue_umap.py

Stage 7b — place the MPNN rescue variants in the SAME UMAP space as the datasets
previously plotted by NaturalnessClassification/PlotEmbeddingsPCA_UMAP.py.

Produces two side-by-side panels saved as a single PNG + interactive HTML:
  Left  — MPNN variants colored by temperature (T=100.0/1.0/0.7/0.5/0.3 + parent control).
          T=100.0 (infinite-temp / randomize rung) is drawn FIRST so it sits UNDERNEATH
          the lower-temperature points (in particular underneath T=1.0).
  Right — MPNN variants colored by funnel stage:
            "not passed" (gray), "Tier-1 pass (AF2)" (orange), "Tier-2 pass" (red star)

Two figures are written:
  umap_rescue_funnel_temp_reverse.{png,html}  — ALL variants (every parent)
  umap_rescue_funnel_final.{png,html}         — ONLY parents with >=1 Tier-2 passer
                                                (their variants + parent control)

Background: same datasets from PlotEmbeddingsPCA_UMAP.py, fitted with UMAP once and
shared across both panels.

CPU only; no GPU. Use --subsample-bg to cap background rows for a faster preview.

Usage:
  python 07_plot_rescue_umap.py
  python 07_plot_rescue_umap.py --subsample-bg 20000
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
FEATURE_COLS = [f"column_{i}" for i in range(960)]
BASE = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix")
DEFAULT_EMBED_DIR = Path("/stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP_mfix")
DEFAULT_MPNN_EMB = BASE / "mpnn_variants/mpnn_variants_embeddings.csv"

# same friendly labels as PlotEmbeddingsPCA_UMAP.py
DATASET_LABELS = {
    "GSAF_metagenomic": "Metagenomically mined",
    "GSAF_bindcraft": "BindCraft",
    "rfdiffusion3_joint_embeddings": "RFDiffusion3",
    "boltzgen_joint_embeddings": "Boltzgen",
    "uniref50_sample_embeddings": "Uniref50 (control)",
}
TEMP_RE = re.compile(r"temp=([^|]+)")
SKIP_BG_STEMS = {"bindcraft_joint_embeddings"}


def parse_args():
    p = argparse.ArgumentParser(description="Project MPNN variants (by temperature) into the background UMAP (Stage 7b).")
    p.add_argument("--rescue-embeddings", type=Path, default=DEFAULT_MPNN_EMB)
    p.add_argument("--embed-dir", type=Path, default=DEFAULT_EMBED_DIR)
    p.add_argument("--bg-files", nargs="*", default=None, help="Background CSV names in --embed-dir (default: all).")
    p.add_argument("--out-dir", type=Path, default=BASE / "summary")
    p.add_argument("--id-col", default="seq_id")
    p.add_argument("--subsample-bg", type=int, default=None, help="Max rows per background file (speed/preview).")
    p.add_argument("--seed", type=int, default=1282026)
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--min-dist", type=float, default=0.1)
    p.add_argument("--doublefilter-csv", type=Path,
                   default=BASE / "doublefilter_predictions.csv",
                   help="Stage 04 double-filter predictions (adds double-filter pass stage).")
    p.add_argument("--af2-merged-csv", type=Path,
                   default=BASE / "af2_validation/rescue_final_design_stats.csv",
                   help="AF2 Tier-1 results (for funnel-stage coloring in right panel). "
                        "Built by 06; carries seq_id + pass_af2_filters. "
                        "(Legacy af2_validation_merged.csv is no longer produced.)")
    p.add_argument("--tier2-csv", type=Path,
                   default=BASE / "af2_validation/tier2_interface_stats.csv",
                   help="Tier-2 PyRosetta results (for funnel-stage coloring in right panel).")
    p.add_argument("--tier2-filters-json", type=Path,
                   default=Path("/stor/work/Ellington/DougC/BindCraft/settings_filters/default_filters.json"),
                   help="Filters JSON to determine Tier-2 pass/fail (default: BindCraft default_filters.json).")
    p.add_argument("--no-interactive", action="store_true",
                   help="Skip the plotly HTML (it is written by default; hover shows sequence ID).")
    p.add_argument("--no-final-figure", action="store_true",
                   help="Skip the productive-parents-only 'final' figure (write only the all-variants figure).")
    p.add_argument("--umap-cache", type=Path, default=None,
                   help="Path to a .npz cache file. If it exists, skip UMAP fit/transform and load "
                        "coordinates from it. If it does not exist, run UMAP and save the result there.")
    return p.parse_args()


def load_feats(path, subsample=None, seed=0):
    """Load column_0..959 from a CSV (polars), drop NaN rows, optional subsample."""
    df = pl.read_csv(path, ignore_errors=True)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  [skip] {Path(path).name}: missing {missing[0]}"); return None, None
    df = df.filter(pl.all_horizontal(pl.col(FEATURE_COLS).is_not_null()))
    if subsample and len(df) > subsample:
        df = df.sample(n=subsample, seed=seed)
    ids = (df["ID"].to_list() if "ID" in df.columns else
           df[df.columns[0]].to_list())
    return ids, df.select(FEATURE_COLS).to_numpy()


def mpnn_temp_group(seq_id):
    m = TEMP_RE.search(str(seq_id))
    if not m:
        return None
    t = m.group(1)
    return "parent (control)" if t == "control" else f"T={t}"


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.rescue_embeddings.exists():
        sys.exit(f"ERROR: rescue embeddings not found: {args.rescue_embeddings}")

    # ---- background datasets (skip loading raw embeddings when cache will be used) ----
    cache = args.umap_cache
    bg_X = None
    if cache is None or not cache.exists():
        bg_files = args.bg_files
        if bg_files is None:
            bg_files = sorted(f.name for f in args.embed_dir.glob("*.csv"))
        bg_X_list, bg_groups, bg_ids = [], [], []
        for name in bg_files:
            if Path(name).stem in SKIP_BG_STEMS:
                print(f"  [bg] skipping {name}"); continue
            path = args.embed_dir / name
            if not path.exists():
                print(f"  [bg] missing {path}"); continue
            ids, X = load_feats(path, args.subsample_bg, args.seed)
            if X is None:
                continue
            label = DATASET_LABELS.get(Path(name).stem, Path(name).stem)
            bg_X_list.append(X); bg_groups += [label] * len(X); bg_ids += [str(i) for i in ids]
            print(f"  [bg] {name} -> '{label}': {len(X):,}")
        if not bg_X_list:
            sys.exit("ERROR: no background datasets loaded.")
        bg_X = np.vstack(bg_X_list)

    # ---- fit UMAP (or load from cache) ----
    if cache is not None and cache.exists():
        print(f"\nLoading UMAP coordinates from cache: {cache}")
        npz = np.load(cache, allow_pickle=True)
        bg_emb   = npz["bg_emb"]
        m_emb    = npz["m_emb"]
        bg_groups = npz["bg_groups"].tolist()
        bg_ids    = npz["bg_ids"].tolist()
        mids      = npz["mids"].tolist()
        mgroups   = npz["mgroups"].tolist()
        print(f"  bg points: {bg_emb.shape[0]:,}  MPNN variants: {m_emb.shape[0]:,}")
    else:
        from umap import UMAP
        print(f"\nFitting UMAP on {bg_X.shape[0]:,} background points "
              f"(n_neighbors={args.n_neighbors}, min_dist={args.min_dist})...")
        reducer = UMAP(n_components=2, random_state=args.seed,
                       n_neighbors=args.n_neighbors, min_dist=args.min_dist)
        bg_emb = reducer.fit_transform(bg_X)

        # ---- project MPNN variants into that space ----
        mids, mX = load_feats(args.rescue_embeddings)
        if mX is None:
            sys.exit("ERROR: rescue embeddings missing feature columns.")
        mdf = pl.read_csv(args.rescue_embeddings, ignore_errors=True)
        idcol = args.id_col if args.id_col in mdf.columns else mdf.columns[0]
        mids = mdf.filter(pl.all_horizontal(pl.col(FEATURE_COLS).is_not_null()))[idcol].to_list()
        mgroups = [mpnn_temp_group(i) for i in mids]
        n_bad = sum(g is None for g in mgroups)
        if n_bad:
            print(f"  WARNING: {n_bad} MPNN rows had no parseable temp= in '{idcol}' (labeled 'MPNN ?')")
            mgroups = [g or "MPNN ?" for g in mgroups]
        print(f"Projecting {len(mids):,} MPNN variants into the background layout...")
        m_emb = reducer.transform(mX)

        if cache is not None:
            np.savez(cache,
                     bg_emb=bg_emb, m_emb=m_emb,
                     bg_groups=np.array(bg_groups), bg_ids=np.array(bg_ids),
                     mids=np.array(mids), mgroups=np.array(mgroups))
            print(f"  UMAP cache saved: {cache}")

    # ---- load funnel-stage labels (Tier-1 / Tier-2 passers) ----
    import json, pandas as pd

    double_pass_ids = set()
    if args.doublefilter_csv.exists():
        dpdf = pd.read_csv(args.doublefilter_csv, low_memory=False)
        if "doublefilter_pass" in dpdf.columns and "seq_id" in dpdf.columns:
            double_pass_ids = set(dpdf.loc[dpdf["doublefilter_pass"] == True, "seq_id"].astype(str))  # noqa: E712
        print(f"  [funnel] double-filter passers: {len(double_pass_ids)}")

    tier1_pass_ids = set()
    if args.af2_merged_csv.exists():
        af2df = pd.read_csv(args.af2_merged_csv, low_memory=False)
        if "pass_af2_filters" in af2df.columns and "seq_id" in af2df.columns:
            tier1_pass_ids = set(af2df.loc[af2df["pass_af2_filters"] == True, "seq_id"].astype(str))  # noqa: E712
        print(f"  [funnel] Tier-1 passers: {len(tier1_pass_ids)}")
    else:
        print(f"  [funnel] WARNING: --af2-merged-csv not found ({args.af2_merged_csv}); "
              "Tier-1 (AF2) layer will be MISSING from the figure. Run 06 first or pass --af2-merged-csv.")

    tier2_pass_ids = set()
    if args.tier2_csv.exists():
        t2df = pd.read_csv(args.tier2_csv, low_memory=False)
        # Prefer 05b's authoritative pass_all_filters (BindCraft check_filters, which
        # also evaluates non-numeric filters like InterfaceAAs that a numeric re-derivation
        # cannot). Falling back to a local threshold sweep over-counts (it skips NaN/
        # composition filters) and disagrees with the 08 deliverable.
        if "pass_all_filters" in t2df.columns and "seq_id" in t2df.columns:
            tier2_pass_ids = set(t2df.loc[t2df["pass_all_filters"] == True, "seq_id"].astype(str))  # noqa: E712
        elif args.tier2_filters_json.exists():
            print("  [funnel] WARNING: pass_all_filters absent; re-deriving Tier-2 pass from "
                  "thresholds (approximate — may over-count vs 08). Re-run 05b to populate it.")
            filt = json.load(open(args.tier2_filters_json))
            def _passes(row):
                for k, v in filt.items():
                    if not isinstance(v, dict) or v.get("threshold") is None: continue
                    col = k if k.startswith("Average_") or k[0].isdigit() else f"Average_{k}"
                    if col not in row or pd.isna(row[col]): continue
                    if v.get("higher", True) and row[col] < v["threshold"]: return False
                    if not v.get("higher", True) and row[col] > v["threshold"]: return False
                return True
            t2df["_pass"] = t2df.apply(_passes, axis=1)
            if "seq_id" in t2df.columns:
                tier2_pass_ids = set(t2df.loc[t2df["_pass"], "seq_id"].astype(str))
        print(f"  [funnel] Tier-2 passers: {len(tier2_pass_ids)}")

    def funnel_stage(seq_id):
        s = str(seq_id)
        if s in tier2_pass_ids:   return "Tier-2 pass (all filters)"
        if s in tier1_pass_ids:   return "Tier-1 pass (AF2)"
        if s in double_pass_ids:  return "double-filter pass"
        return "not passed (failed tox/nat)"

    mstages = [funnel_stage(i) for i in mids]

    # parents with >=1 Tier-2 passer (for the productive-parents-only "final" figure).
    # seq_id provenance format is "<parentIdentifier>|temp=...|mpnn_sample=...".
    def parent_of(seq_id):
        return str(seq_id).split("|")[0]
    productive_parents = {parent_of(t) for t in tier2_pass_ids}

    # ---- shared palette / ordering (computed once; identical across both figures) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.collections import PathCollection
    from matplotlib.legend_handler import HandlerPathCollection

    # Build the same tab10 hex palette as PlotEmbeddingsPCA_UMAP.py:
    # sort by friendly label alphabetically, assign tab10 in that order.
    bg_labels = sorted(set(bg_groups))
    tab10 = plt.cm.tab10.colors
    shared_colors = {
        g: "#{:02x}{:02x}{:02x}".format(
            int(tab10[i % len(tab10)][0] * 255),
            int(tab10[i % len(tab10)][1] * 255),
            int(tab10[i % len(tab10)][2] * 255),
        )
        for i, g in enumerate(bg_labels)
    }

    # T=100.0 first => drawn first => sits UNDERNEATH the lower temps (incl. T=1.0);
    # also ensures the T=100.0 rung appears in the legend/palette.
    temp_order = ["T=100.0", "T=1.0", "T=0.7", "T=0.5", "T=0.3"]
    temp_cmap = cm.get_cmap("plasma_r")
    all_temp_groups = set(mgroups)  # full set so color assignment is stable across both figures
    present = [t for t in temp_order if t in all_temp_groups]
    present += sorted(g for g in all_temp_groups if g not in temp_order and g != "parent (control)")

    class _FixedHandler(HandlerPathCollection):
        def update_prop(self, legend_handle, orig_handle, legend):
            super().update_prop(legend_handle, orig_handle, legend)
            legend_handle.set_sizes([64])  # uniform 8pt marker in legend
            legend_handle.set_alpha(1.0)   # fully opaque in legend

    def render(m_emb_f, mgroups_f, mstages_f, mids_f, out_stem, subtitle):
        """Render both panels for a given (possibly filtered) set of MPNN variants."""
        mgroups_f = np.array(mgroups_f)
        mstages_f = np.array(mstages_f)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
        for ax in (ax1, ax2):
            ax.set_box_aspect(1)

        for ax in (ax1, ax2):
            for g in bg_labels:
                mask = np.array(bg_groups) == g
                kw = dict(label=g) if ax is ax1 else dict()
                ax.scatter(bg_emb[mask, 0], bg_emb[mask, 1], s=3, alpha=0.15,
                           color=shared_colors[g], zorder=1, linewidths=0, **kw)

        # LEFT: by temperature (present is drawn in order; T=100.0 first => bottom)
        for j, g in enumerate(present):
            mask = mgroups_f == g
            frac = j / max(1, len(present) - 1)
            ax1.scatter(m_emb_f[mask, 0], m_emb_f[mask, 1], s=10, alpha=0.85,
                        color=temp_cmap(frac), label=f"MPNN {g}", zorder=3, linewidths=0)
        if (mgroups_f == "parent (control)").any():
            mask = mgroups_f == "parent (control)"
            ax1.scatter(m_emb_f[mask, 0], m_emb_f[mask, 1], s=120, alpha=1.0, marker="*",
                        color="white", edgecolors="black", linewidths=0.6,
                        label="parent (control)", zorder=4)
        ax1.set_title("By temperature"); ax1.set_xlabel("UMAP-1"); ax1.set_ylabel("UMAP-2")

        # RIGHT: by funnel stage
        stage_styles = {
            "not passed (failed tox/nat)": dict(s=4,   alpha=0.20, color="#000000", zorder=2, marker="o",  linewidths=0),
            "double-filter pass":          dict(s=10,  alpha=0.55, color="#3dc0a4", zorder=3, marker="o",  linewidths=0),
            "Tier-1 pass (AF2)":           dict(s=22,  alpha=0.85, color="#73da20", zorder=4, marker="o",  linewidths=0),
            "Tier-2 pass (all filters)":   dict(s=80,  alpha=1.0,  color="#fffc4f", zorder=5, marker="*",
                                                edgecolors="black", linewidths=0.5),
        }
        for stage, kw in stage_styles.items():
            mask = mstages_f == stage
            if mask.any():
                ax2.scatter(m_emb_f[mask, 0], m_emb_f[mask, 1], label=stage, **kw)
        ax2.set_title("By funnel stage"); ax2.set_xlabel("UMAP-1"); ax2.set_ylabel("UMAP-2")

        _h = {PathCollection: _FixedHandler()}
        ax1.legend(handler_map=_h, fontsize=7, loc="best", framealpha=0.9)
        ax2.legend(handler_map=_h, fontsize=8, loc="best", framealpha=0.9)

        fig.suptitle(f"MPNN rescue variants projected onto background UMAP{subtitle}", fontsize=12)
        plt.tight_layout()
        out = args.out_dir / f"{out_stem}.png"
        plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
        print(f"Saved: {out}")

        if not args.no_interactive:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            fig_html = make_subplots(rows=1, cols=2,
                                     subplot_titles=("By temperature", "By funnel stage"),
                                     shared_xaxes=False)

            def _rgba(hex_color, alpha):
                h = hex_color.lstrip("#")
                r, g_, b_ = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                return f"rgba({r},{g_},{b_},{alpha})"

            # left panel: background + temperature groups
            for g in bg_labels:
                mask = np.array(bg_groups) == g
                fig_html.add_trace(go.Scattergl(
                    x=bg_emb[mask, 0], y=bg_emb[mask, 1], mode="markers",
                    marker=dict(size=3, color=_rgba(shared_colors[g], 0.15)),
                    name=g, legendgroup=f"bg_{g}", showlegend=True,
                    hovertemplate="%{customdata}<extra></extra>",
                    customdata=[str(bg_ids[j]) for j in np.where(mask)[0]],
                ), row=1, col=1)
            for j, g in enumerate(present):
                mask = mgroups_f == g
                frac = j / max(1, len(present) - 1)
                r, gb, b = temp_cmap(frac)[:3]
                faded = f"rgba({int(r*255)},{int(gb*255)},{int(b*255)},0.8)"
                fig_html.add_trace(go.Scattergl(
                    x=m_emb_f[mask, 0], y=m_emb_f[mask, 1], mode="markers",
                    marker=dict(size=6, color=faded, line=dict(width=0)),
                    name=f"MPNN {g}", legendgroup=f"temp_{g}", showlegend=True,
                    legendgrouptitle=None,
                    hovertemplate="%{customdata}<extra></extra>",
                    customdata=[str(mids_f[k]) for k in np.where(mask)[0]],
                ), row=1, col=1)

            # right panel: funnel stages
            stage_plotly = {
                "not passed (failed tox/nat)": dict(size=4,  color=_rgba("#000000", 0.25), symbol="circle"),
                "double-filter pass":          dict(size=6,  color=_rgba("#3dc0a4", 0.6),  symbol="circle"),
                "Tier-1 pass (AF2)":           dict(size=9,  color=_rgba("#73da20", 0.9),  symbol="circle"),
                "Tier-2 pass (all filters)":   dict(size=14, color="#fffc4f", symbol="star", line=dict(color="black", width=1)),
            }
            for stage, mk in stage_plotly.items():
                mask = mstages_f == stage
                if mask.any():
                    fig_html.add_trace(go.Scattergl(
                        x=m_emb_f[mask, 0], y=m_emb_f[mask, 1], mode="markers",
                        marker=dict(**mk), name=stage,
                        legendgroup=f"stage_{stage}", showlegend=True,
                        hovertemplate="%{customdata}<extra></extra>",
                        customdata=[str(mids_f[k]) for k in np.where(mask)[0]],
                    ), row=1, col=2)

            fig_html.update_layout(
                title=f"MPNN rescue variants projected onto background UMAP{subtitle} (hover for seq_id)",
                width=1400, height=700,
                legend=dict(itemsizing="constant", itemwidth=40, font=dict(size=12)))
            out_html = args.out_dir / f"{out_stem}.html"
            fig_html.write_html(str(out_html))
            print(f"Saved: {out_html}")

    # ---- figure 1: all variants (every parent) ----
    render(m_emb, mgroups, mstages, mids, "umap_rescue_funnel_temp_reverse", "")

    # ---- figure 2: only parents with >=1 Tier-2 passer (+ their parent control) ----
    if args.no_final_figure:
        print("  [final] --no-final-figure set; skipping productive-parents-only figure.")
    elif not productive_parents:
        print("  [final] no Tier-2 passers found; skipping productive-parents-only figure.")
    else:
        keep = np.array([parent_of(i) in productive_parents for i in mids])
        print(f"  [final] restricting to {len(productive_parents)} productive parent(s) "
              f"{sorted(productive_parents)}: {int(keep.sum()):,} / {len(mids):,} variants")
        render(m_emb[keep],
               [mgroups[i] for i in np.where(keep)[0]],
               [mstages[i] for i in np.where(keep)[0]],
               [mids[i] for i in np.where(keep)[0]],
               "umap_rescue_funnel_final",
               " — productive parents only")


if __name__ == "__main__":
    main()
