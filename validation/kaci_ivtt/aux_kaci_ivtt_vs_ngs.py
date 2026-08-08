"""
validation/kaci_ivtt/aux_kaci_ivtt_vs_ngs.py

Compares Kaci's IVTT toxicity call against the GSAF NGS depletion phenotype for the
same protein. Two independent experimental measurements, no model involved.

Named aux_, not 04d_, and writing to ToxNatFilterPipeline/outputs/ rather than to a
per-seed outputs_model_training_0611/seed_<S>/ directory, because neither is true here:
this is not a step in the 04 prediction family, and nothing it computes depends on a
seed or on a trained model. Every number below comes from the two experiments.

  IVTT toxicity   : cell-free translation readout, yes/no, from the Kaci sheet
  GSAF NGS        : in-vivo pooled growth-depletion, DESeq2 log2FC + padj
                    label = 1 (toxic) iff padj < 0.05 AND log2FC < -1
                    (same rule as 00_consolidate_data.py:126-131)

Pairing is two-stage and requires EXACT protein identity:
  1. exact ID match against the DESeq2 ID column
  2. exact translated-protein match against reference7kLib.fa / reference30kLib.fna
     (BC translated with the prepended ATG, metagenomic as-is; mirrors
     00_consolidate_data.py find_and_translate)

Kaci sequences are cleaned for matching only (whitespace stripped, truncated at the
first stop codon). This does NOT touch the embeddings used by 04c.

Usage:
    python validation/kaci_ivtt/aux_kaci_ivtt_vs_ngs.py
    python validation/kaci_ivtt/aux_kaci_ivtt_vs_ngs.py --keep-conflicts
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as pln
from Bio import SeqIO
from Bio.Seq import Seq
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
_REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(_REPO))

from colors import TOXIC, NONTOXIC, GENERATED, NATURAL       # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402
from data_paths import GSAF_REF_7K, GSAF_REF_30K  # noqa: E402

# ==================== CONFIGURATION ====================

SHEET_CSV = str(_REPO / "validation/kaci_ivtt/Kaci_ivtt_tox.csv")
DESEQ_BC = str(_REPO / "data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv")
DESEQ_META = str(_REPO / "data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv")
FASTA_BC = str(GSAF_REF_7K)
FASTA_META = str(GSAF_REF_30K)
OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs/KACI_IVTT_vs_NGS")

# label thresholds — keep in sync with 00_consolidate_data.py
BASEMEAN_MIN = 5
PADJ_THRESHOLD = 0.05
L2FC_THRESHOLD = -1.0

ID_COL = "ID"
SEQ_COL = "Sequence"
LABEL_COL = "IVTT toxicity"

# pIF1245 carries an internal '*' at the exact junction where its 7 sibling constructs
# (pIF1240-1247) have an uninterrupted AAAEENSGGGG... linker, so the stop is almost
# certainly a data-entry error and the true construct length is ambiguous. Excluded
# rather than guessed. See also gA253, whose sheet entry was missing its AAAEENLIGRW
# tag; corrected in the source CSV, and it no longer matches any 7k library entry
# (0/7334 reference entries contain AAAEEN) so it now falls out as unmatched.
DROP_IDS = ["pIF1245"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", default=SHEET_CSV)
    p.add_argument("--deseq-bc", default=DESEQ_BC)
    p.add_argument("--deseq-meta", default=DESEQ_META)
    p.add_argument("--fasta-bc", default=FASTA_BC)
    p.add_argument("--fasta-meta", default=FASTA_META)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--drop-ids", nargs="*", default=DROP_IDS,
                   help="IDs excluded before pairing (default: %(default)s).")
    p.add_argument("--keep-conflicts", action="store_true",
                   help="Keep Kaci rows whose cleaned sequence is duplicated with "
                        "contradictory IVTT calls (default: drop them).")
    return p.parse_args()


def load_kaci(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.rename(columns={c: c.strip() for c in df.columns})
    df["seq_clean"] = (df[SEQ_COL].str.replace(r"\s+", "", regex=True)
                       .str.upper().str.split("*").str[0])
    df["ivtt_yes"] = (df[LABEL_COL].str.strip().str.lower() == "yes").astype(int)
    return df


def load_deseq(deseq_csv, fasta_path, force_prepend_m, source):
    """DESeq2 stats + translated protein, labelled by the standard rule."""
    d = pd.read_csv(deseq_csv)
    before = len(d)
    d = d[d["baseMean"] >= BASEMEAN_MIN].copy()
    print(f"  {source}: {before:,} -> {len(d):,} rows after baseMean >= {BASEMEAN_MIN}")

    index = {}
    for rec in SeqIO.parse(fasta_path, "fasta"):
        dna = ("ATG" if force_prepend_m else "") + str(rec.seq).upper()
        try:
            prot = str(Seq(dna).translate(to_stop=True))
        except Exception:
            prot = None
        if prot:
            index[rec.id] = prot
    print(f"  {source}: translated {len(index):,} FASTA records")

    d["prot"] = d["ID"].map(index)
    d = d.dropna(subset=["prot"])
    d["label"] = ((d["padj"] < PADJ_THRESHOLD) &
                  (d["log2FoldChange"] < L2FC_THRESHOLD)).astype(int)
    d["source"] = source
    return d


def pair(kaci, deseq):
    """Exact ID match, then exact protein match. Returns one row per Kaci entry."""
    by_id = deseq.set_index("ID")
    prot_map = {}
    for rid, prot in zip(deseq["ID"], deseq["prot"]):
        prot_map.setdefault(prot, []).append(rid)

    rows = []
    for _, r in kaci.iterrows():
        hit_id = r[ID_COL] if r[ID_COL] in by_id.index else None
        # BC translations carry the prepended Met, so also try "M" + cleaned sequence
        cands = prot_map.get(r["seq_clean"], []) + prot_map.get("M" + r["seq_clean"], [])
        hit_seq = cands[0] if cands else None
        match = hit_id or hit_seq

        rec = {"ID": r[ID_COL], "ivtt_toxicity": r[LABEL_COL], "ivtt_yes": r["ivtt_yes"],
               "seq_len": len(r["seq_clean"]),
               "match_by": "id" if hit_id else ("sequence" if hit_seq else "none"),
               "deseq_ID": match}
        if match is not None:
            g = by_id.loc[match]
            rec.update(label=int(g["label"]), log2FC=float(g["log2FoldChange"]),
                       padj=float(g["padj"]), baseMean=float(g["baseMean"]),
                       source=g["source"])
        rows.append(rec)
    return pd.DataFrame(rows)


def drop_conflicts(paired):
    """Remove Kaci entries whose cleaned sequence maps to a DESeq2 record already
    claimed by another Kaci entry carrying the OPPOSITE IVTT call."""
    p = paired[paired["match_by"] != "none"]
    drop = set()
    for did, g in p.groupby("deseq_ID"):
        if g["ivtt_yes"].nunique() > 1:
            drop |= set(g["ID"])
            print(f"  CONFLICT on {did}: "
                  + ", ".join(f"{r.ID}={r.ivtt_toxicity}" for r in g.itertuples()))
    return drop


def contingency_stats(p):
    ct = pd.crosstab(p["label"], p["ivtt_toxicity"]).reindex(
        index=[0, 1], columns=["no", "yes"], fill_value=0)
    t = ct.values
    odds, p_fisher = stats.fisher_exact(t)
    tn, fp, fn, tp = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
    yes = p.loc[p["ivtt_yes"] == 1, "log2FC"]
    no = p.loc[p["ivtt_yes"] == 0, "log2FC"]
    u, p_mwu = stats.mannwhitneyu(no, yes, alternative="two-sided")
    return ct, {
        "n": int(len(p)),
        "NGS_nontox_IVTT_no": int(tn), "NGS_nontox_IVTT_yes": int(fp),
        "NGS_tox_IVTT_no": int(fn), "NGS_tox_IVTT_yes": int(tp),
        "odds_ratio": float(odds), "fisher_p": float(p_fisher),
        "phi": float(stats.pearsonr(p["label"], p["ivtt_yes"])[0]),
        "phi_p": float(stats.pearsonr(p["label"], p["ivtt_yes"])[1]),
        "median_log2FC_ivtt_yes": float(yes.median()),
        "median_log2FC_ivtt_no": float(no.median()),
        "mannwhitney_p": float(p_mwu),
        "auroc_log2FC": float(u / (len(yes) * len(no))),
        "frac_IVTT_yes_caught_by_NGS": float(tp / (fp + tp)) if (fp + tp) else np.nan,
        "frac_NGS_tox_that_are_IVTT_yes": float(tp / (fn + tp)) if (fn + tp) else np.nan,
    }


def make_scatter(p):
    """log2FC vs -log10(padj) volcano, shaped by IVTT call, with the label gates drawn."""
    d = p.copy()
    d["neglog10_padj"] = -np.log10(d["padj"].clip(lower=1e-300))
    d["IVTT toxicity"] = pd.Categorical(d["ivtt_toxicity"], categories=["no", "yes"])
    return (
        pln.ggplot(d, pln.aes(x="log2FC", y="neglog10_padj",
                              color="IVTT toxicity", shape="source"))
        + pln.geom_vline(xintercept=L2FC_THRESHOLD, linetype="dashed", color="grey")
        + pln.geom_hline(yintercept=-np.log10(PADJ_THRESHOLD), linetype="dashed",
                         color="grey")
        + pln.geom_point(size=2.2, alpha=0.85)
        + pln.scale_color_manual(values={"no": NONTOXIC, "yes": TOXIC})
        + pln.scale_shape_manual(values={"bindcraft": "o", "metagenomic": "^"})
        + pln.labs(x="NGS log2 fold change (M1 vs M2)",
                   y="-log10 adjusted p-value",
                   color="IVTT toxicity", shape="Library")
        + pln.theme_bw()
        + paper_theme()
        + panel_box()
    )


def panel_box():
    """Closed box around the panel + inward-pointing tick marks."""
    return pln.theme(
        panel_border=pln.element_rect(color="black", fill="none", size=0.6),
        axis_ticks_major_x=pln.element_line(color="black", size=0.6),
        axis_ticks_major_y=pln.element_line(color="black", size=0.6),
        axis_ticks_direction="in",
        axis_ticks_length_major=4,
    )


def sig_stars(pv):
    """Significance stars, same thresholds as 04_predict_leah.py:338-344."""
    if not np.isfinite(pv):
        return "n.s."
    for thr, s in ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (5e-2, "*")):
        if pv < thr:
            return s
    return "n.s."


def make_strip(p, p_val):
    """log2FC distribution split by IVTT call, points jittered over a boxplot,
    with a significance bracket carrying the two-sided Mann-Whitney p."""
    d = p.copy()
    counts = d["ivtt_toxicity"].value_counts()
    d["x"] = d["ivtt_toxicity"].map(lambda v: f"{v}\n(n={counts[v]:,})")
    order = [f"{v}\n(n={counts[v]:,})" for v in ["no", "yes"] if v in counts]
    d["x"] = pd.Categorical(d["x"], categories=order, ordered=True)

    lo, hi = d["log2FC"].min(), d["log2FC"].max()
    span = hi - lo
    bar_y = hi + 0.08 * span
    tick = 0.025 * span
    bracket = pd.DataFrame({
        "x":    [1.0, 1.0, 2.0],
        "xend": [2.0, 1.0, 2.0],
        "y":    [bar_y, bar_y, bar_y],
        "yend": [bar_y, bar_y - tick, bar_y - tick],
    })
    stars = sig_stars(p_val)
    p_txt = f"p = {p_val:.3f}" if p_val >= 1e-3 else f"p = {p_val:.1e}"

    return (
        pln.ggplot(d, pln.aes(x="x", y="log2FC", fill="ivtt_toxicity"))
        + pln.geom_hline(yintercept=L2FC_THRESHOLD, linetype="dashed", color="grey")
        + pln.geom_boxplot(width=0.5, outlier_alpha=0, alpha=0.5)
        + pln.geom_jitter(width=0.14, height=0, size=1.6, alpha=0.7)
        + pln.scale_fill_manual(values={"no": NONTOXIC, "yes": TOXIC}, guide=None)
        + pln.geom_segment(pln.aes(x="x", xend="xend", y="y", yend="yend"),
                           data=bracket, inherit_aes=False, size=0.5)
        + pln.annotate("text", x=1.5, y=bar_y + 0.05 * span, label=stars, size=12)
        + pln.annotate("text", x=1.5, y=bar_y + 0.15 * span, label=p_txt, size=9)
        + pln.expand_limits(y=bar_y + 0.24 * span)
        + pln.labs(x="IVTT toxicity", y="NGS log2 fold change")
        + pln.theme_bw()
        + paper_theme()
        + panel_box()
    )


def make_mosaic(ct):
    """2x2 count grid of NGS label vs IVTT call."""
    d = ct.reset_index().melt(id_vars="label", var_name="ivtt", value_name="count")
    d["NGS label"] = d["label"].map({0: "nontoxic", 1: "toxic"})
    total = d["count"].sum()
    d["pct"] = 100 * d["count"] / total
    d["lab"] = d.apply(lambda r: f"{int(r['count'])}\n({r['pct']:.1f}%)", axis=1)
    d["text_color"] = np.where(d["pct"] > 50, "white", "black")
    return (
        pln.ggplot(d, pln.aes(x="ivtt", y="NGS label", fill="count"))
        + pln.geom_tile(color="white", size=1.5)
        + pln.geom_text(pln.aes(label="lab", color="text_color"), size=13)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap("YlOrRd")
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(x="IVTT toxicity", y="GSAF NGS depletion label", fill="Count")
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + paper_theme()
        + pln.theme(axis_title=pln.element_text(size=15),
                    axis_text=pln.element_text(size=13),
                    legend_title=pln.element_text(size=12),
                    legend_text=pln.element_text(size=11))
    )


def main():
    args = parse_args()
    out = Path(args.output_dir)
    os.makedirs(out, exist_ok=True)

    kaci = load_kaci(args.sheet)
    if args.drop_ids:
        before = len(kaci)
        kaci = kaci[~kaci[ID_COL].isin(args.drop_ids)]
        print(f"--drop-ids removed {before - len(kaci)} row(s): {args.drop_ids}")
    print(f"Kaci sheet: {len(kaci)} rows "
          f"({int(kaci.ivtt_yes.sum())} IVTT-toxic / "
          f"{int((kaci.ivtt_yes == 0).sum())} IVTT-nontoxic)")

    print("\nLoading DESeq2 + reference libraries ...")
    deseq = pd.concat([
        load_deseq(args.deseq_bc, args.fasta_bc, True, "bindcraft"),
        load_deseq(args.deseq_meta, args.fasta_meta, False, "metagenomic"),
    ], ignore_index=True)

    paired = pair(kaci, deseq)
    print("\nPairing:", paired["match_by"].value_counts().to_dict())

    conflicts = drop_conflicts(paired)
    if conflicts and not args.keep_conflicts:
        paired = paired[~paired["ID"].isin(conflicts)]
        print(f"  dropped {len(conflicts)} conflicting row(s): {sorted(conflicts)}")
    elif conflicts:
        print(f"  --keep-conflicts: retaining {sorted(conflicts)}")

    paired.to_csv(out / "kaci_ivtt_vs_ngs_paired.csv", index=False)

    p = paired[paired["match_by"] != "none"].copy()
    print(f"\nPaired n = {len(p)}  ({p['source'].value_counts().to_dict()})")
    print(f"Unmatched n = {(paired['match_by'] == 'none').sum()} "
          "(not present in either GSAF library)")

    ct, m = contingency_stats(p)
    print("\n2x2 (rows = NGS label, cols = IVTT toxicity):")
    print(ct)
    print("\n--- stats ---")
    for k, v in m.items():
        print(f"  {k:32s} {v}")

    pd.DataFrame([m]).to_csv(out / "association_stats.csv", index=False)
    ct.to_csv(out / "contingency_2x2.csv")

    save_plotnine(make_scatter(p), str(out / "volcano_by_ivtt"), width_in=6.0, aspect=0.72)
    save_plotnine(make_strip(p, m["mannwhitney_p"]), str(out / "log2FC_by_ivtt"),
                  width_in=4.5, aspect=0.85)
    # 13 pt cell text calibrated to the 6 in canvas, as in 04_predict_leah.py:568
    save_plotnine(make_mosaic(ct), str(out / "contingency_ivtt_vs_ngs"),
                  width_in=6.0, aspect=0.82)
    print(f"\nOutputs -> {out}")


if __name__ == "__main__":
    main()
