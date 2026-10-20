#!/usr/bin/env python3
"""NatFilter: plain argmax vs relaxed ratio-0.2, side by side, on every figure-relevant dataset.

Read-only with respect to the pipeline. Loads cached 960-d ESMC embeddings plus the five
shipped ``natfilter_pca20.pkl`` bundles, derives BOTH decision rules from ONE proba matrix,
and writes deltas into its own output directory. Touches no shipped prediction tree, figure,
or tracked table.

Why both rules off one matrix: the rescue run-1 embedding cache does not reproduce its stored
predictions (up to 1.9e-2 rel-L2), so a "relaxed now vs stored argmax" delta would be
confounded with embedding drift. Scoring both rules on the same freshly computed proba matrix
isolates the rule effect.

CPU only -- sklearn SVC.predict_proba on 20 PCs. No torch, no GPU, no joblib fan-out.

Usage:
    .venv/bin/python tools/natfilter_rule_sensitivity.py --list
    .venv/bin/python tools/natfilter_rule_sensitivity.py --only testsplits --limit 2000
    .venv/bin/python tools/natfilter_rule_sensitivity.py            # full sweep
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _find_repo_root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError("repo root not found (needs data_paths.py + colors.py)")


_REPO = _find_repo_root()
sys.path.insert(0, str(_REPO))
from data_paths import DATA_ROOT  # noqa: E402

# Honour $TOXFILTER_DATA_ROOT via data_paths rather than hardcoding a lab path: this
# script's output dir is a named bundle artifact (docs/VERIFY_BUNDLE.md:175), so it has
# to run from a released bundle.
DATA = DATA_ROOT
SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
OUT = _REPO / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity"

# Class indices are asserted against each bundle's own `classes` list before use.
BC, META, UNIREF = 0, 1, 2
RATIO = 0.2          # the operating point; the 0.15 pickled in the bundles is a dead fossil

# --------------------------------------------------------------------------------------
# the two rules
# --------------------------------------------------------------------------------------


def both_rules(proba, base_pred):
    """Return (base_pred, relaxed_pred, meta_vs_bc_ratio) under the RETIRED meta-only rule.

    This is deliberately NOT the canonical rule. ``toxsynfilter.apply_nat_ratio`` takes the
    ratio over metagenomic OR uniref and no longer offers a metagenomic-only arm; the
    numerator below is metagenomic alone, which is what produced the shipped
    ``outputs_03_thresh_p75`` tree. It is kept here so ``verify_against_shipped`` can still
    check that tree, and because the consumers of this script's tables re-derive the
    canonical rule themselves from the stored ``p_bc``/``p_meta``/``p_uniref`` columns.

    IMPORTANT -- the pipeline uses a MIXED BASIS and we must reproduce it: the base class
    comes from ``clf.predict``, which for a multiclass SVC is one-vs-one decision-function
    voting, while the ratio comes from ``predict_proba`` (Platt-scaled). sklearn documents
    that these two can disagree, so using ``proba.argmax(1)`` as the base does NOT reproduce
    the shipped trees (measured: ~1.2% of rows differ). Always pass ``clf.predict(...)``.
    """
    ratio = proba[:, META] / (proba[:, META] + proba[:, BC] + 1e-12)
    relaxed = np.where((base_pred == BC) & (ratio >= RATIO), META, base_pred)
    return base_pred, relaxed, ratio


def _selfcheck():
    """The override must be monotone: it can only ever admit MORE sequences as natural."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1.0, 1.0, 1.0], size=50_000)
    # an INDEPENDENT base, to prove monotonicity does not rely on base == proba.argmax
    base = rng.integers(0, 3, size=50_000)
    a, r, ratio = both_rules(p, base)
    assert np.all((a != BC) <= (r != BC)), "relaxed natural-pass must be a superset of the base"
    assert np.array_equal(r[a != BC], a[a != BC]), "relaxed must not alter non-bindcraft calls"
    assert np.all(np.isin(r[a == BC], [BC, META])), "bindcraft rows may only stay or become meta"
    fired = (a == BC) & (ratio >= RATIO)
    assert np.array_equal(r != a, fired), "override must fire exactly when ratio >= threshold"
    # a pass under the base rule can never be lost; the PI question rests on exactly this
    assert (r != BC).sum() >= (a != BC).sum()
    print("selfcheck: override is monotone and fires exactly on ratio >= %.2f  [OK]" % RATIO)


# --------------------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------------------
# `per_seed` pairs each seed with its OWN split file (the test splits differ per seed).
# everything else is one fixed file scored by all five bundles.

DATASETS = [
    dict(key="testsplits", id_col="ID", feeds="Fig 3d CM, Fig 3e funnel (VERIFICATION: both rules already shipped)",
         per_seed=str(DATA / "splits_mfix0611_seed{seed}/Test_combined.csv"),
         keep=["ID", "sequence", "label", "source_class"]),

    dict(key="gsaf_bindcraft", id_col="ID", feeds="Fig 5 rescue parents (06_filter unanimous_nat_bindcraft) -- DECIDES T01A1470",
         paths=[("train", DATA / "splits_mfix0611_seed5132026/Train_bindcraft.csv"),
                ("test", DATA / "splits_mfix0611_seed5132026/Test_bindcraft.csv")],
         keep=["ID", "sequence", "label"]),

    dict(key="joint_untested", id_col="design_id", feeds="Fig 4b CM, supp untested_score_dist, order list + untested panels (05)",
         paths=[("bindcraft", DATA / "joint_untested_csvs_BC_BG_RF3/bindcraft_joint_embeddings.csv"),
                ("boltzgen", DATA / "joint_untested_csvs_BC_BG_RF3/boltzgen_joint_embeddings.csv"),
                ("rfdiffusion3", DATA / "joint_untested_csvs_BC_BG_RF3/rfdiffusion3_joint_embeddings.csv")],
         keep=["design_id", "sequence"]),

    dict(key="leah_cart", id_col="global_id", feeds="Fig 4e recovery, supp NatFilter-alone CAR-T enrichment",
         paths=[("mpnn", DATA / "12k_esmc_embeddings_mpnn.csv"),
                ("no_mpnn", DATA / "12k_esmc_embeddings_no_mpnn.csv")],
         keep=["global_id", "sequence", "leah_12k_detected", "mpnn_used"]),

    dict(key="rescue", id_col="seq_id", feeds="Fig 5b UMAP, Fig 5c stage-04 gate (AF2 stage NOT recomputable)",
         paths=[("T10_combined", DATA / "bindcraft_rescue_mfix_T10/combined_final/combined_embeddings.csv"),
                ("T100_nofix", DATA / "bindcraft_rescue_mfix_T100_nofix/mpnn_variants/mpnn_variants_embeddings.csv"),
                ("T01A1011", DATA / "bindcraft_rescue_mfix_T01A1011/combined_summary/combined_embeddings.csv"),
                ("run1", DATA / "bindcraft_rescue_mfix/mpnn_variants/mpnn_variants_embeddings.csv")],
         keep=["seq_id"]),
]


def load_bundle(seed):
    with open(_REPO / f"models/mfix0611/seed_{seed}/natfilter_pca20.pkl", "rb") as fh:
        b = pickle.load(fh)
    # never assume index order -- assert it against the bundle's own record
    assert b["classes"] == ["bindcraft", "metagenomic", "uniref"], b["classes"]
    assert b["bc_idx"] == BC and b["meta_idx"] == META
    assert list(b["clf"].classes_) == [BC, META, UNIREF], b["clf"].classes_
    return b


def load_X(path, keep, id_col, limit=None):
    """Read a cached-embedding CSV -> (metadata frame, 960-d float64 matrix)."""
    head = pd.read_csv(path, nrows=0)
    emb = [c for c in head.columns if c.startswith("column_")]
    if len(emb) != 960:
        raise RuntimeError(f"{path}: expected 960 embedding cols, found {len(emb)}")
    cols = [c for c in keep if c in head.columns] + emb
    df = pd.read_csv(path, usecols=cols, nrows=limit)
    X = df[emb].to_numpy(dtype=np.float64)
    meta = df.drop(columns=emb).copy()
    if id_col not in meta.columns:
        raise RuntimeError(f"{path}: id column {id_col!r} missing")
    return meta, X


def score(ds, limit=None):
    """Score one dataset under both rules for all five seeds. Returns a tidy long frame."""
    rows = []
    jobs = ([(s, Path(ds["per_seed"].format(seed=s)), f"seed{s}") for s in SEEDS]
            if "per_seed" in ds else
            [(s, p, tag) for tag, p in ds["paths"] for s in SEEDS])
    # group by file so each CSV is read once, not five times
    by_file = {}
    for seed, path, tag in jobs:
        by_file.setdefault((path, tag), []).append(seed)

    for (path, tag), seeds in by_file.items():
        t0 = time.time()
        meta, X = load_X(path, ds["keep"], ds["id_col"], limit)
        print(f"  [{ds['key']}/{tag}] {len(meta):,} rows loaded in {time.time()-t0:.1f}s", flush=True)
        for seed in seeds:
            b = load_bundle(seed)
            t1 = time.time()
            Z = b["pca"].transform(X)
            base = b["clf"].predict(Z)              # OvO voting, NOT proba.argmax
            proba = b["clf"].predict_proba(Z)       # Platt-scaled, ratio source only
            a, r, ratio = both_rules(proba, base)
            # the pipeline's own mixed-basis disagreement rate, reported as a diagnostic
            n_disagree = int((proba.argmax(1) != base).sum())
            print(f"      seed {seed}: scored in {time.time()-t1:.1f}s  "
                  f"natpass base={int((a != BC).sum()):,} relaxed={int((r != BC).sum()):,} "
                  f"flipped={int((a != r).sum()):,}  "
                  f"[predict vs proba.argmax disagree: {n_disagree:,}]", flush=True)
            rows.append(pd.DataFrame({
                "dataset": ds["key"], "tag": tag, "seed": seed,
                "id": meta[ds["id_col"]].to_numpy(),
                "pred_base": a, "pred_relaxed": r,
                "natpass_base": a != BC, "natpass_relaxed": r != BC,
                "ratio_meta_vs_bc": ratio,
                "proba_argmax": proba.argmax(1),
                "p_bc": proba[:, BC], "p_meta": proba[:, META], "p_uniref": proba[:, UNIREF],
            }))
    return pd.concat(rows, ignore_index=True)


def per_id(long):
    """Collapse to one row per (dataset, tag, id) with the seed-vote counts the gates use."""
    g = long.groupby(["dataset", "tag", "id"], sort=False)
    out = g.agg(
        n_seeds=("seed", "nunique"),
        n_natpass_base=("natpass_base", "sum"),
        n_natpass_relaxed=("natpass_relaxed", "sum"),
        mean_ratio=("ratio_meta_vs_bc", "mean"),
        max_ratio=("ratio_meta_vs_bc", "max"),
    ).reset_index()
    # the two unanimity gates that actually appear in the pipeline
    out["unanimous_natural_base"] = out.n_natpass_base == out.n_seeds
    out["unanimous_natural_relaxed"] = out.n_natpass_relaxed == out.n_seeds
    # 06_filter's EXCLUSION gate: all seeds call bindcraft
    out["unanimous_bindcraft_base"] = out.n_natpass_base == 0
    out["unanimous_bindcraft_relaxed"] = out.n_natpass_relaxed == 0
    out["gate_changed"] = (
        (out.unanimous_natural_base != out.unanimous_natural_relaxed)
        | (out.unanimous_bindcraft_base != out.unanimous_bindcraft_relaxed)
    )
    return out


def summarize(long, ids):
    rows = []
    for (d, tag, seed), g in long.groupby(["dataset", "tag", "seed"], sort=False):
        rows.append(dict(dataset=d, tag=tag, seed=seed, n=len(g),
                         natpass_base=int(g.natpass_base.sum()),
                         natpass_relaxed=int(g.natpass_relaxed.sum()),
                         flipped=int((g.pred_base != g.pred_relaxed).sum()),
                         pct_natpass_base=100 * g.natpass_base.mean(),
                         pct_natpass_relaxed=100 * g.natpass_relaxed.mean()))
    per_seed = pd.DataFrame(rows)
    rows = []
    for (d, tag), g in ids.groupby(["dataset", "tag"], sort=False):
        rows.append(dict(dataset=d, tag=tag, n_ids=len(g),
                         unan_natural_base=int(g.unanimous_natural_base.sum()),
                         unan_natural_relaxed=int(g.unanimous_natural_relaxed.sum()),
                         unan_bindcraft_base=int(g.unanimous_bindcraft_base.sum()),
                         unan_bindcraft_relaxed=int(g.unanimous_bindcraft_relaxed.sum()),
                         ids_whose_gate_changed=int(g.gate_changed.sum())))
    return per_seed, pd.DataFrame(rows)


def watchlist():
    """The wet-lab IDs whose selection justification is on the line."""
    wl = {}
    for name, rel in [
        ("monoculture_panel", "validation/monoculture/monoculture_order_panel.csv"),
        ("untested_design_panel", "validation/monoculture/untested_design_panel.csv"),
        ("meta_order_panel", "validation/monoculture/meta_order_panel.csv"),
        ("leah_panel_v2", "validation/monoculture/leah_panel_v2.csv"),
    ]:
        p = _REPO / rel
        if not p.exists():
            continue
        df = pd.read_csv(p)
        # resolve the id column BY NAME -- these panels put `method`/`question` first
        cand = [c for c in ("ID", "design_id", "seq_id", "global_id", "id") if c in df.columns]
        if not cand:
            print(f"  watchlist: no id column in {rel} (cols={list(df.columns)[:6]})", file=sys.stderr)
            continue
        for v in df[cand[0]].astype(str):
            wl[v] = name
    for v in ("T01A1470", "T01A1011", "T06A1103", "T02A0195"):
        wl.setdefault(v, "named_pick")
    return wl


def verify_against_shipped(long):
    """The correctness gate: testsplits must reproduce BOTH shipped trees exactly."""
    base = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611"
    rows = []
    sub = long[long.dataset == "testsplits"]
    for seed in sorted(sub.seed.unique()):
        mine = sub[sub.seed == seed]
        for tree, col in [("outputs_03_DoubleFilter_inference_p75", "pred_base"),
                          ("outputs_03_thresh_p75", "pred_relaxed")]:
            f = base / f"seed_{seed}/{tree}/test_combined_all_predictions.csv"
            if not f.exists():
                rows.append(dict(seed=seed, tree=tree, status="shipped tree MISSING"))
                continue
            ship = pd.read_csv(f, usecols=["ID", "pred_nat"])
            m = mine[["id", col]].rename(columns={"id": "ID"}).merge(ship, on="ID", how="inner")
            n_match = int((m[col] == m.pred_nat).sum())
            rows.append(dict(seed=seed, tree=tree, n_compared=len(m), n_match=n_match,
                             status="EXACT" if n_match == len(m) and len(m) else "MISMATCH"))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="dataset keys to run (default: all)")
    ap.add_argument("--limit", type=int, help="rows per file, for timing a batch")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for d in DATASETS:
            n = len(d.get("paths", [])) or len(SEEDS)
            print(f"  {d['key']:16s} {n} file(s)  <- {d['feeds']}")
        return 0

    _selfcheck()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [d for d in DATASETS if not a.only or d["key"] in a.only]
    if not todo:
        print(f"no dataset matched {a.only}; see --list", file=sys.stderr)
        return 2

    wl = watchlist()
    all_ids, all_seed, all_tag = [], [], []
    for ds in todo:
        print(f"\n=== {ds['key']}  <- {ds['feeds']}", flush=True)
        long = score(ds, a.limit)
        ids = per_id(long)
        s_seed, s_tag = summarize(long, ids)
        long.to_csv(out / f"{ds['key']}_per_seed.csv.gz", index=False, compression="gzip")
        ids.to_csv(out / f"{ds['key']}_per_id.csv.gz", index=False, compression="gzip")
        all_ids.append(ids); all_seed.append(s_seed); all_tag.append(s_tag)
        print(s_seed.to_string(index=False), flush=True)
        if ds["key"] == "testsplits" and not a.limit:
            v = verify_against_shipped(long)
            v.to_csv(out / "VERIFICATION_vs_shipped_trees.csv", index=False)
            print("\n--- verification vs shipped trees ---")
            print(v.to_string(index=False), flush=True)

    ids = pd.concat(all_ids, ignore_index=True)
    pd.concat(all_seed, ignore_index=True).to_csv(out / "summary_per_seed.csv", index=False)
    pd.concat(all_tag, ignore_index=True).to_csv(out / "summary_per_dataset.csv", index=False)

    # per-ID verdict for the wet-lab picks
    hit = ids[ids.id.astype(str).isin(wl)].copy()
    if len(hit):
        hit["watchlist"] = hit.id.astype(str).map(wl)
        hit.to_csv(out / "WATCHLIST_wetlab_ids.csv", index=False)
        print(f"\n--- watchlist: {len(hit)} rows, "
              f"{int(hit.gate_changed.sum())} whose unanimity gate CHANGES ---")
        print(hit[["watchlist", "dataset", "tag", "id", "n_seeds", "n_natpass_base",
                   "n_natpass_relaxed", "max_ratio", "gate_changed"]].to_string(index=False),
              flush=True)
    print(f"\nwrote -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
