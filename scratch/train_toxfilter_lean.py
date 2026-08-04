#!/usr/bin/env python
"""
Lean ToxFilter trainer — exploratory rewrite of ToxNatFilterPipeline/01_train_toxfilter.py.

Same modelling contract, ~320 lines instead of 1175:
  cluster-grouped 5-fold CV
  -> stage 1: coarse grid over 6 model families (triage)
  -> stage 2: refined grid for the top-2 families
  -> winner = best row across both stages by --refit-metric (AP), Dummy excluded
  -> OOF scores via cross_val_predict on the same folds
  -> refit on full train, score test once
  -> lowest OOF threshold hitting each precision target + best-MCC threshold
  -> pickle bundle

Deliberately dropped (all reporting, no modelling impact): run manifests, plotnine
CM/PR/ROC plots, per-precision-target output trees, sentinel scoring, model-family
alias table, and the duplicated post-Platt sweep. OOF/test scores are written to CSV
so any of those plots can be regenerated downstream.

Defaults reproduce the canonical mfix0611 run (the one reported in the paper), i.e. the
flags orchestrate_seed_sensitivity.py passes to 01_train_toxfilter.py — NOT the stale
CONFIG block at the top of that script. Seed also selects the split directory, as in the
orchestrator.

Per seed/head, writes into <out>/seed_<S>/: cv_results_{h}.csv, thresholds_{h}.csv,
scores_{h}.csv, oof_scores_{h}.npy, toxfilter_{h}_pca{N}.pkl

Usage:
  python train_toxfilter_lean.py --head bc                       # one seed, bc head
  python train_toxfilter_lean.py --head both --seeds 5132026 5132027 5132028 5132029 5132030
  python train_toxfilter_lean.py --families SVM MLP --pca 100 200 300

CPU-only (sklearn/XGBoost). n_jobs is joblib process parallelism — no CUDA here.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, fbeta_score, make_scorer,
                             matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
P.add_argument("--seeds", nargs="+", type=int, default=[5132030],
               help="canonical mfix0611 seeds: 5132026 5132027 5132028 5132029 5132030")
P.add_argument("--splits-tmpl", default="/stor/home/dhc837/ToxFilter_data/splits_mfix0611_seed{seed}",
               help="split dir; '{seed}' is substituted per seed")
P.add_argument("--out", default="/home/dhc837/ToxicityFilter_mfix/scratch/toxfilter_lean")
P.add_argument("--head", default="bc", choices=["bc", "meta", "both"])
P.add_argument("--folds", type=int, default=5)
P.add_argument("--n-jobs", type=int, default=48)
P.add_argument("--pca", nargs="+", type=int, default=[20, 50, 100, 125, 200, 300])
P.add_argument("--families", nargs="+", default=None, help="subset of LR SVM RF XGB MLP Dummy")
P.add_argument("--refit-metric", default="ap", choices=["ap", "mcc", "f05", "recall_at_p70"])
P.add_argument("--precision-targets", nargs="+", type=float,
               default=[round(0.05 * i, 2) for i in range(1, 20)])   # 0.05 .. 0.95
P.add_argument("--min-support", type=int, default=20,
               help="min predicted positives for a threshold to count (kills tiny-n precision spikes)")
P.add_argument("--scale-after-pca", action="store_true", help="PCA -> StandardScaler -> clf for LR/SVM/MLP")
P.add_argument("--no-platt", action="store_true", help="keep SVM decision-function margins instead of refitting with probability=True")
A = P.parse_args()

A.pca = sorted(A.pca)
FEATS = [f"column_{i}" for i in range(960)]           # ESMC mean-pooled embedding dims
SEED = A.seeds[0]                                     # rebound per seed by the main loop below


def CV():
    return StratifiedGroupKFold(n_splits=A.folds, shuffle=True, random_state=SEED)


# ── scoring helpers ──────────────────────────────────────────────────────────
def pos_scores(est, X):
    """Positive-class score: P(toxic) if available, else the decision margin."""
    return est.predict_proba(X)[:, 1] if hasattr(est, "predict_proba") else est.decision_function(X)


def _pr_scan(y, s, min_support):
    """PR-curve points (ascending threshold) with at least `min_support` predicted positives."""
    if len(np.unique(y)) < 2:
        return np.array([]), np.array([]), np.array([])
    prec, rec, thr = precision_recall_curve(y, s, pos_label=1)
    n_pred = len(s) - np.searchsorted(np.sort(s), thr, side="left")   # |{s >= thr}|
    keep = n_pred >= min_support
    # precision/recall are len(thr)+1; the trailing (1, 0) point has no threshold
    return prec[:len(thr)][keep], rec[:len(thr)][keep], thr[keep]


def threshold_at_precision(y, s, target, min_support):
    """Lowest threshold reaching `target` precision, or nan if unreachable."""
    prec, _, thr = _pr_scan(y, s, min_support)
    hit = np.flatnonzero(prec >= target)
    return float(thr[hit[0]]) if len(hit) else float("nan")


def recall_at_precision(y, s, target=0.70, min_support=20):
    """Max recall among thresholds meeting `target` precision (0 if none)."""
    prec, rec, _ = _pr_scan(y, s, min_support)
    return float(rec[prec >= target].max()) if np.any(prec >= target) else 0.0


SCORING = {
    "ap": "average_precision",
    "mcc": make_scorer(matthews_corrcoef),
    "f05": make_scorer(fbeta_score, beta=0.5, pos_label=1),
    "recall_at_p70": make_scorer(recall_at_precision, min_support=A.min_support,
                                 response_method=("predict_proba", "decision_function")),
}


def metrics_at(y, s, t):
    p = (s >= t).astype(int)
    return {"precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "f05": fbeta_score(y, p, beta=0.5, zero_division=0),
            "mcc": matthews_corrcoef(y, p),
            "n_pred_toxic": int(p.sum())}


# ── model families: name -> (base pipeline, stage-1 coarse grid, stage-2 refined grid) ──
def build_families(spw, n_train):
    """`spw` = n_nontoxic/n_toxic for XGBoost (mirrors class_weight='balanced')."""
    def scaled(clf):                        # scale-sensitive: PCA centers but doesn't unit-scale
        steps = [("pca", PCA(random_state=SEED))]
        if A.scale_after_pca:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("clf", clf)])

    def plain(clf):
        return Pipeline([("pca", PCA(random_state=SEED)), ("clf", clf)])

    coarse_pca = [c for c in (60, 100, 300) if c in A.pca] or A.pca[:3]
    big = n_train > 10_000                  # metagenomic (~20k) vs bindcraft (~4.7k)
    n_est = [100, 200, 400, 800] if big else [100, 200, 400]
    hidden = [(64,), (128,), (256,), (64, 32), (128, 64)] + ([(256, 128), (128, 64, 32)] if big else [])
    svm_c = [.03, .1, .3, 1, 3, 10, 30, 100]

    fams = {
        "LR": (scaled(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
               {"pca__n_components": coarse_pca, "clf__C": [0.1, 1, 10]},
               {"pca__n_components": A.pca,
                "clf__C": [.001, .003, .01, .03, .1, .3, 1, 3, 10, 30, 100],
                "clf__solver": ["lbfgs", "liblinear"]}),

        "SVM": (scaled(SVC(class_weight="balanced", cache_size=2000, random_state=SEED)),
                [{"pca__n_components": coarse_pca, "clf__kernel": ["linear"], "clf__C": [0.1, 1, 10]},
                 {"pca__n_components": coarse_pca, "clf__kernel": ["rbf"], "clf__C": [1, 10, 100],
                  "clf__gamma": ["scale", 0.01]}],
                # PCA capped at 3 values in stage 2 — the full sweep is too slow on the meta head
                [{"pca__n_components": [100, 200, 300], "clf__kernel": ["linear"], "clf__C": svm_c},
                 {"pca__n_components": [100, 200, 300], "clf__kernel": ["rbf"], "clf__C": svm_c,
                  "clf__gamma": ["scale", "auto", .001, .003, .01, .03, .05]}]),

        "RF": (plain(RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=SEED)),
               {"pca__n_components": coarse_pca, "clf__n_estimators": [100, 300],
                "clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 2],
                "clf__max_features": ["sqrt"]},
               {"pca__n_components": A.pca, "clf__n_estimators": n_est,
                "clf__max_depth": [None, 5, 10, 15, 25], "clf__min_samples_split": [2, 3, 5, 8]}),

        "XGB": (plain(XGBClassifier(tree_method="hist", n_jobs=1, eval_metric="logloss",
                                    verbosity=0, scale_pos_weight=spw, random_state=SEED)),
                {"pca__n_components": coarse_pca, "clf__n_estimators": [100, 300],
                 "clf__max_depth": [3, 5], "clf__learning_rate": [0.03, 0.1],
                 "clf__min_child_weight": [1, 5],
                 "clf__subsample": [0.8], "clf__colsample_bytree": [0.8], "clf__reg_lambda": [1.0]},
                # colsample dropped in stage 2 — PCA features are already decorrelated
                {"pca__n_components": A.pca, "clf__n_estimators": n_est,
                 "clf__max_depth": [3, 5, 7], "clf__learning_rate": [0.05, 0.1, 0.2],
                 "clf__subsample": [0.7, 0.8, 1.0]}),

        "MLP": (scaled(MLPClassifier(max_iter=500, random_state=SEED)),
                {"pca__n_components": coarse_pca, "clf__hidden_layer_sizes": [(64,), (128,), (64, 32)],
                 "clf__alpha": [1e-4, 1e-3, 1e-2], "clf__learning_rate_init": [5e-4, 1e-3]},
                {"pca__n_components": A.pca, "clf__hidden_layer_sizes": hidden,
                 "clf__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
                 "clf__learning_rate_init": [5e-4, 1e-3, 3e-3]}),

        "Dummy": (plain(DummyClassifier(strategy="stratified", random_state=SEED)),
                  {"pca__n_components": coarse_pca[:1]}, None),   # floor only, never a winner
    }
    if A.families:
        want = {f.lower() for f in A.families}
        fams = {k: v for k, v in fams.items() if k.lower() in want}
        assert fams, "--families matched nothing; valid: LR SVM RF XGB MLP Dummy"
    return fams


# ── grid search ──────────────────────────────────────────────────────────────
def run_grid(grids, stage, X, y, groups):
    """Fit each family's grid; return (all cv_results_ rows, {(stage, name): base pipeline})."""
    rows, built = [], {}
    for name, (pipe, grid) in grids.items():
        gs = GridSearchCV(pipe, grid, cv=CV(), scoring=SCORING, refit=False,
                          n_jobs=A.n_jobs, verbose=1)
        gs.fit(X, y, groups=groups)
        df = pd.DataFrame(gs.cv_results_).assign(Model=name, stage=stage)
        rows.append(df)
        built[(stage, name)] = pipe
        print(f"  [{stage}] {name:6s} {len(df):4d} combos  best AP={df['mean_test_ap'].max():.3f}")
    return pd.concat(rows, ignore_index=True), built


def rank(cv):
    """Best-first by the refit metric, AP as tiebreak. Dummy is a reported floor, not a candidate."""
    return cv[cv["Model"] != "Dummy"].sort_values(
        [f"mean_test_{A.refit_metric}", "mean_test_ap"], ascending=False)


# ── per-head training ────────────────────────────────────────────────────────
def load_split(path):
    df = pl.read_csv(path)
    return (df.select(FEATS).to_numpy(), df["label"].to_numpy(),
            df["cluster_rep"].to_numpy(), df["ID"].to_list())


def train_head(head, d, out):
    short = {"bindcraft": "bc", "metagenomic": "meta"}[head]
    Xtr, ytr, gtr, _ = load_split(d / f"Train_{head}.csv")
    Xte, yte, gte, id_te = load_split(d / f"Test_{head}.csv")
    leak = set(gtr) & set(gte)
    assert not leak, f"{head}: {len(leak)} cluster_rep group(s) in both train and test — fix the splits"

    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    print(f"\n{'='*70}\n{head}: train {len(ytr):,} ({(ytr==1).sum():,} toxic, spw={spw:.2f})  "
          f"test {len(yte):,} ({(yte==1).sum():,} toxic)\n{'='*70}")

    fams = build_families(spw, len(ytr))
    cv1, built = run_grid({k: (p, g1) for k, (p, g1, _) in fams.items()}, "s1", Xtr, ytr, gtr)
    top2 = rank(cv1).drop_duplicates("Model").head(2)["Model"].tolist()
    print(f"  top-2 for stage 2: {top2}")

    cv2, built2 = run_grid({k: (fams[k][0], fams[k][2]) for k in top2}, "s2", Xtr, ytr, gtr)
    cv = pd.concat([cv1, cv2], ignore_index=True)
    cv.to_csv(out / f"cv_results_{short}.csv", index=False)

    best = rank(cv).iloc[0]
    model = clone({**built, **built2}[(best["stage"], best["Model"])]).set_params(**best["params"])
    n_pca = model.named_steps["pca"].n_components
    print(f"  winner: {best['Model']} ({best['stage']}) CV AP={best['mean_test_ap']:.3f} "
          f"MCC={best['mean_test_mcc']:.3f} n_pca={n_pca}\n          {best['params']}")

    # SVC margins aren't probabilities — refit the winner with Platt scaling by default
    if best["Model"] == "SVM" and not A.no_platt:
        model.set_params(clf__probability=True)
        print("  SVM winner -> refitting with probability=True (Platt)")

    method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
    print(f"  OOF cross_val_predict ({A.folds}-fold, method={method}, n_jobs={A.n_jobs}) ...")
    oof = cross_val_predict(clone(model), Xtr, ytr, cv=CV(), groups=gtr,
                            method=method, n_jobs=A.n_jobs)
    oof = oof[:, 1] if oof.ndim == 2 else oof
    fitted = clone(model).fit(Xtr, ytr)
    s_test = pos_scores(fitted, Xte)

    # thresholds are chosen on OOF only; test is scored once at those thresholds
    sweep = []
    for tgt in A.precision_targets:
        t = threshold_at_precision(ytr, oof, tgt, A.min_support)
        row = {"target_p": tgt, "threshold": t, "unreachable": bool(np.isnan(t))}
        if not np.isnan(t):
            row |= {f"oof_{k}": v for k, v in metrics_at(ytr, oof, t).items()}
            row |= {f"test_{k}": v for k, v in metrics_at(yte, s_test, t).items()}
            print(f"    P>={tgt:.0%} thr={t:.3f}  OOF p={row['oof_precision']:.3f} r={row['oof_recall']:.3f}"
                  f"  | test p={row['test_precision']:.3f} r={row['test_recall']:.3f} n={row['test_n_pred_toxic']}")
        else:
            print(f"    P>={tgt:.0%} UNREACHABLE (no threshold with n_pred >= {A.min_support})")
        sweep.append(row)
    pd.DataFrame(sweep).to_csv(out / f"thresholds_{short}.csv", index=False)

    # best-MCC OOF threshold (the operating point the meta head uses downstream)
    cand = np.unique(oof)
    mcc = np.array([matthews_corrcoef(ytr, (oof >= t).astype(int)) for t in cand])
    t_mcc = float(cand[mcc.argmax()])

    summary = {"oof_ap": average_precision_score(ytr, oof), "test_ap": average_precision_score(yte, s_test),
               "oof_auroc": roc_auc_score(ytr, oof), "test_auroc": roc_auc_score(yte, s_test),
               "mcc_threshold": t_mcc, "mcc_at_threshold": float(mcc.max())}
    print("  " + "  ".join(f"{k}={v:.3f}" for k, v in summary.items()))

    pd.DataFrame({"ID": id_te, "split": "test", "label": yte, "score": s_test}).to_csv(
        out / f"scores_{short}.csv", index=False)
    np.save(out / f"oof_scores_{short}.npy", np.column_stack([ytr, oof]))

    pkl = out / f"toxfilter_{short}_pca{n_pca}.pkl"
    with open(pkl, "wb") as f:
        pickle.dump({"pipeline": fitted,
                     "thresholds": {r["target_p"]: r["threshold"] for r in sweep},
                     "threshold": float("nan"),   # pick a key from `thresholds` at deploy time
                     "model_name": best["Model"], "best_params": best["params"],
                     "selected_stage": best["stage"], "trained_on": head, "n_pca": n_pca,
                     "score_method": method, "scaling_mode": "after_pca" if A.scale_after_pca else "none",
                     "refit_metric": A.refit_metric, "seed": SEED, **summary}, f)
    print(f"  saved {pkl}")


HEADS = {"bc": ["bindcraft"], "meta": ["metagenomic"], "both": ["bindcraft", "metagenomic"]}[A.head]

for SEED in A.seeds:                      # rebinds the global read by CV()/build_families()
    np.random.seed(SEED)
    splits = Path(A.splits_tmpl.format(seed=SEED))
    out = Path(A.out) / f"seed_{SEED}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'#'*70}\n# seed {SEED}   splits={splits}\n#   out={out}\n{'#'*70}")
    for h in HEADS:
        train_head(h, splits, out)
