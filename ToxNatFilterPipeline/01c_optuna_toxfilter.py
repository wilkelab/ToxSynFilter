"""
ToxNatFilterPipeline/01c_optuna_toxfilter.py

Bayesian (Optuna/TPE) hyperparameter exploration for the ToxFilter *BC head*.
THROWAWAY EXPLORATION / ROBUSTNESS script — a clean add-on that does NOT modify
01_train_toxfilter.py or any downstream consumer. Default target: seed 5132030.

Structure (Optuna analog of 01's two-stage GridSearchCV)
--------------------------------------------------------
  Stage 1  : one Optuna study PER FAMILY with the SAME trial budget each
             (logreg / svm_linear / svm_rbf / mlp / xgb) -> rank families by
             pooled out-of-fold (OOF) Average Precision -> take top-2.
  Stage 2  : larger study for EACH top-2 family, warm-started (enqueue_trial)
             with that family's Stage-1 best.
  Winner   : best OOF AP across ALL Stage 1+2 trials (matches 01's global
             Stage-1+2 selection).

Honesty / reporting
-------------------
  * Group-aware CV everywhere: StratifiedGroupKFold(5, shuffle, random_state=seed),
    groups=cluster_rep (the BindCraft sibling / cluster-leakage guard).
  * NESTED CV re-runs the ENTIRE Stage1->top2->Stage2 selection inside each outer
    fold, so the selection *procedure* is validated (guards against overfitting AP
    noise on the small toxic class).
  * Objective = pooled inner-OOF AP; also records recall@p70 and F0.5@p70 per trial.
    Secondary ranking tables (best AP / best recall@p70 / best F0.5) are emitted.
  * Held-out Test_bindcraft.csv is scored ONCE, compared to the mfix0611 grid winner
    with a PAIRED BOOTSTRAP CI on the test-AP difference.

Search space (per family; family is FIXED within a study)
---------------------------------------------------------
  pca          : categorical [40,60,80,100,150,200,300,400,500]  (stepped, not any-int)
  scaling      : {none, after_pca}  for LR/SVM/MLP   (SEARCHED — grid fixed 'none')
                 XGB always 'none' (trees are scale-invariant).
  class_weight : {balanced, None}   for LR/SVM       (SEARCHED — grid fixed 'balanced')
  logreg       : C log[1e-3,1e3], solver{lbfgs,liblinear}
  svm_linear   : C log[1e-3,1e3]                            (cache_size=500)
  svm_rbf      : C log[1e-3,1e3], gamma {scale} U log[1e-5,1e0]   (cache_size=500)
  mlp          : hidden{(64,),(128,),(256,),(64,32),(128,64)}, alpha log[1e-6,1e-1],
                 lr_init log[5e-5,5e-3]
  xgb          : n_estimators[100,600], max_depth[3,8], lr log[1e-2,3e-1],
                 subsample[0.6,1], colsample[0.6,1], min_child_weight[1,8],
                 scale_pos_weight = data_spw * [0.5,2]
NOTE: XGB runs on PCA features for apples-to-apples comparison; a poor XGB result
here is "bad under the PCA setup", not a global verdict on XGB.

Parallelism / safety (CPU only — NO CUDA here)
----------------------------------------------
Real CPU parallelism lives at the CV-FOLD layer, not the Optuna-trial layer.
Optuna's Study.optimize(n_jobs>1) uses a THREAD pool, which is GIL-bound for
CPU-bound sklearn fits (observed: ~1 core no matter how many threads). So:
  * Optuna stays sequential  (--n-jobs 1, default) — preserves clean TPE history.
  * Each trial's CV folds run across loky PROCESSES (--cv-jobs, default 5 = #folds)
    → real cores, GIL-free. Ceiling = inner-folds (5); ~3-4x wall-clock in practice.
  * Each fold worker is single-threaded (BLAS pinned to 1 via env vars set BEFORE
    numpy import; XGB n_jobs=1) so total load ~= cv_jobs cores. No oversubscription.
  * Do NOT set --n-jobs 48 --cv-jobs 5 (≈240 workers = oversubscription hell).
  * To use more cores: run several SEEDS as separate `&` processes, each --cv-jobs 5.
To stop a run, Ctrl-C / SIGTERM — do NOT kill -9.

Usage
-----
    # conservative dry run first (Optuna sequential; CV folds parallel)
    python 01c_optuna_toxfilter.py --stage1-trials 5 --stage2-trials 5 \
        --inner-stage1-trials 3 --inner-stage2-trials 5 --outer-folds 2 --cv-jobs 5
    # full run (held-out test scored ONCE)
    python 01c_optuna_toxfilter.py --cv-jobs 5
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]

# ── BLAS thread pinning MUST happen before numpy import ────────────────────────
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import psutil

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, fbeta_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import optuna

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==================== CONSTANTS ====================
N_EMBED_DIMS = 960
MIN_SUPPORT  = 20
PRIMARY_P    = 0.70
PREC_TARGETS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65,
                0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
PCA_CHOICES  = [40, 60, 80, 100, 150, 200, 300, 400, 500]
FAMILIES_ALL = ["logreg", "svm_linear", "svm_rbf", "mlp", "xgb"]
_MLP_HIDDEN  = {"64": (64,), "128": (128,), "256": (256,), "64_32": (64, 32), "128_64": (128, 64)}

_phys = psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
# CPU parallelism lives at the CV-fold layer (loky processes), NOT Optuna trials.
# Optuna's Study.optimize n_jobs uses THREADS -> GIL-bound for CPU sklearn (~1 core).
# So Optuna stays sequential by default; real cores come from --cv-jobs.
NJOBS_DEFAULT = 1

# ==================== CLI ====================
p = argparse.ArgumentParser(description="Optuna staged HPO for ToxFilter BC head.")
p.add_argument("--seed", type=int, default=5132030)
p.add_argument("--splits-dir", default=None, help="default: splits_mfix0611_seed{SEED}")
p.add_argument("--output-dir", default=None, help="default: outputs_optuna_{SEED}")
p.add_argument("--models-dir", default=None, help="default: models/optuna_{SEED}")
p.add_argument("--grid-bundle", default=None,
               help="default: the single .pkl in models/mfix0611/seed_{SEED}/AP-based_BC/")
p.add_argument("--families", nargs="+", default=FAMILIES_ALL, choices=FAMILIES_ALL)
p.add_argument("--stage1-trials", type=int, default=30, help="Trials per family (Stage 1 screen).")
p.add_argument("--stage2-trials", type=int, default=120, help="Trials per top-2 family (Stage 2).")
p.add_argument("--inner-stage1-trials", type=int, default=15, help="Nested-CV Stage 1 trials/family.")
p.add_argument("--inner-stage2-trials", type=int, default=40, help="Nested-CV Stage 2 trials/family.")
p.add_argument("--outer-folds", type=int, default=5)
p.add_argument("--inner-folds", type=int, default=5)
p.add_argument("--n-jobs", type=int, default=NJOBS_DEFAULT,
               help="Concurrent Optuna trials (THREAD pool; GIL-bound for CPU sklearn). "
                    "Keep at 1; use --cv-jobs for real CPU parallelism.")
p.add_argument("--cv-jobs", type=int, default=5,
               help="Parallel CV folds inside each trial (loky processes = real cores). "
                    "Capped by --inner-folds (5). This is the CPU-parallelism knob.")
p.add_argument("--bootstrap", type=int, default=2000)
p.add_argument("--skip-nested", action="store_true")
p.add_argument("--skip-full", action="store_true")
args = p.parse_args()

SEED       = args.seed
SPLITS_DIR = Path(args.splits_dir or f"/stor/home/dhc837/ToxFilter_data/splits_mfix0611_seed{SEED}")
OUTPUT_DIR = Path(args.output_dir or (Path(__file__).resolve().parent / f"outputs_optuna_{SEED}"))
MODELS_DIR = Path(args.models_dir or fstr(_REPO / "models/optuna_{SEED}"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS       = args.n_jobs
CV_JOBS      = args.cv_jobs
FEATURE_COLS = [f"column_{i}" for i in range(N_EMBED_DIMS)]

# Oversubscription guard: concurrent Optuna trials x parallel CV folds must not blow
# past the physical cores (each fold worker already runs BLAS/XGB single-threaded).
if N_JOBS * CV_JOBS > _phys:
    print(f"[warn] n_jobs({N_JOBS}) x cv_jobs({CV_JOBS}) = {N_JOBS*CV_JOBS} > "
          f"{_phys} physical cores — risk of oversubscription. Prefer --n-jobs 1.")


def resolve_grid_bundle():
    if args.grid_bundle:
        return args.grid_bundle
    d = fstr(_REPO / "models/mfix0611/seed_{SEED}/AP-based_BC")
    hits = sorted(glob.glob(os.path.join(d, "*.pkl")))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly 1 grid bundle in {d}, found {len(hits)}: {hits}")
    return hits[0]


GRID_BUNDLE = resolve_grid_bundle()
print(f"[config] seed={SEED}  splits={SPLITS_DIR}")
print(f"[config] grid_bundle={GRID_BUNDLE}")
print(f"[config] physical_cores={_phys}  optuna_n_jobs={N_JOBS}  cv_jobs={CV_JOBS} "
      f"(real CPU parallelism = CV folds)  BLAS_threads=1")
print(f"[config] families={args.families}  stage1/family={args.stage1_trials}  "
      f"stage2/top2={args.stage2_trials}")


# ── Data + scorer helpers (mirror 01_train_toxfilter.py) ──────────────────────
def load_split(path):
    import polars as pl
    df     = pl.read_csv(path)
    X      = df.select(FEATURE_COLS).to_numpy()
    y      = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    return df, X, y, groups


def _positive_scores(y_score):
    s = np.asarray(y_score)
    return s[:, 1] if s.ndim == 2 else s


def score_response_method(estimator):
    if hasattr(estimator, "predict_proba"):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    raise AttributeError("Estimator must expose predict_proba or decision_function.")


def estimator_scores(estimator, X):
    return _positive_scores(getattr(estimator, score_response_method(estimator))(X))


def threshold_for_precision(y_true, scores, target_precision, min_support=MIN_SUPPORT):
    """Lowest score threshold reaching target precision with >= min_support positives."""
    precision, _, thresholds = precision_recall_curve(y_true, scores, pos_label=1)
    for i, thr in enumerate(thresholds):
        if int((scores >= thr).sum()) < min_support:
            continue
        if precision[i] >= target_precision:
            return float(thr)
    return float("nan")


def metrics_at_threshold(y_true, scores, thr):
    if np.isnan(thr):
        return {"precision": float("nan"), "recall": float("nan"), "f05": float("nan")}
    pred = (scores >= thr).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall":    recall_score(y_true, pred, zero_division=0),
        "f05":       fbeta_score(y_true, pred, beta=0.5, pos_label=1, zero_division=0),
    }


def oof_scores_for(pipeline, X, y, groups, n_folds):
    """Pooled OOF scores via group-aware CV (matches 01's cross_val_score_vector).

    CPU parallelism lives here: the n_folds fits run across CV_JOBS loky processes
    (real cores, GIL-free). Each fold worker is itself single-threaded (BLAS pinned,
    XGB n_jobs=1), so total load ~= CV_JOBS cores. Capped by n_folds.
    """
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    method = score_response_method(pipeline)
    raw = cross_val_predict(pipeline, X, y, cv=cv, groups=groups, method=method, n_jobs=CV_JOBS)
    return _positive_scores(raw)


# ── Search space -> pipeline (family fixed within a study) ────────────────────
def suggest_params(trial, family):
    pr = {"pca": trial.suggest_categorical("pca", PCA_CHOICES)}
    if family != "xgb":
        pr["scaling"] = trial.suggest_categorical("scaling", ["none", "after_pca"])
    if family == "logreg":
        pr["C"] = trial.suggest_float("C", 1e-3, 1e3, log=True)
        pr["solver"] = trial.suggest_categorical("solver", ["lbfgs", "liblinear"])
        pr["class_weight"] = trial.suggest_categorical("class_weight", ["balanced", "none"])
    elif family == "svm_linear":
        pr["C"] = trial.suggest_float("C", 1e-3, 1e3, log=True)
        pr["class_weight"] = trial.suggest_categorical("class_weight", ["balanced", "none"])
    elif family == "svm_rbf":
        pr["C"] = trial.suggest_float("C", 1e-3, 1e3, log=True)
        pr["gamma_mode"] = trial.suggest_categorical("gamma_mode", ["scale", "value"])
        if pr["gamma_mode"] == "value":
            pr["gamma"] = trial.suggest_float("gamma", 1e-5, 1e0, log=True)
        pr["class_weight"] = trial.suggest_categorical("class_weight", ["balanced", "none"])
    elif family == "mlp":
        pr["hidden"] = trial.suggest_categorical("hidden", list(_MLP_HIDDEN))
        pr["alpha"] = trial.suggest_float("alpha", 1e-6, 1e-1, log=True)
        pr["lr"] = trial.suggest_float("lr", 5e-5, 5e-3, log=True)
    elif family == "xgb":
        pr["n_estimators"] = trial.suggest_int("n_estimators", 100, 600)
        pr["max_depth"] = trial.suggest_int("max_depth", 3, 8)
        pr["learning_rate"] = trial.suggest_float("learning_rate", 1e-2, 3e-1, log=True)
        pr["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        pr["colsample"] = trial.suggest_float("colsample", 0.6, 1.0)
        pr["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 8)
        pr["spw_mult"] = trial.suggest_float("spw_mult", 0.5, 2.0)
    return pr


def build_clf(family, pr, spw):
    cw = None if pr.get("class_weight") == "none" else "balanced"
    if family == "logreg":
        return LogisticRegression(max_iter=2000, random_state=SEED,
                                  C=pr["C"], solver=pr["solver"], class_weight=cw)
    if family == "svm_linear":
        return SVC(kernel="linear", probability=False, random_state=SEED, cache_size=500,
                   C=pr["C"], class_weight=cw)
    if family == "svm_rbf":
        gamma = "scale" if pr["gamma_mode"] == "scale" else pr["gamma"]
        return SVC(kernel="rbf", probability=False, random_state=SEED, cache_size=500,
                   gamma=gamma, C=pr["C"], class_weight=cw)
    if family == "mlp":
        return MLPClassifier(max_iter=500, random_state=SEED, early_stopping=False,
                             hidden_layer_sizes=_MLP_HIDDEN[pr["hidden"]],
                             alpha=pr["alpha"], learning_rate_init=pr["lr"])
    if family == "xgb":
        return XGBClassifier(tree_method="hist", n_jobs=1, random_state=SEED,
                             eval_metric="logloss", verbosity=0,
                             n_estimators=pr["n_estimators"], max_depth=pr["max_depth"],
                             learning_rate=pr["learning_rate"], subsample=pr["subsample"],
                             colsample_bytree=pr["colsample"], min_child_weight=pr["min_child_weight"],
                             scale_pos_weight=spw * pr["spw_mult"])
    raise ValueError(family)


def build_pipeline(family, pr, spw):
    steps = [("pca", PCA(n_components=pr["pca"], random_state=SEED))]
    if family != "xgb" and pr.get("scaling") == "after_pca":
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", build_clf(family, pr, spw)))
    return Pipeline(steps)


# ── Optuna study per family ───────────────────────────────────────────────────
def make_objective(family, X, y, groups, spw, n_folds, failures):
    def objective(trial):
        pr = suggest_params(trial, family)
        try:
            oof = oof_scores_for(build_pipeline(family, pr, spw), X, y, groups, n_folds)
        except ValueError as e:                         # invalid hyperparameter combo -> skip
            failures.append({"family": family, "params": json.dumps(pr), "error": repr(e)})
            return 0.0
        # (unexpected exceptions intentionally propagate so real bugs surface)
        ap  = average_precision_score(y, oof, pos_label=1)
        thr = threshold_for_precision(y, oof, PRIMARY_P)
        m   = metrics_at_threshold(y, oof, thr)
        trial.set_user_attr("recall_at_p70", m["recall"])
        trial.set_user_attr("f05_at_p70", m["f05"])
        trial.set_user_attr("prec_at_p70", m["precision"])
        return float(ap)
    return objective


def run_family_study(family, X, y, groups, spw, n_trials, n_folds, name, failures, enqueue=None):
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
        study_name=name,
    )
    if enqueue:
        study.enqueue_trial(enqueue)
    study.optimize(make_objective(family, X, y, groups, spw, n_folds, failures),
                   n_trials=n_trials, n_jobs=N_JOBS, show_progress_bar=False)
    return study


def _collect(study, family, stage, rows):
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None:
            rows.append({
                "family": family, "stage": stage, "oof_ap": float(t.value),
                "recall_at_p70": t.user_attrs.get("recall_at_p70", float("nan")),
                "f05_at_p70": t.user_attrs.get("f05_at_p70", float("nan")),
                "scaling": t.params.get("scaling", "none"),
                "params_json": json.dumps(t.params),
            })


def run_selection(X, y, groups, spw, s1_trials, s2_trials, n_folds, tag, failures):
    """Full Stage1 (per-family screen) -> top-2 -> Stage2 selection. Returns winner + trials_df."""
    rows = []
    fam_best = {}
    for fam in args.families:
        st = run_family_study(fam, X, y, groups, spw, s1_trials, n_folds, f"{tag}_s1_{fam}", failures)
        _collect(st, fam, 1, rows)
        if st.best_trial is not None and st.best_value is not None:
            fam_best[fam] = (float(st.best_value), dict(st.best_params))
    if not fam_best:
        raise RuntimeError(f"[{tag}] all Stage-1 families failed; see failed_trials.")
    ranked = sorted(fam_best.items(), key=lambda kv: kv[1][0], reverse=True)
    top2 = [f for f, _ in ranked[:2]]
    print(f"  [{tag}] Stage-1 family AP: " +
          "  ".join(f"{f}={v[0]:.3f}" for f, v in ranked) + f"  -> top2={top2}")
    for fam in top2:
        st = run_family_study(fam, X, y, groups, spw, s2_trials, n_folds, f"{tag}_s2_{fam}",
                              failures, enqueue=fam_best[fam][1])
        _collect(st, fam, 2, rows)
    trials_df = pd.DataFrame(rows)
    win = trials_df.loc[trials_df["oof_ap"].idxmax()]
    winner = {"family": win["family"], "params": json.loads(win["params_json"]),
              "oof_ap": float(win["oof_ap"])}
    return winner, trials_df, top2


# ── Load data ─────────────────────────────────────────────────────────────────
_, X_train, y_train, g_train = load_split(SPLITS_DIR / "Train_bindcraft.csv")
_, X_test,  y_test,  g_test  = load_split(SPLITS_DIR / "Test_bindcraft.csv")

overlap = set(g_train) & set(g_test)
if overlap:
    raise ValueError(f"cluster_rep leakage: {len(overlap)} group(s) in both Train and Test "
                     f"(e.g. {sorted(overlap)[:5]}). Fix the split generation.")

n_tox = int((y_train == 1).sum()); n_non = int((y_train == 0).sum())
SPW   = n_non / n_tox if n_tox > 0 else 1.0
print(f"[data] Train: {len(y_train):,} ({n_non:,} nontoxic / {n_tox:,} toxic)  spw={SPW:.2f}")
print(f"[data] Test:  {len(y_test):,} "
      f"({int((y_test==0).sum()):,} nontoxic / {int((y_test==1).sum()):,} toxic)")


# ── 1. Nested CV (validates the whole selection procedure) ────────────────────
def run_nested_cv(failures):
    print(f"\n{'='*64}\nNESTED CV ({args.outer_folds} outer folds; "
          f"inner s1={args.inner_stage1_trials}/fam, s2={args.inner_stage2_trials}/top2)\n{'='*64}")
    outer = StratifiedGroupKFold(n_splits=args.outer_folds, shuffle=True, random_state=SEED)
    rows = []
    for k, (tr, te) in enumerate(outer.split(X_train, y_train, groups=g_train), 1):
        Xtr, ytr, gtr = X_train[tr], y_train[tr], g_train[tr]
        Xte, yte      = X_train[te], y_train[te]
        spw_k = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
        winner, _, _ = run_selection(Xtr, ytr, gtr, spw_k,
                                     args.inner_stage1_trials, args.inner_stage2_trials,
                                     args.inner_folds, f"nested{k}", failures)
        pipe   = build_pipeline(winner["family"], winner["params"], spw_k)
        oof_tr = oof_scores_for(clone(pipe), Xtr, ytr, gtr, args.inner_folds)  # honest p70 threshold
        thr    = threshold_for_precision(ytr, oof_tr, PRIMARY_P)
        pipe.fit(Xtr, ytr)
        s_te = estimator_scores(pipe, Xte)
        m    = metrics_at_threshold(yte, s_te, thr)
        row = {"outer_fold": k, "family": winner["family"], "inner_oof_ap": winner["oof_ap"],
               "outer_test_ap": float(average_precision_score(yte, s_te, pos_label=1)),
               "outer_test_recall_at_p70": m["recall"], "outer_test_f05_at_p70": m["f05"],
               "outer_test_prec_at_p70": m["precision"], "p70_threshold": thr,
               "params": json.dumps(winner["params"])}
        rows.append(row)
        print(f"  fold {k}: {row['family']:11s}  inner_oof_AP={row['inner_oof_ap']:.3f}  "
              f"outer_test_AP={row['outer_test_ap']:.3f}  rec@p70={m['recall']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "nested_cv_summary.csv", index=False)
    aps = df["outer_test_ap"].to_numpy()
    print(f"\n  Nested outer-test AP: mean={aps.mean():.3f}  std={aps.std(ddof=1):.3f}  "
          f"min={aps.min():.3f}  max={aps.max():.3f}")
    print(f"  Saved: {OUTPUT_DIR/'nested_cv_summary.csv'}")
    return df


# ── 2. Full run + held-out test + grid comparison (runs ONCE) ─────────────────
def _eval_candidate(family, params, spw):
    """Refit a candidate on full train, score test once; return (pipe, scores, metrics)."""
    pipe = build_pipeline(family, params, spw)
    oof  = oof_scores_for(clone(pipe), X_train, y_train, g_train, args.inner_folds)
    thr  = threshold_for_precision(y_train, oof, PRIMARY_P)
    pipe.fit(X_train, y_train)
    s    = estimator_scores(pipe, X_test)
    m    = metrics_at_threshold(y_test, s, thr)
    return pipe, oof, s, {
        "test_ap": float(average_precision_score(y_test, s, pos_label=1)),
        "test_auc": float(roc_auc_score(y_test, s)),
        "test_recall_at_p70": m["recall"], "test_f05_at_p70": m["f05"],
        "test_prec_at_p70": m["precision"], "p70_threshold": thr,
    }


def bootstrap_ap_diff(y, s_opt, s_grid, B, seed):
    rng = np.random.default_rng(seed)
    n = len(y); y = np.asarray(y)
    diffs, ap_o, ap_g = [], [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        a_o = average_precision_score(y[idx], s_opt[idx], pos_label=1)
        a_g = average_precision_score(y[idx], s_grid[idx], pos_label=1)
        diffs.append(a_o - a_g); ap_o.append(a_o); ap_g.append(a_g)
    diffs = np.array(diffs)
    return {"diff_mean": float(diffs.mean()),
            "diff_lo95": float(np.percentile(diffs, 2.5)),
            "diff_hi95": float(np.percentile(diffs, 97.5)),
            "frac_diff_gt0": float((diffs > 0).mean()),
            "boot_ap_optuna_mean": float(np.mean(ap_o)),
            "boot_ap_grid_mean": float(np.mean(ap_g))}


def run_full(failures):
    print(f"\n{'='*64}\nFULL RUN  (Stage1 {args.stage1_trials}/fam -> top2 -> "
          f"Stage2 {args.stage2_trials}/fam)\n{'='*64}")
    winner, trials_df, top2 = run_selection(
        X_train, y_train, g_train, SPW, args.stage1_trials, args.stage2_trials,
        args.inner_folds, "full", failures)
    trials_df.to_csv(OUTPUT_DIR / "trials.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR/'trials.csv'}  ({len(trials_df)} completed trials)")

    # ── secondary ranking tables: best AP / recall@p70 / F0.5 ─────────────────
    sec_specs = {"best_ap": "oof_ap", "best_recall_p70": "recall_at_p70", "best_f05_p70": "f05_at_p70"}
    sec_rows = []
    for label, col in sec_specs.items():
        r = trials_df.loc[trials_df[col].idxmax()]
        fam, prm = r["family"], json.loads(r["params_json"])
        _, _, _, tm = _eval_candidate(fam, prm, SPW)
        sec_rows.append({"ranking": label, "family": fam,
                         "oof_ap": float(r["oof_ap"]), "oof_recall_at_p70": float(r["recall_at_p70"]),
                         "oof_f05_at_p70": float(r["f05_at_p70"]), **tm,
                         "params": r["params_json"]})
    agree = len({row["params"] for row in sec_rows}) == 1
    for row in sec_rows:
        row["all_three_agree"] = agree
    pd.DataFrame(sec_rows).to_csv(OUTPUT_DIR / "secondary_rankings.csv", index=False)
    print(f"  Secondary rankings (best-AP / recall@p70 / F0.5) agree: {agree}")
    print(f"  Saved: {OUTPUT_DIR/'secondary_rankings.csv'}")

    # ── primary deployable candidate = best OOF AP ────────────────────────────
    pipe, oof, s_test, tm = _eval_candidate(winner["family"], winner["params"], SPW)
    thresholds = {pt: threshold_for_precision(y_train, oof, pt) for pt in PREC_TARGETS}
    score_method = score_response_method(pipe)
    print(f"  Optuna winner: family={winner['family']}  scaling={winner['params'].get('scaling','none')}  "
          f"OOF_AP={winner['oof_ap']:.3f}  Test_AP={tm['test_ap']:.3f}  "
          f"Test rec@p70={tm['test_recall_at_p70']:.3f}")

    # ── grid winner comparison on the SAME test split ─────────────────────────
    with open(GRID_BUNDLE, "rb") as f:
        grid = pickle.load(f)
    s_grid  = estimator_scores(grid["pipeline"], X_test)
    grid_ap = float(average_precision_score(y_test, s_grid, pos_label=1))
    boot = bootstrap_ap_diff(y_test, s_test, s_grid, args.bootstrap, SEED)

    comp = {
        "optuna_family": winner["family"], "optuna_params": json.dumps(winner["params"]),
        "optuna_oof_ap": winner["oof_ap"], "optuna_test_ap": tm["test_ap"],
        "optuna_test_auc": tm["test_auc"], "optuna_test_recall_at_p70": tm["test_recall_at_p70"],
        "optuna_test_f05_at_p70": tm["test_f05_at_p70"],
        "grid_model": grid.get("model_name"), "grid_best_params": str(grid.get("best_params")),
        "grid_test_ap": grid_ap, "test_ap_diff_point": tm["test_ap"] - grid_ap,
        **{f"bootstrap_{k}": v for k, v in boot.items()},
        "n_test": int(len(y_test)), "n_test_toxic": int((y_test == 1).sum()),
    }
    verdict = ("Optuna BEATS grid (95% CI excludes 0)" if boot["diff_lo95"] > 0
               else "Grid BEATS optuna (95% CI excludes 0)" if boot["diff_hi95"] < 0
               else "NO significant difference (95% CI includes 0)")
    comp["verdict"] = verdict
    pd.DataFrame([comp]).to_csv(OUTPUT_DIR / "final_comparison.csv", index=False)
    print(f"\n  GRID ({comp['grid_model']}): Test_AP={grid_ap:.3f}")
    print(f"  OPTUNA: Test_AP={tm['test_ap']:.3f}  diff={comp['test_ap_diff_point']:+.3f}  "
          f"bootstrap 95% CI=[{boot['diff_lo95']:+.3f}, {boot['diff_hi95']:+.3f}]  "
          f"P(diff>0)={boot['frac_diff_gt0']:.2f}")
    print(f"  VERDICT: {verdict}")
    print(f"  Saved: {OUTPUT_DIR/'final_comparison.csv'}")

    # ── deployable bundle (01's schema) ───────────────────────────────────────
    n_pca = winner["params"]["pca"]
    bundle = {
        "pipeline": pipe, "thresholds": thresholds, "threshold": float("nan"),
        "model_name": f"optuna_{winner['family']}", "best_params": json.dumps(winner["params"]),
        "selected_stage": "optuna_staged", "trained_on": "bindcraft", "n_pca": int(n_pca),
        "scaling_mode": winner["params"].get("scaling", "none"), "score_method": score_method,
        "svm_probability": False, "platt_applied": False, "meta_mcc_threshold": None,
        "seed": SEED, "precision_targets": PREC_TARGETS, "refit_metric": "ap",
        "selection_metric": "ap", "option": "OPTUNA",
    }
    pkl_path = MODELS_DIR / f"toxfilter_bc_pca{n_pca}_optuna.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  Saved bundle: {pkl_path}")

    _safe(lambda: _plot_curves(s_test, s_grid, tm["test_ap"], grid_ap), "curve plots")
    _safe(lambda: _plot_optuna(trials_df), "optuna plots")
    return comp


# ── Plotting (best-effort; pandas passed directly to plotnine) ────────────────
def _safe(fn, what):
    try:
        fn()
    except Exception as e:                              # noqa: BLE001 — plots are non-fatal
        print(f"  [warn] {what} skipped: {e}")


def _plot_curves(s_opt, s_grid, ap_opt, ap_grid):
    import plotnine as pln
    rows = []
    for label, s in [(f"Optuna (AP={ap_opt:.3f})", s_opt), (f"Grid (AP={ap_grid:.3f})", s_grid)]:
        pr_p, pr_r, _ = precision_recall_curve(y_test, s, pos_label=1)
        rows += [{"recall": float(r), "precision": float(pp), "curve": label} for pp, r in zip(pr_p, pr_r)]
    (pln.ggplot(pd.DataFrame(rows), pln.aes("recall", "precision", color="curve"))
     + pln.geom_line(size=1) + pln.xlim(0, 1) + pln.ylim(0, 1)
     + pln.labs(title=f"Test PR — Optuna vs Grid (BC, seed {SEED})", x="Recall", y="Precision", color="")
     + pln.theme_bw() + pln.theme(figure_size=(6, 4))
     ).save(OUTPUT_DIR / "pr_optuna_vs_grid.png", dpi=300, verbose=False)
    rr = []
    for label, s in [("Optuna", s_opt), ("Grid", s_grid)]:
        fpr, tpr, _ = roc_curve(y_test, s, pos_label=1)
        rr += [{"fpr": float(a), "tpr": float(b), "curve": f"{label} (AUC={roc_auc_score(y_test, s):.3f})"}
               for a, b in zip(fpr, tpr)]
    (pln.ggplot(pd.DataFrame(rr), pln.aes("fpr", "tpr", color="curve"))
     + pln.geom_line(size=1) + pln.geom_abline(intercept=0, slope=1, linetype="dashed", color="#CCCCCC")
     + pln.xlim(0, 1) + pln.ylim(0, 1)
     + pln.labs(title=f"Test ROC — Optuna vs Grid (BC, seed {SEED})",
                x="False positive rate", y="True positive rate", color="")
     + pln.theme_bw() + pln.theme(figure_size=(6, 4))
     ).save(OUTPUT_DIR / "roc_optuna_vs_grid.png", dpi=300, verbose=False)


def _plot_optuna(trials_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for fam, sub in trials_df.groupby("family"):
        ax.scatter(sub.index, sub["oof_ap"], s=10, label=fam)
    ax.set_xlabel("trial (collection order)"); ax.set_ylabel("OOF AP")
    ax.set_title(f"Optuna trials by family (BC, seed {SEED})"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "optuna_trials_by_family.png", dpi=150); plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    failures = []
    manifest = {"timestamp": datetime.now().isoformat(timespec="seconds"), "seed": SEED,
                "splits_dir": str(SPLITS_DIR), "grid_bundle": GRID_BUNDLE, "n_jobs": N_JOBS,
                "physical_cores": _phys, "spw": SPW, "args": vars(args)}
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    if not args.skip_nested:
        run_nested_cv(failures)
    if not args.skip_full:
        run_full(failures)

    pd.DataFrame(failures).to_csv(OUTPUT_DIR / "failed_trials.csv", index=False)
    print(f"\n  Failed trials: {len(failures)} (see failed_trials.csv)")
    print(f"\n{'='*64}\nDONE. Outputs: {OUTPUT_DIR}\nModels: {MODELS_DIR}\n{'='*64}")


if __name__ == "__main__":
    main()
