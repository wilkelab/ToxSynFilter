"""Shared ToxSynFilter model-bundle helpers and the NatFilter decision rule.

The training, inference, figure and tools layers all import this. It deliberately depends on
nothing else in the repo -- pickle, pathlib and numpy only -- so any stage can import it
without pulling in a downstream pipeline.
"""

import pickle
import sys
from pathlib import Path

import numpy as np

# This module sits at the repo root, so its own directory IS the root.
REPO_ROOT = Path(__file__).resolve().parent

MODELS_ROOT_DEFAULT = REPO_ROOT / "models" / "mfix0611"
N_EMBED_DIMS = 960
NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
BC_IDX, META_IDX, UNIREF_IDX = 0, 1, 2
BC_PRECISION_TARGET_DEFAULT = 0.75

SEED_DIRS = {
    "5132026":  ("seed_5132026/AP-based_BC", "seed_5132026"),
    "5132027":  ("seed_5132027/AP-based_BC", "seed_5132027"),
    "5132028":  ("seed_5132028/AP-based_BC", "seed_5132028"),
    "5132029":  ("seed_5132029/AP-based_BC", "seed_5132029"),
    "5132030":  ("seed_5132030/AP-based_BC", "seed_5132030"),
}
ALL_SEEDS = list(SEED_DIRS.keys())


# ==================== double-filter bundle helpers ====================

def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _positive_scores(raw_scores):
    raw_scores = np.asarray(raw_scores)
    if raw_scores.ndim == 2:
        return raw_scores[:, 1]
    return raw_scores


def _legacy_estimator(bundle):
    clf = bundle["clf"]
    pca = bundle.get("pca")

    def transform(X):
        return pca.transform(X) if pca is not None else X

    return clf, transform


def predict_class(bundle, X):
    if "pipeline" in bundle:
        return bundle["pipeline"].predict(X)
    if "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        return clf.predict(transform(X))
    if hasattr(bundle, "predict"):
        return bundle.predict(X)
    raise TypeError("Unsupported bundle format")


def predict_scores(bundle, X):
    if "pipeline" in bundle:
        est = bundle["pipeline"]
        if hasattr(est, "predict_proba"):
            return est.predict_proba(X)[:, 1]
        if hasattr(est, "decision_function"):
            return _positive_scores(est.decision_function(X))
    elif "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        Xt = transform(X)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(Xt)[:, 1]
        if hasattr(clf, "decision_function"):
            return _positive_scores(clf.decision_function(Xt))
    raise TypeError("Unsupported bundle format for scoring")


def predict_proba_class(bundle, X):
    """Return the full per-class probability matrix (n_samples, n_classes).

    Used for the NatFilter to read off P(bindcraft) = column for class 0.
    """
    if "pipeline" in bundle:
        est = bundle["pipeline"]
        if hasattr(est, "predict_proba"):
            return est.predict_proba(X)
    elif "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(transform(X))
    raise TypeError("Unsupported bundle format for class probabilities")


# ---- NatFilter decision rule: the relaxed rule -------------------------------
NAT_RATIO_DEFAULT = 0.2   # the operating point when the override is enabled


def apply_nat_ratio(proba, base_pred, threshold, dest="auto"):
    """Promote a synthetic-like (BindCraft-like) sequence to natural-like when the combined natural probability clears the
    threshold. This allows more sequences to pass the naturalness filter. Naturalness is metagenomic OR uniref, so the ratio
    [P(meta) + P(uniref)] / [P(meta) + P(uniref) + P(bc)], so "natural if P(bc) <= 1 - threshold".

    proba      (n, 3) predict_proba matrix, columns ordered [bindcraft, metagenomic, uniref].
    base_pred  (n,) class indices from the estimator's own predict().
    threshold  Ratio cutoff. 0 or None disables the override and returns base_pred untouched.
    dest       Which natural class an overridden row is labelled. Never changes WHICH rows
               are overridden, so `pred != BC_IDX` is identical under either setting; it
               matters only where the 3-class label is shown rather than collapsed, i.e.
               Fig 3d and Fig 4b. "auto"/"argmax" take whichever of metagenomic/uniref is
               more probable; "meta" always labels metagenomic.
    """
    if not threshold or threshold <= 0:
        return base_pred
    natural = proba[:, META_IDX] + proba[:, UNIREF_IDX]
    ratio = natural / (natural + proba[:, BC_IDX] + 1e-12)
    if dest in ("auto", "argmax"):
        target = np.where(proba[:, UNIREF_IDX] > proba[:, META_IDX], UNIREF_IDX, META_IDX)
    elif dest == "meta":
        target = META_IDX
    else:
        raise ValueError(f"dest must be 'auto', 'argmax' or 'meta', got {dest!r}")
    return np.where((base_pred == BC_IDX) & (ratio >= threshold), target, base_pred)


def nat_out_suffix(threshold):
    """Suffix marking a relaxed-rule output dir, so it can never overwrite a base-rule one.

    No artifact records which rule produced it -- column names are identical under both -- so
    the directory name is the only marker. Keep it.
    """
    return "_natrelaxed" if threshold and threshold > 0 else ""


def threshold_from_bundle(bundle, precision_target):
    thresholds = bundle.get("thresholds", {})
    for key in [precision_target, round(precision_target, 2), str(precision_target),
                f"{precision_target:.1f}", f"{precision_target:.2f}"]:
        if key in thresholds and thresholds[key] is not None and np.isfinite(thresholds[key]):
            return float(thresholds[key])
    if "threshold" in bundle and bundle["threshold"] is not None and np.isfinite(bundle["threshold"]):
        return float(bundle["threshold"])
    raise KeyError(f"No valid threshold for precision target {precision_target}")


def _glob_single(directory, pattern, seed):
    matches = list(Path(directory).glob(pattern))
    if len(matches) == 0:
        sys.exit(f"ERROR: No file matching '{pattern}' found in {directory} (seed={seed})")
    if len(matches) > 1:
        sys.exit(f"ERROR: Multiple files matching '{pattern}' in {directory} (seed={seed}): "
                 + ", ".join(str(m) for m in matches))
    return matches[0]


def resolve_seed_paths(seed, models_root):
    """Return (bc_path, nat_path) for a seed, discovering filenames by glob.

    Prefers a Platt-recalibrated bundle in AP-based_BC_platt/ when one exists, falling back
    to AP-based_BC/. Which one was taken is printed, because nothing in the output records it.
    """
    bc_dir_rel, nat_dir_rel = SEED_DIRS[seed]
    bc_dir_orig = models_root / bc_dir_rel
    bc_dir_platt = models_root / bc_dir_rel.replace("AP-based_BC", "AP-based_BC_platt")
    nat_dir = models_root / nat_dir_rel

    platt_matches = list(bc_dir_platt.glob("toxfilter_bc_pca*_oof.pkl"))
    if len(platt_matches) == 1:
        bc_path = platt_matches[0]
        print(f"  [Platt] using calibrated BC bundle: {bc_path.name}")
    elif len(platt_matches) > 1:
        sys.exit(f"ERROR: Multiple Platt bundles in {bc_dir_platt} (seed={seed}): "
                 + ", ".join(str(m) for m in platt_matches))
    else:
        bc_path = _glob_single(bc_dir_orig, "toxfilter_bc_pca*_oof.pkl", seed)

    nat_path = _glob_single(nat_dir, "natfilter_pca*.pkl", seed)
    return bc_path, nat_path
