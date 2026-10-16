"""Shared PDB parsing, parent-structure resolution, and CPU model-bundle helpers.

Embedding runs separately through data_prep/embed_runner.py and embed_sequences.py.
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np

# ---- model locations / constants (mirror 05) ----
REPO_ROOT = Path(__file__).resolve().parents[2]          # the ToxSynFilter repo root
sys.path.insert(0, str(REPO_ROOT))
from data_paths import RESCUE_PARENT_STRUCTURES  # noqa: E402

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

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


# ==================== provenance id <-> filesystem-safe design name ====================

_TEMP_RE = re.compile(r"temp=([^|]+)")
_SAMPLE_RE = re.compile(r"mpnn_sample=([^|]+)")


def parse_seq_id(seq_id):
    """Parse a provenance seq_id into (parent, temp, sample).

    seq_id e.g. 'T01A1011|temp=0.3|mpnn_sample=000167|source=...pdb'
                'T01A1011|temp=control|mpnn_sample=000000|source=...pdb'
    Returns (parent, temp, sample) as strings; any missing field is None.
    """
    seq_id = str(seq_id)
    parent = seq_id.split("|", 1)[0] if "|" in seq_id else seq_id
    t = _TEMP_RE.search(seq_id)
    s = _SAMPLE_RE.search(seq_id)
    return parent, (t.group(1) if t else None), (s.group(1) if s else None)


def safe_design_name(seq_id):
    """Convert a provenance seq_id to a deterministic filesystem-safe name.

    Example: T01A1011|temp=0.3|mpnn_sample=000167|... -> T01A1011_t0p3_n000167.
    Control IDs map to <parent>_control; unparsed IDs are scrubbed of punctuation.
    """
    parent, temp, sample = parse_seq_id(seq_id)
    if temp is None or sample is None:
        return re.sub(r"[^A-Za-z0-9]+", "_", str(seq_id)).strip("_")
    if temp == "control":
        return f"{parent}_control"
    return f"{parent}_t{temp.replace('.', 'p')}_n{sample}"


# ==================== PDB parsing ====================

def resolve_parent_pdb(pdb_path):
    """Locate a parent Accepted complex using its recorded path or bundled mirror.

    Fallback: RESCUE_PARENT_STRUCTURES/<run_dir>/Accepted/<filename>.
    """
    p = Path(pdb_path)
    if p.exists():
        return p
    mirror = RESCUE_PARENT_STRUCTURES / p.parent.parent.name / p.parent.name / p.name
    if mirror.exists():
        return mirror
    raise FileNotFoundError(
        f"parent PDB not found: {p}\n  and no bundle mirror at: {mirror}")


def parse_pdb_chains(pdb_path):
    """Return {chain_id: (sequence, [resnum_strings])} from CA atoms, in file order.

    resnum_strings preserve the PDB residue-number field (cols 22:27, stripped)
    so MPNN fixed-residue specifiers (e.g. 'B7') can be reproduced exactly.
    """
    seqs, resnums, seen = {}, {}, set()
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
                chain = line[21]
                resnum = line[22:27].strip()
                key = (chain, line[22:27])
                if key in seen:
                    continue
                seen.add(key)
                seqs.setdefault(chain, []).append(AA3TO1.get(line[17:20].strip(), "X"))
                resnums.setdefault(chain, []).append(resnum)
    return {c: ("".join(seqs[c]), resnums[c]) for c in seqs}


# ==================== double-filter bundle helpers (verbatim from 05) ====================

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


# ---- NatFilter decision rule: the Option-B ratio override -------------------------------
NAT_RATIO_DEFAULT = 0.2   # the operating point when the override is enabled


def apply_nat_ratio(proba, base_pred, threshold, arm="natural", dest="auto"):
    """Override a bindcraft call toward natural on a probability ratio.

    arm="natural" (CANONICAL, default)
        ratio = [P(meta) + P(uniref)] / [P(meta) + P(uniref) + P(bc)]
        Naturalness is metagenomic OR uniref everywhere else in this repo, so the override
        is taken over BOTH natural classes. Because predict_proba rows sum to 1, this ratio
        is just 1 - P(bindcraft), i.e. the rule reduces to "natural if P(bc) <= 1 - threshold".

    arm="meta" (LEGACY -- reproduces the shipped outputs_03_thresh_p75 tree)
        ratio = P(meta) / [P(meta) + P(bc)]
        Promotes toward metagenomic only. This is the same metagenomic-only asymmetry that
        was removed from the pass/fail rule on 2026-09-03 as a conceptual error (uniref is a
        natural class); it survived one layer down in the override until it was broadened.
        Kept solely so the published meta-only figures remain reproducible.

    The override is MONOTONE under either arm: it can only move bindcraft -> natural, so
    "looks natural" (pred != BC_IDX) can only flip False -> True. Nothing that passes the
    naturalness filter under the plain rule can stop passing under this one.

    `threshold` of 0 / None disables it and returns `base_pred` untouched, so every caller
    defaults to byte-identical behaviour versus the plain per-seed rule.

    `base_pred` MUST come from the estimator's own `predict()` -- one-vs-one decision-function
    voting for a multiclass SVC -- and NOT from `proba.argmax(1)`. sklearn documents that the
    two can disagree; measured here they differ on ~1% of rows, and every shipped output tree
    was produced with `predict()`. Passing argmax reproduces neither tree.

    `dest` picks WHICH natural class an overridden row is then labelled. It never changes
    WHICH rows are overridden, so `pred != BC_IDX` -- the only thing any gate consumes -- is
    identical under every setting. It matters solely where the 3-class label is displayed
    rather than collapsed, i.e. Fig 3d and Fig 4c.

        "auto" (default)  "meta" for arm="meta", "argmax" for arm="natural"
        "argmax"          whichever of META_IDX / UNIREF_IDX has the higher probability
        "meta"            always META_IDX

    Why "auto" splits by arm: the legacy meta arm exists only to reproduce the shipped
    `outputs_03_thresh_p75` tree byte-for-byte, so it must keep labelling every override
    METAGENOMIC as it always did. The canonical arm admits rows on combined
    metagenomic+uniref evidence, so booking them all as metagenomic froze the UniRef50
    column of both confusion matrices at its base-rule value under every threshold --
    measured 2026-10-14: 41.5% of canonical overrides have P(uniref) > P(meta).
    """
    if not threshold or threshold <= 0:
        return base_pred
    if arm == "natural":
        num = proba[:, META_IDX] + proba[:, UNIREF_IDX]
    elif arm == "meta":
        num = proba[:, META_IDX]
    else:
        raise ValueError(f"arm must be 'natural' or 'meta', got {arm!r}")
    ratio = num / (num + proba[:, BC_IDX] + 1e-12)

    if dest == "auto":
        dest = "meta" if arm == "meta" else "argmax"
    if dest == "argmax":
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
    """Return (bc_path, nat_path) for a seed; prefers Platt-recalibrated BC bundle."""
    bc_dir_rel, nat_dir_rel = SEED_DIRS[seed]
    bc_dir_orig = models_root / bc_dir_rel
    bc_dir_platt = models_root / bc_dir_rel.replace("AP-based_BC", "AP-based_BC_platt")
    nat_dir = models_root / nat_dir_rel

    platt_matches = list(bc_dir_platt.glob("toxfilter_bc_pca*_oof.pkl"))
    if len(platt_matches) == 1:
        bc_path = platt_matches[0]
    elif len(platt_matches) > 1:
        sys.exit(f"ERROR: Multiple Platt bundles in {bc_dir_platt} (seed={seed})")
    else:
        bc_path = _glob_single(bc_dir_orig, "toxfilter_bc_pca*_oof.pkl", seed)
    nat_path = _glob_single(nat_dir, "natfilter_pca*.pkl", seed)
    return bc_path, nat_path
