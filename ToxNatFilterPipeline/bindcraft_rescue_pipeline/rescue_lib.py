"""
rescue_lib.py — shared helpers for the BindCraft toxic-design rescue pipeline.

Groups three concerns used across stages:
  1. PDB chain parsing (Stage 2 indexer, Stage 4/6 sanity).
  2. Double-filter bundle helpers (Stage 5) — copied verbatim from
     05_predict_general_DF_inference_multiseed.py so this package is self-contained
     and a later edit to 05 cannot silently change rescue behavior.
  3. ESMC mean-pool embedding (Stage 5 encode) — replicates
     NaturalnessClassification/embedFASTA.py exactly (esmc_300m, mean over tokens
     [1:-1], columns column_0..column_959) so embeddings match how the models were trained.

GPU note: only esmc_embed() touches CUDA/torch and imports them lazily. The bundle
helpers are CPU sklearn. Never wrap esmc_embed in joblib multiprocessing.
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np

# ---- model locations / constants (mirror 05) ----
REPO_ROOT = Path(__file__).resolve().parents[2]          # .../ToxicityFilter
sys.path.insert(0, str(REPO_ROOT))
from data_paths import RESCUE_PARENT_STRUCTURES  # noqa: E402

MODELS_ROOT_DEFAULT = REPO_ROOT / "models" / "mfix0611"
N_EMBED_DIMS = 960
NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
BC_IDX, META_IDX, UNIREF_IDX = 0, 1, 2
BC_PRECISION_TARGET_DEFAULT = 0.75

SEED_DIRS = {
    "5132026": ("seed_5132026/AP-based_BC", "seed_5132026"),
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
    """Deterministic filesystem-safe design name from a seq_id (no '|', '=', '.').

    'T01A1011|temp=0.3|mpnn_sample=000167|...'  -> 'T01A1011_t0p3_n000167'
    'T01A1011|temp=control|mpnn_sample=000000|...' -> 'T01A1011_control'
    Deterministic so it both names new outputs and renames existing files identically.
    Falls back to scrubbing non-alphanumerics if the id doesn't parse.
    """
    parent, temp, sample = parse_seq_id(seq_id)
    if temp is None or sample is None:
        return re.sub(r"[^A-Za-z0-9]+", "_", str(seq_id)).strip("_")
    if temp == "control":
        return f"{parent}_control"
    return f"{parent}_t{temp.replace('.', 'p')}_n{sample}"


# ==================== PDB parsing ====================

def resolve_parent_pdb(pdb_path):
    """Locate a parent Accepted complex named by selected_parent_designs.csv.

    That CSV stores absolute paths into the DARPA-RIDDL campaign tree, which is not
    part of the release; the two parents it selects are mirrored in the bundle at
    rescue_inputs/parent_structures/<run_dir>/Accepted/<file>. Prefer the recorded
    path when it exists (unchanged behaviour where the campaign tree is present),
    otherwise fall back to the shipped mirror.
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


# ==================== ESMC embedding (replicates embedFASTA.py) ====================

def ensure_leading_met(seq):
    """Prepend M if absent. Training was done on sequences that all start with M
    (find_and_translate forces a leading Met via ATG prepend). Inference must match."""
    s = str(seq)
    return s if s.startswith("M") else "M" + s


def esmc_embed(id_seq_pairs, device=None, model_name="esmc_300m", batch_log_every=200):
    """Mean-pool ESMC embeddings for (id, sequence) pairs.

    Returns (ids, X) where X is (n, 960) float32. Imports torch/esm lazily so the
    rest of the package runs without a GPU/torch. CUDA-only path; no joblib.
    """
    import torch
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[esmc] device={device} model={model_name}")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained(model_name).to(torch.float32).to(device)
    model.eval()

    ids, vecs = [], []
    with torch.no_grad():
        for i, (sid, seq) in enumerate(id_seq_pairs):
            seq = ensure_leading_met(seq)
            tokens = tokenizer([seq], padding=False, truncation=False, return_tensors="pt")
            tokens = tokens["input_ids"].to(device)
            out = model(sequence_tokens=tokens)
            emb = out.embeddings[0][1:-1, :].detach().cpu()   # drop CLS/EOS, mean-pool
            vecs.append(emb.mean(dim=0).numpy())
            ids.append(sid)
            if (i + 1) % batch_log_every == 0:
                print(f"[esmc] {i + 1} sequences embedded")
    X = np.vstack(vecs).astype(np.float32)
    return ids, X
