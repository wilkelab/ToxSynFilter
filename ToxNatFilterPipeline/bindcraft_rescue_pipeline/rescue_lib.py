"""Rescue-pipeline PDB parsing, parent-structure resolution, and provenance id handling.

Model-bundle helpers and the NatFilter decision rule live in the repo-root `toxsynfilter`
module, because stages upstream of this pipeline (training, inference, figures, tools) need
them too. They are re-exported below so existing `rescue_lib.*` callers keep working.

Embedding runs separately through data_prep/embed_runner.py and embed_sequences.py.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]          # the ToxSynFilter repo root
sys.path.insert(0, str(REPO_ROOT))
from data_paths import RESCUE_PARENT_STRUCTURES  # noqa: E402
from toxsynfilter import (  # noqa: E402,F401  re-exported for rescue-internal callers
    ALL_SEEDS,
    BC_IDX,
    BC_PRECISION_TARGET_DEFAULT,
    META_IDX,
    MODELS_ROOT_DEFAULT,
    N_EMBED_DIMS,
    NAT_CLASSES,
    NAT_RATIO_DEFAULT,
    SEED_DIRS,
    UNIREF_IDX,
    _glob_single,
    _legacy_estimator,
    _positive_scores,
    apply_nat_ratio,
    load_bundle,
    nat_out_suffix,
    predict_class,
    predict_proba_class,
    predict_scores,
    resolve_seed_paths,
    threshold_from_bundle,
)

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
