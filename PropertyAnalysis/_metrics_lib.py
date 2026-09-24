"""Shared physicochemical sequence metrics."""

import math
import re
from collections import Counter

import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
_EISENBERG = {
    "A":  0.25, "R": -1.76, "N": -0.64, "D": -0.72, "C":  0.04,
    "Q": -0.69, "E": -0.62, "G":  0.16, "H": -0.40, "I":  0.73,
    "L":  0.53, "K": -1.10, "M":  0.26, "F":  0.61, "P": -0.07,
    "S": -0.26, "T": -0.18, "W":  0.37, "Y":  0.02, "V":  0.54,
}

METRIC_COLS = [
    # Bulk / size
    "seq_length", "gravy_score", "aa_sequence_entropy",
    "aromaticity", "instability_index",
    "helix_fraction", "turn_fraction", "sheet_fraction",
    "aliphatic_index", "hydrophobic_moment",
    # Charge windows / density (seq_charge, isoelectric_point, molecular_weight dropped: collinear)
    "max_charge_len_20", "min_charge_len_20",
    "max_gravy_len_20", "min_gravy_len_20", "max_gravy_window_9",
    "net_charge_per_res",
    # Individual AA ratios — 20 standard AAs
    # (num_cysteines dropped: collinear with ratio_C)
    "ratio_A", "ratio_C", "ratio_D", "ratio_E", "ratio_F",
    "ratio_G", "ratio_H", "ratio_I", "ratio_K", "ratio_L",
    "ratio_M", "ratio_N", "ratio_P", "ratio_Q", "ratio_R",
    "ratio_S", "ratio_T", "ratio_V", "ratio_W", "ratio_Y",
    # Grouped ratios — kept for literature comparability
    # (ratio_negative, ratio_charged, ratio_aromatic, ratio_aliphatic_aa,
    #  ratio_pro, ratio_gly dropped: collinear with kept members)
    "ratio_KE", "ratio_positive", "ratio_polar", "ratio_hydrophobic",
    # Repeat / stretch patterns
    # (total_duplicated_residues dropped: collinear with longest_dup_substr_len)
    "longest_stretch_of_K", "longest_stretch_of_E",
    "longest_stretch_of_A", "longest_stretch_of_R",
    "num_E_repeats_aa",
    "longest_dup_substr_len", "longest_dup_occurrences",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _clean(seq):
    return "".join(aa for aa in str(seq).upper() if aa in _STANDARD_AA)

def _pa(seq):
    return ProteinAnalysis(_clean(seq))

def _window(seq, fn, w, agg=max):
    seq = _clean(seq)
    if not seq:
        return 0.0
    if len(seq) <= w:
        return fn(seq)
    return agg(fn(seq[i:i+w]) for i in range(len(seq) - w + 1))

def _longest_stretch(seq, char):
    return max((len(m) for m in re.findall(f"{re.escape(char)}+", seq)), default=0)

def _longest_dup(seq):
    n = len(seq)
    suffixes = sorted((seq[i:], i) for i in range(n))
    max_len, best_sub = 0, ""
    for i in range(1, n):
        s1, idx1 = suffixes[i-1]; s2, idx2 = suffixes[i]
        j, lim = 0, min(len(s1), len(s2))
        while j < lim and s1[j] == s2[j]: j += 1
        lcp = min(j, abs(idx1 - idx2))
        if lcp > max_len:
            max_len = lcp
            best_sub = seq[min(idx1, idx2):min(idx1, idx2) + max_len]
    occ = 0
    if max_len:
        idx = 0
        while True:
            idx = seq.find(best_sub, idx)
            if idx == -1: break
            occ += 1; idx += 1
    return max_len, occ

def _num_e_repeats(seq):
    return sum(len(m) - 1 for m in re.findall("E+", seq))

def _aa_ratios_dict(seq):
    """All 20 standard AA ratios as 0-1 fractions via Biopython amino_acids_percent."""
    cleaned = _clean(seq)
    if not cleaned:
        return {f"ratio_{aa}": 0.0 for aa in "ACDEFGHIKLMNPQRSTVWY"}
    aa_pct = ProteinAnalysis(cleaned).amino_acids_percent
    return {f"ratio_{aa}": aa_pct.get(aa, 0.0) / 100.0 for aa in "ACDEFGHIKLMNPQRSTVWY"}

def _hydrophobic_moment(seq, window=11, angle_deg=100.0):
    seq = _clean(seq); n = len(seq)
    if n == 0: return 0.0
    w = min(window, n); delta = math.radians(angle_deg); max_hm = 0.0
    for s in range(n - w + 1):
        win = seq[s:s+w]
        sin_s = sum(_EISENBERG.get(aa, 0.) * math.sin(j*delta) for j, aa in enumerate(win))
        cos_s = sum(_EISENBERG.get(aa, 0.) * math.cos(j*delta) for j, aa in enumerate(win))
        hm = math.sqrt(sin_s**2 + cos_s**2) / w
        if hm > max_hm: max_hm = hm
    return max_hm

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_metrics(df: pd.DataFrame, seq_col="sequence") -> pd.DataFrame:
    seqs = df[seq_col].astype(str)
    df = df.copy()
    print("  Lengths and BioPython metrics ...")
    df["seq_length"]          = seqs.apply(len)
    df["gravy_score"]         = seqs.apply(lambda s: _pa(s).gravy() if _clean(s) else 0.0)
    df["aa_sequence_entropy"] = seqs.apply(lambda s: sum(
        -(p/100)*math.log2(p/100) for p in _pa(s).amino_acids_percent.values() if p > 0)
        if _clean(s) else 0.0)
    df["seq_charge"]          = seqs.apply(lambda s: _pa(s).charge_at_pH(7.0) if _clean(s) else 0.0)
    df["aromaticity"]         = seqs.apply(lambda s: _pa(s).aromaticity() if _clean(s) else 0.0)
    df["instability_index"]   = seqs.apply(lambda s: _pa(s).instability_index() if _clean(s) else 0.0)
    print("  Secondary structure ...")
    ss = seqs.apply(lambda s: _pa(s).secondary_structure_fraction() if _clean(s) else (0.0, 0.0, 0.0))
    df["helix_fraction"] = ss.apply(lambda x: x[0])
    df["turn_fraction"]  = ss.apply(lambda x: x[1])
    df["sheet_fraction"] = ss.apply(lambda x: x[2])
    print("  Windows and hydrophobic moment ...")
    _gravy_fn  = lambda s: ProteinAnalysis(s).gravy() if s else 0.
    _charge_fn = lambda s: ProteinAnalysis(s).charge_at_pH(7.0) if s else 0.
    df["max_charge_len_20"]  = seqs.apply(lambda s: _window(s, _charge_fn, 20, max))
    df["min_charge_len_20"]  = seqs.apply(lambda s: _window(s, _charge_fn, 20, min))
    df["max_gravy_len_20"]   = seqs.apply(lambda s: _window(s, _gravy_fn,  20, max))
    df["min_gravy_len_20"]   = seqs.apply(lambda s: _window(s, _gravy_fn,  20, min))
    df["max_gravy_window_9"] = seqs.apply(lambda s: _window(s, _gravy_fn,  9,  max))
    df["hydrophobic_moment"] = seqs.apply(_hydrophobic_moment)
    print("  Composition ratios ...")
    def _r(s, letters): s=s.upper(); return sum(s.count(l) for l in letters)/len(s) if s else 0.
    c = _clean
    df["aliphatic_index"]   = seqs.apply(lambda s: (Counter(c(s))["A"] + 2.9*Counter(c(s))["V"] +
                                                     3.9*(Counter(c(s))["I"]+Counter(c(s))["L"])) / max(len(c(s)),1) * 100)
    df["net_charge_per_res"] = df["seq_charge"] / df["seq_length"]

    aa_ratios = pd.DataFrame(seqs.apply(_aa_ratios_dict).tolist(), index=df.index)
    df = pd.concat([df, aa_ratios], axis=1)

    df["ratio_KE"]           = seqs.apply(lambda s: _r(s,["K","E"]))
    df["ratio_positive"]     = seqs.apply(lambda s: _r(s,["K","R"]))
    df["ratio_polar"]        = seqs.apply(lambda s: _r(s,["S","T","N","Q"]))
    df["ratio_hydrophobic"]  = seqs.apply(lambda s: _r(s,["A","V","I","L","M","F","W","P"]))
    print("  Stretches and duplicates (slow) ...")
    for aa in ["K","E","A","R"]:
        df[f"longest_stretch_of_{aa}"] = seqs.apply(lambda s, a=aa: _longest_stretch(s, a))
    df["num_E_repeats_aa"] = seqs.apply(_num_e_repeats)
    dup = seqs.apply(lambda s: pd.Series(_longest_dup(s),
                                         index=["longest_dup_substr_len","longest_dup_occurrences"]))
    df = pd.concat([df, dup], axis=1)
    print("  Done.")
    return df
