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
# Eisenberg consensus hydrophobicity scale (unnormalized).
# Eisenberg et al., J. Mol. Biol. 179:125–142 (1984), Table 1.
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

def _standardized(seqs, seq_col):
    """One uppercase, standard-residue-only string per row, shared by every metric.

    Missing and empty sequences raise: `.astype(str)` renders NaN as "nan", which
    uppercases into the scorable tripeptide NAN. Non-standard residues are dropped
    rather than rejected, because UniRef entries carry X (0.3% of rows) and ProtParam's
    gravy and instability_index have no parameter for it. The drop is reported, not
    silent, and costs two things: seq_length counts standard residues only, and
    neighbours in the cleaned string need not be neighbours in the source (KXK -> KK).
    """
    if seqs.isna().any():
        raise ValueError(f"{seq_col}: {int(seqs.isna().sum())} missing sequences")
    upper = seqs.astype(str).str.upper()
    clean = upper.map(lambda s: "".join(aa for aa in s if aa in _STANDARD_AA))
    empty = clean.index[clean.str.len() == 0]
    if len(empty):
        raise ValueError(f"{seq_col}: {len(empty)} sequences hold no standard residues "
                         f"(first at index {empty[0]})")
    stripped = int((clean.str.len() != upper.str.len()).sum())
    if stripped:
        print(f"  {stripped} sequences had non-standard residues dropped")
    return clean

def _window(seq, fn, w, agg=max):
    if len(seq) <= w:
        return fn(seq)
    return agg(fn(seq[i:i+w]) for i in range(len(seq) - w + 1))

def _longest_stretch(seq, char):
    return max((len(m) for m in re.findall(f"{re.escape(char)}+", seq)), default=0)

def _longest_dup(seq):
    """Longest substring occurring at least twice without overlap, and how often.

    Binary search on length: two length-L occurrences at least L apart imply two
    length-(L-1) occurrences at least L-1 apart, so the predicate is monotone.
    Comparing adjacent sorted suffixes cannot answer this -- in "AAAA" the pair that
    realizes the answer ("AA" at 0 and 2) is two apart in suffix order, never adjacent.
    Occurrences are counted non-overlapping to match the length; ties between equally
    long motifs go to the leftmost first occurrence.
    """
    def first_repeat(length):
        """The qualifying substring of this length whose first occurrence is leftmost."""
        seen, best, best_start = {}, None, None
        for i in range(len(seq) - length + 1):
            sub = seq[i:i+length]
            if sub not in seen:
                seen[sub] = i          # earliest start, which maximizes the gap
            elif i - seen[sub] >= length and (best_start is None or seen[sub] < best_start):
                best, best_start = sub, seen[sub]
        return best

    lo, hi, best = 1, len(seq) // 2, ""
    while lo <= hi:
        mid = (lo + hi) // 2
        hit = first_repeat(mid)
        if hit is None:
            hi = mid - 1
        else:
            best, lo = hit, mid + 1
    if not best:
        return 0, 0
    occ, idx = 0, 0
    while (idx := seq.find(best, idx)) != -1:
        occ += 1
        idx += len(best)
    return len(best), occ

def _num_e_repeats(seq):
    return sum(len(m) - 1 for m in re.findall("E+", seq))

def _aa_ratios_dict(seq):
    """All 20 standard AA ratios as 0-1 fractions via Biopython amino_acids_percent."""
    aa_pct = ProteinAnalysis(seq).amino_acids_percent
    return {f"ratio_{aa}": aa_pct.get(aa, 0.0) / 100.0 for aa in "ACDEFGHIKLMNPQRSTVWY"}

def _aliphatic_index(seq):
    n = Counter(seq)
    return (n["A"] + 2.9 * n["V"] + 3.9 * (n["I"] + n["L"])) / len(seq) * 100

def _hydrophobic_moment(seq, window=11, angle_deg=100.0):
    """Max mean Eisenberg hydrophobic moment over `window`-residue ideal-helix windows.

    Measures potential helical amphipathicity; it does not establish that the sequence
    forms a helix. Eisenberg scale here, Kyte-Doolittle for the GRAVY columns.
    """
    n = len(seq)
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
    df = df.copy()
    seqs = _standardized(df[seq_col], seq_col)
    print("  Lengths and BioPython metrics ...")
    df["seq_length"]          = seqs.str.len()
    df["gravy_score"]         = seqs.apply(lambda s: ProteinAnalysis(s).gravy())
    df["aa_sequence_entropy"] = seqs.apply(lambda s: sum(
        -(p/100)*math.log2(p/100)
        for p in ProteinAnalysis(s).amino_acids_percent.values() if p > 0))
    df["seq_charge"]          = seqs.apply(lambda s: ProteinAnalysis(s).charge_at_pH(7.0))
    df["aromaticity"]         = seqs.apply(lambda s: ProteinAnalysis(s).aromaticity())
    df["instability_index"]   = seqs.apply(lambda s: ProteinAnalysis(s).instability_index())
    print("  Secondary structure ...")
    # Fraction of residues in ProtParam's helix/turn/sheet preference sets, not predicted
    # structure. The sets overlap, so these three need not sum to 1.
    ss = seqs.apply(lambda s: ProteinAnalysis(s).secondary_structure_fraction())
    df["helix_fraction"] = ss.apply(lambda x: x[0])
    df["turn_fraction"]  = ss.apply(lambda x: x[1])
    df["sheet_fraction"] = ss.apply(lambda x: x[2])
    print("  Windows and hydrophobic moment ...")
    # Charge windows hold the window's total charge scored as an isolated peptide
    # (ProtParam adds termini to each); GRAVY windows hold a mean. A sequence shorter
    # than the window scores its full length.
    _gravy_fn  = lambda s: ProteinAnalysis(s).gravy()
    _charge_fn = lambda s: ProteinAnalysis(s).charge_at_pH(7.0)
    df["max_charge_len_20"]  = seqs.apply(lambda s: _window(s, _charge_fn, 20, max))
    df["min_charge_len_20"]  = seqs.apply(lambda s: _window(s, _charge_fn, 20, min))
    df["max_gravy_len_20"]   = seqs.apply(lambda s: _window(s, _gravy_fn,  20, max))
    df["min_gravy_len_20"]   = seqs.apply(lambda s: _window(s, _gravy_fn,  20, min))
    df["max_gravy_window_9"] = seqs.apply(lambda s: _window(s, _gravy_fn,  9,  max))
    df["hydrophobic_moment"] = seqs.apply(_hydrophobic_moment)
    print("  Composition ratios ...")
    def _r(s, letters): return sum(s.count(l) for l in letters) / len(s)
    df["aliphatic_index"]    = seqs.apply(_aliphatic_index)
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


if __name__ == "__main__":
    # Non-overlapping repeats. The adjacent-suffix version returned length 1 for every
    # homopolymer, because adjacent suffixes of A^n always start one residue apart.
    assert _longest_dup("AAAA") == (2, 2), _longest_dup("AAAA")
    assert _longest_dup("AAAAAAAA") == (4, 2), _longest_dup("AAAAAAAA")
    assert _longest_dup("ABAB") == (2, 2), _longest_dup("ABAB")
    assert _longest_dup("ABCABC") == (3, 2), _longest_dup("ABCABC")
    assert _longest_dup("ABCDE") == (0, 0), _longest_dup("ABCDE")
    assert _longest_dup("A") == (0, 0), _longest_dup("A")
    # One basis for every column: KXK scores as KK on the Biopython and the count paths
    # alike. Before, seq_length was 3, ratio_K 1.0 and ratio_positive 0.667.
    row = compute_metrics(pd.DataFrame({"sequence": ["KXK"]})).iloc[0]
    assert row["seq_length"] == 2, row["seq_length"]
    assert row["ratio_K"] == 1.0 and row["ratio_positive"] == 1.0, row[["ratio_K", "ratio_positive"]]
    assert row["net_charge_per_res"] == row["seq_charge"] / 2
    assert row["longest_stretch_of_K"] == 2, row["longest_stretch_of_K"]
    for bad in (None, float("nan"), "", "XXX"):
        try:
            compute_metrics(pd.DataFrame({"sequence": [bad]}))
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was accepted")
    print("ok")
