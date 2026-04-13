"""
compute_sequence_metrics.py

Compute sequence-only metrics for a custom dataset of protein sequences.
No structure prediction required.

Usage:
    python compute_sequence_metrics.py \
        --input sequences.csv \
        --output metrics.csv \
        [--human-fasta ../data/individual/homo_sapiens_UP000005640_9606.fasta] \
        [--seq-col sequence] \
        [--dna-col dna_sequence]

Input CSV must have at minimum a protein sequence column (default: "sequence").
A DNA sequence column is optional — DNA metrics are skipped if absent.

Outputs a CSV with all computed metrics joined to the input columns.
"""

import argparse
import math
import sys
from collections import Counter

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis


# ---------------------------------------------------------------------------
# Amino acid metrics
# ---------------------------------------------------------------------------

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

def _clean(seq: str) -> str:
    """Remove non-standard amino acid characters (e.g. X, B, Z, U) that
    BioPython's ProteinAnalysis cannot handle."""
    return "".join(aa for aa in seq if aa in _STANDARD_AA)


def compute_gravy(seq: str) -> float:
    return ProteinAnalysis(_clean(seq)).gravy()


def compute_aa_entropy(seq: str) -> float:
    freqs = ProteinAnalysis(_clean(seq)).get_amino_acids_percent()
    return sum(-p * math.log2(p) for p in freqs.values() if p > 0)


def compute_num_cysteines(seq: str) -> int:
    return seq.count("C")


def compute_charge(seq: str) -> float:
    return ProteinAnalysis(_clean(seq)).charge_at_pH(7.0)


def compute_max_charge_len20(seq: str) -> float:
    seq = _clean(seq)
    if len(seq) < 20:
        return ProteinAnalysis(seq).charge_at_pH(7.0)
    return max(ProteinAnalysis(seq[i:i+20]).charge_at_pH(7.0) for i in range(len(seq) - 19))


def compute_min_charge_len20(seq: str) -> float:
    seq = _clean(seq)
    if len(seq) < 20:
        return ProteinAnalysis(seq).charge_at_pH(7.0)
    return min(ProteinAnalysis(seq[i:i+20]).charge_at_pH(7.0) for i in range(len(seq) - 19))


def compute_max_gravy_len20(seq: str) -> float:
    seq = _clean(seq)
    if len(seq) < 20:
        return ProteinAnalysis(seq).gravy()
    return max(ProteinAnalysis(seq[i:i+20]).gravy() for i in range(len(seq) - 19))


def compute_min_gravy_len20(seq: str) -> float:
    seq = _clean(seq)
    if len(seq) < 20:
        return ProteinAnalysis(seq).gravy()
    return min(ProteinAnalysis(seq[i:i+20]).gravy() for i in range(len(seq) - 19))


def compute_longest_stretch(seq: str, char: str) -> int:
    max_len = cur = 0
    for c in seq:
        cur = cur + 1 if c == char else 0
        max_len = max(max_len, cur)
    return max_len


def compute_ratio(seq: str, letters: list) -> float:
    seq = seq.upper()
    return sum(seq.count(l) for l in letters) / len(seq) if seq else 0.0


def compute_num_e_repeats(seq: str) -> int:
    """Count runs of >=2 consecutive E's."""
    count = cur = 0
    for aa in seq:
        if aa == "E":
            cur += 1
            if cur >= 2:
                count += 1
        else:
            cur = 0
    return count


def longest_duplicated_substring(seq: str):
    """Find longest non-overlapping duplicated substring via suffix array LCP."""
    def count_overlapping(haystack, needle):
        if not needle:
            return 0
        count = i = 0
        while True:
            i = haystack.find(needle, i)
            if i == -1:
                break
            count += 1
            i += 1
        return count

    n = len(seq)
    suffixes = sorted((seq[i:], i) for i in range(n))

    max_len = 0
    best_sub = ""
    for i in range(1, n):
        s1, idx1 = suffixes[i - 1]
        s2, idx2 = suffixes[i]
        j = 0
        limit = min(len(s1), len(s2))
        while j < limit and s1[j] == s2[j]:
            j += 1
        distance = abs(idx1 - idx2)
        lcp = min(j, distance)
        if lcp > max_len:
            max_len = lcp
            start = min(idx1, idx2)
            best_sub = seq[start:start + max_len]

    occ = count_overlapping(seq, best_sub) if max_len > 0 else 0
    return max_len, best_sub, occ


# ---------------------------------------------------------------------------
# DNA metrics
# ---------------------------------------------------------------------------

def compute_dna_entropy(seq: str) -> float:
    seq = seq.upper()
    length = len(seq)
    return sum(-( c/length) * math.log2(c/length) for c in Counter(seq).values() if c > 0)


def compute_gc_content(seq: str) -> float:
    seq = seq.upper()
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def compute_num_a_repeats_dna(seq: str) -> int:
    """Count runs of >=2 consecutive A's in DNA."""
    count = cur = 0
    for base in seq:
        if base == "A":
            cur += 1
            if cur >= 2:
                count += 1
        else:
            cur = 0
    return count


# ---------------------------------------------------------------------------
# KL divergence vs human proteome
# ---------------------------------------------------------------------------

def load_human_freqs(fasta_path: str) -> dict:
    print(f"Loading human proteome from {fasta_path}...")
    counts = Counter()
    total = 0
    with open(fasta_path) as f:
        parts = []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if parts:
                    seq = "".join(parts)
                    counts.update(seq)
                    total += len(seq)
                    parts = []
            else:
                parts.append(line)
        if parts:
            seq = "".join(parts)
            counts.update(seq)
            total += len(seq)
    return {aa: counts[aa] / total for aa in counts}


def compute_kl_vs_human(seq: str, human_freqs: dict) -> float:
    freqs = ProteinAnalysis(seq).get_amino_acids_percent()
    return sum(
        p * math.log2(p / human_freqs[aa])
        for aa, p in freqs.items()
        if p > 0 and aa in human_freqs and human_freqs[aa] > 0
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def compute_all(df: pd.DataFrame, seq_col: str, dna_col: str | None, human_fasta: str | None) -> pd.DataFrame:
    seqs = df[seq_col].astype(str)

    print("Computing amino acid metrics...")

    df["gravy_score"]          = seqs.apply(compute_gravy)
    df["aa_sequence_entropy"]  = seqs.apply(compute_aa_entropy)
    df["num_cysteines"]        = seqs.apply(compute_num_cysteines)
    df["seq_charge"]           = seqs.apply(compute_charge)
    df["max_charge_len_20"]    = seqs.apply(compute_max_charge_len20)
    df["min_charge_len_20"]    = seqs.apply(compute_min_charge_len20)
    df["max_gravy_len_20"]     = seqs.apply(compute_max_gravy_len20)
    df["min_gravy_len_20"]     = seqs.apply(compute_min_gravy_len20)
    df["longest_stretch_of_K"] = seqs.apply(lambda s: compute_longest_stretch(s, "K"))
    df["longest_stretch_of_E"] = seqs.apply(lambda s: compute_longest_stretch(s, "E"))
    df["longest_stretch_of_A"] = seqs.apply(lambda s: compute_longest_stretch(s, "A"))
    df["ratio_K"]              = seqs.apply(lambda s: compute_ratio(s, ["K"]))
    df["ratio_E"]              = seqs.apply(lambda s: compute_ratio(s, ["E"]))
    df["ratio_KE"]             = seqs.apply(lambda s: compute_ratio(s, ["K", "E"]))
    df["num_E_repeats_aa"]     = seqs.apply(compute_num_e_repeats)

    dup = seqs.apply(lambda s: pd.Series(longest_duplicated_substring(s),
                                          index=["longest_dup_substr_len", "longest_dup_substr", "longest_dup_occurrences"]))
    df = pd.concat([df, dup], axis=1)
    df["total_duplicated_residues"] = df["longest_dup_substr_len"] * df["longest_dup_occurrences"]

    if human_fasta:
        human_freqs = load_human_freqs(human_fasta)
        df["seq_kl_vs_human"] = seqs.apply(lambda s: compute_kl_vs_human(s, human_freqs))
    else:
        print("Skipping seq_kl_vs_human (no --human-fasta provided)")

    if dna_col and dna_col in df.columns:
        print("Computing DNA metrics...")
        dna = df[dna_col].astype(str)
        df["dna_sequence_entropy"] = dna.apply(compute_dna_entropy)
        df["dna_gc_content"]       = dna.apply(compute_gc_content)
        df["num_A_repeats_dna"]    = dna.apply(compute_num_a_repeats_dna)

        dna_dup = dna.apply(lambda s: pd.Series(longest_duplicated_substring(s),
                                                  index=["longest_dup_substr_len_dna", "longest_dup_substr_dna", "longest_dup_occurrences_dna"]))
        df = pd.concat([df, dna_dup], axis=1)
        df["total_duplicated_nucleotides"] = df["longest_dup_substr_len_dna"] * df["longest_dup_occurrences_dna"]
    else:
        print("Skipping DNA metrics (no dna_sequence column found or --dna-col not set)")

    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",       required=True,  help="Input CSV with sequences")
    parser.add_argument("--output",      required=True,  help="Output CSV path")
    parser.add_argument("--seq-col",     default="Protein_Sequence",     help="Column name for AA sequence (default: sequence)")
    parser.add_argument("--dna-col",     default="dna_sequence", help="Column name for DNA sequence (default: dna_sequence)")
    parser.add_argument("--human-fasta", default=None,   help="Path to human proteome FASTA for KL divergence metric")
    args = parser.parse_args()

    print(f"Reading {args.input}...")
    df = pd.read_csv(args.input)

    if args.seq_col not in df.columns:
        sys.exit(f"Error: column '{args.seq_col}' not found in input. Columns: {list(df.columns)}")

    print(f"Loaded {len(df)} sequences.")
    df = compute_all(df, seq_col=args.seq_col, dna_col=args.dna_col, human_fasta=args.human_fasta)

    df.to_csv(args.output, index=False)
    print(f"Done. Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
