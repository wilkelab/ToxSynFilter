#!/usr/bin/env python3
"""
protein_to_dna_ref7k_optimizer.py
=================================

Standalone, reusable protein -> DNA codon-optimizer that reproduces the scheme
used to build the ref-7k library (``reference7kLib.fa``).

Scheme (reverse-engineered and validated):
  * Weighted codon sampling toward the library's OWN top-E.coli codon usage
    table (usage counts are learned from ``reference7kLib.fa`` at run time).
  * Strict homopolymer cap: no run of the same base longer than 4.
  * Restriction-site avoidance on BOTH strands for BsaI (GGTCTC / GAGACC) and
    AarI (CACCTGC / GCAGGTG).

The original library tool was STOCHASTIC, so a bit-for-bit reproduction of the
reference DNA is not expected. This tool makes the process *reproducible* by
seeding each record's RNG deterministically from ``md5(record_id)``.

Guarantees for every emitted sequence (verified before writing):
  * back-translation exactly reproduces the input protein,
  * maximum homopolymer run <= 4,
  * 0 BsaI sites (both strands),
  * 0 AarI sites (both strands).

USAGE
-----
  # FASTA of protein sequences -> optimized DNA
  python protein_to_dna_ref7k_optimizer.py --in proteins.fasta \
      --out-fasta out.fasta --out-csv out.csv

  # CSV with a protein-sequence column
  python protein_to_dna_ref7k_optimizer.py --in proteins.csv \
      --seq-col protein --id-col id --out-fasta out.fasta --out-csv out.csv

  # shift the RNG (e.g. to regenerate an independent stochastic draw)
  python protein_to_dna_ref7k_optimizer.py --in proteins.fasta \
      --out-csv out.csv --seed-offset 1
"""

import argparse
import csv
import hashlib
import itertools
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data_paths import GSAF_REF_7K  # noqa: E402

# --------------------------------------------------------------------------- #
# Genetic code (standard table 1), built from the classic TCAG-ordered string. #
# --------------------------------------------------------------------------- #
FWD = "TCAG"
AAO = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON2AA = {a + b + c: AAO[i]
            for i, (a, b, c) in enumerate(itertools.product(FWD, repeat=3))}


def translate(seq: str) -> str:
    """Translate a DNA string codon-by-codon (unknown codons -> 'X')."""
    s = str(seq).upper()
    return "".join(CODON2AA.get(s[j:j + 3], "X") for j in range(0, len(s) - 2, 3))


# --------------------------------------------------------------------------- #
# Fallback codon menus. A DEFAULT codon that is never observed in the library  #
# is added to the usage table at weight 1, so it is only ever picked when a    #
# constraint (homopolymer / restriction site) forces the preferred codons out. #
# --------------------------------------------------------------------------- #
DEFAULT = {
    'A': ['GCG', 'GCA'], 'R': ['CGC', 'CGT'], 'N': ['AAC', 'AAT'],
    'D': ['GAT', 'GAC'], 'C': ['TGC', 'TGT'], 'Q': ['CAG', 'CAA'],
    'E': ['GAA', 'GAG'], 'G': ['GGC', 'GGT'], 'H': ['CAT', 'CAC'],
    'I': ['ATT', 'ATC'], 'L': ['CTG', 'CTC', 'CTT'], 'K': ['AAA', 'AAG'],
    'M': ['ATG'], 'F': ['TTT', 'TTC'], 'P': ['CCG', 'CCA'],
    'S': ['AGC', 'TCT', 'TCC'], 'T': ['ACC', 'ACG'], 'W': ['TGG'],
    'Y': ['TAT', 'TAC'], 'V': ['GTG', 'GTT'],
}

# BsaI (GGTCTC) + AarI (CACCTGC) recognition sites and their reverse complements.
BAD_SITES = ["GGTCTC", "GAGACC", "CACCTGC", "GCAGGTG"]

DEFAULT_REF = str(GSAF_REF_7K)


# --------------------------------------------------------------------------- #
# Constraint helpers                                                          #
# --------------------------------------------------------------------------- #
def max_run(s: str) -> int:
    """Length of the longest run of a single repeated character."""
    return max((len(m.group()) for m in re.finditer(r'(.)\1*', s)), default=0)


def window_ok(prefix: str) -> bool:
    """
    Check the trailing 12-nt window of the growing sequence: homopolymer run
    must stay <= 4 and no restriction site may appear. 12 nt is enough context
    to catch any violation introduced by appending the most recent codon
    (longest site = 7 nt, homopolymer cap = 4).
    """
    w = prefix[-12:]
    return max_run(w) <= 4 and not any(b in w for b in BAD_SITES)


# --------------------------------------------------------------------------- #
# Codon-usage table                                                          #
# --------------------------------------------------------------------------- #
def parse_fasta(path):
    """Yield (id, sequence) tuples from a FASTA file (multi-line safe)."""
    cur, buf = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur is not None:
                    yield cur, "".join(buf)
                cur, buf = line[1:].strip(), []
            elif line:
                buf.append(line.strip())
    if cur is not None:
        yield cur, "".join(buf)


def build_usage_table(ref_path):
    """
    Learn per-amino-acid codon usage counts from the reference library, then
    merge in DEFAULT codons at weight 1 for any codon not observed.

    Returns {aa: {codon: weight}}.
    """
    usage = defaultdict(Counter)
    for _id, dna in parse_fasta(ref_path):
        dna = dna.upper()
        for j in range(0, len(dna) - 2, 3):
            cod = dna[j:j + 3]
            aa = CODON2AA.get(cod)
            if aa is None or aa == '*':
                continue
            usage[aa][cod] += 1

    wt = {}
    for aa in set(list(DEFAULT) + list(usage)):
        d = dict(usage.get(aa, {}))          # observed usage (as weights)
        for cod in DEFAULT.get(aa, []):
            d.setdefault(cod, 1)             # weight 1 only if never observed
        wt[aa] = d
    return wt


# --------------------------------------------------------------------------- #
# Core optimizer (validated logic, verbatim behaviour)                        #
# --------------------------------------------------------------------------- #
def weighted_order(aa, rng, wt):
    """
    Return the codons for `aa` in a weighted-random priority order (weighted
    sampling without replacement). Higher-usage codons tend to appear first;
    the tail is used only when constraints reject the earlier choices.
    """
    pool = list(wt[aa].items())
    out = []
    while pool:
        total = sum(w for _, w in pool)
        r = rng.random() * total
        acc = 0.0
        for i, (c, w) in enumerate(pool):
            acc += w
            if r <= acc:
                out.append(c)
                pool.pop(i)
                break
    return out


def optimize(protein, rng, wt, max_iters=200000):
    """
    Codon-optimize a protein via depth-first search with backtracking over the
    weighted codon orders, enforcing the homopolymer + restriction constraints.

    Returns an optimized DNA string, or None if no valid assignment was found
    within `max_iters` iterations.
    """
    n = len(protein)
    order = [weighted_order(a, rng, wt) for a in protein]
    idx = [0] * n
    picked = [None] * n
    i = 0
    steps = 0
    while i < n:
        steps += 1
        if steps > max_iters:
            return None
        advanced = False
        while idx[i] < len(order[i]):
            cod = order[i][idx[i]]
            if window_ok("".join(picked[:i]) + cod):
                picked[i] = cod
                advanced = True
                break
            idx[i] += 1
        if advanced:
            i += 1
        else:
            # dead end: reset this position and backtrack
            idx[i] = 0
            picked[i] = None
            i -= 1
            if i < 0:
                return None
            idx[i] += 1
    return "".join(picked)


# --------------------------------------------------------------------------- #
# Deterministic per-record seeding                                            #
# --------------------------------------------------------------------------- #
def record_rng(record_id, seed_offset=0):
    """RNG seeded deterministically from md5(record_id) (+ optional offset)."""
    h = int(hashlib.md5(str(record_id).encode()).hexdigest(), 16)
    return random.Random(h + int(seed_offset))


def verify(protein, dna):
    """Return (ok, reason) confirming protein + all sequence constraints."""
    if translate(dna) != protein:
        return False, "protein_mismatch"
    if max_run(dna) > 4:
        return False, "homopolymer_gt4"
    if any(b in dna for b in BAD_SITES):
        return False, "restriction_site"
    return True, "ok"


def optimize_record(record_id, protein, wt, seed_offset=0):
    """Optimize one record; raises RuntimeError on failure or bad output."""
    rng = record_rng(record_id, seed_offset)
    dna = optimize(protein, rng, wt)
    if dna is None:
        raise RuntimeError(f"optimizer failed for record {record_id!r}")
    ok, reason = verify(protein, dna)
    if not ok:
        raise RuntimeError(f"constraint violation ({reason}) for {record_id!r}")
    return dna


# --------------------------------------------------------------------------- #
# Input readers                                                               #
# --------------------------------------------------------------------------- #
def read_records(path, seq_col=None, id_col=None):
    """Yield (id, protein) from a FASTA or CSV input."""
    path = str(path)
    if path.lower().endswith((".fa", ".fasta", ".faa", ".fna", ".fah")):
        for i, (rid, seq) in enumerate(parse_fasta(path)):
            yield rid or f"seq{i}", seq.upper()
        return
    # otherwise treat as CSV
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if seq_col is None:
            # best-effort auto-detect a protein-sequence column
            for cand in ("protein", "protein_sequence", "sequence", "seq", "aa"):
                if cand in reader.fieldnames:
                    seq_col = cand
                    break
            if seq_col is None:
                sys.exit(f"--seq-col required; columns are: {reader.fieldnames}")
        for i, row in enumerate(reader):
            rid = row.get(id_col) if id_col else None
            if not rid:
                rid = row.get("id") or row.get("name") or f"seq{i}"
            yield rid, row[seq_col].strip().upper()


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Reproduce the ref-7k codon-optimization scheme (protein -> DNA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--in", dest="inp", required=True,
                    help="input protein FASTA or CSV")
    ap.add_argument("--seq-col", default=None,
                    help="protein-sequence column name (CSV input)")
    ap.add_argument("--id-col", default=None,
                    help="id column name (CSV input)")
    ap.add_argument("--ref", default=DEFAULT_REF,
                    help="reference nucleotide FASTA used to learn codon usage")
    ap.add_argument("--out-fasta", default=None, help="output DNA FASTA path")
    ap.add_argument("--out-csv", default=None, help="output DNA CSV path")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="integer added to each per-record md5 seed")
    args = ap.parse_args()

    if not args.out_fasta and not args.out_csv:
        sys.exit("provide at least one of --out-fasta / --out-csv")

    wt = build_usage_table(args.ref)

    rows = []
    n_ok = 0
    for rid, protein in read_records(args.inp, args.seq_col, args.id_col):
        dna = optimize_record(rid, protein, wt, args.seed_offset)
        rows.append((rid, protein, dna))
        n_ok += 1

    if args.out_fasta:
        with open(args.out_fasta, "w") as fh:
            for rid, _protein, dna in rows:
                fh.write(f">{rid}\n{dna}\n")
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "protein", "dna"])
            w.writerows(rows)

    print(f"optimized {n_ok} sequences (all constraints verified)", file=sys.stderr)


if __name__ == "__main__":
    main()
