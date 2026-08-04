#!/usr/bin/env python3
"""
Bit-identity experiment: re-optimize every protein encoded by reference7kLib.fa
and compare the tool's DNA to the actual ref-7k DNA, codon-by-codon and
base-by-base. Writes bit_identity_report.txt and ref7k_reoptimized_comparison.csv.
"""

import csv
import statistics
from collections import Counter
from pathlib import Path

import protein_to_dna_ref7k_optimizer as opt

REF = opt.DEFAULT_REF
OUTDIR = Path(__file__).resolve().parent
CSV_OUT = OUTDIR / "ref7k_reoptimized_comparison.csv"
TXT_OUT = OUTDIR / "bit_identity_report.txt"


def codons(s):
    return [s[j:j + 3] for j in range(0, len(s), 3)]


def main():
    wt = opt.build_usage_table(REF)

    rows = []                      # for CSV
    per_seq_codon_id = []          # per-sequence codon identity fractions
    tot_codons = tot_codon_match = 0
    tot_bases = tot_base_match = 0
    n_bit_identical = 0
    # AA-level mismatch accounting
    aa_total = Counter()
    aa_mismatch = Counter()
    # constraint / protein guarantees
    n_bad_protein = n_bad_run = n_bad_site = 0
    n_fail = 0

    for rid, ref_dna in opt.parse_fasta(REF):
        ref_dna = ref_dna.upper()
        protein = opt.translate(ref_dna)
        try:
            my_dna = opt.optimize_record(rid, protein, wt, seed_offset=0)
        except RuntimeError:
            n_fail += 1
            continue

        # guarantees
        if opt.translate(my_dna) != protein:
            n_bad_protein += 1
        if opt.max_run(my_dna) > 4:
            n_bad_run += 1
        if any(b in my_dna for b in opt.BAD_SITES):
            n_bad_site += 1

        rc = codons(ref_dna)
        mc = codons(my_dna)
        assert len(rc) == len(mc) == len(protein), (rid, len(rc), len(mc), len(protein))

        cmatch = sum(1 for a, b in zip(rc, mc) if a == b)
        bmatch = sum(1 for a, b in zip(ref_dna, my_dna) if a == b)
        n = len(rc)

        tot_codons += n
        tot_codon_match += cmatch
        tot_bases += len(ref_dna)
        tot_base_match += bmatch

        for aa, a, b in zip(protein, rc, mc):
            aa_total[aa] += 1
            if a != b:
                aa_mismatch[aa] += 1

        cid = cmatch / n
        per_seq_codon_id.append(cid)
        bit_ident = (ref_dna == my_dna)
        if bit_ident:
            n_bit_identical += 1

        rows.append({
            "id": rid,
            "protein": protein,
            "ref7k_dna": ref_dna,
            "optimizer_dna": my_dna,
            "codon_identity": round(cid, 6),
            "bit_identical": bit_ident,
        })

    # ------------------------------------------------------------------ #
    # write comparison CSV
    # ------------------------------------------------------------------ #
    with open(CSV_OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "id", "protein", "ref7k_dna", "optimizer_dna",
            "codon_identity", "bit_identical"])
        w.writeheader()
        w.writerows(rows)

    n_seqs = len(rows)
    codon_id_overall = 100.0 * tot_codon_match / tot_codons
    base_id_overall = 100.0 * tot_base_match / tot_bases
    per_seq_pct = [100.0 * x for x in per_seq_codon_id]

    # per-AA mismatch rate, ranked by number of mismatching codon positions
    aa_rank = sorted(aa_mismatch.items(), key=lambda kv: kv[1], reverse=True)

    # ------------------------------------------------------------------ #
    # write text report
    # ------------------------------------------------------------------ #
    L = []
    L.append("ref-7k codon-optimizer :: bit-identity experiment")
    L.append("=" * 60)
    L.append(f"reference FASTA        : {REF}")
    L.append(f"sequences compared     : {n_seqs}")
    L.append(f"optimizer failures     : {n_fail}")
    L.append("")
    L.append("IDENTITY vs ACTUAL ref-7k DNA")
    L.append("-" * 60)
    L.append(f"overall codon identity : {codon_id_overall:.4f} %  "
             f"({tot_codon_match}/{tot_codons} codons)")
    L.append(f"overall base identity  : {base_id_overall:.4f} %  "
             f"({tot_base_match}/{tot_bases} bases)")
    L.append("")
    L.append("per-sequence codon identity (%)")
    L.append(f"  min    : {min(per_seq_pct):.4f}")
    L.append(f"  median : {statistics.median(per_seq_pct):.4f}")
    L.append(f"  mean   : {statistics.mean(per_seq_pct):.4f}")
    L.append(f"  max    : {max(per_seq_pct):.4f}")
    L.append("")
    L.append(f"BIT-IDENTICAL sequences: {n_bit_identical} / {n_seqs} "
             f"({100.0 * n_bit_identical / n_seqs:.4f} %)")
    L.append("")
    L.append("MISMATCH-DRIVING AMINO ACIDS (by # mismatching codon positions)")
    L.append("-" * 60)
    L.append(f"{'AA':<4}{'mismatch':>10}{'total':>10}{'mismatch_rate':>16}")
    for aa, mm in aa_rank[:8]:
        tot = aa_total[aa]
        L.append(f"{aa:<4}{mm:>10}{tot:>10}{100.0 * mm / tot:>15.2f}%")
    L.append("")
    L.append("AMINO ACIDS with HIGHEST per-residue mismatch RATE (>=200 occ)")
    L.append("-" * 60)
    rate_rank = sorted(
        ((aa, aa_mismatch[aa] / aa_total[aa], aa_total[aa])
         for aa in aa_total if aa_total[aa] >= 200),
        key=lambda kv: kv[1], reverse=True)
    for aa, rate, tot in rate_rank[:8]:
        L.append(f"{aa:<4}{100.0 * rate:>10.2f}%   (n={tot})")
    L.append("")
    L.append("CONSTRAINT / PROTEIN GUARANTEES (reproduced sequences)")
    L.append("-" * 60)
    L.append(f"protein preserved 100% : {'YES' if n_bad_protein == 0 else f'NO ({n_bad_protein} bad)'}")
    L.append(f"max homopolymer run<=4 : {'YES' if n_bad_run == 0 else f'NO ({n_bad_run} bad)'}")
    L.append(f"0 BsaI / 0 AarI sites  : {'YES' if n_bad_site == 0 else f'NO ({n_bad_site} bad)'}")
    L.append("")
    verdict = ("NO — not bit-identical to ref-7k (as expected for a stochastic scheme)."
               if n_bit_identical < n_seqs else
               "YES — bit-identical across the whole library.")
    L.append(f"VERDICT: {verdict}")
    L.append("")

    report = "\n".join(L)
    TXT_OUT.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
