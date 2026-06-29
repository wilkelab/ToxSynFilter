"""
ToxNatFilterPipeline/aux_analyze_sentinel_DEseq2_stats.py

For each sentinel sequence, look up its DESeq2 stats and find its nearest
cluster neighbor (from the per-library MMseqs2 cluster assignments).  Outputs:

  1. Sentinel + cluster-neighbor summary table (baseMean, log2FC, padj, toxic call)
  2. Per-pair AA sequence diff table (position, nontoxic AA, toxic AA, ΔCharge, ΔHydro)
  3. Per-pair aggregate summary (% identity, net charge, mean hydrophobicity)

Toxic call criterion: padj < 0.05 AND log2FoldChange < -1

Usage:
    python aux_analyze_sentinel_DEseq2_stats.py
    python aux_analyze_sentinel_DEseq2_stats.py --deseq-csv /path/to/deseq.csv
"""

import argparse
from pathlib import Path

import polars as pl

# ==================== CONFIGURATION ====================
DESEQ_CSV      = "/stor/home/dhc837/ToxicityFilter/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"
CLUSTERS_CSV   = "/stor/home/dhc837/ToxicityFilter/ToxNatFilterPipeline/outputs_univariate_auc_homology/per_library_clusters/cluster_assignments_bindcraft.csv"
SENTINEL_CSV   = "/stor/home/dhc837/ToxicityFilter/ToxNatFilterPipeline/sentinel_ids.csv"
FASTA_PATH     = "/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References/reference7kLib.fa"
TOX_PADJ_THRESH  = 0.05
TOX_LOG2FC_THRESH = -1.0
MMSEQS_MIN_SEQ_ID = 0.30   # threshold used when building CLUSTERS_CSV
MMSEQS_COVERAGE   = 0.80
# =======================================================

# Kyte-Doolittle hydrophobicity
HYDRO = {
    "A": 1.8,  "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8,  "K": -3.9, "M": 1.9,  "F": 2.8,  "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
# Net charge at physiological pH (simplified)
CHARGE = {"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0, "H": 0.1}


def load_fasta(path: str) -> dict[str, str]:
    """Return {id: nucleotide_sequence} from a FASTA file."""
    seqs: dict[str, str] = {}
    current_id = None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                current_id = line[1:].split()[0]
                seqs[current_id] = ""
            elif current_id is not None:
                seqs[current_id] += line
    return seqs


def translate(nt: str) -> str:
    codon_table = {
        "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
        "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
        "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
        "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
        "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
        "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
        "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
        "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
        "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
        "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
        "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
        "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
        "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
        "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
        "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
        "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
        "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
    }
    aa = []
    for i in range(0, len(nt) - 2, 3):
        codon = nt[i:i+3].upper()
        residue = codon_table.get(codon, "?")
        if residue == "*":
            break
        aa.append(residue)
    return "".join(aa)


def net_charge(seq: str) -> float:
    return sum(CHARGE.get(aa, 0.0) for aa in seq)


def mean_hydro(seq: str) -> float:
    return sum(HYDRO.get(aa, 0.0) for aa in seq) / len(seq)


def diff_seqs(seq_a: str, seq_b: str) -> list[tuple[int, str, str, float, float]]:
    """Return list of (1-based pos, aa_a, aa_b, delta_charge, delta_hydro) for differing positions."""
    diffs = []
    for i, (a, b) in enumerate(zip(seq_a, seq_b)):
        if a != b:
            dc = CHARGE.get(b, 0.0) - CHARGE.get(a, 0.0)
            dh = HYDRO.get(b, 0.0) - HYDRO.get(a, 0.0)
            diffs.append((i + 1, a, b, dc, dh))
    return diffs


def print_section(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deseq-csv",   default=DESEQ_CSV)
    parser.add_argument("--clusters-csv", default=CLUSTERS_CSV)
    parser.add_argument("--sentinel-csv", default=SENTINEL_CSV)
    parser.add_argument("--fasta",        default=FASTA_PATH)
    args = parser.parse_args()

    # ── Load data ──────────────────────────────────────────────────────────
    sentinels_df = pl.read_csv(args.sentinel_csv)
    sentinel_ids = [s.upper() for s in sentinels_df["ID"].to_list()]

    deseq = pl.read_csv(args.deseq_csv, null_values=["NA", ""])
    clusters = pl.read_csv(args.clusters_csv).with_columns([
        pl.col("ID").str.to_uppercase().alias("ID"),
        pl.col("cluster_rep").str.to_uppercase().alias("cluster_rep"),
    ])

    nt_seqs = load_fasta(args.fasta)

    # ── Find cluster neighbors ─────────────────────────────────────────────
    sent_rows = clusters.filter(pl.col("ID").is_in(sentinel_ids))
    cluster_reps = sent_rows["cluster_rep"].to_list()

    all_members = clusters.filter(pl.col("cluster_rep").is_in(cluster_reps))

    # ── Join with DESeq2 ───────────────────────────────────────────────────
    merged = all_members.join(deseq, on="ID", how="left").with_columns(
        pl.col("ID").is_in(sentinel_ids).alias("is_sentinel"),
        (
            (pl.col("padj") < TOX_PADJ_THRESH) &
            (pl.col("log2FoldChange") < TOX_LOG2FC_THRESH)
        ).alias("toxic_call"),
    ).sort(["cluster_rep", "is_sentinel"], descending=[False, True])

    # ── TABLE 1: Sentinel + neighbor DESeq2 summary ────────────────────────
    print_section("TABLE 1 — Sentinel & cluster-neighbor DESeq2 stats")
    print(f"Toxic call criterion: padj < {TOX_PADJ_THRESH} AND log2FC < {TOX_LOG2FC_THRESH}")
    print(f"MMseqs2 clustering: min-seq-id={MMSEQS_MIN_SEQ_ID}, coverage={MMSEQS_COVERAGE}\n")

    header = f"{'ID':<12} {'Role':<10} {'Cluster rep':<14} {'Label':>11} {'baseMean':>10} {'log2FC':>8} {'padj':>10} {'Toxic?':>7}"
    print(header)
    print("-" * len(header))

    for row in merged.iter_rows(named=True):
        role  = "sentinel" if row["is_sentinel"] else "neighbor"
        toxic = "Yes" if row["toxic_call"] else "No"
        base  = f"{row['baseMean']:.1f}"   if row["baseMean"]         is not None else "NA"
        lfc   = f"{row['log2FoldChange']:.3f}" if row["log2FoldChange"] is not None else "NA"
        padj  = f"{row['padj']:.6f}"       if row["padj"]             is not None else "NA"
        print(
            f"{row['ID']:<12} {role:<10} {row['cluster_rep']:<14} "
            f"{row['label']:>11} {base:>10} {lfc:>8} {padj:>10} {toxic:>7}"
        )

    # ── Build nontoxic/toxic pairs for sequence analysis ──────────────────
    # For each cluster rep, pair the sentinel (nontoxic) with its neighbor
    pairs: list[tuple[str, str, str, str]] = []  # (nontox_id, nontox_seq, tox_id, tox_seq)

    merged_pd = merged.to_pandas()
    for rep in cluster_reps:
        cluster_rows = merged_pd[merged_pd["cluster_rep"] == rep]
        sentinel_row  = cluster_rows[cluster_rows["is_sentinel"]]
        neighbor_rows = cluster_rows[~cluster_rows["is_sentinel"]]

        if sentinel_row.empty or neighbor_rows.empty:
            continue

        sent_id = sentinel_row.iloc[0]["ID"]
        for _, nb_row in neighbor_rows.iterrows():
            nb_id = nb_row["ID"]
            if not nb_row["toxic_call"]:
                continue  # only analyze toxic neighbors

            sent_nt = nt_seqs.get(sent_id)
            nb_nt   = nt_seqs.get(nb_id)
            if sent_nt is None or nb_nt is None:
                print(f"\n  WARNING: nucleotide sequence not found for {sent_id} or {nb_id} — skipping pair")
                continue

            sent_aa = translate(sent_nt)
            nb_aa   = translate(nb_nt)

            if len(sent_aa) != len(nb_aa):
                print(f"\n  NOTE: {sent_id} ({len(sent_aa)} AA) and {nb_id} ({len(nb_aa)} AA) differ in length — skipping diff")
                continue

            pairs.append((sent_id, sent_aa, nb_id, nb_aa))

    if not pairs:
        print("\nNo nontoxic-sentinel / toxic-neighbor pairs with equal-length sequences found.")
        return

    for sent_id, sent_aa, tox_id, tox_aa in pairs:
        diffs = diff_seqs(sent_aa, tox_aa)
        n_id  = sum(1 for a, b in zip(sent_aa, tox_aa) if a == b)
        pct   = 100.0 * n_id / len(sent_aa)

        # ── TABLE 2: Per-pair AA diffs ─────────────────────────────────────
        print_section(f"TABLE 2 — AA diff: {sent_id} (nontoxic) vs {tox_id} (toxic)")
        print(f"Length: {len(sent_aa)} AA each")
        print(f"Identical positions: {n_id}/{len(sent_aa)} = {pct:.1f}%  |  Differences: {len(diffs)}")
        print()
        print(f"  {sent_id} (nontoxic): {sent_aa}")
        print(f"  {tox_id}    (toxic): {tox_aa}")
        print()

        hdr2 = f"  {'Pos':>4}  {'Nontoxic':>8}  {'Toxic':>6}  {'dCharge':>8}  {'dHydro':>8}  Notes"
        print(hdr2)
        print("  " + "-" * (len(hdr2) - 2))

        for pos, aa_a, aa_b, dc, dh in diffs:
            notes = []
            if dc != 0:
                notes.append(f"charge{dc:+.0f}")
            if abs(dh) > 1.5:
                notes.append(f"hydro{dh:+.1f}")
            note_str = "  ".join(notes)
            print(f"  {pos:>4}  {aa_a:>8}  {aa_b:>6}  {dc:>+8.1f}  {dh:>+8.2f}  {note_str}")

        charge_gain = sum(dc for _, _, _, dc, _ in diffs if dc > 0)
        charge_loss = sum(dc for _, _, _, dc, _ in diffs if dc < 0)
        print(f"\n  Net charge change across differing positions: gains={charge_gain:+.1f}  losses={charge_loss:+.1f}")

        # ── TABLE 3: Per-pair aggregate ────────────────────────────────────
        print_section(f"TABLE 3 — Aggregate physicochemical summary: {sent_id} vs {tox_id}")

        nc_sent = net_charge(sent_aa)
        nc_tox  = net_charge(tox_aa)
        mh_sent = mean_hydro(sent_aa)
        mh_tox  = mean_hydro(tox_aa)

        col_w = 22
        print(f"  {'Metric':<30} {sent_id + ' (nontoxic)':>{col_w}} {tox_id + ' (toxic)':>{col_w}} {'Difference':>{col_w}}")
        print("  " + "-" * (30 + col_w * 3 + 6))
        rows3 = [
            ("AA length",        f"{len(sent_aa)}",        f"{len(tox_aa)}",        f"{len(tox_aa)-len(sent_aa):+d}"),
            ("AA differences",   f"{len(diffs)}",           "—",                     "—"),
            ("% identity",       f"{pct:.1f}%",             "—",                     "—"),
            ("Net charge",       f"{nc_sent:+.1f}",         f"{nc_tox:+.1f}",        f"{nc_tox - nc_sent:+.1f}"),
            ("Mean hydrophobicity", f"{mh_sent:.3f}",       f"{mh_tox:.3f}",         f"{mh_tox - mh_sent:+.3f}"),
        ]
        for metric, v_sent, v_tox, v_diff in rows3:
            print(f"  {metric:<30} {v_sent:>{col_w}} {v_tox:>{col_w}} {v_diff:>{col_w}}")


if __name__ == "__main__":
    main()
