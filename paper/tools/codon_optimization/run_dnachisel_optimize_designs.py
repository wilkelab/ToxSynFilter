#!/usr/bin/env python3
"""Codon-optimize the designed order-list proteins with DNAChisel 3.2.16.

Uses E. coli codons, avoids CACCTGC (an AarI site), and sets GC 0.3-0.7 with a minimum
codon frequency of 0.2. Records how the 46 designed order-list sequences were optimized;
the 26 GSAF reference rows kept the nucleotides they were ordered with. The workbook now
stores each row's post-optimization nt_source, so DESIGN_SRC selects nothing today and
this is a record of method rather than a re-runnable step.
Writes designs_dnachisel_optimized.csv.
"""
import sys, itertools, re, os, contextlib
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)                   # so `from CodonOptimize import optimize` resolves
import pandas as pd
from CodonOptimize import optimize          # the unmodified Forsberg script: imports dnachisel, seeds numpy at 123

XLSX = os.path.join(_REPO, "validation/order_list/collated_order_list_draft_0710_26.xlsx")
OUT  = os.path.join(_HERE, "designs_dnachisel_optimized.csv")
DESIGN_SRC = "revtrans_ref7k_scheme_bsaI_aarI_free"   # nt_source value marking the rows to (re)optimize

# --- codon table for verification only ---
FWD = "TCAG"; AAO = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
c2a = {a+b+c: AAO[i] for i, (a, b, c) in enumerate(itertools.product(FWD, repeat=3))}
tr  = lambda s: "".join(c2a.get(str(s).upper()[j:j+3], "X") for j in range(0, len(str(s))-2, 3))
mrun = lambda s: max((len(m.group()) for m in re.finditer(r'(.)\1*', str(s))), default=0)

def main():
    d = pd.read_excel(XLSX)
    des = d[d.nt_source == DESIGN_SRC].copy()
    print(f"optimizing {len(des)} design proteins with exact CodonOptimize.optimize("
          f"e_coli, CACCTGC/AarI, 0.3, 0.7, 0.2) ...")
    rows, fails = [], []
    devnull = open(os.devnull, "w")
    for _, r in des.iterrows():
        prot = str(r["sequence"])                       # expressed protein, leading start Met included
        try:
            # optimize() reverse-translates then strips a leading ATG -> nt encodes protein-minus-start-Met
            with contextlib.redirect_stderr(devnull), contextlib.redirect_stdout(devnull):
                nt = str(optimize(prot, "e_coli", "CACCTGC", 0.3, 0.7, 0.2)).upper()
        except Exception as e:
            fails.append((r.ID, str(e)[:60])); nt = ""
        rows.append({
            "ID": r.ID, "protein": prot, "dnachisel_nt": nt, "nt_len": len(nt),
            "encodes_prot_minus_M": tr(nt).rstrip("*") == prot[1:],
            "maxrun": mrun(nt),
            "AarI": nt.count("CACCTGC") + nt.count("GCAGGTG"),
            "BsaI": nt.count("GGTCTC") + nt.count("GAGACC"),
        })
    o = pd.DataFrame(rows)
    o.to_csv(OUT, index=False)
    print(f"failures: {fails if fails else 'none'}")
    print(f"all encode protein-minus-M: {bool(o.encodes_prot_minus_M.all())} ({int(o.encodes_prot_minus_M.sum())}/{len(o)})")
    print(f"max homopolymer run: {o.maxrun.max()} | AarI total: {int(o.AarI.sum())} | BsaI total: {int(o.BsaI.sum())}")
    print("wrote", OUT)

if __name__ == "__main__":
    main()
