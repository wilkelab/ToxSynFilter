"""
Codon-optimize a protein sequence into DNA for one species with DNAChisel.

`optimize()` reverse-translates the protein and strips the leading ATG, so the
DNA it returns encodes the protein minus its start Met.

Script adapted from Siri Kothapalli, Forsberg lab.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dnachisel import *
import numpy
numpy.random.seed(123)

def optimize(sequence, species, avoid_pattern, gc_min, gc_max, rare_codon_min_freq):

    working_sequence = reverse_translate(sequence)
    if working_sequence[:3] == "ATG":
        working_sequence = working_sequence[3:]

    seq_len = len(working_sequence)

    problem = DnaOptimizationProblem(
        sequence=str(working_sequence),
        constraints=[
            AvoidPattern(avoid_pattern),
            AvoidPattern("AAAAA"),
            AvoidPattern("TTTTT"),
            AvoidRareCodons(rare_codon_min_freq, species=species, codon_usage_table=None, location=None, boost=1.0),
            EnforceGCContent(mini=gc_min, maxi=gc_max, window=30, boost=0.1),
            EnforceTranslation(location=(0, seq_len))

        ],
        objectives=[CodonOptimize(species=species, location=(0, seq_len))]
    )

    try:
        problem.resolve_constraints()
        problem.optimize()
    except Exception as e:  # Any constraint failure (usually GC) triggers one retry with the GC window widened to 0.2-0.9.
        print(f"Strict optimization failed: {e}")
        print("Retrying with relaxed GC constraints...")

        problem = DnaOptimizationProblem(
            sequence=str(working_sequence),
            constraints=[

                AvoidPattern(avoid_pattern),
                AvoidPattern("AAAAA"),
                AvoidPattern("TTTTT"),
                AvoidRareCodons(rare_codon_min_freq, species=species, codon_usage_table=None, location=None, boost=1.0),
                EnforceGCContent(mini=0.2, maxi=0.9, window=30, boost=0.1),
                EnforceTranslation(location=(0, seq_len))

            ],
            objectives=[CodonOptimize(species=species, location=(0, seq_len))]
        )
        problem.resolve_constraints()
        problem.optimize()
    return problem.sequence


