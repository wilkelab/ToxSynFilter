#!/usr/bin/env python3

import sys
# EXTERNAL DEPENDENCY, not shipped and not present on the ToxFilter hosts:
# the CodonOptimize module from the Forsberg lab's ForsbergLabScripts repo. Point this
# at your own checkout (or set PYTHONPATH) before running; this script is not part of
# the reproducible pipeline.
sys.path.append('/home2/s224567/Github/ForsbergLabScripts/Siri/CodonOptimize')

import csv

# noinspection PyUnresolvedReferences
from CodonOptimize import optimize
import pandas as pd


def main(file_name, destination_path, output_file):

    pacCl_site = "CACCTGC"
    aa_holder = []
    count = 0

    try:
        with open(file_name, mode='r', newline='') as csvfile:
            reader = csv.reader(csvfile)
            header = next(reader)
            # Iterate through the data rows
            for line_index, line in enumerate(reader):
                nt_sequence = optimize(line[2], "e_coli", pacCl_site, 0.3, 0.7, 0.2)

                aa_holder.append({
                    'ID': line[0],
                    'NT_Sequence': nt_sequence,
                    'Sequence_length': len(nt_sequence),
                    'Design': line[1],
                    'Source_File': line[3]
                })

    except FileNotFoundError:
        print("Error: 'data.csv' not found. Please ensure the file exists.")
    except Exception as e:
        print(f"An error occurred: {e}")

    optimized_nt_sequences = pd.DataFrame(aa_holder)
    print("Count:", count)
    print(optimized_nt_sequences)




    optimized_nt_sequences.to_csv(destination_path+output_file, header=True, index=False)


if __name__ == "__main__":
    
    path="/home2/s224567/Files/DARPA/codon_optimizing/DARPA_bakeoff/Cas9_optimized/OG_sequences/"

    main(path+"SpCas9_Bindcraft_bakeoff.csv", "Cas9_optimized/optimized/", "SpCas9_Bindcraft_bakeoff_OPTIMIZED.csv")
    main(path+"SpCas9_Boltzgen_bakeoff.csv", "Cas9_optimized/optimized/", "SpCas9_Boltzgen_bakeoff_OPTIMIZED.csv")
    main(path+"SpCas9_RFDiffision3_bakeoff.csv", "Cas9_optimized/optimized/", "SpCas9_RFDiffision3_bakeoff_OPTIMIZED.csv")


