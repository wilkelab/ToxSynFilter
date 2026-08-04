from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

def find_and_translate(dna_sequence):
    """Find first ATG and translate to protein until stop codon"""
    dna_sequence = str(dna_sequence).upper()

    # Prepend ATG if sequence doesn't start with it
    if not dna_sequence.startswith('ATG'):
        dna_sequence = 'ATG' + dna_sequence

    # Find first ATG
    atg_position = dna_sequence.find('ATG')

    if atg_position == -1:
        return "No ATG found"

    # Get sequence starting from ATG
    coding_sequence = dna_sequence[atg_position:]

    # Translate using BioPython (to_stop=True stops at stop codon)
    try:
        seq = Seq(coding_sequence)
        protein = seq.translate(to_stop=True)
        return str(protein)
    except:
        return "Translation error"

# Read FASTA file
input_file = str(_REPO / "Dowook_colab/Ref_EvoCas.fa")  # Change to your filename
records = [
    {"ID": record.id, "Sequence": str(record.seq)}
    for record in SeqIO.parse(input_file, "fasta")
]
df = pd.DataFrame(records)

# Apply translation
df['Protein'] = df['Sequence'].apply(find_and_translate)

# Save to CSV
output_file = str(_REPO / "Dowook_colab/Ref_EvoCas.csv")
df.to_csv(output_file, index=False)

print(f"Done! Results saved to {output_file}")
print(f"\nProcessed {len(df)} sequences")
print(f"\nFirst few results:")
print(df[['ID', 'Sequence', 'Protein']].head())