"""
NaturalnessClassification/embedDNA_FASTA.py

Translates a DNA FASTA (ATG-start, first ORF) directly to ESMC embeddings.
No intermediate protein CSV is saved.

Output CSV columns: ID, Name, Protein, column_0 … column_959

Usage:
    python embedDNA_FASTA.py
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]

# ==================== CONFIGURATION ====================
DNA_FASTA  = str(_REPO / "Dowook_colab/Ref_EvoCas.fa")
OUTPUT_DIR = str(_REPO / "Dowook_colab/embeddings")
# =======================================================

import os
import random

import numpy as np
import polars as pl
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from tqdm import tqdm

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

torch.cuda.empty_cache()
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = ('cuda' if torch.cuda.is_available()
          else 'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")


def find_and_translate(dna_sequence):
    dna = str(dna_sequence).upper()
    if not dna.startswith('ATG'):
        dna = 'ATG' + dna
    atg_pos = dna.find('ATG')
    if atg_pos == -1:
        return None
    try:
        protein = str(Seq(dna[atg_pos:]).translate(to_stop=True))
        return protein if protein else None
    except Exception:
        return None


# ── translate ──────────────────────────────────────────────────────────────────
print(f"Parsing {DNA_FASTA} ...")
records = []
for rec in SeqIO.parse(DNA_FASTA, "fasta"):
    protein = find_and_translate(rec.seq)
    if protein is None:
        print(f"  WARNING: skipping {rec.id} (no ORF / translation error)")
        continue
    name = rec.description[len(rec.id):].strip()
    records.append({"ID": rec.id, "Name": name, "Protein": protein})

print(f"Translated {len(records)} sequences")
if not records:
    raise RuntimeError("No sequences translated successfully.")

data = pl.DataFrame(records)

# ── embed ──────────────────────────────────────────────────────────────────────
fasta_stem = os.path.splitext(os.path.basename(DNA_FASTA))[0]
out_csv    = os.path.join(OUTPUT_DIR, f"{fasta_stem}_embeddings.csv")

if os.path.exists(out_csv):
    print(f"Found existing embeddings at {out_csv} — skipping extraction.")
else:
    print("Loading ESMC model...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
    model.eval()

    mean_representations = {}
    with torch.no_grad():
        for seq_id, protein in tqdm(
            data.select(["ID", "Protein"]).iter_rows(),
            desc="Embedding",
            total=len(data),
        ):
            tokens = tokenizer([protein], padding=False, truncation=False,
                               return_tensors='pt')['input_ids'].to(device)
            embeddings = model(sequence_tokens=tokens).embeddings[0]
            mean_representations[seq_id] = embeddings[1:-1, :].detach().cpu().mean(dim=0)

    embed = pl.DataFrame(mean_representations).transpose(
        include_header=True, header_name='ID'
    )
    # final CSV: ID, Name, Protein, column_0 … column_959
    data.join(embed, on='ID').write_csv(out_csv)
    print(f"Saved embeddings to {out_csv}")
