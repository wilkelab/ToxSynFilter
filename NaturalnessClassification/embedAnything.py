import os
import random

import numpy as np
import polars as pl
import torch

from Bio import SeqIO
from tqdm import tqdm

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

torch.cuda.empty_cache()

# ==================== SETUP ====================

# Input FASTA file
fasta_file = "/stor/home/dhc837/ToxFilter_data/Property_analysis/raw/uniref50_sample.fasta"  # <-- change this to your FASTA file path

# Create outputs directory if it doesn't exist
output_dir = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings"
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

seed = 1282026  # Fixed seed for reproducibility
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f'Device: {device}')

# ==================== LOAD DATA FROM FASTA ====================

def parse_fasta_header(record):
    """Extract fields from headers like:
    >10px_1O mol:protein length:122  50S ribosomal protein L14
    """
    parts = record.description.split()  # split on whitespace
    seq_id = record.id                  # first token, e.g. '10px_1O'
    # find the protein name: everything after 'length:NNN'
    name = ""
    for i, part in enumerate(parts):
        if part.startswith("length:"):
            name = " ".join(parts[i + 1:])
            break
    return {"ID": seq_id, "Name": name, "Protein": str(record.seq)}

records = [
    parse_fasta_header(record)
    for record in SeqIO.parse(fasta_file, "fasta")
    if str(record.seq).strip()
]
data_complete = pl.DataFrame(records)
print(f"Loaded {len(data_complete)} sequences from {fasta_file}")

# ==================== EXTRACT EMBEDDINGS ====================

# Derive output CSV name from fasta filename
fasta_stem = os.path.splitext(os.path.basename(fasta_file))[0]
toxEmbeddingsSaved = os.path.join(output_dir, f"{fasta_stem}_embeddings.csv")

if os.path.exists(toxEmbeddingsSaved):
    print(f"\n{'='*50}")
    print(f"Found existing embeddings at {toxEmbeddingsSaved}")
    print("Loading embeddings from file (skipping extraction)...")
    print(f"{'='*50}")
    embed_df = pl.read_csv(toxEmbeddingsSaved)
else:
    print(f"\n{'='*50}")
    print("Extracting embeddings...")
    print(f"{'='*50}")
    
    # Load tokenizer and model
    print("\nLoading ESMC model...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
    model.eval()  # Put in evaluation mode
    
    mean_representations = {}

    with torch.no_grad():  # disable gradient calculations
        for seq_id, sequence in tqdm(  # iterate using a nice progress bar
            data_complete.select(["ID", "Protein"]).iter_rows(),
            desc="Processing sequences",
            leave=False,
            total=len(data_complete),
        ):
            # tokenize without padding or truncation
            tokens = tokenizer([sequence], padding=False, truncation=False, return_tensors='pt')
            
            # move to device
            tokens = tokens['input_ids'].to(device)
            
            # get model output (embeddings from ESMC)
            output = model(sequence_tokens=tokens)
            
            # get the embeddings
            embeddings = output.embeddings[0]  # First and only sequence (batch size = 1)
            
            # extract the mean embeddings for the sequence, excluding [CLS] and [EOS]
            representations = embeddings[1:-1, :].detach().cpu()
            
            # compute mean representation of the sequence
            mean_representations[seq_id] = representations.mean(dim=0)

    # join embeddings and original data frame
    embed = pl.DataFrame(mean_representations).transpose(include_header=True, header_name='ID')
    embed_df = data_complete.join(embed, on='ID')
    
    # Save embeddings for future use
    embed_df.write_csv(toxEmbeddingsSaved)
    print(f"\nSaved embeddings to {toxEmbeddingsSaved}")
    print(f"Next time you run this script, embeddings will be loaded from this file!")

embed_df
