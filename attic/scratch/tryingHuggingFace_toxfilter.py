import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import polars as pl

import polars as pl
df = pl.read_csv("/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_mfix0603.csv").select(["ID", "Protein_Sequence"])

model = AutoModelForSequenceClassification.from_pretrained(
    "EvolutionaryScale/esmc-300m-2024-12", device_map="cuda:0", num_labels=2
).eval()
tokenizer = AutoTokenizer.from_pretrained("EvolutionaryScale/esmc-300m-2024-12")

inputs = tokenizer(df["Protein_Sequence"].iloc[0], return_tensors="pt", padding=True)
inputs = {k: v.to(model.device) for k, v in inputs.items()}

with torch.inference_mode():
    output = model(**inputs)

print(f"logits shape: {tuple(output.logits.shape)}")
