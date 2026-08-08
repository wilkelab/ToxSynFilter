"""Embed one fixed sequence with ESMC and save the 960-d vector.

Mirrors ToxNatFilterPipeline/data_prep/embed_sequences.py:embed_sequences() exactly:
  ESMC.from_pretrained(...).to(float32).to(device), tokenize without padding,
  drop BOS/EOS, mean-pool over residues.

Run in two different venvs and diff the outputs to see whether an esm/torch
version change moves the embeddings.

Device is forced to CPU: the comparison must hold the device constant, and CPU
avoids contending for a shared GPU. Note this measures version drift only --
the stored production embeddings came from a GPU run whose weights were
bfloat16-rounded before the float32 cast, which is a separate ~5e-3 offset.
"""
import json
import sys

import torch
from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

MODEL_NAME = "esmc_300m"
DEVICE = "cpu"

# Fixed probe sequences: one short, one binder-length, one with a rare residue.
SEQS = {
    "probe_short": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
    "probe_binder": (
        "MSKEEALKKLEEALKQLEEAKKLLEEAKKLAEEAKKQAEELAKKLLEEAKKLLEE"
        "AKKQAEEAKKLLEEAKKQAEELKKKLEEAKKLLEEAKKQAEEAKKLLEEAKKQ"
    ),
    "probe_rare": "MWCWCWHHHMNNQQEEDDKKRRSSTTYYVVAAGGPPFFLLIIMM",
}

out_path = sys.argv[1] if len(sys.argv) > 1 else "embed_probe_out.json"

print(f"esm      {__import__('importlib.metadata', fromlist=['x']).version('esm')}")
print(f"torch    {torch.__version__}")
print(f"python   {sys.version.split()[0]}")
print(f"device   {DEVICE}")

tokenizer = get_esmc_model_tokenizers()
model = ESMC.from_pretrained(MODEL_NAME).to(torch.float32).to(DEVICE)
model.eval()

vecs = {}
with torch.no_grad():
    for name, seq in SEQS.items():
        tokens = tokenizer([seq], padding=False, truncation=False,
                           return_tensors="pt")["input_ids"].to(DEVICE)
        out = model(sequence_tokens=tokens)
        v = out.embeddings[0][1:-1].mean(dim=0).cpu()
        vecs[name] = [float(x) for x in v]
        print(f"  {name:14s} dim={len(v)}  mean={v.mean():.8f}  norm={v.norm():.8f}")

with open(out_path, "w") as f:
    json.dump({
        "esm": __import__("importlib.metadata", fromlist=["x"]).version("esm"),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "device": DEVICE,
        "vectors": vecs,
    }, f)
print(f"wrote {out_path}")
