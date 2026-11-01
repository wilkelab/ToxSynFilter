#!/usr/bin/env python
"""Compare ESM-C pseudo-log-likelihood for sequences and composition-matched shuffles.

Saves sample IDs, RNG seed, and paired scores to assess sensitivity to residue order.

    python PropertyAnalysis/validate_esmc_pll_shuffle.py --n 8 --seed 0 --device cpu
"""
import argparse as _ap, os
_pp = _ap.ArgumentParser(add_help=False); _pp.add_argument("--device", default="cpu")
_pre, _ = _pp.parse_known_args()
if _pre.device.startswith("cuda:"):
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre.device.split(":", 1)[1]; DEV = "cuda:0"
else: DEV = _pre.device

import argparse, random, sys
from pathlib import Path
import pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = next(p for p in HERE.parents if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(REPO))
from compute_esmc_pll import pll_for_batchable, MODEL_NAME
import data_paths as dp
from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8, help="sequences per natural class")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default=str(HERE / "outputs_esmc_pll/pll_shuffle_control.csv"))
a = ap.parse_args()

src = dp.splits_dir(5132030) / "Test_combined.csv"
# Both natural classes. Held-out uniref exists only inside Test_combined.csv, so the bindcraft
# rows are dropped here rather than read from a file of their own.
d = (pd.read_csv(src, usecols=["ID", "sequence", "source_class"])
     .query("source_class != 'bindcraft'")
     .groupby("source_class", group_keys=False).head(a.n))
tok = get_esmc_model_tokenizers()
# esm picks weight precision from the host: with a GPU present it rounds the weights to
# bfloat16, on a CPU-only machine it leaves them float32, which shifts every score by ~8e-4.
# Rounding here instead means a sequence scores the same whichever kind of machine runs it.
model = (ESMC.from_pretrained(MODEL_NAME, device=torch.device("cpu"))
         .to(torch.bfloat16).to(torch.float32).to(DEV).eval())
rng = random.Random(a.seed)

rows = []
for i, (sid, s, cls) in enumerate(zip(d.ID, d.sequence, d.source_class)):
    real, _, _ = pll_for_batchable(model, tok, s, DEV, tok.mask_token_id)
    sl = list(s); rng.shuffle(sl); sh = "".join(sl)
    shuf, _, _ = pll_for_batchable(model, tok, sh, DEV, tok.mask_token_id)
    rows.append({"ID": sid, "source_class": cls, "aa_len": len(s), "pll_real": real,
                 "pll_shuffled": shuf, "real_beats_shuffle": bool(real > shuf),
                 "shuffled_sequence": sh})
    print(f"  {i+1:3d}/{len(d)} {cls[:4]} {sid[:24]:26s} real {real:+.3f}  shuffled {shuf:+.3f}  "
          f"{'OK' if real > shuf else 'FAIL'}")

r = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
r.assign(source=str(src), rng_seed=a.seed, model=MODEL_NAME).to_csv(a.out, index=False)
w = int(r.real_beats_shuffle.sum())
print(f"\n  real > shuffled in {w}/{len(r)}   "
      f"mean real {r.pll_real.mean():+.3f} vs shuffled {r.pll_shuffled.mean():+.3f}")
print(r.groupby("source_class").agg(n=("ID", "size"), wins=("real_beats_shuffle", "sum"),
                                    real=("pll_real", "mean"),
                                    shuffled=("pll_shuffled", "mean")).round(3).to_string())
print(f"  wrote {a.out}  (seed={a.seed}, source={src.name})")
