"""
ToxNatFilterPipeline/data_prep/embed_runner.py

Thin shared wrapper around embed_sequences.py for the scripts that need embeddings
in-process (04_predict_doublefilter_from_fasta.py, predict.py).

Why a subprocess and not an import: embed_sequences.py parses sys.argv at MODULE level
(lines 37-44, to set CUDA_VISIBLE_DEVICES before torch loads) and imports torch
unconditionally. Importing it as a library would make it read the caller's argv and pull
in torch even on CPU-only paths. Shelling out also keeps the GPU work in its own process,
which is what the project's GPU/joblib rule wants. 00_consolidate_data.py and
prepare_leah_embeddings.py already do exactly this; this module just stops it being
copy-pasted a third and fourth time.

The --prepend-m policy is never defaulted here on purpose — it is per-artifact and
load-bearing. Callers pass it explicitly; tools/embeddings_manifest.json is the record
of which artifact uses which.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_EMBED_DIMS = 960
EMB_COLS = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def _find_repo_root():
    """Repo root finder function, shared across scripts"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


EMBED_SCRIPT = _find_repo_root() / "ToxNatFilterPipeline" / "data_prep" / "embed_sequences.py"


def embed_to_csv(input_path, output_csv, prepend_m, device="cpu", input_type="auto",
                 id_col=None, seq_col=None, label_col=None, keep_cols=None,
                 model="esmc_300m"):
    """Run embed_sequences.py as a subprocess. Returns the output path.

    embed_sequences.py skips extraction entirely if output_csv already exists, so this
    is restartable. Raises CalledProcessError if the subprocess fails.
    """
    cmd = [sys.executable, str(EMBED_SCRIPT),
           "--input", str(input_path),
           "--output", str(output_csv),
           "--input-type", input_type,
           "--prepend-m", prepend_m,
           "--model", model,
           "--device", device]
    if id_col:
        cmd += ["--id", id_col]
    if seq_col:
        cmd += ["--seq", seq_col]
    if label_col:
        cmd += ["--label", label_col]
    if keep_cols:
        cmd += ["--keep-cols", *keep_cols]
    print(f"[embed_runner] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return Path(output_csv)


def load_embeddings_csv(path, id_col=None, dtype=np.float64):
    """Read an embeddings CSV -> (ids, X (n, 960) of `dtype`, df of the non-embedding cols).

    dtype defaults to float64, NOT float32. The stored CSVs hold float32 values, but every
    existing consumer read them with `to_numpy(dtype=float)` (= float64) before feeding the
    sklearn bundles. Narrowing to float32 here silently perturbs SVM decision values near
    the operating threshold and flips predictions. Do not "optimise" this to float32.

    If id_col is None the first non-embedding column is used, which makes this work for
    both the FASTA convention (ID, Name, Protein) and the table convention (whatever
    --id was).
    """
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in EMB_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} embedding columns, e.g. {missing[:3]}")
    meta_cols = [c for c in df.columns if c not in EMB_COLS]
    if id_col is None:
        if not meta_cols:
            raise ValueError(f"{path}: no non-embedding column to use as an ID")
        id_col = meta_cols[0]
    elif id_col not in df.columns:
        raise ValueError(f"{path}: no id column '{id_col}' (have: {meta_cols})")

    X = df[EMB_COLS].to_numpy(dtype=dtype)
    if not np.isfinite(X).all():
        raise ValueError(f"{path}: non-finite embedding values")
    return df[id_col].astype(str).tolist(), X, df[meta_cols]
