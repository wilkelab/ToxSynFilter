"""Run ESMC embedding in a subprocess and load embedding CSVs for inference.

The subprocess isolates torch/CUDA and embed_sequences.py's argument parsing.
Callers must specify the start-Met policy; tools/embeddings_manifest.json records
the policy for each artifact.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_EMBED_DIMS = 960
EMB_COLS = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def _find_repo_root():
    """Locate the repository by its data_paths.py and colors.py markers."""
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
    """Return (ids, X[n, 960], non-embedding metadata) from a CSV.

    Defaults to float64 to preserve sklearn threshold decisions made by existing
    consumers. If id_col is omitted, uses the first non-embedding column.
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
