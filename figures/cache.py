"""Lightweight plot-data cache so figure *style* can be re-tweaked without re-running
heavy compute (training / inference / SHAP). A heavy script computes once, calls
``save_table``/``save_npz`` with the exact arrays it plots; the plotting code then loads
from cache on subsequent style edits via ``load_table``/``load_npz``.

Cache is keyed by a caller-chosen name; files live under figures/cache/ by default.
Storing/loading here changes nothing about the numbers — it only persists them.
"""
from __future__ import annotations
from pathlib import Path

CACHE_DIR = Path(__file__).with_name("cache")


def _p(name, ext):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}.{ext}"


def have(name, kind="table"):
    ext = "parquet" if kind == "table" else "npz"
    return _p(name, ext).exists() or (kind == "table" and _p(name, "csv").exists())


def save_table(name, df):
    """Persist a pandas or polars DataFrame (parquet, csv fallback). Returns the path."""
    try:
        import pandas as pd
        if not isinstance(df, pd.DataFrame) and hasattr(df, "to_pandas"):
            df = df.to_pandas()  # polars -> pandas
    except Exception:
        pass
    try:
        p = _p(name, "parquet"); df.to_parquet(p); return p
    except Exception:
        p = _p(name, "csv"); df.to_csv(p, index=False); return p


def load_table(name):
    """Return cached DataFrame or None."""
    import pandas as pd
    pq, csv = _p(name, "parquet"), _p(name, "csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    return None


def save_npz(name, **arrays):
    import numpy as np
    p = _p(name, "npz"); np.savez(p, **arrays); return p


def load_npz(name):
    import numpy as np
    p = _p(name, "npz")
    return dict(np.load(p, allow_pickle=True)) if p.exists() else None
