"""Quantify how much the BindCraft and toxic point clouds overlap in Figure 2b.

Reads the panel's own pca_coords.csv and writes overlap_metrics.csv. The two groups
share members, so a metagenomic-only toxic row is included as the disjoint control.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")

IN_DIR = _REPO / "ToxSynFilterPipeline" / "outputs" / "Fig2_PCA_embeddings"
GRID = 200    # kernel evaluations per axis, so GRID**2 points carry the density integral
HDR = 0.95    # a point counts as inside a cloud if it lands in that cloud's densest 95%


def overlap(a, b, grid=GRID, hdr=HDR):
    """Overlap coefficient and directional containment for two 2-D point clouds.

    Returns the shared area under the two kernel densities and, for each cloud, the
    share of its points landing inside the other cloud's densest `hdr` region.
    """
    ka, kb = gaussian_kde(a.T), gaussian_kde(b.T)

    lo, hi = np.minimum(a.min(0), b.min(0)), np.maximum(a.max(0), b.max(0))
    pad = 0.1 * (hi - lo)
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], grid)
    ys = np.linspace(lo[1] - pad[1], hi[1] + pad[1], grid)
    mesh = np.stack(np.meshgrid(xs, ys), 0).reshape(2, -1)

    fa, fb = ka(mesh), kb(mesh)
    cell = (xs[1] - xs[0]) * (ys[1] - ys[0])
    # Each density must integrate to ~1 here, otherwise the grid clips a tail and the
    # overlap integral below is reported against a cloud that is partly off-grid.
    for name, f in (("a", fa), ("b", fb)):
        mass = f.sum() * cell
        assert 0.97 < mass < 1.03, f"cloud {name} integrates to {mass:.3f}, widen the grid"

    ovl = float(np.minimum(fa, fb).sum() * cell)
    ta, tb = np.quantile(ka(a.T), 1 - hdr), np.quantile(kb(b.T), 1 - hdr)
    return ovl, float((kb(a.T) >= tb).mean()), float((ka(b.T) >= ta).mean())


def self_check():
    """Confirm the overlap integral reads ~1 for one cloud against itself and ~0 when
    two clouds are pushed far apart."""
    rng = np.random.default_rng(0)
    g = rng.normal(size=(3000, 2))
    same, _, _ = overlap(g, rng.normal(size=(3000, 2)))
    far, a_in_b, _ = overlap(g, rng.normal(size=(3000, 2)) + 40)
    assert same > 0.9, f"identical distributions gave OVL {same:.3f}"
    assert far < 0.01, f"distant distributions gave OVL {far:.3f}"
    assert a_in_b < 0.01, f"distant distributions contained {a_in_b:.3%}"
    print(f"self-check OK (same {same:.3f}, far {far:.3g})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", default=str(IN_DIR))
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return

    in_dir = Path(args.in_dir)
    df = pd.read_csv(in_dir / "pca_coords.csv")
    meta = pd.read_csv(in_dir / "pca_meta.csv")
    xy = df[["PC1", "PC2"]].to_numpy()
    bc = (df["Library"] == "BindCraft").to_numpy()
    tox = (df["Toxicity"] == "Toxic").to_numpy()

    rows = []
    for label_b, mb in (("toxic (all)", tox), ("toxic (metagenomic only)", tox & ~bc)):
        ovl, a_in_b, b_in_a = overlap(xy[bc], xy[mb])
        rows.append({
            "group_a": "bindcraft", "group_b": label_b,
            "n_a": int(bc.sum()), "n_b": int(mb.sum()),
            "n_shared": int((bc & mb).sum()),
            "ovl_2d": round(ovl, 4),
            "pct_a_in_b_hdr95": round(100 * a_in_b, 2),
            "pct_b_in_a_hdr95": round(100 * b_in_a, 2),
            "pc1_var_pct": float(meta["pc1_var_pct"][0]),
            "pc2_var_pct": float(meta["pc2_var_pct"][0]),
            "n_coords_rows": int(len(df)),
            "splits_dir": str(meta["splits_dir"][0]),
        })

    out = pd.DataFrame(rows)
    for r in rows:
        print(f"\nbindcraft (n={r['n_a']:,}) vs {r['group_b']} (n={r['n_b']:,})"
              f"  shared members: {r['n_shared']:,}")
        print(f"  2-D overlap coefficient        {r['ovl_2d']:.3f}")
        print(f"  bindcraft inside toxic 95%     {r['pct_a_in_b_hdr95']:.1f}%")
        print(f"  toxic inside bindcraft 95%     {r['pct_b_in_a_hdr95']:.1f}%")

    out_path = in_dir / "overlap_metrics.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(f"Plane carries {rows[0]['pc1_var_pct'] + rows[0]['pc2_var_pct']:.1f}% "
          "of embedding variance, so these are panel overlaps, not separability.")


if __name__ == "__main__":
    main()
