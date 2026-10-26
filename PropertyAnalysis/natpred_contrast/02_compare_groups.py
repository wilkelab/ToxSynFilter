"""Rank the sequence metrics by how strongly each separates natural from non-natural calls.

Reads the table written by 01_build_metrics.py and, for each decision rule, compares every
metric between the two consensus groups. Effect size is reported beside significance,
because a shift only matters here if it is large enough to read a design by.

Uncertainty comes from resampling design targets, not designs: designs built against the
same target are near-identical relatives, so treating them as independent evidence would
make every interval too narrow.

Two controls decide how any association may be read:
  per-cohort scopes   the three generators are predicted natural at very different rates,
                      so a metric that merely tells boltzgen from bindcraft would top the
                      pooled ranking; it only counts if it holds inside single cohorts.
  held-out models     a model given length and residue composition is compared against the
                      same model plus the order-dependent metrics. The gain is what
                      sequence arrangement adds beyond what the design is made of.

    python 02_compare_groups.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


def _find_repo_root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError("repo root not found: no parent holds both data_paths.py and colors.py")


_REPO = _find_repo_root()
sys.path.insert(0, str(_REPO))
from PropertyAnalysis._metrics_lib import METRIC_COLS  # noqa: E402

IO_DIR = Path(__file__).resolve().parent.parent / "outputs_natpred_contrast"
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 0
GROUP_COL = "family"            # cohort and target together, the resampling unit
RULES = {"canonical": "group_canonical", "stringent": "group_stringent"}

AA = list("ACDEFGHIKLMNPQRSTVWY")
COMPOSITION = ["seq_length"] + [f"ratio_{aa}" for aa in AA]

# Metrics that change when the same residues are reordered. Everything else in
# METRIC_COLS is fixed once the composition is fixed, so it cannot beat the baseline.
ORDER_DEPENDENT = [
    "max_charge_len_20", "min_charge_len_20",
    "max_gravy_len_20", "min_gravy_len_20", "max_gravy_window_9",
    "hydrophobic_moment",
    "longest_stretch_of_K", "longest_stretch_of_E",
    "longest_stretch_of_A", "longest_stretch_of_R",
    "num_E_repeats_aa", "longest_dup_substr_len", "longest_dup_occurrences",
]


# ── Effect sizes ─────────────────────────────────────────────────────────────

def auroc(y, x):
    """Area under the ROC curve for scores `x` against binary labels `y`, ties shared.

    Above 0.5 means the metric runs higher in the natural group. Returns NaN unless both
    groups are present.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    y, x = y[ok], x[ok]
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(x)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cluster_bootstrap_ci(statistic, groups, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Percentile confidence interval from resampling whole families with replacement.

    `statistic` takes an array of row indices and returns a number. Families are the
    resampling unit, so relatives cannot act as independent evidence.
    """
    groups = pd.Series(groups).to_numpy()
    index_by_group = {}
    for i, g in enumerate(groups):
        index_by_group.setdefault(g, []).append(i)
    keys = np.array(list(index_by_group.keys()), dtype=object)
    members = [np.array(index_by_group[k]) for k in keys]
    rng = np.random.default_rng(seed)

    draws = []
    for _ in range(n_draws):
        picked = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([members[p] for p in picked])
        value = statistic(rows)
        if np.isfinite(value):
            draws.append(value)
    if len(draws) < n_draws * 0.5:
        return np.nan, np.nan
    return tuple(np.percentile(draws, [2.5, 97.5]))


def partial_spearman(x, y, covariate):
    """Spearman correlation between `x` and `y` after removing `covariate` from both.

    Both variables are rank-transformed and linearly residualized, which is what keeps a
    length effect from being reported as a property effect.
    """
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(covariate)
    if ok.sum() < 3:
        return np.nan, np.nan
    rx, ry, rc = (stats.rankdata(v[ok]) for v in (x, y, covariate))
    design = np.column_stack([np.ones(rc.size), rc])
    res = [v - design @ np.linalg.lstsq(design, v, rcond=None)[0] for v in (rx, ry)]
    rho, p = stats.pearsonr(res[0], res[1])
    return float(rho), float(p)


# ── Comparisons ──────────────────────────────────────────────────────────────

def compare_binary(df, metric, scope, rule):
    """Compare one metric between the natural and non-natural consensus groups."""
    # seq_length is itself a metric as well as the covariate, so the column list is deduped.
    cols = list(dict.fromkeys([metric, "is_natural", GROUP_COL, "seq_length"]))
    sub = df[cols].dropna(subset=[metric])
    y = sub["is_natural"].to_numpy(float)
    x = sub[metric].to_numpy(float)
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None

    observed = auroc(y, x)
    lo, hi = cluster_bootstrap_ci(lambda rows: auroc(y[rows], x[rows]), sub[GROUP_COL].to_numpy())
    mw = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    rho_len, _ = partial_spearman(x, y, sub["seq_length"].to_numpy(float))

    # Standardised mean difference, reported beside the rank-based AUROC because the two
    # disagree exactly where a metric is skewed or zero-inflated, which is worth seeing.
    n1, n2 = len(pos), len(neg)
    pooled_sd = np.sqrt(((n1 - 1) * pos.var(ddof=1) + (n2 - 1) * neg.var(ddof=1)) / (n1 + n2 - 2))
    d = ((pos.mean() - neg.mean()) / pooled_sd * (1 - 3 / (4 * (n1 + n2) - 9))
         if pooled_sd > 0 else np.nan)

    return dict(
        rule=rule, scope=scope, metric=metric,
        n_natural=len(pos), n_nonnatural=len(neg),
        mean_natural=float(pos.mean()), mean_nonnatural=float(neg.mean()),
        cohens_d=float(d), abs_d=abs(float(d)),
        median_natural=float(np.median(pos)), median_nonnatural=float(np.median(neg)),
        median_diff=float(np.median(pos) - np.median(neg)),
        auroc=float(observed), auroc_lo=lo, auroc_hi=hi,
        auroc_excludes_half=bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0.5 or hi < 0.5)),
        separation=abs(float(observed) - 0.5) * 2,     # rank-biserial magnitude
        mw_p=float(mw.pvalue),
        auroc_length_adjusted=0.5 + rho_len / 2 if np.isfinite(rho_len) else np.nan,
        n_families=int(sub[GROUP_COL].nunique()),
    )


# ── The composition control ──────────────────────────────────────────────────

def composition_gain(df, scope, rule, folds=5):
    """Held-out separation from composition alone versus composition plus residue order.

    Folds are split by family so no relative of a training design is scored, which is what
    stops near-duplicates from inflating every model equally.
    """
    feature_sets = {
        "length_only": ["seq_length"],
        "composition": COMPOSITION,
        "order_only": ORDER_DEPENDENT,
        "composition_plus_order": COMPOSITION + ORDER_DEPENDENT,
        "all_metrics": METRIC_COLS,
    }
    needed = sorted({c for cols in feature_sets.values() for c in cols})
    sub = df[["is_natural", GROUP_COL, *needed]].dropna()
    y = sub["is_natural"].to_numpy(int)
    if len(np.unique(y)) < 2 or min((y == 1).sum(), (y == 0).sum()) < folds:
        return []

    groups = sub[GROUP_COL].to_numpy()
    splitter = GroupKFold(n_splits=min(folds, len(np.unique(groups))))
    rows, predictions = [], {}
    for name, cols in feature_sets.items():
        X = sub[cols].to_numpy(float)
        oof = np.full(len(y), np.nan)
        for train_idx, test_idx in splitter.split(X, y, groups):
            if len(np.unique(y[train_idx])) < 2:
                continue
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=5000, class_weight="balanced"))
            model.fit(X[train_idx], y[train_idx])
            oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        predictions[name] = oof
        scored = np.isfinite(oof)
        rows.append(dict(rule=rule, scope=scope, features=name, n_features=len(cols),
                         n=int(scored.sum()), n_natural=int((y[scored] == 1).sum()),
                         auroc_heldout=auroc(y[scored], oof[scored])))

    # Interval on the difference from the composition baseline, resampling the same
    # families for both models so the two are compared on identical designs.
    base_oof = predictions["composition"]
    base_auroc = next(r["auroc_heldout"] for r in rows if r["features"] == "composition")
    for r in rows:
        r["gain_over_composition"] = r["auroc_heldout"] - base_auroc
        lo, hi = cluster_bootstrap_ci(
            lambda rows_, this=predictions[r["features"]]:
                auroc(y[rows_], this[rows_]) - auroc(y[rows_], base_oof[rows_]),
            groups)
        r["gain_lo"], r["gain_hi"] = lo, hi
    return rows


def main():
    df = pd.read_csv(IO_DIR / "natpred_metrics.csv")
    df[GROUP_COL] = df["cohort"] + "|" + df["target_tag"]

    assoc_rows, gain_rows = [], []
    for rule, group_col in RULES.items():
        for scope in ["pooled", *sorted(df["cohort"].unique())]:
            frame = df if scope == "pooled" else df[df["cohort"] == scope]
            frame = frame[frame[group_col].isin(["natural", "nonnatural"])].copy()
            frame["is_natural"] = frame[group_col].eq("natural").astype(int)
            print(f"{rule:10s} {scope:13s} "
                  f"natural={int(frame['is_natural'].sum())} "
                  f"nonnatural={int((1 - frame['is_natural']).sum())} "
                  f"families={frame[GROUP_COL].nunique()}")

            for metric in METRIC_COLS:
                row = compare_binary(frame, metric, scope, rule)
                if row is not None:
                    assoc_rows.append(row)
            gain_rows.extend(composition_gain(frame, scope, rule))

    assoc = pd.DataFrame(assoc_rows)
    # Corrected within each rule and scope, across the metrics tested together there.
    # A metric that never varies in a cohort has no p-value, so it stays NaN and is left
    # out of the correction rather than counted as a test that could have succeeded.
    assoc["p_fdr"] = np.nan
    for (rule, scope), block in assoc.groupby(["rule", "scope"]):
        ok = block["mw_p"].notna()
        assoc.loc[block.index[ok], "p_fdr"] = multipletests(
            block.loc[ok, "mw_p"], method="fdr_bh")[1]
    assoc["significant"] = assoc["p_fdr"] < 0.05

    assoc = assoc.sort_values(["rule", "scope", "separation"], ascending=[True, True, False])
    assoc.to_csv(IO_DIR / "assoc_natpred.csv", index=False)
    pd.DataFrame(gain_rows).to_csv(IO_DIR / "composition_gain.csv", index=False)

    # The headline table: metrics that separate the pooled groups and hold within cohorts.
    cohort_scopes = sorted(df["cohort"].unique())
    held = (assoc[assoc["scope"].isin(cohort_scopes)]
            .assign(holds=lambda d: d["auroc_excludes_half"] & d["significant"])
            .groupby(["rule", "metric"])["holds"].sum()
            .rename("n_cohorts_holding"))
    top = (assoc[assoc["scope"] == "pooled"]
           .merge(held, on=["rule", "metric"])
           .sort_values(["rule", "separation"], ascending=[True, False]))
    top.to_csv(IO_DIR / "top_metrics.csv", index=False)

    cols = ["metric", "auroc", "separation", "median_natural", "median_nonnatural",
            "auroc_length_adjusted", "p_fdr", "n_cohorts_holding"]
    for rule in RULES:
        print(f"\n== {rule}: top 10 pooled metrics by separation "
              f"(n_cohorts_holding is out of {len(cohort_scopes)})")
        print(top[top["rule"] == rule][cols].head(10).to_string(index=False))

    print(f"\nwrote assoc_natpred.csv, composition_gain.csv, top_metrics.csv to {IO_DIR}")


if __name__ == "__main__":
    main()
