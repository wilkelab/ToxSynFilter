"""
ToxNatFilterPipeline/naturalness_analysis/analyze_lookalike_toxicity.py

Two analyses:

1. BindCraft "natural-looking" lookalikes (synthetic_natural_lookalikes*.csv):
   T0... BC designs whose UMAP neighbors are mostly natural sequences.
   Joined against labeled BC split CSVs to compare toxicity vs the full pool.

2. Metagenomic "synthetic-looking" lookalikes (natural_synthetic_lookalikes*.csv):
   Metagenomic sequences whose UMAP neighbors are mostly BindCraft/synthetic.
   Joined against labeled metagenomic split CSVs to compare toxicity vs the
   full labeled metagenomic pool.

Both are run over REPORT_SEEDS replicate UMAP draws (n_neighbors=15, seeds 0-9, written by
umap_neighbors_sweep.py --report-only). Seed 0 is canonical; the rest measure how much the
UMAP draw moves the lookalike sets.

Two uncertainties, deliberately kept apart
------------------------------------------
  * SAMPLING  — the lookalike sets are small (order 1e2), so a rate carries a wide binomial
    CI. This is the uncertainty the Fisher p-value reflects, and it is the one that limits
    the analysis.
  * DEFINITIONAL — which sequences land in the set depends on the UMAP draw (membership is
    only ~0.6-0.8 Jaccard-stable). Every drawn number comes from the CANONICAL draw
    (seed 0); the other nine are printed to the console and summarised in the stats CSV as
    `fisher_seeds_significant`, which is where across-draw robustness belongs.

The figure draws the binomial CI as the whisker. Replicate spread is several times tighter
and is deliberately NOT drawn as an error bar -- it would read as a precision it does not
have; `fisher_seeds_significant` in the stats CSV carries the across-draw robustness instead.
The replicates are re-analyses of ONE dataset -- the same sequences with the same labels --
so a t-test over them is not a test of independent samples: its p-value scales with how
*unstable* UMAP is (a perfectly reproducible UMAP would give SD=0 and p=0). Both tests are
written to the stats CSV with a `note` saying what each one answers; neither is hidden.

Caveats:
  * Not all lookalikes have toxicity labels (failed DESeq2/embedding inclusion). The
    no_label count is printed per replicate; rates use labeled rows only.
  * Split source breakdown (Train/Test/missing) is printed for transparency.

Sources joined:
  $TOXFILTER_DATA_ROOT/splits_mfix0611_seed5132026/
    sentinel.csv, Test_bindcraft.csv, Train_bindcraft.csv  (BC analysis)
    Test_metagenomic.csv, Train_metagenomic.csv            (meta analysis)

Outputs (in ToxNatFilterPipeline/outputs/neighbors_sweep/):
  lookalike_toxicity_labels.csv          — BC lookalike join result (canonical seed)
  meta_lookalike_toxicity_labels.csv     — metagenomic lookalike join result (canonical seed)
  lookalike_toxicity_panels.png          — 2-panel bar figure
  lookalike_toxicity_stats.csv           — Fisher, replicate t-test, Jaccard stability
"""

import sys
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



import math

import matplotlib
matplotlib.use("Agg")  # plotnine draws through matplotlib; keep it headless
import numpy as np
import pandas as pd  # plotnine cannot consume polars frames
import polars as pl
from plotnine import (aes, element_blank, facet_wrap, geom_col, geom_errorbar, geom_segment,
                      geom_text, ggplot, labs, scale_fill_manual, scale_y_continuous,
                      theme_bw)
from scipy import stats

_repo_root = _find_repo_root()
sys.path.insert(0, str(_repo_root))
from colors import UMAP_GROUP_DESIGNED, UMAP_GROUP_NATURAL  # noqa: E402
from figures.figure_style import FS  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402
from data_paths import splits_dir  # noqa: E402

OUT_DIR = _find_repo_root() / "ToxNatFilterPipeline" / "outputs" / "neighbors_sweep"

# Replicate UMAP draws written by umap_neighbors_sweep.py --report-only. Must match
# REPORT_N_NEIGHBORS_UMAP / REPORT_SEEDS there.
REPORT_TAG   = "nn15"
REPORT_SEEDS = list(range(10))
CANONICAL_SEED = REPORT_SEEDS[0]

SPLITS_DIR = splits_dir(5132026)
BC_SPLIT_FILES = {
    "sentinel":        SPLITS_DIR / "sentinel.csv",
    "Test_bindcraft":  SPLITS_DIR / "Test_bindcraft.csv",
    "Train_bindcraft": SPLITS_DIR / "Train_bindcraft.csv",
}
META_SPLIT_FILES = {
    "Test_metagenomic":  SPLITS_DIR / "Test_metagenomic.csv",
    "Train_metagenomic": SPLITS_DIR / "Train_metagenomic.csv",
}

# CLAUDE.md: 1 = toxic (depleted in M2), 0 = nontoxic
LABEL_NAMES = {0: "nontoxic", 1: "toxic"}

# Both panels carry the SAME two categories, so a bar sits in the same place and the same
# colour in each: left/green = looks natural, right/purple = looks synthetic. Which of the two
# is the lookalike minority flips between panels (natural-like is rare among BindCraft,
# synthetic-like is rare among metagenomic) -- that flip is the finding, and holding the axis
# fixed is what makes it readable. Shared categories also mean the x scale need not be freed.
BC_PANEL, META_PANEL = "BindCraft designs", "Metagenomic-mined"
NATURAL_LIKE, SYNTHETIC_LIKE = "Natural-like", "Synthetic-like"
GROUP_ORDER = [NATURAL_LIKE, SYNTHETIC_LIKE]
PANEL_ORDER = [BC_PANEL, META_PANEL]

# Fill encodes WHERE A GROUP SITS IN UMAP SPACE, not which library it came from -- that is the
# whole point of the lookalike analysis. Hexes come from colors.py, which carries the pair
# actually rendered in Fig 6b.
SPACE_OF = {NATURAL_LIKE: "natural", SYNTHETIC_LIKE: "synthetic"}

# Vertical layout above each bar, in data units (% points). The significance bracket has to
# clear the n-label *text*, not just its baseline -- at 8 pt on this panel geometry a line of
# text is ~2.3 units tall, so BRACKET_GAP carries that plus the tick and a little padding.
# Both offsets live here because the bracket height is computed from the label position; if
# they drift apart the bracket lands on top of the labels.
N_LABEL_OFFSET = 0.8
BRACKET_GAP    = 4.6
BRACKET_TICK   = 1.0


def _lookalike_path(kind: str, seed: int) -> Path:
    stem = {"bc": "synthetic_natural_lookalikes", "meta": "natural_synthetic_lookalikes"}[kind]
    return OUT_DIR / f"{stem}_{REPORT_TAG}_rs{seed}.csv"


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, in percent.

    ``p`` is the proportion itself (0-1), NOT a success count -- the formula does not need an
    integer numerator, and rounding a mean rate to a whole count before calling this shifted
    the interval off the value it was supposed to describe (~0.3 pt on the small groups, in
    opposite directions for the two panels).

    Wilson rather than normal-approximation because these counts are small and near-ish the
    boundary, where the normal interval misbehaves (and can leave [0, 1]). Note the interval
    is NOT symmetric about p: its centre is (p + z^2/2n)/(1 + z^2/n), shrunk toward 0.5. That
    shift scales with z^2/n, so it is ~1 pt on n=116 and invisible on n=6,643.
    """
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - margin) / denom * 100, (centre + margin) / denom * 100)


def load_labels(split_files: dict, label: str = "sequences") -> pl.DataFrame:
    frames = []
    for split_name, path in split_files.items():
        df = pl.read_csv(path, columns=["ID", "label"]).with_columns(
            pl.lit(split_name).alias("split_source")
        )
        frames.append(df)
        print(f"  {split_name:22s}: {len(df):>5,} labeled {label}")
    out = pl.concat(frames).unique(subset=["ID"], keep="first")
    print(f"  combined (deduped on ID): {len(out):,}\n")
    return out


def toxicity_counts(joined: pl.DataFrame) -> dict:
    return {k: int((joined["toxicity"] == k).sum()) for k in ["toxic", "nontoxic", "no_label"]}


def join_labels(lookalike_df: pl.DataFrame, id_col: str, nn_col: str,
                labels: pl.DataFrame) -> pl.DataFrame:
    return (
        lookalike_df.select(pl.col(id_col).alias("ID"), nn_col)
                    .join(labels, on="ID", how="left")
                    .with_columns(
                        pl.when(pl.col("label").is_null())
                          .then(pl.lit("no_label"))
                          .when(pl.col("label") == 1)
                          .then(pl.lit("toxic"))
                          .otherwise(pl.lit("nontoxic"))
                          .alias("toxicity"),
                        pl.col("split_source").fill_null("not_in_any_split"),
                    )
    )


def load_replicate(kind: str, seed: int, labels: pl.DataFrame) -> pl.DataFrame:
    """Read one replicate's lookalike CSV and attach toxicity labels."""
    path = _lookalike_path(kind, seed)
    if not path.exists():
        sys.exit(f"Missing {path}\n  Run: python {_repo_root}/ToxNatFilterPipeline/"
                 f"naturalness_analysis/umap_neighbors_sweep.py --report-only")
    raw = pl.read_csv(path)
    if kind == "bc":
        sub = (raw.filter(pl.col("source_dataset") == "BindCraft")
                  .filter(pl.col("seq_id").str.starts_with("T0")))
        return join_labels(sub, "seq_id", "natural_nn_count", labels)
    sub = raw.filter(pl.col("source_dataset") == "Metagenomically mined")
    return join_labels(sub, "seq_id", "synthetic_nn_count", labels)


def summarise_replicates(kind: str, labels: pl.DataFrame, name: str):
    """Return (per-seed records, {seed: set of IDs}, canonical joined frame)."""
    records, id_sets, canonical = [], {}, None
    for seed in REPORT_SEEDS:
        joined = load_replicate(kind, seed, labels)
        counts = toxicity_counts(joined)
        n_lab = counts["toxic"] + counts["nontoxic"]
        records.append({
            "seed": seed, "toxic": counts["toxic"], "nontoxic": counts["nontoxic"],
            "no_label": counts["no_label"], "n_labeled": n_lab,
            "pct_toxic": counts["toxic"] / n_lab * 100 if n_lab else float("nan"),
        })
        id_sets[seed] = set(joined["ID"].to_list())
        if seed == CANONICAL_SEED:
            canonical = joined
    print(f"\n{'=' * 70}\n{name} — per-replicate\n{'=' * 70}")
    print(f"  {'seed':>4}  {'n_labeled':>9}  {'no_label':>8}  {'toxic':>5}  {'% toxic':>7}")
    for r in records:
        print(f"  {r['seed']:>4}  {r['n_labeled']:>9,}  {r['no_label']:>8,}  "
              f"{r['toxic']:>5,}  {r['pct_toxic']:>6.2f}%")
    return records, id_sets, canonical


def mean_pairwise_jaccard(id_sets: dict) -> float:
    """Mean Jaccard over all replicate pairs — how stable set MEMBERSHIP is across draws."""
    seeds = sorted(id_sets)
    vals = [len(id_sets[a] & id_sets[b]) / len(id_sets[a] | id_sets[b])
            for i, a in enumerate(seeds) for b in seeds[i + 1:]
            if id_sets[a] or id_sets[b]]
    return float(np.mean(vals)) if vals else float("nan")


def build_stats(name, records, id_sets, pool_toxic, pool_n) -> list[dict]:
    """Fisher on the canonical counts, one-sample t over replicates, Jaccard stability."""
    canon = next(r for r in records if r["seed"] == CANONICAL_SEED)
    k, n = canon["toxic"], canon["n_labeled"]
    pool_pct = pool_toxic / pool_n * 100

    # Disjoint 2x2: lookalikes vs the REST of the pool. The figure's reference bar is the
    # full pool (which contains the lookalikes); the difference is numerically trivial here
    # but the disjoint table is what makes the test valid.
    rest_tox, rest_non = pool_toxic - k, (pool_n - n) - (pool_toxic - k)
    odds, p_fisher = stats.fisher_exact([[k, n - k], [rest_tox, rest_non]])

    # Same disjoint 2x2, evaluated per replicate draw.
    seed_ps = []
    for r in records:
        rk, rn = r["toxic"], r["n_labeled"]
        seed_ps.append(stats.fisher_exact(
            [[rk, rn - rk], [pool_toxic - rk, (pool_n - rn) - (pool_toxic - rk)]])[1])
    n_sig = sum(pv < 0.05 for pv in seed_ps)

    rates = [r["pct_toxic"] for r in records]
    t_stat, p_t = stats.ttest_1samp(rates, pool_pct)

    jac = mean_pairwise_jaccard(id_sets)
    return [
        {"pool": name, "test": "fisher_exact", "statistic": round(float(odds), 4),
         "p_value": float(p_fisher), "n": n,
         "note": f"canonical seed {CANONICAL_SEED}, {k}/{n} lookalike vs {rest_tox}/"
                 f"{rest_tox + rest_non} rest-of-pool; tests whether a lookalike sequence "
                 f"is less/more likely to be toxic. This is the claim-level test."},
        {"pool": name, "test": "t_test_replicates", "statistic": round(float(t_stat), 4),
         "p_value": float(p_t), "n": len(rates),
         "note": f"one-sample t of {len(rates)} replicate rates vs the fixed pool rate "
                 f"{pool_pct:.2f}%. Replicates are re-analyses of ONE dataset (same "
                 f"sequences, same labels), not independent samples; this p scales with "
                 f"UMAP instability, not with effect size."},
        # The bar shows the 10-draw mean but the asterisk is computed on the canonical seed,
        # so state outright how many draws individually clear p<0.05. This is what the
        # caption should quote for robustness -- it needs no assumption about which draw.
        {"pool": name, "test": "fisher_seeds_significant", "statistic": n_sig,
         "p_value": float("nan"), "n": len(records),
         "note": f"{n_sig}/{len(records)} replicate draws individually reach Fisher p<0.05 "
                 f"(per-seed p range {min(seed_ps):.4g}-{max(seed_ps):.4g})."},
        {"pool": name, "test": "jaccard_stability", "statistic": round(jac, 4),
         "p_value": float("nan"), "n": len(id_sets),
         "note": "mean pairwise Jaccard of the replicate lookalike sets; 1.0 would mean the "
                 "UMAP draw does not change which sequences are called lookalikes."},
    ]


def remainder_records(records, pool_toxic, pool_n):
    """Per-draw disjoint complement: the pool MINUS that draw's lookalikes.

    This is the group the Fisher test actually compares against, and because lookalike
    membership shifts from draw to draw the remainder shifts too -- so it carries its own
    replicate spread rather than being a single fixed number.
    """
    out = []
    for r in records:
        k, n = pool_toxic - r["toxic"], pool_n - r["n_labeled"]
        out.append({"seed": r["seed"], "toxic": k, "n_labeled": n,
                    "pct_toxic": k / n * 100})
    return out


def _bar_row(panel, label, records):
    """Canonical-seed rate + its Wilson CI, from that one draw's integer counts.

    Bars used to be the 10-draw mean, which made every number on the panel a derived
    quantity: a non-integer n, a rate that matched no actual draw, and a CI that had to be
    evaluated at a rate/n pair no 2x2 ever produced. Reading off seed 0 instead means the bar
    height, the n label, the whisker and the bracket's Fisher test all come from the same
    table. The other nine draws remain in the console tables and in
    `fisher_seeds_significant`, which is where across-draw robustness belongs.
    """
    canon = next(r for r in records if r["seed"] == CANONICAL_SEED)
    k, n = canon["toxic"], canon["n_labeled"]
    lo, hi = wilson_ci(k / n, n)
    return {"pool": panel, "group": label, "space": SPACE_OF[label], "toxic": k,
            "pct": k / n * 100, "ci_lo": lo, "ci_hi": hi, "n": n}


def build_plot_frames(bc_records, meta_records, pools):
    """Bar frame for the 2-panel figure.

    The two bars in a panel are disjoint and exhaust the library, so the full-library rate is
    just their weighted average -- it is reported to the console rather than drawn. Both bars
    are read off the canonical draw, so the panel is reproducible from one table.
    """
    bars = []
    # Which category the lookalike set maps to flips between panels: a BindCraft lookalike is
    # the natural-like one, a metagenomic lookalike is the synthetic-like one. The remainder
    # takes the other label in each case.
    specs = [
        (BC_PANEL,   NATURAL_LIKE,   SYNTHETIC_LIKE, bc_records,   *pools["bc"]),
        (META_PANEL, SYNTHETIC_LIKE, NATURAL_LIKE,   meta_records, *pools["meta"]),
    ]
    for panel, look_lbl, rest_lbl, records, pool_tox, pool_n in specs:
        rest = remainder_records(records, pool_tox, pool_n)
        for label, recs in ((look_lbl, records), (rest_lbl, rest)):
            bars.append(_bar_row(panel, label, recs))
    bar_df = pd.DataFrame(bars)
    bar_df["pool"] = pd.Categorical(bar_df["pool"], categories=PANEL_ORDER, ordered=True)
    bar_df["group"] = pd.Categorical(bar_df["group"], categories=GROUP_ORDER, ordered=True)
    bar_df = bar_df.sort_values(["pool", "group"]).reset_index(drop=True)
    bar_df["label"] = bar_df["n"].map(lambda v: f"n = {v:,}")
    return bar_df


def sig_stars(p: float) -> str:
    """Conventional significance label. 'ns' rather than a blank so a non-significant
    comparison is stated, not merely unmarked."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def build_brackets(bar_df, fisher_p: dict):
    """Pairwise-comparison brackets: one horizontal span + two downward ticks per panel.

    Height is per-panel (each sits just above that panel's tallest n label) rather than
    shared, so the metagenomic bracket does not float far above its much shorter bars.
    """
    # Numeric x on a discrete scale: the two categories sit at positions 1 and 2 in every
    # panel, so the bracket spans 1->2 and its label sits at 1.5. Categoricals cannot express
    # that midpoint, hence the numeric positions.
    segs, labels = [], []
    for panel, sub in bar_df.groupby("pool", observed=True):
        if panel not in fisher_p:
            continue
        y = (sub["ci_hi"] + N_LABEL_OFFSET).max() + BRACKET_GAP
        segs += [
            {"pool": panel, "x": 1.0, "xend": 2.0, "y": y, "yend": y},
            {"pool": panel, "x": 1.0, "xend": 1.0, "y": y, "yend": y - BRACKET_TICK},
            {"pool": panel, "x": 2.0, "xend": 2.0, "y": y, "yend": y - BRACKET_TICK},
        ]
        labels.append({"pool": panel, "x": 1.5, "y": y + 0.4,
                       "star": sig_stars(fisher_p[panel])})
    seg_df, lab_df = pd.DataFrame(segs), pd.DataFrame(labels)
    for df in (seg_df, lab_df):
        df["pool"] = pd.Categorical(df["pool"], categories=PANEL_ORDER, ordered=True)
    return seg_df, lab_df


def plot_panels(bar_df, seg_df, lab_df, stem: Path):
    p = (
        ggplot(bar_df, aes("group", "pct"))
        # Fill = which region of UMAP space the group occupies (green natural / purple
        # synthetic), so each panel pairs a group against its own complement and the colour
        # says why they were split. Palette matches Fig 6b.
        + geom_col(aes(fill="space"), width=0.68, color="black", size=0.25,
                   show_legend=False)
        + scale_fill_manual(values={"natural": UMAP_GROUP_NATURAL,
                                    "synthetic": UMAP_GROUP_DESIGNED})
        + geom_errorbar(aes(ymin="ci_lo", ymax="ci_hi"), width=0.18, size=0.35)
        + geom_text(aes("group", f"ci_hi + {N_LABEL_OFFSET}", label="label"),
                    inherit_aes=False, size=FS["annot"], va="bottom")
        # Pairwise comparison, lookalike vs its own pool. Bracket + Fisher significance;
        # 'ns' is drawn rather than left blank so the metagenomic null is stated outright
        # instead of being inferred from an absent mark. Exact p is in the stats CSV.
        + geom_segment(aes(x="x", xend="xend", y="y", yend="yend"), data=seg_df,
                       inherit_aes=False, size=0.3, color="black")
        + geom_text(aes(x="x", y="y", label="star"), data=lab_df, inherit_aes=False,
                    size=FS["title"], va="bottom")
        # expand = (mult_lower, add_lower, mult_upper, add_upper): bars flush on the axis,
        # 5% headroom for the n labels (CLAUDE.md bar convention).
        + scale_y_continuous(limits=(0, 40), breaks=[0, 10, 20, 30, 40],
                             expand=(0, 0, 0.05, 0))
        # Both scales fixed: the panels share the same two categories, and a shared y keeps the
        # real library-level contrast (BindCraft ~30% vs metagenomic ~8%) from being flattened.
        + facet_wrap("~pool")
        # "based on UMAP neighbors" qualifies the GROUPING (the x categories), not the
        # toxicity measurement -- toxicity is the DESeq2 call from the NGS depletion screen
        # and has nothing to do with UMAP.
        + labs(x="", y="% Toxic, based on UMAP neighbors")
        + theme_bw() + paper_theme() + _no_minor_x()
    )
    w, h = save_plotnine(p, stem, width_class="intermediate", aspect=0.62)
    print(f"\nSaved figure: {stem}.png  ({w} x {h} in)")


def _no_minor_x():
    from plotnine import theme
    return theme(panel_grid_minor_x=element_blank(), panel_grid_major_x=element_blank())


def print_summary(title: str, look_counts: dict, all_counts: dict) -> None:
    print("\n" + "=" * 70)
    print(f"TOXICITY SUMMARY — {title}")
    print("=" * 70)
    total_look = sum(look_counts.values())
    print(f"Lookalikes (n={total_look}):")
    for k, v in look_counts.items():
        pct = v / total_look * 100 if total_look else 0
        print(f"  {k:10s}: {v:5d}  ({pct:5.1f}%)")
    total_all = sum(all_counts.values())
    print(f"\nAll labeled (n={total_all}):")
    for k, v in all_counts.items():
        pct = v / total_all * 100
        print(f"  {k:10s}: {v:5d}  ({pct:5.1f}%)")
    labeled_look = look_counts["toxic"] + look_counts["nontoxic"]
    if labeled_look > 0 and total_all > 0:
        look_pct = look_counts["toxic"] / labeled_look * 100
        all_pct  = all_counts["toxic"]  / total_all * 100
        print(f"\nAmong LABELED rows only:")
        print(f"  lookalikes: {look_pct:5.1f}% toxic ({look_counts['toxic']}/{labeled_look})")
        print(f"  all:        {all_pct:5.1f}% toxic ({all_counts['toxic']}/{total_all})")
        if all_pct > 0:
            print(f"  ratio (look / all): {look_pct / all_pct:.2f}x")


def main() -> None:
    print("Loading BC labels from split CSVs...")
    bc_labels = load_labels(BC_SPLIT_FILES, label="BC sequences")
    print("Loading metagenomic labels from split CSVs...")
    meta_labels = load_labels(META_SPLIT_FILES, label="metagenomic sequences")

    pools = {
        "bc":   (int((bc_labels["label"] == 1).sum()),   len(bc_labels)),
        "meta": (int((meta_labels["label"] == 1).sum()), len(meta_labels)),
    }

    bc_records, bc_ids, bc_canon = summarise_replicates(
        "bc", bc_labels, "Natural-looking BindCraft")
    meta_records, meta_ids, meta_canon = summarise_replicates(
        "meta", meta_labels, "Synthetic-looking Metagenomic")

    # Canonical-seed per-ID joins, as before.
    bc_canon.write_csv(OUT_DIR / "lookalike_toxicity_labels.csv")
    meta_canon.write_csv(OUT_DIR / "meta_lookalike_toxicity_labels.csv")
    print(f"\nWrote canonical (seed {CANONICAL_SEED}) per-ID joins to {OUT_DIR}")

    print("\n" + "=" * 70)
    print(f"BC LOOKALIKE T0 IDS BY SPLIT SOURCE × TOXICITY (seed {CANONICAL_SEED})")
    print("=" * 70)
    print(bc_canon.group_by(["split_source", "toxicity"]).len()
                  .sort(["split_source", "toxicity"]))
    print("\n" + "=" * 70)
    print(f"META LOOKALIKE IDS BY SPLIT SOURCE × TOXICITY (seed {CANONICAL_SEED})")
    print("=" * 70)
    print(meta_canon.group_by(["split_source", "toxicity"]).len()
                    .sort(["split_source", "toxicity"]))

    bc_canon_counts = toxicity_counts(bc_canon)
    meta_canon_counts = toxicity_counts(meta_canon)
    print_summary("Natural-looking BindCraft vs all BC", bc_canon_counts,
                  {"toxic": pools["bc"][0], "nontoxic": pools["bc"][1] - pools["bc"][0]})
    print_summary("Synthetic-looking Metagenomic vs all Meta", meta_canon_counts,
                  {"toxic": pools["meta"][0], "nontoxic": pools["meta"][1] - pools["meta"][0]})

    # ── statistics ────────────────────────────────────────────────────────────
    rows = (build_stats("BindCraft", bc_records, bc_ids, *pools["bc"])
            + build_stats("Metagenomic", meta_records, meta_ids, *pools["meta"]))
    stats_path = OUT_DIR / "lookalike_toxicity_stats.csv"
    pd.DataFrame(rows).to_csv(stats_path, index=False)

    print("\n" + "=" * 70)
    print("STATISTICS  (both tests reported — they answer different questions)")
    print("=" * 70)
    for r in rows:
        stat = "  n/a" if math.isnan(r["p_value"]) else f"p={r['p_value']:.3g}"
        print(f"  {r['pool']:12s} {r['test']:18s} stat={r['statistic']:>9}  {stat}")
    print(f"\nWrote {stats_path}")

    # ── figure ────────────────────────────────────────────────────────────────
    bar_df = build_plot_frames(bc_records, meta_records, pools)
    # Bracket significance comes from the Fisher test (the claim-level one), never from
    # t_test_replicates -- see the module docstring.
    fisher_p = {panel: next(r["p_value"] for r in rows
                            if r["pool"] == name and r["test"] == "fisher_exact")
                for panel, name in [(BC_PANEL, "BindCraft"), (META_PANEL, "Metagenomic")]}
    seg_df, lab_df = build_brackets(bar_df, fisher_p)

    print("\nPlotted values:")
    print(bar_df[["pool", "group", "pct", "ci_lo", "ci_hi", "n"]].to_string(index=False))
    print("\nBracket significance (Fisher):")
    for panel, pv in fisher_p.items():
        print(f"  {panel:20s} p={pv:.4g}  ->  {sig_stars(pv)}")
    print("\nFull-library rates (not drawn; each panel's two bars exhaust the library):")
    for panel, (tox, n) in [(BC_PANEL, pools["bc"]), (META_PANEL, pools["meta"])]:
        print(f"  {panel:20s} {tox:,}/{n:,} = {tox / n * 100:.2f}%")
    plot_panels(bar_df, seg_df, lab_df, OUT_DIR / "lookalike_toxicity_panels")


if __name__ == "__main__":
    main()
