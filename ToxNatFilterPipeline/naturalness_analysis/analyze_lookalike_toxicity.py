"""
ToxNatFilterPipeline/naturalness_analysis/analyze_lookalike_toxicity.py

Two analyses:

1. BindCraft "natural-looking" lookalikes (synthetic_natural_lookalikes.csv):
   T0... BC designs whose UMAP neighbors are mostly natural sequences.
   Joined against labeled BC split CSVs to compare toxicity vs the full pool.

2. Metagenomic "synthetic-looking" lookalikes (natural_synthetic_lookalikes.csv):
   Metagenomic sequences whose UMAP neighbors are mostly BindCraft/synthetic.
   Joined against labeled metagenomic split CSVs to compare toxicity vs the
   full labeled metagenomic pool.

Caveats:
  * Not all lookalikes have toxicity labels (failed DESeq2/embedding inclusion).
    Pie charts show a 'no_label' slice so missing rows are visible.
  * Split source breakdown (Train/Test/missing) is printed for transparency.

Sources joined:
  $TOXFILTER_DATA_ROOT/splits_mfix0611_seed5132026/
    sentinel.csv, Test_bindcraft.csv, Train_bindcraft.csv  (BC analysis)
    Test_metagenomic.csv, Train_metagenomic.csv            (meta analysis)

Outputs (in ToxNatFilterPipeline/outputs/neighbors_sweep/):
  lookalike_toxicity_labels.csv          — BC lookalike join result
  meta_lookalike_toxicity_labels.csv     — metagenomic lookalike join result
  lookalike_toxicity_pies.png            — pie charts for both analyses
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



import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

_repo_root = _find_repo_root()
sys.path.insert(0, str(_repo_root))
from colors import NONTOXIC, TOXIC  # noqa: E402
from figures.figure_style import apply_style, FS, WIDTHS, save_figure  # noqa: E402
from data_paths import splits_dir  # noqa: E402

apply_style()

OUT_DIR              = _find_repo_root() / "ToxNatFilterPipeline" / "outputs" / "neighbors_sweep"
LOOKALIKES_BC        = OUT_DIR / "synthetic_natural_lookalikes.csv"
LOOKALIKES_META      = OUT_DIR / "natural_synthetic_lookalikes.csv"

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


def make_pie(ax, n_toxic: int, n_nontoxic: int, title: str) -> None:
    counts = [n_toxic, n_nontoxic]
    labels = [f"toxic\n(n={n_toxic})", f"nontoxic\n(n={n_nontoxic})"]
    ax.pie(
        counts,
        labels=labels,
        autopct="%1.1f%%",
        colors=[TOXIC, NONTOXIC],
        startangle=90,
        wedgeprops=dict(edgecolor="white"),
    )
    ax.set_title(f"{title}\n(n={sum(counts):,})", fontsize=FS["subtitle"])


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


def main() -> None:
    # ------------------------------------------------------------------ #
    # 1. BC natural-looking lookalikes (synthetic_natural_lookalikes.csv) #
    # ------------------------------------------------------------------ #
    print(f"Loading BC lookalikes from {LOOKALIKES_BC}")
    bc_lookalikes_raw = pl.read_csv(LOOKALIKES_BC)
    bc_all = bc_lookalikes_raw.filter(pl.col("source_dataset") == "BindCraft")
    bc_T0  = bc_all.filter(pl.col("seq_id").str.starts_with("T0"))
    print(f"  BindCraft lookalike rows: {len(bc_all):,}")
    print(f"  T0... (GSAF-screenable): {len(bc_T0):,}")
    print(f"  Other-prefix BC dropped: {len(bc_all) - len(bc_T0):,}\n")

    print("Loading BC labels from split CSVs...")
    bc_labels = load_labels(BC_SPLIT_FILES, label="BC sequences")

    bc_joined = join_labels(bc_T0, "seq_id", "natural_nn_count", bc_labels)

    out_csv = OUT_DIR / "lookalike_toxicity_labels.csv"
    bc_joined.write_csv(out_csv)
    print(f"Wrote per-ID join: {out_csv}\n")

    print("=" * 70)
    print("BC LOOKALIKE T0 IDS BY SPLIT SOURCE × TOXICITY")
    print("=" * 70)
    print(bc_joined.group_by(["split_source", "toxicity"]).len()
                   .sort(["split_source", "toxicity"]))

    bc_look_counts = toxicity_counts(bc_joined)
    all_bc_counts  = {"toxic": int((bc_labels["label"] == 1).sum()),
                      "nontoxic": int((bc_labels["label"] == 0).sum())}
    print_summary("Natural-looking BindCraft vs all BC", bc_look_counts, all_bc_counts)

    # ------------------------------------------------------------------ #
    # 2. Meta synthetic-looking lookalikes (natural_synthetic_lookalikes) #
    # ------------------------------------------------------------------ #
    print(f"\nLoading meta lookalikes from {LOOKALIKES_META}")
    meta_lookalikes_raw = pl.read_csv(LOOKALIKES_META)
    meta_all = meta_lookalikes_raw.filter(
        pl.col("source_dataset") == "Metagenomically mined"
    )
    print(f"  Metagenomic lookalike rows: {len(meta_all):,}\n")

    print("Loading metagenomic labels from split CSVs...")
    meta_labels = load_labels(META_SPLIT_FILES, label="metagenomic sequences")

    meta_joined = join_labels(meta_all, "seq_id", "synthetic_nn_count", meta_labels)

    meta_out_csv = OUT_DIR / "meta_lookalike_toxicity_labels.csv"
    meta_joined.write_csv(meta_out_csv)
    print(f"Wrote per-ID join: {meta_out_csv}\n")

    print("=" * 70)
    print("META LOOKALIKE IDS BY SPLIT SOURCE × TOXICITY")
    print("=" * 70)
    print(meta_joined.group_by(["split_source", "toxicity"]).len()
                     .sort(["split_source", "toxicity"]))

    meta_look_counts = toxicity_counts(meta_joined)
    all_meta_counts  = {"toxic": int((meta_labels["label"] == 1).sum()),
                        "nontoxic": int((meta_labels["label"] == 0).sum())}
    print_summary("Synthetic-looking Metagenomic vs all Meta", meta_look_counts, all_meta_counts)

    # ------------------------------------------------------------------ #
    # Pie charts                                                           #
    # ------------------------------------------------------------------ #
    # Built at the FINAL two_col width. save_figure() scales a figure uniformly to the
    # width class, but matplotlib text is sized in points and does not scale with it --
    # laying out at 20 in and then shrinking to 7.008 in made every label ~3x oversized
    # and clipped the panel titles off the top of the canvas.
    fig, axes = plt.subplots(1, 4, figsize=(WIDTHS["two_col"], 2.6))
    # Line breaks only -- the wording is fixed. Four panels across two_col leaves ~1.75 in
    # each, and these titles run past that on one line (the first was clipped off the
    # canvas, the last two collided).
    make_pie(axes[0], bc_look_counts["toxic"],   bc_look_counts["nontoxic"],
             "Natural-like BindCraft\n(UMAP)")
    make_pie(axes[1], all_bc_counts["toxic"],    all_bc_counts["nontoxic"],
             "all BindCraft\nsequences")
    make_pie(axes[2], meta_look_counts["toxic"], meta_look_counts["nontoxic"],
             "Synthetic-like\nMetagenomic")
    make_pie(axes[3], all_meta_counts["toxic"],  all_meta_counts["nontoxic"],
             "all Metagenomic-mined\nsequences")
    fig.suptitle("Toxicity: UMAP lookalikes vs full pools", fontsize=FS["title"])
    # Reserve the top strip for the suptitle; without it tight_layout packs the panel
    # titles straight through it.
    plt.tight_layout(rect=(0, 0, 1, 0.90))
    pie_stem = OUT_DIR / "lookalike_toxicity_pies"
    save_figure(fig, pie_stem, width_class="two_col")
    plt.close()
    print(f"\nSaved pie chart: {pie_stem}.png")

    # ------------------------------------------------------------------ #
    # Bar chart                                                            #
    # ------------------------------------------------------------------ #
    groups = [
        ("Natural-looking\nBindCraft",       bc_look_counts),
        ("All labeled\nBindCraft",           all_bc_counts),
        ("Synthetic-looking\nMetagenomic",   meta_look_counts),
        ("All labeled\nMetagenomic",         all_meta_counts),
    ]

    x      = range(len(groups))
    labels = [g[0] for g in groups]
    totals = [c["toxic"] + c["nontoxic"] for _, c in groups]
    tox_pct = [c["toxic"] / t * 100 if t else 0 for (_, c), t in zip(groups, totals)]

    fig2, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(x, tox_pct, color=TOXIC)

    for i, (bar, tot) in enumerate(zip(bars, totals)):
        ax.text(i, bar.get_height() + 0.5, f"n={tot}", ha="center", va="bottom",
                fontsize=FS["annot"], color="black")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=FS["tick"])
    ax.set_ylabel("% toxic (of labeled)")
    ax.set_title("Toxicity rate: UMAP lookalikes vs full pools", fontsize=FS["subtitle"])
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    bar_stem = OUT_DIR / "lookalike_toxicity_bars"
    save_figure(fig2, bar_stem, width_class="intermediate")
    plt.close()
    print(f"Saved bar chart: {bar_stem}.png")


if __name__ == "__main__":
    main()
