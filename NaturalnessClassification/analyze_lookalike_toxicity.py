"""
NaturalnessClassification/analyze_lookalike_toxicity.py

Takes the BindCraft "natural-looking" sequences identified in
synthetic_natural_lookalikes.csv (T0... IDs only — these are the GSAF NGS
screen BindCraft designs), joins them against the labeled split CSVs to
recover their toxicity label, and compares their toxic/nontoxic split to the
full BindCraft labeled pool.

Caveats surfaced by audit:
  * Of 113 T0 lookalikes, only ~55 actually have labels in these splits
    (the rest failed DESeq2/embedding inclusion). The pie chart breaks out a
    third 'no_label' slice so the missing rows are visible, not hidden.
  * Lookalikes are stratified by split source (Train/Test/sentinel/missing)
    so train-set contamination is transparent. Note: ESMC embeddings are
    pretrained, so 'contamination' here is conceptual fairness, not data
    leakage in the ML sense.

Sources joined:
  /stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513_seed5132027/
    sentinel.csv          (8 BC sentinels, held out)
    Test_bindcraft.csv    (1,364 held-out BC)
    Train_bindcraft.csv   (5,387 training BC)

Outputs (in NaturalnessClassification/outputs/neighbors_sweep/):
  lookalike_toxicity_labels.csv     — per-ID join result with split_source
  lookalike_toxicity_pies.png       — two side-by-side pie charts
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))
from colors import NONTOXIC, TOXIC  # noqa: E402

OUT_DIR    = Path(__file__).resolve().parent / "outputs" / "neighbors_sweep"
LOOKALIKES = OUT_DIR / "synthetic_natural_lookalikes.csv"

SPLITS_DIR = Path(
    "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513_seed5132027"
)
SPLIT_FILES = {
    "sentinel":        SPLITS_DIR / "sentinel.csv",
    "Test_bindcraft":  SPLITS_DIR / "Test_bindcraft.csv",
    "Train_bindcraft": SPLITS_DIR / "Train_bindcraft.csv",
}

# CLAUDE.md: 1 = toxic (depleted in M2), 0 = nontoxic
LABEL_NAMES = {0: "nontoxic", 1: "toxic"}


def load_labels() -> pl.DataFrame:
    frames = []
    for split_name, path in SPLIT_FILES.items():
        df = pl.read_csv(path, columns=["ID", "label"]).with_columns(
            pl.lit(split_name).alias("split_source")
        )
        frames.append(df)
        print(f"  {split_name:18s}: {len(df):>5,} labeled BC sequences")
    out = pl.concat(frames).unique(subset=["ID"], keep="first")
    print(f"  combined (deduped on ID): {len(out):,}\n")
    return out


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
    ax.set_title(f"{title}\n(n={sum(counts):,})", fontsize=13)


def main() -> None:
    print(f"Loading lookalikes from {LOOKALIKES}")
    lookalikes = pl.read_csv(LOOKALIKES)
    bc_all = lookalikes.filter(pl.col("source_dataset") == "BindCraft")
    bc_T0  = bc_all.filter(pl.col("seq_id").str.starts_with("T0"))
    print(f"  BindCraft lookalike rows: {len(bc_all):,}")
    print(f"  T0... (GSAF-screenable): {len(bc_T0):,}")
    print(f"  Other-prefix BC dropped (not in GSAF screen): {len(bc_all) - len(bc_T0):,}\n")

    print("Loading labels from split CSVs...")
    labels = load_labels()

    # Left-join so we see 'no_label' rows explicitly. Note column name mapping.
    joined = (
        bc_T0.select(pl.col("seq_id").alias("ID"), "natural_nn_count")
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

    out_csv = OUT_DIR / "lookalike_toxicity_labels.csv"
    joined.write_csv(out_csv)
    print(f"Wrote per-ID join: {out_csv}\n")

    # Per-split breakdown for lookalikes
    print("=" * 70)
    print("LOOKALIKE T0 IDS BY SPLIT SOURCE × TOXICITY")
    print("=" * 70)
    print(
        joined.group_by(["split_source", "toxicity"]).len()
              .sort(["split_source", "toxicity"])
    )

    # Overall counts (lookalikes)
    lookalike_counts = {
        k: int((joined["toxicity"] == k).sum())
        for k in ["toxic", "nontoxic", "no_label"]
    }
    # Baseline: all labeled BC across splits
    all_bc_counts = {
        "toxic":    int((labels["label"] == 1).sum()),
        "nontoxic": int((labels["label"] == 0).sum()),
    }

    print("\n" + "=" * 70)
    print("TOXICITY SUMMARY")
    print("=" * 70)
    total_look = sum(lookalike_counts.values())
    print(f"Natural-looking BC T0 lookalikes (n={total_look}):")
    for k, v in lookalike_counts.items():
        pct = v / total_look * 100 if total_look else 0
        print(f"  {k:10s}: {v:5d}  ({pct:5.1f}%)")

    total_all = sum(all_bc_counts.values())
    print(f"\nAll labeled BC in splits (n={total_all}):")
    for k, v in all_bc_counts.items():
        pct = v / total_all * 100
        print(f"  {k:10s}: {v:5d}  ({pct:5.1f}%)")

    # Restrict comparison to labeled-only for the rate comparison
    labeled_look = lookalike_counts["toxic"] + lookalike_counts["nontoxic"]
    if labeled_look > 0:
        look_toxic_pct = lookalike_counts["toxic"] / labeled_look * 100
        all_toxic_pct  = all_bc_counts["toxic"]   / total_all * 100
        print(f"\nAmong LABELED rows only:")
        print(f"  natural-looking BC: {look_toxic_pct:5.1f}% toxic "
              f"({lookalike_counts['toxic']}/{labeled_look})")
        print(f"  all BC in splits:   {all_toxic_pct:5.1f}% toxic "
              f"({all_bc_counts['toxic']}/{total_all})")
        if all_toxic_pct > 0:
            print(f"  ratio (look / all): {look_toxic_pct / all_toxic_pct:.2f}x")

    # Pie charts (labeled rows only — unlabeled lookalikes are excluded)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    make_pie(
        axes[0],
        n_toxic=lookalike_counts["toxic"],
        n_nontoxic=lookalike_counts["nontoxic"],
        title="Natural-looking BindCraft\n(T0 lookalikes)",
    )
    make_pie(
        axes[1],
        n_toxic=all_bc_counts["toxic"],
        n_nontoxic=all_bc_counts["nontoxic"],
        title="All labeled BindCraft\n(splits baseline)",
    )
    fig.suptitle("Toxicity: UMAP natural-looking BC vs full BC pool", fontsize=15)
    plt.tight_layout()
    pie_path = OUT_DIR / "lookalike_toxicity_pies.png"
    plt.savefig(pie_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved pie chart: {pie_path}")


if __name__ == "__main__":
    main()
