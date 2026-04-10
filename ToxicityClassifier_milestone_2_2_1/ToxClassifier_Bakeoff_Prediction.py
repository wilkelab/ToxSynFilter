"""
Batch Toxicity Prediction Script
=================================
Iterates over subfolders in data/binder_sequences/, finds CSVs, extracts ESM embeddings,
runs the trained SVM classifier, and saves predictions with toxicity columns.

Outputs:
OUTPUT_DIR = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/milestone2_2_1/outputs" #change to own directory; I did this to prevent large embedding data storage on Github
Change accordingly, since embeddings folder is large

Embedding cache:
  outputs/<folder_name>_<csv_stem>_embeddings.csv        (cached per CSV)
"""

import os
import random
import glob

import numpy as np
import pandas as pd
import polars as pl
import torch

import plotnine as pln
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

torch.cuda.empty_cache()

# ==================== paths & names, config ====================

DATA_DIR = "data/binder_sequences"
OUTPUT_DIR = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/milestone2_2_1/outputs" #change to own directory; I did this to prevent large embedding data storage on Github
PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, "predictions")
EMBEDDINGS_DIR = os.path.join(OUTPUT_DIR, "embeddings")
SEED = 1282026
N_COMPONENTS = 20

# Column name candidates (case-insensitive search)
SEQ_COL_CANDIDATES = {"Sequence", "designed_sequence", "seq"}
ID_COL_CANDIDATES = {"Design", "id", "description"}

# ==================== SETUP ====================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Device: {device}")


# ==================== HELPER FUNCTIONS ====================

def find_column(df_columns: list[str], candidates: set[str]) -> str | None:
    """Return the first column name (case-insensitive) that matches any candidate."""
    lower_map = {c.lower(): c for c in df_columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def load_esmc_model():
    print("Loading ESMC model...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
    model.eval()
    return tokenizer, model


def extract_embeddings(df: pl.DataFrame, id_col: str, seq_col: str,
                       tokenizer, model) -> pl.DataFrame:
    """Extract mean per-residue embeddings for each sequence."""
    mean_representations = {}

    with torch.no_grad():
        for seq_id, sequence in tqdm(
            df.select([id_col, seq_col]).iter_rows(),
            desc="  Extracting embeddings",
            leave=False,
            total=len(df),
        ):
            tokens = tokenizer(
                [sequence], padding=False, truncation=False, return_tensors="pt"
            )
            tokens = tokens["input_ids"].to(device)
            output = model(sequence_tokens=tokens)
            embeddings = output.embeddings[0]
            representations = embeddings[1:-1, :].detach().cpu()
            mean_representations[str(seq_id)] = representations.mean(dim=0)

    embed = pl.DataFrame(mean_representations).transpose(
        include_header=True, header_name=id_col
    )
    return df.with_columns(pl.col(id_col).cast(pl.Utf8)).join(
        embed.with_columns(pl.col(id_col).cast(pl.Utf8)), on=id_col
    )


# ==================== TRAIN CLASSIFIER (same as original pipeline) ====================

def train_classifier():
    """
    Same training pipeline from the original script.
    Returns: fitted (pca, clf)
    """
    print("\n" + "=" * 50)
    print("TRAINING CLASSIFIER")
    print("=" * 50)

    # --- Load training data ---
    data_complete = pl.read_csv("data/Round1AcrToxData.csv")

    data_complete = data_complete.with_columns(
        pl.when((pl.col("padj") < 0.05) & (pl.col("log2FoldChange") < -1))
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias("label")
    )

    # --- Embeddings (cached) ---
    tox_emb_path = os.path.join(EMBEDDINGS_DIR, "embeddings.csv")

    if os.path.exists(tox_emb_path):
        print(f"Loading training embeddings from {tox_emb_path}")
        embed_df = pl.read_csv(tox_emb_path)
    else:
        print("Extracting training embeddings...")
        tokenizer, model = load_esmc_model()

        mean_representations = {}
        with torch.no_grad():
            for seq_id, sequence in tqdm(
                data_complete.select(["ID", "Protein_Sequence"]).iter_rows(),
                desc="Processing training sequences",
                leave=False,
                total=len(data_complete),
            ):
                tokens = tokenizer(
                    [sequence], padding=False, truncation=False, return_tensors="pt"
                )
                tokens = tokens["input_ids"].to(device)
                output = model(sequence_tokens=tokens)
                embeddings = output.embeddings[0]
                representations = embeddings[1:-1, :].detach().cpu()
                mean_representations[seq_id] = representations.mean(dim=0)

        embed = pl.DataFrame(mean_representations).transpose(
            include_header=True, header_name="ID"
        )
        embed_df = data_complete.join(embed, on="ID")
        embed_df.write_csv(tox_emb_path)
        print(f"Saved training embeddings to {tox_emb_path}")

    # --- PCA on full data ---
    features = embed_df.select(
        pl.col([f"column_{i}" for i in range(960)])
    )
    X_pca  = PCA(n_components=N_COMPONENTS).fit_transform(features)

    # --- Downsample nontoxic via K-means ---
    toxic_mask = embed_df["label"] == 1
    nontoxic_mask = embed_df["label"] == 0

    toxic_df = embed_df.filter(toxic_mask)
    nontoxic_df = embed_df.filter(nontoxic_mask)
    toxic_features = features.filter(toxic_mask).to_numpy()
    nontoxic_features = features.filter(nontoxic_mask).to_numpy()

    n_toxic = len(toxic_df)
    kmeans = KMeans(n_clusters=n_toxic, random_state=SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(nontoxic_features)

    selected_indices = []
    for cluster_id in range(n_toxic):
        cluster_indices = np.where(cluster_labels == cluster_id)[0]
        if len(cluster_indices) > 0:
            cluster_feats = nontoxic_features[cluster_indices]
            centroid = kmeans.cluster_centers_[cluster_id]
            distances = np.linalg.norm(cluster_feats - centroid, axis=1)
            selected_indices.append(cluster_indices[np.argmin(distances)])

    nontoxic_down = nontoxic_df[selected_indices]
    features_balanced = pl.concat([
        features.filter(toxic_mask),
        features.filter(nontoxic_mask)[selected_indices],
    ])
    embed_df_balanced = pl.concat([toxic_df, nontoxic_down])

    # Update PCA with balanced data
    print(f"\nRecomputing PCA on balanced dataset...")
    pca = PCA(n_components=N_COMPONENTS) #save pca
    X_pca_balanced = pca.fit_transform(features_balanced)

    y_balanced = embed_df_balanced["label"]

    # --- Train SVM ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_pca_balanced, y_balanced,
        test_size=0.2, random_state=SEED, stratify=y_balanced
    )
    clf = SVC(kernel="rbf", random_state=SEED, probability=True)
    clf.fit(X_train, y_train)

    y_test_pred = clf.predict(X_test)
    print(f"\nTest Accuracy: {accuracy_score(y_test, y_test_pred):.2%}")
    print(f"F1: {f1_score(y_test, y_test_pred):.3f}")

    return pca, clf


# ==================== PROCESS SINGLE CSV ====================

def process_csv(csv_path: str, folder_name: str, pca, clf,
                tokenizer, model) -> pd.DataFrame | None:
    """
    Load one CSV, extract embeddings (or load cache), run predictions,
    return a pandas DataFrame with added toxicity columns.
    """
    csv_stem = os.path.splitext(os.path.basename(csv_path))[0]
    print(f"\n  Processing: {os.path.basename(csv_path)}")

    # Load CSV
    df = pl.read_csv(csv_path)
    cols = df.columns

    # Detect sequence column
    seq_col = find_column(cols, SEQ_COL_CANDIDATES)
    if seq_col is None:
        print(f"  [SKIP] No sequence column found in {csv_path}. Columns: {cols}")
        return None

    # Detect ID column
    id_col = find_column(cols, ID_COL_CANDIDATES)

    # Cast ID to string
    df = df.with_columns(pl.col(id_col).cast(pl.Utf8))

    print(f"  ID col: '{id_col}' | Seq col: '{seq_col}' | Rows: {len(df)}")

    # Drop rows with null sequences
    original_len = len(df)
    df = df.filter(pl.col(seq_col).is_not_null())
    if len(df) < original_len:
        print(f"  Dropped {original_len - len(df)} rows with null sequences.")

    if len(df) == 0:
        print(f"  [SKIP] No valid sequences in {csv_path}")
        return None

    # Embedding cache path
    cache_path = os.path.join(
        EMBEDDINGS_DIR, f"{folder_name}__{csv_stem}__embeddings.csv"
    )

    if os.path.exists(cache_path):
        print(f"  Loading cached embeddings from {os.path.basename(cache_path)}")
        embed_df = pl.read_csv(cache_path)
    else:
        print(f"  Extracting embeddings...")
        df_for_emb = df.rename({seq_col: "Protein_Sequence"}) if seq_col != "Protein_Sequence" else df
        embed_df = extract_embeddings(df_for_emb, id_col, "Protein_Sequence", tokenizer, model)

        if seq_col != "Protein_Sequence":
            embed_df = embed_df.rename({"Protein_Sequence": seq_col})

        embed_df.write_csv(cache_path)
        print(f"  Cached embeddings to {os.path.basename(cache_path)}")

    # Check embedding columns exist
    emb_cols = [f"column_{i}" for i in range(960)]

    # PCA transform + predict
    X_ext_pca = pca.transform(embed_df.select(pl.col(emb_cols)))
    y_pred = clf.predict(X_ext_pca)
    y_prob = clf.predict_proba(X_ext_pca)

    # Build output — original columns only (drop embedding columns)
    orig_cols = [c for c in embed_df.columns if c not in emb_cols]
    result_df = embed_df.select(orig_cols).to_pandas()

    result_df["prediction"] = y_pred
    result_df["prediction_label"] = pd.Series(y_pred).map({0: "nontoxic", 1: "toxic"})
    result_df["prob_nontoxic"] = y_prob[:, 0]
    result_df["prob_toxic"] = y_prob[:, 1]
    result_df["source_file"] = os.path.basename(csv_path)

    return result_df


# ==================== MAIN LOOP ====================

def main():
    pca, clf = train_classifier()
    tokenizer, model = load_esmc_model()

    subfolders = sorted([
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    ])

    for folder_name in subfolders:
        folder_path = os.path.join(DATA_DIR, folder_name)
        csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))

        if not csv_files:
            print(f"\n[{folder_name}] No CSV files found, skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"FOLDER: {folder_name}  ({len(csv_files)} CSV file(s))")
        print(f"{'='*60}")

        out_folder = os.path.join(PREDICTIONS_DIR, folder_name)
        os.makedirs(out_folder, exist_ok=True)

        folder_results = []

        for csv_path in csv_files:
            result_df = process_csv(
                csv_path, folder_name, pca, clf, tokenizer, model
            )

            if result_df is None:
                continue

            # Save per-file predictions (original filename preserved)
            out_csv_path = os.path.join(out_folder, os.path.basename(csv_path))
            result_df.to_csv(out_csv_path, index=False)
            print(f"  Saved: {out_csv_path}")

            folder_results.append(result_df)

        # Save concatenated CSV for this folder
        if folder_results:
            combined = pd.concat(folder_results, ignore_index=True)
            combined_path = os.path.join(out_folder, "combined.csv")
            combined.to_csv(combined_path, index=False)
            print(f"\n  Combined CSV saved: {combined_path}")
            print(f"  Total rows: {len(combined)}")
            print(f"  Prediction summary:")
            print(combined["prediction_label"].value_counts().to_string())

    print(f"\n{'='*60}")
    print("ALL DONE")
    print(f"{'='*60}")
    print(f"Predictions saved under: {PREDICTIONS_DIR}/")

if __name__ == "__main__":
    main()