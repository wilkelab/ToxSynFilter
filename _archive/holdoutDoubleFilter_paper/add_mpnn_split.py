"""
holdoutDoubleFilter/add_mpnn_split.py

Joins mpnn_used onto the embeddings CSV and splits it into two files.

mpnn_used is derived from master_data_teams.csv:
  True  → team used ProteinMPNN or SolubleMPNN (mpnn_model is not null / "None")
  False → team did not use MPNN

Join path:
  embeddings (global_id) → 12k_all_results (global_id, team) → master_data_teams (team, mpnn_model)

Outputs:
  EMBEDDINGS_CSV              — original file with mpnn_used column added in-place
  12k_esmc_embeddings_mpnn.csv
  12k_esmc_embeddings_no_mpnn.csv
"""

EMBEDDINGS_CSV   = "/stor/home/dhc837/ToxFilter_data/12k_all_results_esmc_embeddings.csv"
RESULTS_CSV      = "/home/dhc837/bits-to-binders/data/12k_all_results.csv"
TEAMS_CSV        = "/stor/home/dhc837/bits-to-binders/data/individual/master_data_teams.csv"
OUTPUT_DIR       = "/stor/home/dhc837/ToxFilter_data"

import os
import polars as pl

# ── Build team → mpnn_used lookup ─────────────────────────────────────────────
teams = pl.read_csv(TEAMS_CSV, ignore_errors=True)
teams = teams.with_columns(
    pl.when(
        pl.col("mpnn_model").is_null() | (pl.col("mpnn_model") == "None")
    )
    .then(pl.lit(False))
    .otherwise(pl.lit(True))
    .alias("mpnn_used")
).select(["team", "mpnn_used"])

# Leah_labs is hardcoded True in the notebook — preserve that
leah_row = pl.DataFrame({"team": ["Leah_labs"], "mpnn_used": [True]})
teams = pl.concat([teams, leah_row]).unique(subset=["team"], keep="first")

print("Team → mpnn_used:")
print(teams.sort("team"))

# ── Build global_id → team lookup ────────────────────────────────────────────
results = pl.read_csv(RESULTS_CSV, ignore_errors=True).select(["global_id", "team"])

id_to_mpnn = results.join(teams, on="team", how="left").select(["global_id", "mpnn_used"])

# ── Join onto embeddings ──────────────────────────────────────────────────────
print(f"\nLoading embeddings from {EMBEDDINGS_CSV} ...")
embed = pl.read_csv(EMBEDDINGS_CSV, ignore_errors=True)

# drop stale mpnn_used if re-running
if "mpnn_used" in embed.columns:
    embed = embed.drop("mpnn_used")

embed = embed.join(id_to_mpnn, on="global_id", how="left")

n_null = embed["mpnn_used"].is_null().sum()
if n_null:
    print(f"  WARNING: {n_null} rows could not be matched — mpnn_used will be null")

print(f"  mpnn_used distribution:")
print(embed["mpnn_used"].value_counts().sort("mpnn_used"))

# ── Save updated embeddings ───────────────────────────────────────────────────
embed.write_csv(EMBEDDINGS_CSV)
print(f"\nUpdated {EMBEDDINGS_CSV}")

# ── Split and save ────────────────────────────────────────────────────────────
mpnn_embed    = embed.filter(pl.col("mpnn_used") == True)
no_mpnn_embed = embed.filter(pl.col("mpnn_used") == False)

mpnn_path    = os.path.join(OUTPUT_DIR, "12k_esmc_embeddings_mpnn.csv")
no_mpnn_path = os.path.join(OUTPUT_DIR, "12k_esmc_embeddings_no_mpnn.csv")

mpnn_embed.write_csv(mpnn_path)
no_mpnn_embed.write_csv(no_mpnn_path)

print(f"Saved {len(mpnn_embed):,} rows    → {mpnn_path}")
print(f"Saved {len(no_mpnn_embed):,} rows → {no_mpnn_path}")
