"""
filter_syntheticPDB.py

Remove de novo designed / synthetic construct entries from a PDB-derived
embeddings CSV by querying the RCSB PDB GraphQL API.

Synthetic entries are flagged if ANY of these is true:
  - NCBI taxonomy ID = 32630  ("synthetic construct")
  - NCBI taxonomy ID = 28384  ("other sequences" — catch-all for artificial)
  - Source organism scientific name contains "synthetic" or "designed"
  - Entry-level keywords contain "DE NOVO", "DESIGNED PROTEIN", etc.

Chain-level resolution: when the API flags a specific entity as synthetic
(via taxonomy/organism), only the chains belonging to that entity are removed.
Entry-level keyword hits (struct_keywords) still remove the whole entry.

Usage:
    python filter_synthetic.py
    python filter_synthetic.py --input my_embeddings.csv --output filtered.csv
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

# ── Configure ──────────────────────────────────────────────────────────────────
INPUT_CSV    = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/cdhit90PDB_embeddings.csv"
OUTPUT_CSV   = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/cdhit90PDB_embeddings_nosynthetic.csv"
SYNTHETIC_CSV = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/cdhit90PDB_embeddings_synthetic.csv"

SYNTHETIC_TAXIDS = {32630, 28384}
SYNTHETIC_KEYWORDS = {"de novo", "designed protein", "synthetic construct",
                      "protein design", "computational design"}

# Name-column keyword filter — any row whose Name contains one of these
# (case-insensitive substring match) is flagged as synthetic/designed.
# Camelid nanobodies are kept via the CAMELID_TERMS allowlist below.
#
# "fusion protein" removed: too many natural viral fusion proteins (HIV gp41,
# influenza HA, etc.) share this term. The API already catches designed fusions.
NAME_BLOCK_TERMS = [
    "de novo", "designed", "computationally", "hallucinated",
    "darpin", "monobody", "affibody", "minibinder",
    "synthetic nanobody", "synthetic consensus", "synthetic epcr",
    "engineered protein", "engineered antibody", "engineered calmodulin",
    "consensus engineered", "redesigned",
    "chimeric protein",
    "scaffold protein", "scaffoldin", "scaffolding protein",
    "binder",           # catches "minibinder", "designed binder", etc.
]

# If ANY of these terms appear in the Name, override the block and KEEP the row
# (natural camelid single-domain antibodies are fine)
CAMELID_KEEP_TERMS = [
    "camel", "llama", "lama", "alpaca", "camelid",
    "nanobody", "vhh", "single domain antibody",
]

RCSB_GRAPHQL = "https://data.rcsb.org/graphql"
BATCH_SIZE   = 100   # IDs per GraphQL request
RETRY_DELAY  = 2     # seconds between retries on HTTP error
# ──────────────────────────────────────────────────────────────────────────────


# auth_asym_ids added so we can flag at chain level rather than entry level
QUERY = """
query GetSourceOrg($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    struct_keywords {
      pdbx_keywords
    }
    polymer_entities {
      rcsb_entity_source_organism {
        ncbi_taxonomy_id
        scientific_name
      }
      rcsb_polymer_entity_container_identifiers {
        auth_asym_ids
      }
    }
  }
}
"""


def query_batch(pdb_ids: list[str]) -> dict:
    """Query RCSB GraphQL for a batch of PDB IDs.

    Returns a dict keyed by lowercase PDB ID:
      {
        "entry_synthetic": bool,       # True → remove ALL chains (keyword hit)
        "synthetic_chains": set[str],  # auth_asym_ids of synthetic entities only
      }
    """
    resp = requests.post(
        RCSB_GRAPHQL,
        json={"query": QUERY, "variables": {"ids": pdb_ids}},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    result = {}
    for entry in data.get("data", {}).get("entries", []) or []:
        pdb_id = entry["rcsb_id"].lower()
        entry_synthetic = False
        synthetic_chains: set[str] = set()

        # Entry-level keyword check — flags the whole entry
        kw_block = entry.get("struct_keywords") or {}
        keywords = (kw_block.get("pdbx_keywords") or "").lower()
        if any(k in keywords for k in SYNTHETIC_KEYWORDS):
            entry_synthetic = True

        # Per-entity organism check — only flag chains of that entity
        for entity in entry.get("polymer_entities") or []:
            entity_is_synthetic = False
            for org in entity.get("rcsb_entity_source_organism") or []:
                taxid = org.get("ncbi_taxonomy_id")
                name  = (org.get("scientific_name") or "").lower()
                if taxid in SYNTHETIC_TAXIDS:
                    entity_is_synthetic = True
                if "synthetic" in name or "designed" in name:
                    entity_is_synthetic = True

            if entity_is_synthetic:
                chain_ids = (
                    (entity.get("rcsb_polymer_entity_container_identifiers") or {})
                    .get("auth_asym_ids") or []
                )
                synthetic_chains.update(chain_ids)

        result[pdb_id] = {
            "entry_synthetic": entry_synthetic,
            "synthetic_chains": synthetic_chains,
        }
    return result


def get_synthetic_and_natural_full_ids(
    df: pd.DataFrame,
) -> tuple[set[str], set[str]]:
    """Return (synthetic_full_ids, confirmed_natural_full_ids).

    synthetic_full_ids       — IDs whose own entity (or whole entry) is synthetic.
    confirmed_natural_full_ids — IDs the API explicitly confirmed as non-synthetic
                                 (real organism, no entry-level keyword hit).
                                 These override the name-based filter so that a
                                 natural chain in complex with a designed binder is
                                 not accidentally removed because the entry title
                                 mentions "binder" / "designed".

    Chain-level resolution: co-crystal partners that happen to share a PDB entry
    with a synthetic construct are NOT removed unless their own entity is synthetic
    or the entry-level keywords flag the whole entry.
    """
    id_lower = df["ID"].str.lower()
    # pdb_id is everything before the first underscore
    pdb_id_series = id_lower.str.split("_").str[0]

    # Map pdb_id -> [(full_id, chain), ...]
    pdb_to_rows: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for full_id, pdb_id in zip(id_lower, pdb_id_series):
        # chain is everything after the first underscore
        chain = full_id[len(pdb_id) + 1:] if "_" in full_id else ""
        pdb_to_rows[pdb_id].append((full_id, chain))

    unique_pdb_ids = list(pdb_to_rows.keys())
    total = len(unique_pdb_ids)
    synthetic_full_ids: set[str] = set()
    confirmed_natural_full_ids: set[str] = set()

    print(f"Querying RCSB for {total} unique PDB entries in batches of {BATCH_SIZE}...")
    for i in range(0, total, BATCH_SIZE):
        batch = unique_pdb_ids[i:i + BATCH_SIZE]
        for attempt in range(3):
            try:
                result = query_batch(batch)
                break
            except requests.RequestException as e:
                print(f"  Batch {i//BATCH_SIZE + 1} attempt {attempt+1} failed: {e}")
                time.sleep(RETRY_DELAY)
        else:
            print(f"  WARNING: batch {i//BATCH_SIZE + 1} failed after 3 attempts — skipping")
            result = {}

        n_flagged = 0
        for pdb_id, info in result.items():
            rows = pdb_to_rows.get(pdb_id, [])
            if info["entry_synthetic"]:
                # Entry-level keyword hit — remove all chains
                for full_id, _ in rows:
                    synthetic_full_ids.add(full_id)
                    n_flagged += 1
            else:
                # Entity-level hit — remove only synthetic chains; mark the rest
                # as confirmed natural (API returned data and they're not synthetic).
                syn_chains_upper = {c.upper() for c in info["synthetic_chains"]}
                for full_id, chain in rows:
                    if chain.upper() in syn_chains_upper:
                        synthetic_full_ids.add(full_id)
                        n_flagged += 1
                    else:
                        # This specific chain's entity was not flagged by the API —
                        # it is confirmed natural and should not be removed by the
                        # name filter (e.g. target in a "designed binder" complex).
                        confirmed_natural_full_ids.add(full_id)

        print(f"  Batch {i//BATCH_SIZE + 1}/{(total-1)//BATCH_SIZE + 1}  "
              f"({len(batch)} entries, {n_flagged} synthetic rows in this batch)")
        time.sleep(0.1)  # be polite to the API

    print(f"\nTotal synthetic rows found by API:          {len(synthetic_full_ids)}")
    print(f"Total confirmed-natural rows (API rescued): {len(confirmed_natural_full_ids)}")
    return synthetic_full_ids, confirmed_natural_full_ids


def flag_by_name(df: pd.DataFrame) -> pd.Series:
    """
    Return a boolean Series: True = row should be removed based on Name column.
    Logic:
      - Block if Name contains any NAME_BLOCK_TERMS
      - BUT keep if Name also contains any CAMELID_KEEP_TERMS
        (natural camelid single-domain antibodies / VHH domains are legitimate)
    """
    names = df["Name"].fillna("").str.lower()
    blocked = pd.Series(False, index=df.index)
    for term in NAME_BLOCK_TERMS:
        blocked |= names.str.contains(term, regex=False)

    # Override: if name signals a natural camelid antibody, keep it
    camelid = pd.Series(False, index=df.index)
    for term in CAMELID_KEEP_TERMS:
        camelid |= names.str.contains(term, regex=False)

    return blocked & ~camelid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",     default=INPUT_CSV)
    parser.add_argument("--output",    default=OUTPUT_CSV)
    parser.add_argument("--synthetic", default=SYNTHETIC_CSV)
    args = parser.parse_args()

    print(f"Loading {args.input}...")
    df = pd.read_csv(args.input)
    print(f"  {len(df)} rows loaded.")

    # ── 1. Name-based filter (disabled — too many false positives on natural
    #        sequences co-crystallized with synthetic stabilizers/binders) ──
    # name_mask = flag_by_name(df)
    # print(f"\nName-based filter: flagged {name_mask.sum()} rows as synthetic/designed.")

    # ── 2. RCSB API filter — chain-level resolution ────────────────────────
    synthetic_full_ids, confirmed_natural_full_ids = get_synthetic_and_natural_full_ids(df)
    id_lower = df["ID"].str.lower()
    api_mask = id_lower.isin(synthetic_full_ids)
    print(f"RCSB API filter: flagged {api_mask.sum()} rows as synthetic/designed.")

    # ── 3. Combined ────────────────────────────────────────────────────────
    combined_mask = api_mask
    n_removed = combined_mask.sum()
    df_filtered  = df[~combined_mask]
    df_synthetic = df[combined_mask]

    print(f"\nTotal removed: {n_removed} rows ({n_removed/len(df)*100:.1f}%)")
    print(f"Remaining:     {len(df_filtered)} rows.")

    df_filtered.to_csv(args.output, index=False)
    print(f"Saved → {args.output}")

    df_synthetic.to_csv(args.synthetic, index=False)
    print(f"Synthetic rows saved → {args.synthetic}")

    # Log removed names for inspection
    removed_names_path = Path(args.output).with_suffix(".removed_names.txt")
    removed_names = df.loc[combined_mask, "Name"].dropna().sort_values().unique()
    with open(removed_names_path, "w") as f:
        f.write("\n".join(removed_names) + "\n")
    print(f"Removed Names logged → {removed_names_path}")

    removed_ids_path = Path(args.output).with_suffix(".removed_pdbids.txt")
    removed_pdb_ids = df.loc[api_mask, "ID"].str.lower().str.split("_").str[0].unique()
    with open(removed_ids_path, "w") as f:
        f.write("\n".join(sorted(removed_pdb_ids)) + "\n")
    print(f"Removed PDB IDs logged → {removed_ids_path}")


if __name__ == "__main__":
    main()
