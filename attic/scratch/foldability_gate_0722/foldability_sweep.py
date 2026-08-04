#!/usr/bin/env python3
"""What the temperature figure looks like if the AF2 stage is a pure foldability
gate (binder pLDDT only) instead of BindCraft's combined fold+interface Tier-1.

Denominator matches the original figure: n_generated per (parent, temperature).

NOTE on missing metrics: BindCraft's resume path (colabdesign_utils.py:253-256)
skips re-prediction when the PDB already exists, leaving prediction_stats empty
while pass_af2_filters stays True. So some passers carry no pLDDT. Since passing
Tier-1 REQUIRES pLDDT >= 0.80, we impute those as satisfying any threshold <= 0.80.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("/stor/home/dhc837/ToxFilter_data")
RUNS = [
    DATA / "bindcraft_rescue_mfix_T01A1011",
    DATA / "bindcraft_rescue_mfix",
    DATA / "bindcraft_rescue_mfix_T10",
]

stats = pd.concat(
    [pd.read_csv(r / "af2_validation" / "rescue_final_design_stats.csv", low_memory=False)
     for r in RUNS],
    ignore_index=True, sort=False,
)
stats = stats[stats["temperature"].notna()].copy()
stats["temperature"] = stats["temperature"].astype(float)

# best-available complex binder pLDDT (model1 == "1_" == binder-masked pLDDT)
plddt = stats["model1_pLDDT"]
for alt in ("1_pLDDT", "Average_pLDDT"):
    if alt in stats.columns:
        plddt = plddt.fillna(stats[alt])
stats["pLDDT"] = plddt
stats["is_pass"] = stats["pass_af2_filters"] == True  # noqa: E712

fun = pd.concat([pd.read_csv(r / "summary" / "funnel_per_temperature.csv") for r in RUNS],
                ignore_index=True)
fun = fun[fun["temperature"] != "control"].copy()
fun["temperature"] = fun["temperature"].astype(float)
gen = fun.groupby(["parent_identifier", "temperature"])["n_generated"].max()

THRESH = [0.50, 0.70, 0.80]
rows = []
for (par, temp), g in stats.groupby(["parent_identifier", "temperature"]):
    ng = int(gen.get((par, temp), np.nan))
    rec = {"parent": par, "temp": temp, "n_gen": ng, "n_af2": len(g),
           "n_missing_pLDDT": int(g["pLDDT"].isna().sum()),
           "median_pLDDT": g["pLDDT"].median(),
           "tier1": int(g["is_pass"].sum())}
    for t in THRESH:
        # passing Tier-1 implies pLDDT >= 0.80, so it satisfies any threshold <= 0.80
        ok = (g["pLDDT"] >= t) | (g["is_pass"] & (t <= 0.80))
        rec[f"pct{t:.2f}"] = 100.0 * int(ok.sum()) / ng
    rec["pct_tier1"] = 100.0 * rec["tier1"] / ng
    rows.append(rec)

out = pd.DataFrame(rows).sort_values(["parent", "temp"])
pd.set_option("display.width", 220)

print("=" * 110)
print("PER PARENT x TEMPERATURE   (denominator = n_generated, as in the original figure)")
print("=" * 110)
print(out.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

print()
print("=" * 110)
print("POOLED  (mean over parents of per-parent %, matching the bar+points figure)")
print("=" * 110)
agg = out.groupby("temp")[["pct0.50", "pct0.70", "pct0.80", "pct_tier1"]].agg(["mean", "min", "max"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.rename(columns={"pct0.50_mean": "pLDDT>=0.50", "pct0.70_mean": "pLDDT>=0.70",
                          "pct0.80_mean": "pLDDT>=0.80", "pct_tier1_mean": "Tier1 (current)"})
print(agg[["pLDDT>=0.50", "pLDDT>=0.70", "pLDDT>=0.80", "Tier1 (current)"]]
      .to_string(float_format=lambda v: f"{v:.1f}"))

print()
print("SANITY — designs with pLDDT >= 0.80 that still FAILED Tier-1 (i.e. folded but did not dock):")
folded = stats[stats["pLDDT"] >= 0.80]
tab = folded.groupby("temperature")["is_pass"].agg(["size", "sum"])
tab["folded_but_failed"] = tab["size"] - tab["sum"]
tab["pct_of_folded_failing"] = 100 * tab["folded_but_failed"] / tab["size"]
print(tab.to_string(float_format=lambda v: f"{v:.1f}"))

out.to_csv(Path(__file__).parent / "foldability_sweep.csv", index=False)
print("\nwrote foldability_sweep.csv")
