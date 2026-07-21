"""Re-render every re-renderable manuscript figure into a separate standardized tree
(FIG_STD_ROOT) with the shared typography, self-checking each against 6-12 pt (FIG_AUDIT),
and aggregate the results into the final audit deliverables.

Only the CHEAP (reload-from-saved) scripts are driven here. The heavy scripts
(04_predict_leah, 01b_crosscheck, 02_train_natfilter_5class) are run separately in tmux to
their own --output-dir; the SHAP scripts (09, 09b) are left for the user to run. All three
groups use the same figures.* helpers, so their outputs land in the same standardized form.

Usage:
    FIG_STD_ROOT=$PWD/figures/standardized python figures/render_all_figures.py
    python figures/render_all_figures.py --status-only   # just re-aggregate the CSVs
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
STD_DEFAULT = REPO / "figures" / "standardized"

# (script relative to repo, working directory relative to repo)
CHEAP = [
    ("NaturalnessClassification/makePieChart.py", "NaturalnessClassification"),
    ("NaturalnessClassification/PlotUMAP_ToxLibrary.py", "NaturalnessClassification"),
    ("NaturalnessClassification/analyze_lookalike_toxicity.py", "NaturalnessClassification"),
    ("NaturalnessClassification/PlotEmbeddingsPCA_UMAP_sentinels.py", "NaturalnessClassification"),
    ("ToxNatFilterPipeline/05c_venn_testset_overlap.py", "ToxNatFilterPipeline"),
    ("ToxNatFilterPipeline/05b_venn_unanimous_per_seed.py", "ToxNatFilterPipeline"),
    ("ToxNatFilterPipeline/aux_seed_sensitivity_report.py", "ToxNatFilterPipeline"),
    ("ToxNatFilterPipeline/eval_natfilter_3class_on_generated.py", "ToxNatFilterPipeline"),
    ("PropertyAnalysis/09c_regenerate_heatmaps.py", "."),
]

# Not run here (documented in the final report):
COULD_NOT_RUN = [
    ("ToxNatFilterPipeline/04_predict_leah.py", "heavy: re-inference on Leah 12k — run in tmux (figstd_infer) to --output-dir"),
    ("ToxNatFilterPipeline/01b_crosscheck_toxfilter.py", "heavy: re-inference on test splits — run in tmux (figstd_infer)"),
    ("ToxNatFilterPipeline/02_train_natfilter_5class.py", "heavy: retrains 5-class NatFilter + MMseqs — run in tmux (figstd_train)"),
    ("PropertyAnalysis/09_shap_pc_property_analysis.py", "heavy: recomputes SHAP over ~15.9k-SV SVMs — user runs later (edit pending)"),
    ("PropertyAnalysis/09b_shap_nat_decisionfunction.py", "heavy: recomputes SHAP (NAT decision fn) — user runs later (edit pending)"),
    ("R_scripts/plot_read_count_distribution.R", "R/ggplot toolchain — matching theme handled separately"),
]


def run_all(std_root):
    env = dict(os.environ, FIG_STD_ROOT=str(std_root), FIG_AUDIT="1")
    rows = []
    for script, cwd in CHEAP:
        t0 = time.time()
        p = subprocess.run([PY, str(REPO / script)], cwd=str(REPO / cwd), env=env,
                           capture_output=True, text=True)
        dt = time.time() - t0
        ok = p.returncode == 0
        rows.append((script, "OK" if ok else "FAILED", f"{dt:.1f}s",
                     "" if ok else p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "nonzero exit"))
        print(f"[{'OK ' if ok else 'ERR'}] {script}  ({dt:.1f}s)")
        if not ok:
            print("      " + (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""))
    return rows


def aggregate(std_root):
    """Scan every *.audit.json under the standardized tree -> manifest + text-audit CSVs."""
    sys.path.insert(0, str(REPO))
    from figures.figure_style import spread_violation
    audits = sorted(Path(std_root).rglob("*.audit.json"))
    man_rows, txt_rows = [], []
    for aj in audits:
        a = json.loads(aj.read_text())
        stem = Path(a["stem"])
        w, h = a["size_in"]
        nviol = len(a["violations"])
        spread, spread_bad = spread_violation(a["all"])  # computed from text list -> works on any sidecar
        ok = nviol == 0 and not spread_bad
        man_rows.append([stem.name, str(stem.relative_to(std_root) if str(stem).startswith(str(std_root)) else stem),
                         f"{w:.3f}", f"{h:.3f}", a["n_text"], nviol, spread,
                         "PASS" if ok else ("RANGE" if nviol else "") + ("+SPREAD" if spread_bad else "")])
        sizes = {}
        for e in a["all"]:
            sizes.setdefault(e["fontsize_pt"], 0)
            sizes[e["fontsize_pt"]] += 1
        txt_rows.append([stem.name, ";".join(f"{k}pt x{v}" for k, v in sorted(sizes.items())),
                         "in-range" if nviol == 0 else ";".join(f"{v['text']}={v['fontsize_pt']}" for v in a["violations"][:6])])
    outdir = REPO / "figures" / "audit"
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "figure_render_status.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "final_width_in", "final_height_in", "n_text", "n_range_violation", "spread_pt", "status"])
        for r in man_rows:
            w.writerow([r[0], r[2], r[3], r[4], r[5], r[6], r[7]])
    with open(outdir / "figure_manifest_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "output_stem_rel", "final_width_in", "final_height_in", "n_text", "n_range_violation", "spread_pt", "status"])
        w.writerows(man_rows)
    with open(outdir / "figure_text_audit_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "font_sizes_present_pt", "violations"])
        w.writerows(txt_rows)
    npass = sum(1 for r in man_rows if r[7] == "PASS")
    print(f"\nAggregated {len(man_rows)} standardized figures: {npass} PASS, {len(man_rows)-npass} with violations")
    print(f"  -> figures/audit/figure_render_status.csv, figure_manifest_final.csv, figure_text_audit_final.csv")
    return man_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status-only", action="store_true", help="skip rendering; just re-aggregate CSVs")
    ap.add_argument("--std-root", default=os.environ.get("FIG_STD_ROOT", str(STD_DEFAULT)))
    args = ap.parse_args()
    std_root = Path(args.std_root)
    std_root.mkdir(parents=True, exist_ok=True)
    render_rows = []
    if not args.status_only:
        render_rows = run_all(std_root)
        with open(REPO / "figures" / "audit" / "figure_render_status_runs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["script", "run_status", "seconds", "error_tail"])
            w.writerows(render_rows)
    aggregate(std_root)
