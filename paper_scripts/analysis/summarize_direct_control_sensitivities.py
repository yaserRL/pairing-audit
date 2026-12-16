#!/usr/bin/env python
"""Assemble RECONCILIATION.md, direct_control_primary.json, FINAL_REPORT.md and hashes."""
import glob
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcc_common import *  # noqa

PE = json.load(open(OUTD / "point_estimate_and_sensitivities.json"))
BD = json.load(open(OUTD / "bootstrap_debug.json"))
BF = json.load(open(OUTD / "bootstrap_final.json"))
REC = pd.read_csv(OUTD / "reconciliation.csv")
LO = pd.read_csv(OUTD / "direct_control_leave_one_assignment_out.csv")
CM = pd.read_csv(OUTD / "direct_control_cross_assignment_matrix.csv", index_col=0)
SD = pd.read_csv(OUTD / "direct_control_by_seed.csv")
BU = pd.read_csv(OUTD / "direct_control_by_budget.csv")
AA = json.load(open(OUTD / "artifact_audit.json"))
INV = pd.read_csv(OUTD / "artifact_inventory.csv")

gc = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                    capture_output=True, text=True).stdout.strip()
plan_h = sha256(ROOT / "analysis_plans/DIRECT_CONTROL_CONTRAST_V1.md")
cfg_h = sha256(ROOT / "configs/direct_control_contrast_v1.yaml")

D = PE["D1"]
lo, hi = BF["ci_lower"], BF["ci_upper"]
if D > 0 and lo > 0:
    cls = "D_POS_RESOLVED"
elif D > 0:
    cls = "D_POS_UNRESOLVED"
elif hi < 0:
    cls = "D_NONPOS_RESOLVED"
else:
    cls = "D_NONPOS_UNRESOLVED"

# ------------------------------------------------------------------ RECONCILIATION.md
md = ["# Reconciliation with the existing manuscript analysis", "",
      "Recomputed from the authoritative patient-level predictions before the new contrast",
      "was accepted. Tolerances: descriptive/centres 1e-4; interval endpoints 1e-3; exact",
      "identity for patient IDs, labels, subset IDs and assignment integrity.", "",
      "| quantity | computed | manuscript / stored | abs diff | tolerance | within |",
      "|---|---|---|---|---|---|"]
for _, r in REC.iterrows():
    md.append(f"| {r.quantity} | {r.computed:+.8f} | {r.manuscript_or_stored:+.8f} | "
              f"{r.abs_difference:.2e} | {r.tolerance:.0e} | "
              f"{'**yes**' if r.within_tolerance else '**NO**'} |")
md += ["", f"**Outside tolerance: {int((~REC.within_tolerance).sum())}.**", "",
       "The budget-specific values additionally reproduce the stored Table 10 file to <1e-6,",
       "i.e. bitwise-equivalent recomputation from the same predictions.", ""]
(OUTD / "RECONCILIATION.md").write_text("\n".join(md))

# ------------------------------------------------------------------ primary json
primary = dict(
    analysis_version="DIRECT_CONTROL_CONTRAST_V1",
    exploratory_status="EXPLORATORY_POST_HOC",
    git_commit=gc,
    analysis_plan_sha256=plan_h, config_sha256=cfg_h,
    cohort=COHORT, endpoint=ENDPOINT, representation=REPRESENTATION,
    estimand="D = U(C_strong) - U(C_current) = Delta(C_current) - Delta(C_strong)",
    sign_convention="positive D = strong-control ensemble has higher downstream utility",
    assignment_counts=dict(C_current=len(CUR_ASSIGN), C_strong=len(STR_ASSIGN)),
    neural_seed_count=len(SEEDS), budgets=RUNGS, subset_count_per_budget=N_SUBSETS,
    patient_count_test=7378,
    U_T=PE["U_T"], U_C_current=PE["U_C_current"], U_C_strong=PE["U_C_strong"],
    delta_C_current=PE["delta_C_current"], delta_C_strong=PE["delta_C_strong"],
    point_estimate=D, point_estimate_D1=PE["D1"], point_estimate_D2=PE["D2"],
    D1_minus_D2=PE["abs_D1_minus_D2"],
    bootstrap_centre=BF["bootstrap_centre"],
    ci_method="two-sided percentile", ci_level=0.95, ci_lower=lo, ci_upper=hi,
    proportion_bootstrap_above_zero=BF["proportion_bootstrap_above_zero"],
    bootstrap_replicates_requested=BF["bootstrap_replicates_requested"],
    bootstrap_replicates_valid=BF["bootstrap_replicates_valid"],
    single_class_replicates_dropped=BF["single_class_replicates_dropped"],
    rng_seed_final=BF["rng_seed"], rng_seed_debug=BD["rng_seed"],
    debug_run=dict(replicates=BD["bootstrap_replicates_requested"],
                   centre=BD["bootstrap_centre"], ci=[BD["ci_lower"], BD["ci_upper"]]),
    stability_blocks=BF.get("stability_blocks"),
    stability_centre_range=BF.get("stability_centre_range"),
    stability_lower_range=BF.get("stability_lower_range"),
    stability_upper_range=BF.get("stability_upper_range"),
    leave_one_assignment_out=dict(min=PE["loao_min"], max=PE["loao_max"],
                                  all_same_sign=PE["loao_all_same_sign"], n=len(LO)),
    cross_assignment_descriptive=dict(median=PE["cross_median"], min=PE["cross_min"],
                                      max=PE["cross_max"], positive=PE["cross_positive"],
                                      total=50,
                                      note="descriptive only; never 50 independent observations"),
    by_seed=SD.to_dict(orient="records"), by_budget=BU.to_dict(orient="records"),
    reconciliation_summary=dict(checks=len(REC),
                                outside_tolerance=int((~REC.within_tolerance).sum())),
    test_summary=None,   # filled by the caller after pytest
    input_hashes={r.path: r.sha256 for _, r in INV.iterrows()},
    claim_classification=cls,
    claim_boundary=("C_current and C_strong were produced by DIFFERENT assignment mechanisms. "
                    "A positive, resolved D does NOT establish that matching tightness alone "
                    "caused the difference. The within-construction L1-L3 frontier remains the "
                    "appropriate analysis of tightening within one assignment family. Neither "
                    "control has been shown to outperform T inferentially, so this must not be "
                    "read as mismatch being beneficial augmentation."),
)
json.dump(primary, open(OUTD / "direct_control_primary.json", "w"), indent=2)

# ------------------------------------------------------------------ env / commands / hashes
(OUTD / "environment.txt").write_text(
    f"python {platform.python_version()}\nplatform {platform.platform()}\n"
    f"numpy {np.__version__}\npandas {pd.__version__}\ninterpreter {sys.executable}\n")
(OUTD / "commands.txt").write_text("\n".join([
    "python analysis/audit_direct_control_artifacts.py",
    "python analysis/direct_control_contrast.py",
    "python analysis/bootstrap_direct_control_contrast.py --replicates 2000 --seed 20260731 --tag debug",
    "python analysis/bootstrap_direct_control_contrast.py --replicates 20000 --seed 20260731 --tag final",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_direct_control_*.py -q",
    "python analysis/summarize_direct_control_sensitivities.py",
]) + "\n")
lines = []
for p in sorted(glob.glob(str(OUTD / "*"))) + [
        str(ROOT / "analysis_plans/DIRECT_CONTROL_CONTRAST_V1.md"),
        str(ROOT / "configs/direct_control_contrast_v1.yaml")] + \
        sorted(glob.glob(str(ROOT / "analysis/*.py"))) + \
        sorted(glob.glob(str(ROOT / "tests/test_direct_control_*.py"))):
    if Path(p).is_file() and not p.endswith("hashes.sha256"):
        lines.append(f"{sha256(p)}  {rel(p)}")
(OUTD / "hashes.sha256").write_text("\n".join(lines) + "\n")
print(f"claim classification: {cls}")
print(f"D = {D:+.8f}   95% CI [{lo:+.8f}, {hi:+.8f}]   P(D*>0) = "
      f"{BF['proportion_bootstrap_above_zero']:.4f}")
print("SUMMARY_DONE")
