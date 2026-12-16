#!/usr/bin/env python
"""Stage 0: artifact inventory and provenance audit for the direct control contrast."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from dcc_common import *  # noqa

OUTD.mkdir(parents=True, exist_ok=True)
rows = []
problems = []

# ------------------------------------------------------------- predictions
for arm in ("T", "C_current", "C_strong"):
    asgs = [None] if arm == "T" else ARMS[arm]
    for asg in asgs:
        for sd in SEEDS:
            p = pred_path(arm, asg, sd)
            if not p.exists():
                problems.append(f"MISSING prediction: {rel(p)}")
                continue
            z = np.load(p)
            rows.append(dict(
                kind="prediction", path=rel(p),
                purpose="stored patient-level test predictions",
                dims=";".join(f"n{nb}={z[f'n{nb}'].shape}" for nb in RUNGS),
                cohort=COHORT, arm=arm, assignment=asg or "true", neural_seed=sd,
                label_budgets="|".join(map(str, RUNGS)),
                labelled_subset_ids=f"0..{N_SUBSETS-1} (rows of each n{{budget}} matrix)",
                n_test_patients=len(z["y"]),
                patient_order_sha256=arr_sha256(np.asarray(z["stay_id"]).astype(np.int64))[:16],
                label_sha256=arr_sha256(np.asarray(z["y"]).astype(np.int64))[:16],
                sha256=sha256(p)))

# ------------------------------------------------------------- assignments
for asg_file, arm, note in (
        [(GATE3B / "gate3b_pair_assignments_clinical_hard.csv", "C_current",
          "legacy coarse PC1-block derangement, 5 assignments in one long file")] +
        [(RH / f"assignments/C_strong_observed_context_a{i}_seed{20260717+i}.csv.gz",
          "C_strong", "26-dim shrinkage-Mahalanobis derangement") for i in range(10)]):
    if not asg_file.exists():
        problems.append(f"MISSING assignment: {rel(asg_file)}")
        continue
    d = pd.read_csv(asg_file)
    rows.append(dict(
        kind="assignment", path=rel(asg_file), purpose=f"frozen pairing assignment ({note})",
        dims=f"{d.shape[0]}x{d.shape[1]}", cohort=COHORT, arm=arm,
        assignment="|".join(sorted(map(str, d.assignment.unique()))),
        neural_seed="n/a", label_budgets="n/a", labelled_subset_ids="n/a",
        n_test_patients=int((d.split == "test").sum()) // max(d.assignment.nunique(), 1),
        patient_order_sha256="n/a", label_sha256="n/a", sha256=sha256(asg_file)))

# ------------------------------------------------------------- code / metrics
for p, purpose in (
        (ROOT / "scripts/authoritative/run_cell.py", "authoritative cell runner (subsets, head, retrieval)"),
        (ROOT / "scripts/authoritative/bootstrap_pairing.py", "A.11 bootstrap convention (patient + subset)"),
        (AUTH / "metrics/pairing_cells.csv", "authoritative per-cell contrasts"),
        (AUTH / "metrics/pairing_assignment_means.csv", "authoritative arm summaries"),
        (AUTH / "metrics/matching_integrity.csv", "assignment integrity counters"),
        (ROOT / "existing_output_final_audit_v1/outputs/assignment_bootstrap_intervals.csv",
         "corrected seed-averaged assignment-level intervals (Supplement A.11)"),
        (ROOT / "existing_output_final_audit_v1/outputs/static_cstrong_by_budget.csv",
         "budget-specific C_strong contrasts (Supplement Table 10)")):
    if not p.exists():
        problems.append(f"MISSING: {rel(p)}")
        continue
    rows.append(dict(kind="code_or_metric", path=rel(p), purpose=purpose, dims="-", cohort=COHORT, arm="-",
                     assignment="-", neural_seed="-", label_budgets="-",
                     labelled_subset_ids="-", n_test_patients="-",
                     patient_order_sha256="-", label_sha256="-", sha256=sha256(p)))

INV = pd.DataFrame(rows)
INV.to_csv(OUTD / "artifact_inventory.csv", index=False)

# ------------------------------------------------------------- provenance checks
preds = INV[INV.kind == "prediction"]
checks = {
    "all_predictions_present": len(preds) == 5 + 25 + 50,
    "single_patient_order_across_all_arms": preds.patient_order_sha256.nunique() == 1,
    "single_label_vector_across_all_arms": preds.label_sha256.nunique() == 1,
    "n_test_is_7378_corrected_cohort": set(preds.n_test_patients) == {7378},
    "not_strict_cohort": all("strict" not in p for p in preds.path),
    "not_reconciliation_branch": all("outcome_architecture_extension_v1" not in p for p in preds.path),
    "not_nested_trajectories": all("branchA" not in p for p in preds.path),
    "not_invalid_eval_perm_run": all("INVALID_eval_perm" not in p for p in preds.path),
    "not_grud": all("temporal_encoder_v1" not in p for p in preds.path),
    "c_current_assignment_count_5": len(preds[preds.arm == "C_current"].assignment.unique()) == 5,
    "c_strong_assignment_count_10": len(preds[preds.arm == "C_strong"].assignment.unique()) == 10,
    "neural_seed_count_5": sorted(preds.neural_seed.unique()) == SEEDS,
}

# the authoritative rerun is identified by the frozen cell logs, not by filename alone
import glob
logs = [json.loads(open(p).read()) for p in glob.glob(str(AUTH / "logs/cell_*.json"))]
L = pd.DataFrame(logs)
La = L[(L.cohort == "authoritative") & (L.arm.isin(["T", "C_current", "C_strong"]))]
checks["cell_logs_report_authoritative_cohort"] = len(La) == 80
checks["cell_logs_all_status_OK"] = bool((La.status == "OK").all())
checks["cell_logs_zero_collapsed"] = bool((~La.collapsed.astype(bool)).all())
checks["cell_logs_single_git_commit"] = La.git_commit.nunique() == 1
perm_src = {a: sorted(set(g.perm_source))[0] for a, g in La.groupby("arm")}
checks["c_current_perm_source_is_clinical_hard"] = "clinical_hard" in perm_src.get("C_current", "")
checks["c_strong_perm_source_is_observed_context"] = "C_strong_observed_context" in perm_src.get("C_strong", "")
checks["T_perm_source_is_identity"] = perm_src.get("T", "") == "identity"

integ = pd.read_csv(AUTH / "metrics/matching_integrity.csv")
for col in ("self_pairs", "duplicate_recipients", "split_crossings"):
    if col in integ.columns:
        checks[f"integrity_{col}_zero"] = bool((integ[col] == 0).all())

git_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

md = ["# Stage 0 — artifact and provenance audit", "",
      "**Direct control-to-control contrast, Phase 1.** Read-only inventory of the artifacts",
      "that produce the C_current and C_strong contrasts, the corrected A.11 intervals and the",
      "budget-specific Table 10 values.", "",
      f"- git commit: `{git_commit}`",
      f"- cohort: **{COHORT}**",
      f"- endpoint: **{ENDPOINT}**",
      f"- representation: **{REPRESENTATION}**",
      f"- artifacts inventoried: **{len(INV)}** (full table: `artifact_inventory.csv`)", "",
      "## Provenance checks", "",
      "| check | result |", "|---|---|"]
for k, v in checks.items():
    md.append(f"| {k} | {'**PASS**' if v else '**FAIL**'} |")

md += ["", "## Identity of the shared evaluation frame", "",
       f"- test patients: **{preds.n_test_patients.iloc[0]}**",
       f"- patient-order SHA-256 (shared by all 80 prediction files): "
       f"`{preds.patient_order_sha256.iloc[0]}`",
       f"- label-vector SHA-256 (shared): `{preds.label_sha256.iloc[0]}`",
       f"- frozen-run git commit recorded in every cell log: `{La.git_commit.iloc[0]}`", "",
       "## Arm provenance (from the frozen cell logs, field `perm_source`)", ""]
for a, s in perm_src.items():
    md.append(f"- `{a}` -> `{s}`")
md += ["", "Note: the recorded `perm_source` for `C_current` resolves to a path under",
       "`ts4h_2026_revision/...` that now lives beneath `rest/`; the file content is intact and",
       "is hashed in the inventory. This is a stale-path record only, reported previously.", "",
       "## A.11 bootstrap convention located", "",
       "`scripts/authoritative/bootstrap_pairing.py` — for each replicate: one labelled-subset",
       "index `r ~ U{0..19}` drawn once and applied to both arms and every budget; one",
       "unstratified patient resample with replacement shared across arms; unweighted mean over",
       "the five budgets; replicates whose resample is single-class are set to NaN and dropped",
       "via `nanmean`/`nanpercentile`. This convention is reused verbatim.", "",
       "## Excluded by scope", "",
       "- strict-timing cohort predictions (`strict_*`)",
       "- GRU-D (`temporal_encoder_v1/`)",
       "- secondary-outcome / nested-trajectory reconciliation (`outcome_architecture_extension_v1/branchA`)",
       "- CIFA (`branchB`), frontier levels L1–L3, and the RNG-defective run",
       "  (`results_authoritative_INVALID_eval_perm/`)", ""]
if problems:
    md += ["## Problems", ""] + [f"- {p}" for p in problems] + [""]
else:
    md += ["## Problems", "", "None. Every required artifact was located.", ""]

(OUTD / "ARTIFACT_AUDIT.md").write_text("\n".join(md))
json.dump(dict(git_commit=git_commit, checks=checks, perm_source=perm_src,
               n_artifacts=len(INV), problems=problems),
          open(OUTD / "artifact_audit.json", "w"), indent=2)

n_fail = sum(1 for v in checks.values() if not v)
print(f"artifacts inventoried: {len(INV)}")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print(f"\nfailed checks: {n_fail}; problems: {len(problems)}")
print("STAGE0_STOP" if (n_fail or problems) else "STAGE0_OK")
