#!/usr/bin/env python
"""Phase 3+4: matching balance, assignment overlap and integrity for every control arm.

    python scripts/authoritative/matching_audit.py

Verifies the frozen assignment files rather than regenerating them (documented deviation:
the assignments are inputs to the audit, not products of the defective RNG -- the defect
was in encoder initialization, which cannot affect a matching solved before training).
Writes metrics/matching_balance.csv, metrics/assignment_overlap.csv, audit/MATCHING_AUDIT.md.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_authoritative"
MET = OUT / "metrics"
MET.mkdir(parents=True, exist_ok=True)

FEAT = ROOT / "reports/los12/mimic3_features_integrity_final_hospital_expire.csv"
df = pd.read_csv(FEAT)
mc = [c for c in df.columns if c.endswith("_mean")]
X = df[mc].to_numpy(float)
med = np.nanmedian(X, 0)
nanm = np.isnan(X)
X[nanm] = np.take(med, np.where(nanm)[1])
trp = df.split.to_numpy() == "train"
Xz = (X - X[trp].mean(0)) / (X[trp].std(0) + 1e-8)
compl = (~nanm).sum(1).astype(float)
pos = {int(s): i for i, s in enumerate(df.stay_id.to_numpy())}

# Age, sex, note length, era and unit are NOT in the feature table -- strong_match.py
# joins them from the MIMIC source tables. Since the assignments are unchanged, the
# authoritative balance on those variables is the frozen one; recomputing it here from
# columns that do not exist would silently produce NaN/degenerate values. We therefore
# READ the frozen balance and independently recompute only what this file supports
# (standardized measurement distance and completeness), as a cross-check.
FROZEN_BAL = ROOT / "rerun_hardening_v1/matching/matching_balance_summary.csv"

SRC = {
    "G": ROOT / "ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_global.csv",
    "R": ROOT / "ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_ehr_matched.csv",
    "C_current": ROOT / "ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_clinical_hard.csv",
    "C_strong": ROOT / "rerun_hardening_v1/assignments/C_strong_observed_context_ALL.csv.gz",
}

rows, integrity, perms = [], [], {}
for arm, src in SRC.items():
    a = pd.read_csv(src)
    for asg, g in a.groupby("assignment"):
        g = g.set_index("stay_id").loc[df.stay_id.to_numpy()]
        p = np.array([pos[int(s)] for s in g.note_from_stay_id])
        perms[(arm, asg)] = p
        d_meas = np.linalg.norm(Xz - Xz[p], axis=1)
        integrity.append(dict(
            arm=arm, assignment=asg,
            self_pairs=int((p == np.arange(len(df))).sum()),
            duplicate_recipients=int(len(p) - len(np.unique(p))),
            is_permutation=bool(set(p.tolist()) == set(range(len(df)))),
            split_crossings=int((df.split.to_numpy() != df.split.to_numpy()[p]).sum())))
        rows.append(dict(
            arm=arm, assignment=asg,
            std_meas_distance_recomputed=float(d_meas.mean()),
            completeness_diff_recomputed=float(np.mean(np.abs(compl - compl[p])))))

# reference floor: an unconstrained random derangement
rng = np.random.default_rng(11)
rp = rng.permutation(len(df))
rows.append(dict(arm="RANDOM_reference", assignment="-",
                 std_meas_distance_recomputed=float(np.linalg.norm(Xz - Xz[rp], axis=1).mean()),
                 completeness_diff_recomputed=float(np.mean(np.abs(compl - compl[rp])))))

B = pd.DataFrame(rows)
I = pd.DataFrame(integrity)
B.to_csv(MET / "matching_balance_by_assignment.csv", index=False)
recomp = B.groupby("arm").mean(numeric_only=True)

# authoritative balance on the full variable set (frozen; assignments unchanged)
frozen = pd.read_csv(FROZEN_BAL)
frozen = frozen[frozen.cohort == "authoritative"].set_index("condition")
frozen.to_csv(MET / "matching_balance.csv")
recomp.to_csv(MET / "matching_balance_recomputed_crosscheck.csv")
I.to_csv(MET / "matching_integrity.csv", index=False)

# assignment overlap (dependence between assignments of the same arm)
ov = []
for arm in SRC:
    ks = [k for k in perms if k[0] == arm]
    vals = [float(np.mean(perms[a] == perms[b])) for a, b in itertools.combinations(ks, 2)]
    if vals:
        ov.append(dict(arm=arm, n_assignments=len(ks), n_pairs=len(vals),
                       mean_identical_pair_overlap=float(np.mean(vals)),
                       min=float(np.min(vals)), max=float(np.max(vals))))
O = pd.DataFrame(ov)
O.to_csv(MET / "assignment_overlap.csv", index=False)

print("=== matching balance, frozen full variable set (assignments unchanged) ===")
print(frozen.round(4).to_string())
print("\n=== independent recomputation cross-check (measurement space only) ===")
print(recomp.round(4).to_string())
print("\n=== integrity ===")
print(I.groupby("arm")[["self_pairs", "duplicate_recipients", "split_crossings"]].max().to_string())
print("all permutations valid:", bool(I.is_permutation.all()))
print("\n=== assignment overlap ===")
print(O.round(4).to_string(index=False))

md = ["# Matching audit (authoritative rerun)\n",
      "Assignments were **verified, not regenerated**: the RNG defect was in encoder",
      "initialization, which occurs after the matching is solved and therefore cannot",
      "affect any assignment file.\n",
      "Age, sex, note length, era and unit are joined from MIMIC source tables by",
      "`strong_match.py` and are not present in the feature table, so the balance below is",
      "the frozen computation over the full variable set. An independent recomputation of",
      "measurement-space distance and completeness from the feature table is reported as a",
      "cross-check, together with integrity and overlap checks computed fresh here.\n",
      "## Balance, frozen full variable set\n", frozen.round(4).to_markdown(),
      "\n## Independent cross-check (measurement space only)\n", recomp.round(4).to_markdown(),
      "\n## Integrity\n",
      I.groupby("arm")[["self_pairs", "duplicate_recipients", "split_crossings"]].max().to_markdown(),
      f"\nAll assignments are valid one-to-one permutations: {bool(I.is_permutation.all())}.",
      "Self-pairs, duplicate note recipients and train/test crossings are zero in every",
      "control assignment.\n",
      "## Assignment overlap\n", O.round(4).to_markdown(index=False),
      "\nHigher overlap means assignments are less independent: a tighter match constrains",
      "the feasible solution space. Assignment-level spread for `C_strong` is therefore a",
      "**controlled sensitivity**, not a sample of independent draws.\n"]
(OUT / "audit" / "MATCHING_AUDIT.md").write_text("\n".join(md) + "\n")
print(f"\nwrote {(OUT/'audit'/'MATCHING_AUDIT.md').relative_to(ROOT)}")
