#!/usr/bin/env python
"""Point estimate, A.11 reconciliation and all descriptive sensitivities."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcc_common import *  # noqa

OUTD.mkdir(parents=True, exist_ok=True)
print("loading frozen predictions ...", flush=True)
S, y, sid, cells = load_scores()
Tsc = load_true_scores()
np.save(OUTD / "_cache_meta.npy", np.array([len(cells)]))

# per-cell x per-budget descriptive U (mean over the 20 stored subsets)
print("computing per-cell descriptive AUROC ...", flush=True)
U = descriptive_U(S, y)                                   # (n_cells, n_budgets)
UT = np.empty((len(SEEDS), len(RUNGS)))
for si in range(len(SEEDS)):
    for bi in range(len(RUNGS)):
        UT[si, bi] = float(np.mean(auc_rows(y, Tsc[si, bi])))

meta = pd.DataFrame(cells, columns=["arm", "assignment", "seed"])
meta["U_mean_low_label"] = U.mean(axis=1)
for bi, nb in enumerate(RUNGS):
    meta[f"U_n{nb}"] = U[:, bi]
meta.to_csv(OUTD / "cell_level_U.csv", index=False)

def arm_mean(arm, budgets=None, drop_assignment=None, seeds=None, assignments=None):
    bsel = slice(None) if budgets is None else budgets
    m = (meta.arm == arm)
    if drop_assignment is not None:
        m &= (meta.assignment != drop_assignment)
    if assignments is not None:
        m &= meta.assignment.isin(assignments)
    if seeds is not None:
        m &= meta.seed.isin(seeds)
    idx = np.where(m.to_numpy())[0]
    sub = U[idx][:, bsel] if budgets is not None else U[idx]
    # average budgets, then seeds, then assignments (balanced design -> order-invariant)
    per_cell = sub.mean(axis=1)
    df = meta.iloc[idx].copy(); df["u"] = per_cell
    return float(df.groupby("assignment").u.mean().mean())

# ------------------------------------------------------------------ D_hat, two ways
U_cur, U_str = arm_mean("C_current"), arm_mean("C_strong")
U_T = float(UT.mean())
D1 = U_str - U_cur
delta_cur = float(np.mean([np.mean([UT[s].mean() - U[i].mean()
                                    for i in np.where((meta.arm == "C_current") &
                                                      (meta.assignment == a) & (meta.seed == s))[0]])
                           for a in CUR_ASSIGN for s in SEEDS]))
def delta(arm, asgs):
    vals = []
    for a in asgs:
        per_seed = []
        for s in SEEDS:
            i = np.where((meta.arm == arm) & (meta.assignment == a) & (meta.seed == s))[0][0]
            per_seed.append(UT[s].mean() - U[i].mean())
        vals.append(np.mean(per_seed))
    return float(np.mean(vals))
d_cur, d_str = delta("C_current", CUR_ASSIGN), delta("C_strong", STR_ASSIGN)
D2 = d_cur - d_str
print(f"\nU(T)={U_T:.8f}  U(C_current)={U_cur:.8f}  U(C_strong)={U_str:.8f}")
print(f"Delta(C_current)={d_cur:+.8f}   Delta(C_strong)={d_str:+.8f}")
print(f"D1 = U(C_strong)-U(C_current) = {D1:+.10f}")
print(f"D2 = Delta(C_cur)-Delta(C_str) = {D2:+.10f}")
print(f"|D1-D2| = {abs(D1-D2):.3e}")
assert abs(D1 - D2) < 1e-12, "D1 and D2 disagree beyond numerical tolerance"

# ------------------------------------------------------------------ reconciliation
auth = pd.read_csv(AUTH / "metrics/pairing_assignment_means.csv")
a_cur = float(auth[(auth.cohort == "authoritative") & (auth.control == "C_current")].cell_mean.iloc[0])
a_str = float(auth[(auth.cohort == "authoritative") & (auth.control == "C_strong")].cell_mean.iloc[0])
prev = pd.read_csv(ROOT / "existing_output_final_audit_v1/outputs/assignment_bootstrap_summary.csv")
pc = prev[(prev.cohort == "authoritative") & (prev.control == "C_current")].iloc[0]
ps = prev[(prev.cohort == "authoritative") & (prev.control == "C_strong")].iloc[0]
bud = pd.read_csv(ROOT / "existing_output_final_audit_v1/outputs/static_cstrong_by_budget.csv")

recon = []
def rec(name, computed, manuscript, tol):
    d = abs(computed - manuscript)
    recon.append(dict(quantity=name, computed=computed, manuscript_or_stored=manuscript,
                      abs_difference=d, tolerance=tol, within_tolerance=bool(d <= tol)))

rec("descriptive Delta(C_current)", d_cur, a_cur, 1e-4)
rec("descriptive Delta(C_strong)", d_str, a_str, 1e-4)
rec("corrected bootstrap centre C_current", float(pc.boot_center_mean), 0.02457, 1e-4)
rec("corrected bootstrap centre C_strong", float(ps.boot_center_mean), -0.00006, 1e-4)
rec("C_current assignments excluding zero", float(pc.n_excluding_zero), 5.0, 0.0)
rec("C_strong assignments excluding zero", float(ps.n_excluding_zero), 0.0, 0.0)
# budget-specific C_strong contrasts, recomputed here from scratch
tgt = {50: 0.00351, 100: -0.01014, 250: -0.00121, 500: 0.00250, 1000: 0.00487}
for bi, nb in enumerate(RUNGS):
    v = float(np.mean([np.mean([UT[s][bi] - U[i][bi]
                                for i in np.where((meta.arm == "C_strong") &
                                                  (meta.assignment == a) & (meta.seed == s))[0]])
                       for a in STR_ASSIGN for s in SEEDS]))
    rec(f"budget-specific Delta(C_strong) n={nb}", v, tgt[nb], 1e-4)
    rec(f"  vs stored Table 10 n={nb}", v, float(bud[bud.budget == nb].delta.iloc[0]), 1e-6)

REC = pd.DataFrame(recon)
REC.to_csv(OUTD / "reconciliation.csv", index=False)
n_bad = int((~REC.within_tolerance).sum())
print("\n--- reconciliation ---")
print(REC.to_string(index=False, float_format=lambda x: f"{x:+.8f}"))
print(f"outside tolerance: {n_bad}")

# ------------------------------------------------------------------ sensitivities
# A. leave-one-assignment-out
loao = []
for a in CUR_ASSIGN:
    loao.append(dict(dropped_arm="C_current", dropped_assignment=a,
                     D=arm_mean("C_strong") - arm_mean("C_current", drop_assignment=a)))
for a in STR_ASSIGN:
    loao.append(dict(dropped_arm="C_strong", dropped_assignment=a,
                     D=arm_mean("C_strong", drop_assignment=a) - arm_mean("C_current")))
LO = pd.DataFrame(loao)
LO["sign"] = np.sign(LO.D).astype(int)
LO.to_csv(OUTD / "direct_control_leave_one_assignment_out.csv", index=False)

# B. descriptive 5 x 10 cross-assignment matrix
def u_of(arm, a):
    idx = np.where((meta.arm == arm) & (meta.assignment == a))[0]
    return float(U[idx].mean())
M = np.array([[u_of("C_strong", j) - u_of("C_current", i) for j in STR_ASSIGN] for i in CUR_ASSIGN])
CM = pd.DataFrame(M, index=[f"C_current_{a}" for a in CUR_ASSIGN],
                  columns=[f"C_strong_{a}" for a in STR_ASSIGN])
CM.to_csv(OUTD / "direct_control_cross_assignment_matrix.csv")

# C. by neural seed
seedrows = []
for s in SEEDS:
    seedrows.append(dict(neural_seed=s,
                         U_C_current=arm_mean("C_current", seeds=[s]),
                         U_C_strong=arm_mean("C_strong", seeds=[s]),
                         D=arm_mean("C_strong", seeds=[s]) - arm_mean("C_current", seeds=[s])))
SD = pd.DataFrame(seedrows)
SD.to_csv(OUTD / "direct_control_by_seed.csv", index=False)

# D. by budget
budrows = []
for bi, nb in enumerate(RUNGS):
    uc = arm_mean("C_current", budgets=[bi]); us = arm_mean("C_strong", budgets=[bi])
    pos = int(sum(1 for i in CUR_ASSIGN for j in STR_ASSIGN
                  if (U[np.where((meta.arm == "C_strong") & (meta.assignment == j))[0]][:, bi].mean()
                      - U[np.where((meta.arm == "C_current") & (meta.assignment == i))[0]][:, bi].mean()) > 0))
    budrows.append(dict(budget=nb, U_C_current=uc, U_C_strong=us, D=us - uc,
                        positive_assignment_pairs=pos, total_assignment_pairs=50))
BD = pd.DataFrame(budrows)
BD.to_csv(OUTD / "direct_control_by_budget.csv", index=False)

print("\n--- leave-one-assignment-out ---")
print(LO.to_string(index=False, float_format=lambda x: f"{x:+.8f}"))
print(f"range [{LO.D.min():+.8f}, {LO.D.max():+.8f}]  all same sign: {LO.sign.nunique()==1}")
print("\n--- cross-assignment matrix (5x10) ---")
print(f"median {np.median(M):+.8f}  min {M.min():+.8f}  max {M.max():+.8f}  "
      f"positive {int((M>0).sum())}/50")
print("\n--- by seed ---"); print(SD.to_string(index=False, float_format=lambda x: f"{x:+.8f}"))
print("\n--- by budget ---"); print(BD.to_string(index=False, float_format=lambda x: f"{x:+.8f}"))

json.dump(dict(U_T=U_T, U_C_current=U_cur, U_C_strong=U_str,
               delta_C_current=d_cur, delta_C_strong=d_str,
               D1=D1, D2=D2, abs_D1_minus_D2=abs(D1 - D2),
               reconciliation_outside_tolerance=n_bad,
               loao_min=float(LO.D.min()), loao_max=float(LO.D.max()),
               loao_all_same_sign=bool(LO.sign.nunique() == 1),
               cross_median=float(np.median(M)), cross_min=float(M.min()),
               cross_max=float(M.max()), cross_positive=int((M > 0).sum()),
               by_seed=SD.to_dict(orient="records"), by_budget=BD.to_dict(orient="records")),
          open(OUTD / "point_estimate_and_sensitivities.json", "w"), indent=2)
print("\nPOINT_ESTIMATE_DONE" if n_bad == 0 else "\nRECONCILIATION_FAILED")
