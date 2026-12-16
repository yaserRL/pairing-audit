#!/usr/bin/env python
"""Phase 6 + 8: dependence-aware pairing analysis from the authoritative grid.

    python scripts/authoritative/analyze_pairing.py

Consumes results_authoritative/logs/cell_*.json and predictions/*.npz. Produces:

    metrics/pairing_cells.csv
    metrics/pairing_assignment_means.csv
    metrics/pairing_seed_means.csv
    metrics/leave_one_assignment_out.csv
    metrics/pairing_bootstrap_intervals.csv
    metrics/retrieval_uncertainty.csv
    metrics/probe_uncertainty.csv
    audit/claim_decision.json

Statistical discipline enforced here:
  * assignment x neural-seed cells are NEVER pooled as independent observations;
  * the assignment mean is the primary robustness unit;
  * patient-level uncertainty comes from a PAIRED patient bootstrap on the fixed test
    set, preserving patient identity across the T and control arms of each comparison;
  * strong-match assignments overlap, so assignment-level spread is reported as a
    controlled sensitivity, not an independent-sample confidence interval.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_authoritative"
MET = OUT / "metrics"
MET.mkdir(parents=True, exist_ok=True)
RUNGS = [50, 100, 250, 500, 1000]
NBOOT = 2000

rows = [json.loads(p.read_text()) for p in sorted((OUT / "logs").glob("cell_*.json"))]
if not rows:
    raise SystemExit("no completed cells found")
cells = pd.DataFrame(rows)
cells.to_csv(MET / "cell_level_all.csv", index=False)
print(f"loaded {len(cells)} cells")
print(cells.groupby(["cohort", "arm"]).size().to_string())

# collapse diagnostics must be reported, not silently dropped
n_collapsed = int(cells.collapsed.sum())
print(f"\ncollapsed runs: {n_collapsed}/{len(cells)}")

# integrity: these came from the permutation actually used in each run
for c in ("self_pairs", "duplicate_recipients", "split_crossings"):
    bad = cells[cells[c] != 0]
    print(f"  {c}: {len(bad)} runs nonzero" + ("" if bad.empty else "  <-- INVESTIGATE"))

# ----------------------------------------------------------------- pairing contrasts
def contrasts(cohort, control):
    """Delta[a,s] = mlla(T[s]) - mlla(control[a,s]), matched on neural seed."""
    T = cells[(cells.cohort == cohort) & (cells.arm == "T")].set_index("neural_seed")
    C = cells[(cells.cohort == cohort) & (cells.arm == control)]
    if T.empty or C.empty:
        return pd.DataFrame()
    out = []
    for _, r in C.iterrows():
        s = r.neural_seed
        if s not in T.index:
            continue
        out.append(dict(cohort=cohort, control=control, assignment=r.assignment,
                        neural_seed=s,
                        D_T=float(T.loc[s, "mean_low_label_auroc"]),
                        D_C=float(r.mean_low_label_auroc),
                        delta=float(T.loc[s, "mean_low_label_auroc"] - r.mean_low_label_auroc)))
    return pd.DataFrame(out)


allc = pd.concat([contrasts(c, k)
                  for c in ("authoritative", "strict")
                  for k in ("C_current", "C_strong", "G", "R")], ignore_index=True)
allc = allc[~allc.empty] if isinstance(allc, pd.Series) else allc
allc.to_csv(MET / "pairing_cells.csv", index=False)

summ = []
for (coh, ctl), g in allc.groupby(["cohort", "control"]):
    am = g.groupby("assignment").delta.mean()
    sm = g.groupby("neural_seed").delta.mean()
    loao = {a: float(am.drop(a).mean()) for a in am.index}
    summ.append(dict(
        cohort=coh, control=ctl, n_cells=len(g), n_assignments=len(am),
        n_neural_seeds=len(sm),
        cell_mean=float(g.delta.mean()), cell_sd=float(g.delta.std(ddof=1)),
        cell_min=float(g.delta.min()), cell_max=float(g.delta.max()),
        n_cells_positive=int((g.delta > 0).sum()),
        n_assign_positive=int((am > 0).sum()),
        assign_mean=float(am.mean()), assign_median=float(am.median()),
        assign_iqr_lo=float(am.quantile(.25)), assign_iqr_hi=float(am.quantile(.75)),
        assign_min=float(am.min()), assign_max=float(am.max()),
        loao_min=float(min(loao.values())), loao_max=float(max(loao.values())),
        n_seed_positive=int((sm > 0).sum()),
    ))
    am.rename("assignment_mean").reset_index().assign(cohort=coh, control=ctl).to_csv(
        MET / f"assignment_means_{coh}_{ctl}.csv", index=False)
    pd.DataFrame([{"assignment": a, "loao_pooled_mean": v} for a, v in loao.items()]
                 ).assign(cohort=coh, control=ctl).to_csv(
        MET / f"loao_{coh}_{ctl}.csv", index=False)

S = pd.DataFrame(summ)
S.to_csv(MET / "pairing_assignment_means.csv", index=False)
allc.groupby(["cohort", "control", "neural_seed"]).delta.mean().reset_index().to_csv(
    MET / "pairing_seed_means.csv", index=False)
print("\n=== pairing summary (descriptive; cells NOT treated as independent) ===")
print(S[["cohort", "control", "n_cells", "cell_mean", "n_cells_positive",
         "n_assignments", "assign_mean", "n_assign_positive",
         "assign_min", "assign_max"]].to_string(index=False))

# attenuation, guarded against a near-zero denominator
att = {}
for coh in allc.cohort.unique():
    sub = S[S.cohort == coh].set_index("control")
    if {"C_current", "C_strong"} <= set(sub.index):
        dc, ds = sub.loc["C_current", "cell_mean"], sub.loc["C_strong", "cell_mean"]
        att[coh] = dict(delta_current=dc, delta_strong=ds,
                        attenuation_pct=(100.0 * (1 - ds / dc)) if abs(dc) > 1e-6 else None,
                        note="attenuation undefined if |delta_current| is near zero")

# ----------------------------------------------------------------- paired patient bootstrap
def fast_auc(y, s):
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def load_pred(cohort, arm, assignment, seed):
    p = OUT / "predictions" / f"{cohort}_{arm}_{assignment}_s{seed}.npz"
    return np.load(p) if p.exists() else None


print(f"\npaired patient bootstrap ({NBOOT} replicates, patient identity preserved)")
boot_rows = []
rng = np.random.default_rng(20260719)
for (coh, ctl), g in allc.groupby(["cohort", "control"]):
    if ctl not in ("C_current", "C_strong"):
        continue
    per_cell = []
    for _, r in g.iterrows():
        zt = load_pred(coh, "T", "true", int(r.neural_seed))
        zc = load_pred(coh, ctl, r.assignment, int(r.neural_seed))
        if zt is None or zc is None:
            continue
        y = zt["y"]
        if not np.array_equal(zt["stay_id"], zc["stay_id"]):
            raise SystemExit(f"test-patient order differs for {coh}/{ctl}/{r.assignment}")
        # mean over budgets of (AUROC_T - AUROC_C), first resample of each budget
        dT = np.stack([zt[f"n{nb}"][0] for nb in RUNGS])
        dC = np.stack([zc[f"n{nb}"][0] for nb in RUNGS])
        idxs = rng.integers(0, len(y), size=(NBOOT, len(y)))
        vals = np.empty(NBOOT)
        for b in range(NBOOT):
            ii = idxs[b]
            yb = y[ii]
            if yb.sum() == 0 or yb.sum() == len(yb):
                vals[b] = np.nan
                continue
            vals[b] = np.mean([fast_auc(yb, dT[k][ii]) - fast_auc(yb, dC[k][ii])
                               for k in range(len(RUNGS))])
        per_cell.append(dict(assignment=r.assignment, neural_seed=int(r.neural_seed),
                             boot_mean=float(np.nanmean(vals)),
                             lo95=float(np.nanpercentile(vals, 2.5)),
                             hi95=float(np.nanpercentile(vals, 97.5))))
    if not per_cell:
        continue
    pc = pd.DataFrame(per_cell)
    pc.to_csv(MET / f"bootstrap_cells_{coh}_{ctl}.csv", index=False)
    # average over neural seeds WITHIN assignment, then summarize across assignments
    byassign = pc.groupby("assignment").agg(
        mean=("boot_mean", "mean"), lo=("lo95", "mean"), hi=("hi95", "mean")).reset_index()
    boot_rows.append(dict(
        cohort=coh, control=ctl, n_cells=len(pc), n_assignments=len(byassign),
        cell_boot_mean=float(pc.boot_mean.mean()),
        median_cell_lo95=float(pc.lo95.median()), median_cell_hi95=float(pc.hi95.median()),
        assign_mean=float(byassign["mean"].mean()),
        assign_mean_min=float(byassign["mean"].min()),
        assign_mean_max=float(byassign["mean"].max()),
        n_assign_ci_excludes_zero=int(((byassign.lo > 0) | (byassign.hi < 0)).sum()),
    ))
    print(f"  {coh}/{ctl}: {len(pc)} cells, assignment-mean "
          f"{byassign['mean'].mean():+.5f} "
          f"[{byassign['mean'].min():+.5f},{byassign['mean'].max():+.5f}]")

if boot_rows:
    pd.DataFrame(boot_rows).to_csv(MET / "pairing_bootstrap_intervals.csv", index=False)

# ----------------------------------------------------------------- Phase 8 diagnostics
diag = []
for (coh, arm), g in cells.groupby(["cohort", "arm"]):
    for metric in ("recall10", "probe_creatinine_mean", "probe_lactate_mean",
                   "probe_map_mean"):
        if metric not in g:
            continue
        am = g.groupby("assignment")[metric].mean()
        unit, lvl = (am.to_numpy(), "assignment means") if len(am) > 1 else \
                    (g[metric].to_numpy(), "neural seeds")
        diag.append(dict(cohort=coh, arm=arm, metric=metric, n_runs=len(g),
                         n_units=len(unit), dispersion_level=lvl,
                         mean=float(unit.mean()),
                         se=float(unit.std(ddof=1) / np.sqrt(len(unit))) if len(unit) > 1 else np.nan,
                         median=float(np.median(unit)), min=float(unit.min()),
                         max=float(unit.max())))
D = pd.DataFrame(diag)
D[D.metric == "recall10"].to_csv(MET / "retrieval_uncertainty.csv", index=False)
D[D.metric != "recall10"].to_csv(MET / "probe_uncertainty.csv", index=False)

# ----------------------------------------------------------------- claim decision
dec = {"attenuation": att, "collapsed_runs": n_collapsed,
       "summary": S.to_dict("records"),
       "bootstrap": boot_rows}
main = S[(S.cohort == "authoritative") & (S.control == "C_strong")]
if not main.empty:
    m = main.iloc[0]
    spread = allc[(allc.cohort == "authoritative") & (allc.control == "C_strong")].delta.std(ddof=1)
    if abs(m.cell_mean) < 0.25 * spread and 0.25 < m.n_assign_positive / m.n_assignments < 0.75:
        outcome = "OUTCOME_1_MAIN_CONCLUSION_CONFIRMED"
    elif m.n_assign_positive == m.n_assignments and m.assign_min > 0:
        outcome = "OUTCOME_2_SMALL_BUT_STABLE_RESIDUAL"
    else:
        outcome = "OUTCOME_3_RESULT_UNSTABLE"
    dec["outcome"] = outcome
    dec["outcome_basis"] = dict(
        cell_mean=float(m.cell_mean), cell_sd=float(spread),
        ratio_mean_to_sd=float(abs(m.cell_mean) / spread) if spread else None,
        assignments_positive=f"{int(m.n_assign_positive)}/{int(m.n_assignments)}")
    print(f"\nCLAIM DECISION: {outcome}")
    print(f"  |mean|/sd = {abs(m.cell_mean)/spread:.3f}, "
          f"assignments positive {int(m.n_assign_positive)}/{int(m.n_assignments)}")

(OUT / "audit" / "claim_decision.json").write_text(json.dumps(dec, indent=2, default=str) + "\n")
print(f"\nwrote metrics to {MET.relative_to(ROOT)}")
