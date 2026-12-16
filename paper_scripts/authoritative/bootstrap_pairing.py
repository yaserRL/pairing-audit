#!/usr/bin/env python
"""Phase 6 (corrected): paired patient bootstrap that also integrates the labelled subset.

    python scripts/authoritative/bootstrap_pairing.py

The first implementation bootstrapped patients using only resample 0 of the 20 labelled
subsets stored per budget. Its central estimate therefore carried subset noise that the
20-resample descriptive mean averages out, and the two disagreed by up to 0.0059 -- large
relative to the contrast being estimated.

Ensembling the 20 prediction vectors does not fix this (ensemble AUROC != mean AUROC, and
it favours the arm with more headroom: measured +0.0127 against a descriptive +0.0017).

Correct construction: on each bootstrap replicate, draw BOTH
  * a patient resample (with replacement, patient identity preserved across arms), and
  * a labelled-subset index r ~ Uniform{0..19} applied identically to both arms.
The resulting interval covers patient sampling AND labelled-subset variability, and the
central estimate converges to the descriptive mean.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_authoritative"
MET = OUT / "metrics"
RUNGS = [50, 100, 250, 500, 1000]
NBOOT = 2000


def fast_auc(y, s):
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def load(coh, arm, asg, s):
    p = OUT / "predictions" / f"{coh}_{arm}_{asg}_s{s}.npz"
    return np.load(p) if p.exists() else None


pair = pd.read_csv(MET / "pairing_cells.csv")
rng = np.random.default_rng(20260720)
summary = []

for (coh, ctl), g in pair.groupby(["cohort", "control"]):
    if ctl not in ("C_current", "C_strong"):
        continue
    rows = []
    for _, r in g.iterrows():
        zt = load(coh, "T", "true", int(r.neural_seed))
        zc = load(coh, ctl, r.assignment, int(r.neural_seed))
        if zt is None or zc is None:
            continue
        y = zt["y"]
        assert np.array_equal(zt["stay_id"], zc["stay_id"]), "test-patient order differs"
        T = np.stack([zt[f"n{nb}"] for nb in RUNGS])       # budgets x resamples x n_test
        C = np.stack([zc[f"n{nb}"] for nb in RUNGS])
        nres = T.shape[1]
        vals = np.empty(NBOOT)
        rs = rng.integers(0, nres, size=NBOOT)             # labelled-subset draw
        for b in range(NBOOT):
            ii = rng.integers(0, len(y), len(y))           # patient resample
            yb = y[ii]
            if yb.sum() == 0 or yb.sum() == len(yb):
                vals[b] = np.nan
                continue
            rr = rs[b]
            vals[b] = np.mean([fast_auc(yb, T[k, rr][ii]) - fast_auc(yb, C[k, rr][ii])
                               for k in range(len(RUNGS))])
        rows.append(dict(assignment=r.assignment, neural_seed=int(r.neural_seed),
                         boot_mean=float(np.nanmean(vals)),
                         lo95=float(np.nanpercentile(vals, 2.5)),
                         hi95=float(np.nanpercentile(vals, 97.5))))
    if not rows:
        continue
    pc = pd.DataFrame(rows)
    pc.to_csv(MET / f"bootstrap_cells_{coh}_{ctl}.csv", index=False)
    ba = pc.groupby("assignment").agg(mean=("boot_mean", "mean"), lo=("lo95", "mean"),
                                      hi=("hi95", "mean"))
    desc = float(g.delta.mean())
    summary.append(dict(cohort=coh, control=ctl, n_cells=len(pc), n_assignments=len(ba),
                        descriptive_mean=desc, cell_boot_mean=float(pc.boot_mean.mean()),
                        gap=abs(float(pc.boot_mean.mean()) - desc),
                        assign_mean_min=float(ba["mean"].min()),
                        assign_mean_max=float(ba["mean"].max()),
                        n_assign_ci_excludes_zero=int(((ba.lo > 0) | (ba.hi < 0)).sum()),
                        median_cell_lo95=float(pc.lo95.median()),
                        median_cell_hi95=float(pc.hi95.median())))
    print(f"{coh}/{ctl}: boot {pc.boot_mean.mean():+.5f} vs descriptive {desc:+.5f} "
          f"(gap {abs(pc.boot_mean.mean()-desc):.5f}) | "
          f"{int(((ba.lo>0)|(ba.hi<0)).sum())}/{len(ba)} assignments exclude 0", flush=True)

S = pd.DataFrame(summary)
S.to_csv(MET / "pairing_bootstrap_intervals.csv", index=False)
print("\n" + S.round(5).to_string(index=False))
print("\nBOOTSTRAP_DONE")
