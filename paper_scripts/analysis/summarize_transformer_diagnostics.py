#!/usr/bin/env python
"""Stage 6: descriptive seed / budget / retrieval diagnostics from the frozen grid."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUTH = ROOT / "results_authoritative/predictions"
GRID = ROOT / "reports/transformer_sensitivity/grid"
OUT = ROOT / "reports/transformer_sensitivity"
RUNGS = [50, 100, 250, 500, 1000]
SEEDS = list(range(5))
ASG = [f"a{i}" for i in range(5)]


def auc_rows(y, S):
    n = S.shape[1]
    o = np.argsort(S, axis=1, kind="mergesort")
    r = np.empty_like(S, dtype=np.float64)
    np.put_along_axis(r, o, np.broadcast_to(np.arange(1, n + 1, dtype=np.float64), S.shape), axis=1)
    npos = y.sum()
    return (r[:, y == 1].sum(axis=1) - npos * (npos + 1) / 2) / (npos * (n - npos))


def path_for(repr_, arm, asg, seed):
    if repr_ == "tfidf" and arm in ("T", "C_strong"):
        return AUTH / f"strict_{arm}_{'true' if arm=='T' else asg}_s{seed}.npz"
    return GRID / f"predictions/{repr_}_strict_{arm}_{'true' if arm=='T' else asg}_s{seed}.npz"


# per-cell U by budget
rows = []
for repr_ in ("tfidf", "biomedbert"):
    arms = [("T", ["true"]), ("G_strict", ASG), ("C_strong", ASG)]
    for arm, asgs in arms:
        for a in asgs:
            for s in SEEDS:
                p = path_for(repr_, arm, a, s)
                if not p.exists():
                    continue
                z = np.load(p)
                y = np.asarray(z["y"]).astype(np.int64)
                for bi, nb in enumerate(RUNGS):
                    rows.append(dict(representation=repr_, arm=arm, assignment=a, seed=s,
                                     budget=nb, U=float(np.mean(auc_rows(y, z[f"n{nb}"])))))
C = pd.DataFrame(rows)
C.to_csv(OUT / "transformer_cell_U_by_budget.csv", index=False)

# ---- by budget: V_G and V_S
bud = []
for repr_ in ("tfidf", "biomedbert"):
    T = C[(C.representation == repr_) & (C.arm == "T")].groupby(["seed", "budget"]).U.mean()
    for arm, name in (("G_strict", "V_G"), ("C_strong", "V_S")):
        g = C[(C.representation == repr_) & (C.arm == arm)]
        if g.empty:
            continue
        for nb in RUNGS:
            per_a = []
            for a in ASG:
                v = [T.loc[(s, nb)] - g[(g.assignment == a) & (g.seed == s) & (g.budget == nb)].U.iloc[0]
                     for s in SEEDS]
                per_a.append(np.mean(v))
            bud.append(dict(representation=repr_, estimand=name, budget=nb,
                            contrast=float(np.mean(per_a)),
                            positive_assignments=int(np.sum(np.array(per_a) > 0)),
                            total_assignments=len(per_a)))
B = pd.DataFrame(bud)
B.to_csv(OUT / "transformer_by_budget.csv", index=False)

# ---- by seed
sd = []
for repr_ in ("tfidf", "biomedbert"):
    T = C[(C.representation == repr_) & (C.arm == "T")].groupby("seed").U.mean()
    for arm, name in (("G_strict", "V_G"), ("C_strong", "V_S")):
        g = C[(C.representation == repr_) & (C.arm == arm)]
        if g.empty:
            continue
        for s in SEEDS:
            per_a = [T.loc[s] - g[(g.assignment == a) & (g.seed == s)].U.mean() for a in ASG]
            sd.append(dict(representation=repr_, estimand=name, seed=s,
                           U_true=float(T.loc[s]), contrast=float(np.mean(per_a))))
S = pd.DataFrame(sd)
S.to_csv(OUT / "transformer_by_seed.csv", index=False)

# ---- retrieval, from the frozen cell logs
logs = pd.DataFrame([json.loads(open(p).read()) for p in glob.glob(str(GRID / "logs/cell_*.json"))])
alog = pd.DataFrame([json.loads(open(p).read()) for p in glob.glob(str(ROOT / "results_authoritative/logs/cell_*.json"))])
alog = alog[alog.cohort == "strict"].assign(representation="tfidf")
allog = pd.concat([logs, alog[[c for c in logs.columns if c in alog.columns]]], ignore_index=True)
CH = 10 / 7302
ret = (allog.groupby(["representation", "arm"])
       .agg(recall10_mean=("recall10", "mean"), recall10_sd=("recall10", "std"),
            eff_rank=("eff_rank", "mean"), median_rank=("median_rank", "mean"),
            n_cells=("recall10", "size")).reset_index())
ret["chance_recall10"] = CH
ret["fold_over_chance"] = ret.recall10_mean / CH
ret["above_chance"] = ret.recall10_mean - CH
for repr_ in ret.representation.unique():
    m = ret.representation == repr_
    t = ret[m & (ret.arm == "T")].recall10_mean
    if len(t):
        ret.loc[m, "retained_fraction_of_true_above_chance"] = (
            (ret.loc[m, "recall10_mean"] - CH) / (float(t.iloc[0]) - CH))
ret.to_csv(OUT / "transformer_retrieval.csv", index=False)

print(B.to_string(index=False, float_format=lambda x: f"{x:+.6f}"))
print()
print(S.to_string(index=False, float_format=lambda x: f"{x:+.6f}"))
print()
print(ret.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print("DIAGNOSTICS_DONE")
