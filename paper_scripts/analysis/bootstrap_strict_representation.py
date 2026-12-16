#!/usr/bin/env python
"""Stage 6: assignment-level bootstrap for V_G, V_S and the H_S interaction.

One pass computes every estimand so that, within each replicate, ALL arms and BOTH
representations share the identical patient resample and the identical labelled-subset index —
which is what the interaction estimand H_S requires (spec section 18).

Per replicate (authoritative A.11 convention):
  * one unstratified patient resample with replacement, shared everywhere
  * one labelled-subset index r ~ U{0..19}, applied to both arms, all seeds, all budgets
  * single-class resample -> NaN, dropped by nanmean / nanpercentile
  * AUROC via the authoritative stable-mergesort sequential-rank kernel
  * the five neural seeds averaged INSIDE the replicate
  * the five budgets averaged unweighted
  * assignments averaged within arm only for the ensemble figure; each assignment also gets
    its own interval

    V_G = U(T) - U(G_strict) ;  V_S = U(T) - U(C_strong) ;  H_S = V_S(bbert) - V_S(tfidf)

Usage: python analysis/bootstrap_strict_representation.py --replicates 20000 --tag final
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUTH = ROOT / "results_authoritative/predictions"
GRID = ROOT / "reports/transformer_sensitivity/grid/predictions"
OUT = ROOT / "reports/transformer_sensitivity"
RUNGS = [50, 100, 250, 500, 1000]
SEEDS = list(range(5))
ASG = [f"a{i}" for i in range(5)]

ap = argparse.ArgumentParser()
ap.add_argument("--replicates", type=int, required=True)
ap.add_argument("--seed", type=int, default=20260801)
ap.add_argument("--tag", type=str, required=True)
args = ap.parse_args()


def auc_rows(y, S):
    """Authoritative kernel: stable-mergesort sequential ranks, no tie correction."""
    n = S.shape[1]
    o = np.argsort(S, axis=1, kind="mergesort")
    r = np.empty_like(S, dtype=np.float64)
    cols = np.arange(1, n + 1, dtype=np.float64)
    np.put_along_axis(r, o, np.broadcast_to(cols, S.shape), axis=1)
    npos = y.sum()
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return np.full(S.shape[0], np.nan)
    return (r[:, y == 1].sum(axis=1) - npos * (npos + 1) / 2) / (npos * nneg)


def path_for(repr_, arm, asg, seed):
    if repr_ == "tfidf" and arm in ("T", "C_strong"):
        return AUTH / f"strict_{arm}_{'true' if arm=='T' else asg}_s{seed}.npz"
    return GRID / f"{repr_}_strict_{arm}_{'true' if arm=='T' else asg}_s{seed}.npz"


# ------------------------------------------------------------------ load
t0 = time.time()
store, y, sid = {}, None, None
spec = [("tfidf", "T", ["true"]), ("biomedbert", "T", ["true"]),
        ("tfidf", "G_strict", ASG), ("biomedbert", "G_strict", ASG),
        ("tfidf", "C_strong", ASG), ("biomedbert", "C_strong", ASG)]
for repr_, arm, asgs in spec:
    for a in asgs:
        for s in SEEDS:
            p = path_for(repr_, arm, a, s)
            z = np.load(p)
            if y is None:
                y, sid = np.asarray(z["y"]).astype(np.int64), np.asarray(z["stay_id"])
            else:
                assert np.array_equal(np.asarray(z["stay_id"]), sid), f"patient order differs: {p}"
                assert np.array_equal(np.asarray(z["y"]).astype(np.int64), y), f"labels differ: {p}"
            store[(repr_, arm, a, s)] = np.stack([z[f"n{nb}"] for nb in RUNGS])  # (bud, sub, n)
n_test = len(y)
n_sub = store[("tfidf", "T", "true", 0)].shape[1]
print(f"[{args.tag}] loaded {len(store)} cells  n_test={n_test}  subsets={n_sub}  "
      f"{time.time()-t0:.0f}s", flush=True)

# flatten to one stacked tensor per (subset) for fast per-replicate gathers
keys = list(store)
K = len(keys)
BIG = np.empty((n_sub, K * len(RUNGS), n_test), dtype=np.float32)
for ki, k in enumerate(keys):
    BIG[:, ki * len(RUNGS):(ki + 1) * len(RUNGS), :] = store[k].transpose(1, 0, 2)
del store
kidx = {k: i for i, k in enumerate(keys)}
print(f"[{args.tag}] tensor {BIG.shape} ({BIG.nbytes/1e9:.2f} GB)", flush=True)

rng = np.random.default_rng(args.seed)
NB = args.replicates
rs = rng.integers(0, n_sub, size=NB)

# per-replicate storage: U for every (repr, arm, assignment)
units = [(r_, a_, g) for r_, a_, gs in spec for g in gs]
U = {u: np.full(NB, np.nan) for u in units}
n_singleclass = 0
t1 = time.time()
for b in range(NB):
    ii = rng.integers(0, n_test, n_test)
    yb = y[ii]
    if yb.sum() == 0 or yb.sum() == len(yb):
        n_singleclass += 1
        continue
    A = auc_rows(yb, BIG[rs[b]][:, ii]).reshape(K, len(RUNGS))   # (cell, budget)
    per_cell = A.mean(axis=1)                                    # unweighted budget mean
    for (r_, arm, a) in units:
        U[(r_, arm, a)][b] = float(np.mean([per_cell[kidx[(r_, arm, a, s)]] for s in SEEDS]))
    if (b + 1) % 500 == 0:
        el = time.time() - t1
        print(f"[{args.tag}] {b+1}/{NB}  {el:.0f}s  eta {el/(b+1)*(NB-b-1)/60:.1f}min", flush=True)

# ------------------------------------------------------------------ estimands
def ci(v):
    v = v[~np.isnan(v)]
    return float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


rows, inter = [], []
for repr_ in ("tfidf", "biomedbert"):
    for arm, name in (("G_strict", "V_G"), ("C_strong", "V_S")):
        for a in ASG:
            d = U[(repr_, "T", "true")] - U[(repr_, arm, a)]
            m, lo, hi = ci(d)
            rows.append(dict(representation=repr_, estimand=name, arm=arm, assignment=a,
                             bootstrap_centre=m, ci_lower=lo, ci_upper=hi,
                             excludes_zero=bool(lo > 0 or hi < 0),
                             interval_width=hi - lo))
        ens = np.nanmean(np.stack([U[(repr_, "T", "true")] - U[(repr_, arm, a)] for a in ASG]), 0)
        m, lo, hi = ci(ens)
        rows.append(dict(representation=repr_, estimand=name, arm=arm, assignment="ENSEMBLE",
                         bootstrap_centre=m, ci_lower=lo, ci_upper=hi,
                         excludes_zero=bool(lo > 0 or hi < 0), interval_width=hi - lo))
# H_S per assignment and ensemble, computed INSIDE the replicate
for a in ASG:
    h = ((U[("biomedbert", "T", "true")] - U[("biomedbert", "C_strong", a)])
         - (U[("tfidf", "T", "true")] - U[("tfidf", "C_strong", a)]))
    m, lo, hi = ci(h)
    inter.append(dict(estimand="H_S", assignment=a, bootstrap_centre=m, ci_lower=lo,
                      ci_upper=hi, excludes_zero=bool(lo > 0 or hi < 0)))
hens = np.nanmean(np.stack([
    (U[("biomedbert", "T", "true")] - U[("biomedbert", "C_strong", a)])
    - (U[("tfidf", "T", "true")] - U[("tfidf", "C_strong", a)]) for a in ASG]), 0)
m, lo, hi = ci(hens)
inter.append(dict(estimand="H_S", assignment="ENSEMBLE", bootstrap_centre=m, ci_lower=lo,
                  ci_upper=hi, excludes_zero=bool(lo > 0 or hi < 0)))
# H_G descriptive
hg = np.nanmean(np.stack([
    (U[("biomedbert", "T", "true")] - U[("biomedbert", "G_strict", a)])
    - (U[("tfidf", "T", "true")] - U[("tfidf", "G_strict", a)]) for a in ASG]), 0)
m, lo, hi = ci(hg)
inter.append(dict(estimand="H_G", assignment="ENSEMBLE", bootstrap_centre=m, ci_lower=lo,
                  ci_upper=hi, excludes_zero=bool(lo > 0 or hi < 0)))

R = pd.DataFrame(rows)
I = pd.DataFrame(inter)
R.to_csv(OUT / f"transformer_assignment_results_{args.tag}.csv", index=False)
I.to_csv(OUT / f"representation_interaction_{args.tag}.csv", index=False)
np.savez_compressed(OUT / f"bootstrap_U_{args.tag}.npz",
                    **{f"{r}|{a}|{g}": U[(r, a, g)] for (r, a, g) in units})

gate = R[(R.representation == "biomedbert") & (R.estimand == "V_G") & (R.assignment != "ENSEMBLE")]
gate_pass = bool((gate.bootstrap_centre > 0).all() and gate.excludes_zero.all())
summ = dict(tag=args.tag, replicates_requested=NB,
            replicates_valid=int(NB - n_singleclass), single_class_dropped=n_singleclass,
            rng_seed=args.seed, n_test=int(n_test),
            G_GATE_biomedbert_PASS=gate_pass,
            gate_detail=gate[["assignment", "bootstrap_centre", "ci_lower", "ci_upper",
                              "excludes_zero"]].to_dict(orient="records"),
            wall_minutes=round((time.time() - t0) / 60, 1))
json.dump(summ, open(OUT / f"bootstrap_summary_{args.tag}.json", "w"), indent=2)
print("\n" + R.to_string(index=False, float_format=lambda x: f"{x:+.6f}"))
print("\n" + I.to_string(index=False, float_format=lambda x: f"{x:+.6f}"))
print(f"\n  G GATE (BiomedBERT): {'PASS' if gate_pass else 'FAIL'}")
print(f"  valid replicates {NB-n_singleclass}/{NB}   wall {(time.time()-t0)/60:.1f} min")
print("BOOTSTRAP_DONE")
