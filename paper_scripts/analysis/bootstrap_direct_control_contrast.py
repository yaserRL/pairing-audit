#!/usr/bin/env python
"""Paired patient+subset bootstrap for D = U(C_strong) - U(C_current).

Reuses the A.11 convention verbatim (scripts/authoritative/bootstrap_pairing.py):
  * one labelled-subset index r ~ U{0..19} per replicate, drawn for all replicates up
    front, applied identically to both arms, all seeds and all budgets;
  * one unstratified patient resample with replacement per replicate, shared by both arms;
  * single-class resamples -> NaN, dropped by nanmean / nanpercentile;
  * unweighted mean over the five budgets;
  * seeds averaged INSIDE the replicate; assignments averaged within each arm.

Usage:  python analysis/bootstrap_direct_control_contrast.py --replicates 2000 --tag debug
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcc_common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--replicates", type=int, required=True)
ap.add_argument("--seed", type=int, default=20260731)
ap.add_argument("--tag", type=str, required=True)
args = ap.parse_args()

OUTD.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print(f"[{args.tag}] loading predictions ...", flush=True)
S, y, sid, cells = load_scores()
n_cells, n_bud, n_sub, n_test = S.shape
meta = pd.DataFrame(cells, columns=["arm", "assignment", "seed"])
is_cur = (meta.arm == "C_current").to_numpy()
is_str = (meta.arm == "C_strong").to_numpy()
cur_asg = meta.assignment.to_numpy()[is_cur]
str_asg = meta.assignment.to_numpy()[is_str]

# (subset, cell*budget, patient) so a replicate is one contiguous gather
S2 = np.ascontiguousarray(S.transpose(2, 0, 1, 3).reshape(n_sub, n_cells * n_bud, n_test))
del S
print(f"[{args.tag}] score tensor {S2.shape} ({S2.nbytes/1e6:.0f} MB), "
      f"{time.time()-t0:.0f}s", flush=True)

rng = np.random.default_rng(args.seed)
NB = args.replicates
rs = rng.integers(0, n_sub, size=NB)          # labelled-subset index, drawn up front (A.11)
D = np.full(NB, np.nan)
Ucur = np.full(NB, np.nan)
Ustr = np.full(NB, np.nan)
n_singleclass = 0

# per-arm assignment groupings for the within-arm average
cur_groups = [np.where(cur_asg == a)[0] for a in CUR_ASSIGN]
str_groups = [np.where(str_asg == a)[0] for a in STR_ASSIGN]

t1 = time.time()
for b in range(NB):
    ii = rng.integers(0, n_test, n_test)
    yb = y[ii]
    if yb.sum() == 0 or yb.sum() == len(yb):
        n_singleclass += 1
        continue
    A = auc_rows(yb, S2[rs[b]][:, ii])                    # (n_cells*n_bud,)
    A = A.reshape(n_cells, n_bud).mean(axis=1)            # unweighted budget mean -> per cell
    ac = A[is_cur]
    as_ = A[is_str]
    # seeds average inside the replicate, then assignments within each arm
    uc = float(np.mean([ac[g].mean() for g in cur_groups]))
    us = float(np.mean([as_[g].mean() for g in str_groups]))
    Ucur[b], Ustr[b], D[b] = uc, us, us - uc
    if (b + 1) % 500 == 0:
        el = time.time() - t1
        print(f"[{args.tag}] {b+1}/{NB}  {el:.0f}s  eta {el/(b+1)*(NB-b-1):.0f}s  "
              f"D={np.nanmean(D[:b+1]):+.6f}", flush=True)

valid = ~np.isnan(D)
Dv = D[valid]
res = dict(
    tag=args.tag, rng_seed=args.seed,
    bootstrap_replicates_requested=NB, bootstrap_replicates_valid=int(valid.sum()),
    single_class_replicates_dropped=n_singleclass,
    bootstrap_centre=float(np.mean(Dv)),
    ci_lower=float(np.percentile(Dv, 2.5)), ci_upper=float(np.percentile(Dv, 97.5)),
    proportion_bootstrap_above_zero=float(np.mean(Dv > 0)),
    U_C_current_bootstrap_mean=float(np.nanmean(Ucur)),
    U_C_strong_bootstrap_mean=float(np.nanmean(Ustr)),
    wall_seconds=round(time.time() - t0, 1),
)
pd.DataFrame(dict(replicate=np.arange(NB), subset_index=rs, D=D,
                  U_C_current=Ucur, U_C_strong=Ustr)).to_csv(
    OUTD / f"direct_control_bootstrap_replicates_{args.tag}.csv.gz", index=False)

# stability design B: consecutive blocks of the frozen stream
blocks = []
if NB >= 4:
    bs = NB // 4
    for k in range(4):
        seg = D[k * bs:(k + 1) * bs]
        seg = seg[~np.isnan(seg)]
        blocks.append(dict(block=k + 1, n=len(seg), centre=float(np.mean(seg)),
                           lo=float(np.percentile(seg, 2.5)),
                           hi=float(np.percentile(seg, 97.5))))
    res["stability_blocks"] = blocks
    res["stability_centre_range"] = max(b["centre"] for b in blocks) - min(b["centre"] for b in blocks)
    res["stability_lower_range"] = max(b["lo"] for b in blocks) - min(b["lo"] for b in blocks)
    res["stability_upper_range"] = max(b["hi"] for b in blocks) - min(b["hi"] for b in blocks)

json.dump(res, open(OUTD / f"bootstrap_{args.tag}.json", "w"), indent=2)
print(json.dumps(res, indent=2))
print(f"[{args.tag}] BOOTSTRAP_DONE")
