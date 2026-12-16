#!/usr/bin/env python
"""Phases 7-11: frontier contrasts, dependence-aware uncertainty, shape analysis."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_pairing_frontier"; MET = OUT / "metrics"; AUTH = ROOT / "results_authoritative"
RUNGS = [50,100,250,500,1000]; NBOOT = 2000
F = pd.DataFrame([json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(OUT/"logs/cell_*.json")))])
A = pd.DataFrame([json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(AUTH/"logs/cell_*.json")))])
T = A[(A.cohort=="authoritative")&(A.arm=="T")].set_index("neural_seed").mean_low_label_auroc
bal = pd.read_csv(MET/"frontier_matching_balance.csv")
pilot = pd.read_csv(MET/"pilot_matching_balance.csv")
anch_bal = pilot[~pilot.level.str.startswith("B")].groupby("level").mahalanobis_mean.mean()
authsum = pd.read_csv(AUTH/"metrics/pairing_assignment_means.csv")

# ---- Phase 7 cells
F = F.assign(delta=[T[s]-v for s,v in zip(F.neural_seed,F.mean_low_label_auroc)])
F.to_csv(MET/"frontier_cells.csv", index=False)
rows=[]
for (lv,blk),g in F.groupby(["level","block"]):
    am=g.groupby("assign_seed").delta.mean(); sm=g.groupby("neural_seed").delta.mean()
    loao={a: float(am.drop(a).mean()) for a in am.index}
    rows.append(dict(level=lv, block=int(blk),
        achieved_maha=float(bal[bal.level==lv].achieved_maha.mean()),
        n_cells=len(g), cell_mean=float(g.delta.mean()), cell_sd=float(g.delta.std(ddof=1)),
        cell_min=float(g.delta.min()), cell_max=float(g.delta.max()),
        n_cells_positive=int((g.delta>0).sum()), n_assignments=len(am),
        n_assign_positive=int((am>0).sum()), assign_mean=float(am.mean()),
        assign_median=float(am.median()), assign_min=float(am.min()), assign_max=float(am.max()),
        n_seed_positive=int((sm>0).sum()),
        loao_min=float(min(loao.values())), loao_max=float(max(loao.values()))))
S=pd.DataFrame(rows).sort_values("achieved_maha", ascending=False)
S.to_csv(MET/"frontier_assignment_means.csv", index=False)
pd.DataFrame([{"level":lv,"assign_seed":a,"loao_pooled_mean":v}
              for lv,g in F.groupby("level")
              for a,v in {x: float(g.groupby("assign_seed").delta.mean().drop(x).mean())
                          for x in g.assign_seed.unique()}.items()]
            ).to_csv(MET/"frontier_leave_one_assignment_out.csv", index=False)
print(S.to_string(index=False, float_format=lambda x:f"{x:+.5f}")); print()

# ---- Phase 8 bootstrap (patient + labelled-subset, as in the authoritative analysis)
def fauc(y,s):
    o=np.argsort(s,kind="mergesort"); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    np_=y.sum(); nn=len(y)-np_
    return np.nan if np_==0 or nn==0 else (r[y==1].sum()-np_*(np_+1)/2)/(np_*nn)
rng=np.random.default_rng(20260720); brows=[]
for _,r in F.iterrows():
    zt=np.load(AUTH/f"predictions/authoritative_T_true_s{int(r.neural_seed)}.npz")
    zc=np.load(OUT/f"predictions/{r.level}_a{int(r.assign_seed)}_s{int(r.neural_seed)}.npz")
    y=zt["y"]; assert np.array_equal(zt["stay_id"],zc["stay_id"]), "patient order differs"
    Tm=np.stack([zt[f"n{n}"] for n in RUNGS]); Cm=np.stack([zc[f"n{n}"] for n in RUNGS])
    rs=rng.integers(0,Tm.shape[1],NBOOT); vals=np.empty(NBOOT)
    for b in range(NBOOT):
        ii=rng.integers(0,len(y),len(y)); yb=y[ii]
        if yb.sum()==0 or yb.sum()==len(yb): vals[b]=np.nan; continue
        rr=rs[b]
        vals[b]=np.mean([fauc(yb,Tm[k,rr][ii])-fauc(yb,Cm[k,rr][ii]) for k in range(len(RUNGS))])
    brows.append(dict(level=r.level, assign_seed=int(r.assign_seed), neural_seed=int(r.neural_seed),
                      boot_mean=float(np.nanmean(vals)), lo95=float(np.nanpercentile(vals,2.5)),
                      hi95=float(np.nanpercentile(vals,97.5))))
    print(f"  {r.level} a{int(r.assign_seed)} s{int(r.neural_seed)}: "
          f"{brows[-1]['boot_mean']:+.5f} [{brows[-1]['lo95']:+.5f},{brows[-1]['hi95']:+.5f}]", flush=True)
Bc=pd.DataFrame(brows); Bc.to_csv(MET/"frontier_bootstrap_cells.csv", index=False)
bs=[]
for lv,g in Bc.groupby("level"):
    ba=g.groupby("assign_seed").agg(mean=("boot_mean","mean"),lo=("lo95","mean"),hi=("hi95","mean"))
    d=float(S[S.level==lv].cell_mean.iloc[0])
    bs.append(dict(level=lv, n_cells=len(g), n_assignments=len(ba), descriptive_mean=d,
                   boot_mean=float(g.boot_mean.mean()), gap=abs(float(g.boot_mean.mean())-d),
                   assign_min=float(ba["mean"].min()), assign_max=float(ba["mean"].max()),
                   n_assign_ci_excludes_zero=int(((ba.lo>0)|(ba.hi<0)).sum()),
                   median_cell_lo95=float(g.lo95.median()), median_cell_hi95=float(g.hi95.median())))
BS=pd.DataFrame(bs); BS.to_csv(MET/"frontier_bootstrap.csv", index=False)
print(); print(BS.to_string(index=False, float_format=lambda x:f"{x:+.5f}"))

# ---- Phase 11 shape
pts=[]
for _,r in S.iterrows():
    for a,v in F[F.level==r.level].groupby("assign_seed").delta.mean().items():
        pts.append(dict(x=r.achieved_maha, y=float(v), src=r.level))
P=pd.DataFrame(pts)
rho,pv=spearmanr(P.x,P.y)
slope=np.polyfit(P.x,P.y,1)[0]
ladder=S.sort_values("achieved_maha",ascending=False).cell_mean.tolist()
viol=sum(1 for i in range(len(ladder)-1) if ladder[i+1]>ladder[i])
res=dict(spearman_rho_assignment_level=float(rho), spearman_p=float(pv),
         linear_slope=float(slope), monotonicity_violations_within_ladder=int(viol),
         ladder=ladder,
         anchors={k: float(anch_bal[k]) for k in ("G","R","C_current","C_strong","RANDOM_reference","NN_floor_reference")},
         anchor_deltas={r.control: float(r.cell_mean) for _,r in authsum[authsum.cohort=="authoritative"].iterrows()})
print(f"\nSpearman(achieved Mahalanobis, Delta) at assignment level: rho={rho:+.3f} p={pv:.4f}")
print(f"linear slope = {slope:+.5f} per unit Mahalanobis")
print(f"monotonicity violations within the frontier ladder: {viol}")
(OUT/"metrics/frontier_shape.json").write_text(json.dumps(res,indent=2)+"\n")
print("ANALYZE_DONE")
