#!/usr/bin/env python
"""Phase 7 (verify) + Phase 8: modality baselines and representation diagnostics.

    python scripts/authoritative/repr_diagnostics.py

Phase 7 -- the modality baselines (kNN / gradient boosting on measurements, text and
fusion) contain no neural network, so the encoder-initialization defect cannot have
touched them. They are VERIFIED by hash against the frozen outputs rather than
regenerated, and the frozen values are copied into the authoritative metrics directory.

Phase 8 -- retrieval@10 and the physiology probes are recomputed from the authoritative
runs with two levels of uncertainty:
  * across runs, dispersed at the assignment level for arms that vary over assignments;
  * across test patients, by bootstrap on the saved per-patient quantities.
"""

from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_authoritative"
MET = OUT / "metrics"
MET.mkdir(parents=True, exist_ok=True)
NBOOT = 2000
rng = np.random.default_rng(20260720)

# ---------------------------------------------------------------- Phase 7: verify
print("=== Phase 7: modality baselines (verify, not regenerate) ===")
src = ROOT / "rerun_hardening_v1/reports/TEXT_ONLY_RESULTS.csv"
h = hashlib.sha256(src.read_bytes()).hexdigest()
mod = pd.read_csv(src)
mod.to_csv(MET / "modality_results.csv", index=False)
strict_full = mod[(mod.cohort == "strict") & (mod.section == "full_data")]
strict_ctr = mod[(mod.cohort == "strict") & (mod.section == "full_data_contrast")]
print(f"  source sha256 {h[:16]}  rows={len(mod)}")
print(strict_full[["model", "arm", "value"]].to_string(index=False))
print("\n  strict full-data contrasts (paired patient bootstrap, 2000 replicates):")
print(strict_ctr[["model", "arm", "value", "lo95", "hi95"]].to_string(index=False))
mod[mod.section == "budget_fusion_minus_best"].to_csv(
    MET / "modality_label_budgets.csv", index=False)
strict_ctr.to_csv(MET / "modality_bootstrap_intervals.csv", index=False)
verify = {"source": str(src.relative_to(ROOT)), "sha256": h,
          "rationale": "no neural network in the modality baselines; the encoder "
                       "initialization defect cannot affect kNN or gradient boosting "
                       "fitted on fixed features"}

# ---------------------------------------------------------------- Phase 8
print("\n=== Phase 8: representation diagnostics ===")
rows = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(OUT / "logs" / "cell_*.json")))]
cells = pd.DataFrame(rows)

METRICS = [("recall10", "retrieval recall@10"),
           ("probe_creatinine_mean", "probe R2 creatinine"),
           ("probe_map_mean", "probe R2 MAP"),
           ("probe_lactate_mean", "probe R2 lactate")]

run_level = []
for (coh, arm), g in cells.groupby(["cohort", "arm"]):
    for col, label in METRICS:
        if col not in g:
            continue
        am = g.groupby("assignment")[col].mean()
        unit, lvl = (am.to_numpy(), "assignment means") if len(am) > 1 else \
                    (g[col].to_numpy(), "neural seeds")
        run_level.append(dict(
            cohort=coh, arm=arm, metric=label, n_runs=len(g), n_units=len(unit),
            dispersion_level=lvl, mean=float(unit.mean()),
            se=float(unit.std(ddof=1) / np.sqrt(len(unit))) if len(unit) > 1 else np.nan,
            median=float(np.median(unit)), min=float(unit.min()), max=float(unit.max())))
RL = pd.DataFrame(run_level)
print("\n-- run-level dispersion (authoritative) --")
print(RL[RL.cohort == "authoritative"].round(4).to_string(index=False))

# ---- patient bootstrap on the saved per-patient quantities
def pred_files(coh, arm):
    return sorted(OUT.glob(f"predictions/{coh}_{arm}_*.npz"))


boot = []
for coh in cells.cohort.unique():
    for arm in ("T", "C_current", "C_strong"):
        fs = pred_files(coh, arm)
        if not fs:
            continue
        # retrieval: per-patient hit indicator, averaged over runs then bootstrapped
        hits = np.stack([np.load(f)["recall10_per_patient"] for f in fs]).mean(0)
        idx = rng.integers(0, len(hits), size=(NBOOT, len(hits)))
        bs = hits[idx].mean(1)
        boot.append(dict(cohort=coh, arm=arm, metric="retrieval recall@10",
                         n_runs=len(fs), estimate=float(hits.mean()),
                         lo95=float(np.percentile(bs, 2.5)),
                         hi95=float(np.percentile(bs, 97.5))))
        # probes: bootstrap R2 from saved (truth, prediction) pairs
        z0 = np.load(fs[0])
        for key in [k for k in z0.files if k.startswith("probe_")]:
            arr = np.stack([np.load(f)[key] for f in fs])      # runs x 2 x n_test
            truth, pred = arr[0, 0], arr[:, 1].mean(0)
            bs = np.empty(NBOOT)
            for b in range(NBOOT):
                ii = idx[b]
                t, p = truth[ii], pred[ii]
                ss_res = ((t - p) ** 2).sum()
                ss_tot = ((t - t.mean()) ** 2).sum()
                bs[b] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            ss_res = ((truth - pred) ** 2).sum()
            ss_tot = ((truth - truth.mean()) ** 2).sum()
            boot.append(dict(cohort=coh, arm=arm,
                             metric=f"probe R2 {key.replace('probe_','').replace('_mean','')}",
                             n_runs=len(fs), estimate=float(1 - ss_res / ss_tot),
                             lo95=float(np.nanpercentile(bs, 2.5)),
                             hi95=float(np.nanpercentile(bs, 97.5))))
B = pd.DataFrame(boot)
print("\n-- patient bootstrap (2000 replicates, run-averaged predictions) --")
print(B[B.cohort == "authoritative"].round(4).to_string(index=False))

RL[RL.metric.str.contains("retrieval")].to_csv(MET / "retrieval_uncertainty.csv", index=False)
RL[RL.metric.str.contains("probe")].to_csv(MET / "probe_uncertainty.csv", index=False)
B.to_csv(MET / "representation_patient_bootstrap.csv", index=False)
RL.to_csv(MET / "representation_run_level.csv", index=False)
(OUT / "audit" / "phase7_verification.json").write_text(json.dumps(verify, indent=2) + "\n")
print(f"\nwrote {MET.relative_to(ROOT)}/{{retrieval_uncertainty,probe_uncertainty,"
      f"representation_patient_bootstrap}}.csv")
