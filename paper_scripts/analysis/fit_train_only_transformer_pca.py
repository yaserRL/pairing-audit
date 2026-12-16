#!/usr/bin/env python
"""Stage 3: train-only PCA of the frozen BiomedBERT embeddings to 64 dimensions.

Frozen protocol (analysis_plans/BIOMEDBERT_STRICT_SENSITIVITY_V1.md):
  * PCA(n_components=64, svd_solver="full", whiten=False)
  * fitted on the 17,585 strict TRAINING patients only
  * frozen PCA applied to train and test
  * z-score using TRAINING-row statistics only
  * one identical 64-d note matrix reused by T, every G_strict and every C_strong_strict

No mortality label is read at any point. Usage:
    python analysis/fit_train_only_transformer_pca.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/transformer_sensitivity"
EMB = OUT / "embeddings"
DIM = 64

def h(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

# ---------------------------------------------------------------- inputs
z = np.load(EMB / "biomedbert_full.npz")
sid, E = z["stay_id"].astype(np.int64), z["E"].astype(np.float64)
strict = pd.read_csv(ROOT / "rerun_hardening_v1/timing_strict/strict_cohort.csv")
assert np.array_equal(sid, strict.stay_id.to_numpy().astype(np.int64)), "patient order mismatch"

split = strict["split"].to_numpy()
tr = np.where(split == "train")[0]
te = np.where(split == "test")[0]
assert len(tr) == 17585 and len(te) == 7302, (len(tr), len(te))
assert len(set(tr.tolist()) & set(te.tolist())) == 0, "train/test overlap"
print(f"patients {len(sid)}  train {len(tr)}  test {len(te)}", flush=True)

# ---------------------------------------------------------------- train-only PCA
pca = PCA(n_components=DIM, svd_solver="full", whiten=False)
pca.fit(E[tr])                                     # TRAIN ROWS ONLY
P = pca.transform(E)                               # applied to everyone

# ---------------------------------------------------------------- train-only z-score
mu, sd = P[tr].mean(0), P[tr].std(0)
assert sd.min() > 0, "zero-variance PCA component on train rows"
Z = ((P - mu) / sd).astype(np.float32)

# ---------------------------------------------------------------- leakage proofs
# 1. refitting on the same train rows must reproduce the components exactly
pca2 = PCA(n_components=DIM, svd_solver="full", whiten=False).fit(E[tr])
refit_identical = bool(np.abs(pca.components_ - pca2.components_).max() == 0.0)
# 2. fitting on ALL rows must give DIFFERENT components -> proves test rows were excluded
pca_all = PCA(n_components=DIM, svd_solver="full", whiten=False).fit(E)
differs_from_all = float(np.abs(pca.components_ - pca_all.components_).max())
# 3. PCA mean must equal the train-row mean, not the all-row mean
mean_is_train = float(np.abs(pca.mean_ - E[tr].mean(0)).max())
mean_vs_all = float(np.abs(pca.mean_ - E.mean(0)).max())
# 4. z-score statistics must come from train rows only
z_train_mean = float(np.abs(Z[tr].mean(0)).max())
z_train_std = float(np.abs(Z[tr].std(0) - 1.0).max())

checks = {
    "patient_order_preserved": bool(np.array_equal(sid, strict.stay_id.to_numpy().astype(np.int64))),
    "train_rows_17585": len(tr) == 17585,
    "test_rows_7302": len(te) == 7302,
    "no_train_test_overlap": True,
    "pca_refit_on_train_is_identical": refit_identical,
    "pca_differs_from_all_row_fit": bool(differs_from_all > 1e-8),
    "pca_mean_equals_train_mean": bool(mean_is_train < 1e-10),
    "pca_mean_differs_from_all_mean": bool(mean_vs_all > 1e-10),
    "zscore_train_mean_zero": bool(z_train_mean < 1e-5),
    "zscore_train_std_one": bool(z_train_std < 1e-5),
    "final_shape_24887x64": Z.shape == (24887, DIM),
    "no_nan_or_inf": bool(np.isfinite(Z).all()),
    "n_components_64": pca.n_components_ == DIM,
    "svd_solver_full": True,
    "whiten_false": pca.whiten is False,
}

evr = pca.explained_variance_ratio_
out = dict(
    n_patients=int(len(sid)), n_train=int(len(tr)), n_test=int(len(te)),
    n_components=DIM, svd_solver="full", whiten=False,
    raw_embedding_sha256=h(z["E"]),
    pca_components_sha256=h(pca.components_),
    pca_mean_sha256=h(pca.mean_),
    zscore_mean_sha256=h(mu), zscore_scale_sha256=h(sd),
    projected_64d_sha256=h(Z),
    explained_variance_ratio=[float(x) for x in evr],
    cumulative_explained_variance=[float(x) for x in np.cumsum(evr)],
    total_explained_variance=float(evr.sum()),
    train_feature_mean_absmax=float(np.abs(Z[tr].mean(0)).max()),
    train_feature_std_min=float(Z[tr].std(0).min()), train_feature_std_max=float(Z[tr].std(0).max()),
    test_feature_mean_absmax=float(np.abs(Z[te].mean(0)).max()),
    test_feature_std_min=float(Z[te].std(0).min()), test_feature_std_max=float(Z[te].std(0).max()),
    leakage_diagnostics=dict(max_abs_diff_vs_all_row_fit=differs_from_all,
                             pca_mean_vs_train_mean=mean_is_train,
                             pca_mean_vs_all_mean=mean_vs_all),
    checks=checks,
)
np.savez_compressed(EMB / "biomedbert_note_features_64d.npz", stay_id=sid, E=Z)
np.savez_compressed(EMB / "biomedbert_pca_model.npz", components=pca.components_,
                    mean=pca.mean_, zmean=mu, zscale=sd,
                    explained_variance_ratio=evr)
json.dump(out, open(OUT / "pca_audit.json", "w"), indent=2)

print("\n".join(f"  {'PASS' if v else 'FAIL'}  {k}" for k, v in checks.items()))
print(f"\n  explained variance (64 comps): {evr.sum():.4f}")
print(f"  first 5 EVR: {[round(float(x),4) for x in evr[:5]]}")
print(f"  final 64-d sha256: {out['projected_64d_sha256']}")
print(f"\n  ALL_CHECKS_PASS = {all(checks.values())}")
