#!/usr/bin/env python
"""Phase 2A cell runner: ONE (representation, arm, assignment, seed) strict cell.

Byte-for-byte the authoritative scripts/authoritative/run_cell.py protocol, with exactly three
additions: (a) --note-emb selects the frozen note matrix (TF-IDF/SVD or BiomedBERT 64-d PCA),
(b) --arm G_strict reads the frozen strict global derangements, (c) --pilot runs the
outcome-blind pilot and fits NO mortality head. Architecture, VICReg coefficients, optimizer,
epochs, seeds, subsets, budgets and the downstream classifier are untouched.

Original header:

    python scripts/authoritative/run_cell.py --cohort authoritative --arm C_strong \
           --assignment a0 --seed 0

Evaluation protocol is byte-identical to rerun_hardening_v1/scripts/vicreg_strong.py
(Enc(d_in,64,32), Adam lr 1e-3, bs 1024, 400 epochs, VICReg ls=lv=25 lc=1; downstream L2
logistic C=1 max_iter=2000 balanced; 5 budgets x 20 resamples with subset rng
default_rng(9000 + seed*1000 + r*17 + nb)). The ONLY change is that pretraining goes
through det.pretrain_deterministic, which reseeds every RNG immediately before encoder
construction. One process per cell guarantees run-order invariance.

Writes checkpoint, test embeddings, per-budget test predictions, and a metrics/manifest
JSON containing every hash required for provenance.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "authoritative"))
sys.path.insert(0, str(ROOT / "scripts"))

from det import (determinism_settings, pretrain_deterministic, param_hash, array_hash,
                 file_hash, zfit, zapply, strat_subset)                      # noqa: E402

DEV_SETTINGS = determinism_settings()

import torch                                                                  # noqa: E402
from wp3_mvp import _knn                                                      # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge                    # noqa: E402
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score  # noqa: E402

OUTROOT = ROOT / "reports/transformer_sensitivity/grid"
(OUTROOT/"logs").mkdir(parents=True, exist_ok=True)
(OUTROOT/"predictions").mkdir(parents=True, exist_ok=True)
(OUTROOT/"checkpoints").mkdir(parents=True, exist_ok=True)
RUNGS = [50, 100, 250, 500, 1000]
R_RESAMPLES = 20

ap = argparse.ArgumentParser()
ap.add_argument("--cohort", required=True, choices=["authoritative", "strict"])
ap.add_argument("--arm", required=True,
                choices=["T", "G", "R", "C_current", "C_strong", "G_strict"])
ap.add_argument("--repr", required=True, choices=["tfidf", "biomedbert"])
ap.add_argument("--pilot", action="store_true", help="outcome-blind: fit NO mortality head")
ap.add_argument("--assignment", default="true")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=400)
args = ap.parse_args()

KEY = f"{args.repr}_{args.cohort}_{args.arm}_{args.assignment}_s{args.seed}"
t0 = time.time()

# ------------------------------------------------------------------ data (frozen)
if args.cohort == "authoritative":
    FEAT = ROOT / "reports/los12/mimic3_features_integrity_final_hospital_expire.csv"
    NEMB = ROOT / "reports/los12/mimic3_note_embeddings.npz"
else:
    FEAT = ROOT / "rerun_hardening_v1/timing_strict/strict_cohort.csv"
    NEMB = (ROOT / "rerun_hardening_v1/timing_strict/strict_note_embeddings.npz" if args.repr == "tfidf"
            else ROOT / "reports/transformer_sensitivity/embeddings/biomedbert_note_features_64d.npz")

df = pd.read_csv(FEAT)
z = np.load(NEMB)
mc = [c for c in df.columns if c.endswith("_mean")]
Earr = np.asarray(z["E"])
ids = np.asarray(z["icustay_id"]) if "icustay_id" in z.files else np.asarray(z["stay_id"])
emb = {int(s): Earr[i] for i, s in enumerate(ids)}

X = df[mc].to_numpy(float)
med = np.nanmedian(X, 0)
nanm = np.isnan(X)
X[nanm] = np.take(med, np.where(nanm)[1])
X = X.astype(np.float32)
y = df["died"].to_numpy().astype(float)
E = np.stack([emb[int(s)] for s in df.stay_id]).astype(np.float32)

trp = np.where(df.split.to_numpy() == "train")[0]
te = np.where(df.split.to_numpy() == "test")[0]
yte = y[te]
pos_of = {int(s): i for i, s in enumerate(df.stay_id.to_numpy())}
Xs = zapply(X, zfit(X[trp]))
Es = zapply(E, zfit(E[trp]))

# ------------------------------------------------------------------ pairing permutation
def load_perm(arm, assignment):
    if arm == "T":
        return np.arange(len(df)), "identity"
    tag = "" if args.cohort == "authoritative" else "_strict"
    if arm == "G_strict":
        src = ROOT / "assignments/strict_global/G_strict_ALL.csv.gz"
        a = pd.read_csv(src)
    elif arm == "C_strong":
        src = ROOT / f"rerun_hardening_v1/assignments/C_strong_observed_context{tag}_ALL.csv.gz"
        a = pd.read_csv(src)
    else:
        fn = {"C_current": "clinical_hard", "G": "global", "R": "ehr_matched"}[arm]
        src = ROOT / f"rest/ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_{fn}.csv"
        a = pd.read_csv(src)
    a = a[a.assignment == assignment]
    if a.empty:
        raise SystemExit(f"assignment {assignment} not found for arm {arm} in {src}")
    a = a.set_index("stay_id").loc[df.stay_id.to_numpy()]
    return np.array([pos_of[int(s)] for s in a.note_from_stay_id]), str(src.relative_to(ROOT))


perm, perm_src = load_perm(args.arm, args.assignment)

# integrity of the permutation actually used
n_self = int((perm == np.arange(len(df))).sum())
n_dup = int(len(perm) - len(np.unique(perm)))
split_arr = df.split.to_numpy()
n_cross = int((split_arr != split_arr[perm]).sum())

# ------------------------------------------------------------------ pretrain (CORRECTED)
encM, encT, init_hash, losses = pretrain_deterministic(
    Xs[trp], Es[perm][trp], shuffle=False, epochs=args.epochs, seed=args.seed,
    return_init_hash=True)

# FROZEN PROTOCOL: the derangement is a PRETRAINING-ONLY intervention. Training used
# Es[perm][trp], but every arm is EVALUATED on the unpermuted note matrix, so each patient
# carries their own note downstream and only the pretraining pairing differs between arms.
# (Matches branch() in rerun_hardening_v1/scripts/vicreg_strong.py.) Evaluating on
# Es[perm] instead would additionally hand each patient someone else's note at test time,
# which collapses control AUROC for reasons unrelated to representation learning.
with torch.no_grad():
    zx = encM(torch.tensor(Xs, dtype=torch.float32)).numpy()
    zt = encT(torch.tensor(Es, dtype=torch.float32)).numpy()

Dz = zapply(np.hstack([zx, zt]).astype(np.float32), zfit(np.hstack([zx, zt])[trp]))

# ------------------------------------------------------------------ downstream head
if args.pilot:
    # OUTCOME-BLIND PILOT: no mortality label is used, no classifier is fitted.
    bud = pd.DataFrame(columns=["r", "nb", "auc", "ap"])
    mean_low_label_auroc = float("nan")
    preds = {}
else:
    rows, preds = [], {}
    for r in range(R_RESAMPLES):
        for nb in RUNGS:
            sub = strat_subset(trp, y, nb, np.random.default_rng(9000 + args.seed * 1000 + r * 17 + nb))
            if len(np.unique(y[sub])) < 2:
                rows.append((r, nb, np.nan, np.nan))
                continue
            clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                                     class_weight="balanced").fit(Dz[sub], y[sub])
            q = clf.predict_proba(Dz[te])[:, 1]
            rows.append((r, nb, roc_auc_score(yte, q), average_precision_score(yte, q)))
            preds.setdefault(f"n{nb}", []).append(q.astype(np.float32))

    bud = pd.DataFrame(rows, columns=["r", "nb", "auc", "ap"])
    mean_low_label_auroc = float(bud.groupby("r").auc.mean().mean())

# keep ALL resample predictions so Phase 6 can bootstrap patients within a fixed head
pred_arrays = {k: np.stack(v) for k, v in preds.items()}
repr_tag = args.repr

# ------------------------------------------------------------------ diagnostics
zxt = zapply(zx[te], zfit(zx[trp]))
ztt = zapply(zt[te], zfit(zt[trp]))
idx, _ = _knn(ztt, zxt, 10)
rec10 = float(np.mean([k in idx[k] for k in range(len(te))]))
rec10_per_patient = np.array([k in idx[k] for k in range(len(te))], dtype=np.int8)

a2 = (ztt ** 2).sum(1)
ranks = np.empty(len(te))
for c0 in range(0, len(te), 512):
    q = zxt[c0:c0 + 512]
    d2 = (q ** 2).sum(1)[:, None] + a2[None, :] - 2.0 * (q @ ztt.T)
    dtrue = d2[np.arange(len(q)), np.arange(c0, c0 + len(q))]
    ranks[c0:c0 + len(q)] = (d2 < dtrue[:, None]).sum(1)

physio = {n: mc.index(n) for n in ("lactate_mean", "creatinine_mean", "map_mean") if n in mc}
probe_r2, probe_resid = {}, {}
for nm, ci in physio.items():
    tgt = X[:, ci]
    rg = Ridge(alpha=1.0).fit(zt[trp], tgt[trp])
    pr = rg.predict(zt[te])
    probe_r2[nm] = float(r2_score(tgt[te], pr))
    probe_resid[nm] = np.stack([tgt[te], pr]).astype(np.float32)   # for patient bootstrap

vx, vt = zx[trp].std(0), zt[trp].std(0)
cx, ct = np.corrcoef(zx[trp].T), np.corrcoef(zt[trp].T)
off = lambda C: float(np.nanmean(np.abs(C[~np.eye(C.shape[0], dtype=bool)])))


def eff_rank(Z):
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
    s = s[s > 1e-9]
    return float((s.sum() ** 2) / (s ** 2).sum())


# ------------------------------------------------------------------ persist
ck = OUTROOT / "checkpoints" / f"{KEY}.pt"
pf = OUTROOT / "predictions" / f"{KEY}.npz"
torch.save({"encM": encM.state_dict(), "encT": encT.state_dict(), "cohort": args.cohort,
            "arm": args.arm, "assignment": args.assignment, "neural_seed": args.seed}, ck)
np.savez_compressed(pf, stay_id=df.stay_id.to_numpy()[te], y=yte,
                    recall10_per_patient=rec10_per_patient,
                    **{f"probe_{k}": v for k, v in probe_resid.items()},
                    **pred_arrays)

try:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                     text=True).strip()
except Exception:
    commit = "unavailable"

row = dict(
    representation=args.repr, pilot=bool(args.pilot),
    cohort=args.cohort, arm=args.arm, assignment=args.assignment, neural_seed=args.seed,
    mean_low_label_auroc=mean_low_label_auroc,
    **{f"AUROC_n{nb}": float(bud[bud.nb == nb].auc.mean()) for nb in RUNGS},
    recall10=rec10, median_rank=float(np.median(ranks)), eff_rank=eff_rank(Dz[te]),
    **{f"probe_{k}": v for k, v in probe_r2.items()},
    emb_std_meas=float(vx.mean()), emb_std_text=float(vt.mean()),
    emb_min_std_meas=float(vx.min()), emb_min_std_text=float(vt.min()),
    offdiag_corr_meas=off(cx), offdiag_corr_text=off(ct),
    collapsed=bool(vx.min() < 1e-3 or vt.min() < 1e-3),
    final_train_loss=float(losses[-1]), epochs=args.epochs,
    n=len(df), n_train=len(trp), n_test=len(te), deaths=int(y.sum()),
    self_pairs=n_self, duplicate_recipients=n_dup, split_crossings=n_cross,
    init_param_hash=init_hash, final_param_hash=param_hash(encM, encT),
    checkpoint_sha256=file_hash(ck), predictions_sha256=file_hash(pf),
    embedding_hash=array_hash(np.hstack([zx[te], zt[te]])),
    cohort_hash=array_hash(df.stay_id.to_numpy()),
    split_hash=array_hash(split_arr.astype("U8")),
    feature_hash=array_hash(Xs), note_emb_hash=array_hash(Es),
    perm_hash=array_hash(perm), perm_source=perm_src,
    checkpoint_path=str(ck.relative_to(ROOT)), prediction_path=str(pf.relative_to(ROOT)),
    git_commit=commit, python=platform.python_version(), torch=torch.__version__,
    numpy=np.__version__, platform=platform.platform(),
    determinism=json.dumps(DEV_SETTINGS), wall_s=round(time.time() - t0, 1),
    status="OK",
)

(OUTROOT / "logs" / f"cell_{KEY}.json").write_text(json.dumps(row, indent=2) + "\n")
bud.assign(cohort=args.cohort, arm=args.arm, assignment=args.assignment,
           seed=args.seed).to_csv(OUTROOT / "logs" / f"budget_{KEY}.csv", index=False)

print(f"CELL_DONE {KEY} mlla={mean_low_label_auroc:.6f} rec10={rec10:.4f} "
      f"init={init_hash[:10]} final={row['final_param_hash'][:10]} "
      f"({row['wall_s']:.0f}s)")
