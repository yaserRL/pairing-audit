#!/usr/bin/env python
"""Phase 6: one frontier control cell, isolated process. Protocol identical to the
authoritative run_cell.py; only the pairing permutation source differs.

    python scripts/frontier/run_frontier_cell.py --level L1 --assign_seed 20260717 --seed 0
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "authoritative"))
sys.path.insert(0, str(ROOT / "scripts"))

from det import (determinism_settings, pretrain_deterministic, param_hash, array_hash,
                 file_hash, zfit, zapply, strat_subset)                      # noqa: E402

DEV = determinism_settings()

import torch                                                                  # noqa: E402
from wp3_mvp import _knn                                                      # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge                    # noqa: E402
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score  # noqa: E402

OUT = ROOT / "results_pairing_frontier"
RUNGS = [50, 100, 250, 500, 1000]
R_RESAMPLES = 20

ap = argparse.ArgumentParser()
ap.add_argument("--level", required=True)
ap.add_argument("--assign_seed", type=int, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=400)
args = ap.parse_args()

KEY = f"{args.level}_a{args.assign_seed}_s{args.seed}"
t0 = time.time()

FEAT = ROOT / "reports/los12/mimic3_features_integrity_final_hospital_expire.csv"
NEMB = ROOT / "reports/los12/mimic3_note_embeddings.npz"
df = pd.read_csv(FEAT)
z = np.load(NEMB)
mc = [c for c in df.columns if c.endswith("_mean")]
Earr, ids = np.asarray(z["E"]), np.asarray(z["icustay_id"])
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

# ---- pairing permutation from the frozen frontier assignment
cand = sorted((OUT / "frozen_assignments").glob(f"frontier_{args.level}_B*_seed{args.assign_seed}.npz"))
if not cand:
    raise SystemExit(f"no frozen assignment for {args.level} seed {args.assign_seed}")
asg_path = cand[0]
a = np.load(asg_path)
order = {int(s): i for i, s in enumerate(a["stay_id"])}
perm = np.array([pos_of[int(a["note_from_stay_id"][order[int(s)]])] for s in df.stay_id.to_numpy()])

split_arr = df.split.to_numpy()
n_self = int((perm == np.arange(len(df))).sum())
n_dup = int(len(perm) - len(np.unique(perm)))
n_cross = int((split_arr != split_arr[perm]).sum())
assert n_self == 0 and n_dup == 0 and n_cross == 0, \
    f"integrity violation: self={n_self} dup={n_dup} cross={n_cross}"

# ---- pretraining (permuted notes) ------------------------------------------------
encM, encT, init_hash, losses = pretrain_deterministic(
    Xs[trp], Es[perm][trp], shuffle=False, epochs=args.epochs, seed=args.seed,
    return_init_hash=True)

# ---- evaluation: UNPERMUTED notes. Derangement is a pretraining-only intervention.
with torch.no_grad():
    zx = encM(torch.tensor(Xs, dtype=torch.float32)).numpy()
    zt = encT(torch.tensor(Es, dtype=torch.float32)).numpy()

Dz = zapply(np.hstack([zx, zt]).astype(np.float32), zfit(np.hstack([zx, zt])[trp]))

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
mlla = float(bud.groupby("r").auc.mean().mean())

zxt = zapply(zx[te], zfit(zx[trp]))
ztt = zapply(zt[te], zfit(zt[trp]))
idx, _ = _knn(ztt, zxt, 10)
rec10 = float(np.mean([k in idx[k] for k in range(len(te))]))
physio = {n: mc.index(n) for n in ("lactate_mean", "creatinine_mean", "map_mean") if n in mc}
probe = {}
for nm, ci in physio.items():
    tgt = X[:, ci]
    rg = Ridge(alpha=1.0).fit(zt[trp], tgt[trp])
    probe[nm] = float(r2_score(tgt[te], rg.predict(zt[te])))

vx, vt = zx[trp].std(0), zt[trp].std(0)

ck = OUT / "checkpoints" / f"{KEY}.pt"
pf = OUT / "predictions" / f"{KEY}.npz"
torch.save({"encM": encM.state_dict(), "encT": encT.state_dict(), "level": args.level,
            "assign_seed": args.assign_seed, "neural_seed": args.seed}, ck)
np.savez_compressed(pf, stay_id=df.stay_id.to_numpy()[te], y=yte,
                    **{k: np.stack(v) for k, v in preds.items()})

try:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
except Exception:
    commit = "unavailable"

row = dict(
    level=args.level, assign_seed=args.assign_seed, neural_seed=args.seed,
    block=int(asg_path.stem.split("_B")[1].split("_")[0]),
    mean_low_label_auroc=mlla,
    **{f"AUROC_n{nb}": float(bud[bud.nb == nb].auc.mean()) for nb in RUNGS},
    recall10=rec10, **{f"probe_{k}": v for k, v in probe.items()},
    emb_min_std_meas=float(vx.min()), emb_min_std_text=float(vt.min()),
    collapsed=bool(vx.min() < 1e-3 or vt.min() < 1e-3),
    final_train_loss=float(losses[-1]), epochs=args.epochs,
    self_pairs=n_self, duplicate_recipients=n_dup, split_crossings=n_cross,
    init_param_hash=init_hash, final_param_hash=param_hash(encM, encT),
    assignment_sha256=file_hash(asg_path), assignment_path=str(asg_path.relative_to(ROOT)),
    checkpoint_sha256=file_hash(ck), predictions_sha256=file_hash(pf),
    cohort_hash=array_hash(df.stay_id.to_numpy()), split_hash=array_hash(split_arr.astype("U8")),
    feature_hash=array_hash(Xs), perm_hash=array_hash(perm),
    checkpoint_path=str(ck.relative_to(ROOT)), prediction_path=str(pf.relative_to(ROOT)),
    git_commit=commit, python=platform.python_version(), torch=torch.__version__,
    determinism=json.dumps(DEV), wall_s=round(time.time() - t0, 1), status="OK",
)
(OUT / "logs" / f"cell_{KEY}.json").write_text(json.dumps(row, indent=2) + "\n")
print(f"FRONTIER_CELL_DONE {KEY} mlla={mlla:.6f} rec10={rec10:.4f} "
      f"init={init_hash[:10]} ({row['wall_s']:.0f}s)")
