#!/usr/bin/env python
"""Minimal multimodal pretraining (VICReg) + frozen small-n logistic learning curve.

Tests the LABEL-scarcity axis (semi-supervised), distinct from our patient-scarcity curve:
does label-free VICReg alignment of measurements+text, learned from ALL 12,010 training
patients with labels HIDDEN, improve label efficiency for a frozen small-n logistic head?

Arms (per the CAT-BRIDGE pretraining plan):
  A  logistic on measurements only                         (small-n baseline)
  B  logistic on raw [measurements + text] concat          (current CAT-BRIDGE method)
  C  random-init frozen encoders -> logistic               (controls architecture/dimensionality)
  D  VICReg paired pretraining, frozen -> logistic         (MAIN method)
  E  VICReg on SHUFFLED text-patient pairs, frozen -> log.  (controls: is correct pairing essential?)

Local, no LLM. Leakage-safe: scalers/encoders fit on the train pool only; labels never used in
pretraining. AUROC on the fixed 5000-patient test set; paired gains + CIs across training resamples.

Usage: python scripts/mimic3_pretrain_vicreg.py
Output: reports/mimic3_pretrain_vicreg.txt (+ figure)
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)
torch.manual_seed(0); np.random.seed(0)
DEV = "cpu"


def zfit(A):
    m, s = A.mean(0), A.std(0) + 1e-8
    return m, s


def zapply(A, ms):
    return (A - ms[0]) / ms[1]


class Enc(nn.Module):
    def __init__(self, d_in, d_hid=64, d_out=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU(),
                                 nn.Linear(d_hid, d_out))

    def forward(self, x):
        return self.net(x)


def vicreg(zx, zt, ls=25.0, lv=25.0, lc=1.0):
    inv = ((zx - zt) ** 2).mean()

    def var_cov(z):
        std = torch.sqrt(z.var(0) + 1e-4)
        var = torch.relu(1.0 - std).mean()
        zc = z - z.mean(0)
        cov = (zc.T @ zc) / (z.shape[0] - 1)
        off = (cov ** 2).sum() - (torch.diagonal(cov) ** 2).sum()
        return var, off / z.shape[1]

    vx, cx = var_cov(zx); vt, ct = var_cov(zt)
    return ls * inv + lv * (vx + vt) + lc * (cx + ct)


def pretrain(Xm, Xt, shuffle=False, epochs=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    encM, encT = Enc(Xm.shape[1]).to(DEV), Enc(Xt.shape[1]).to(DEV)
    if seed:  # re-seed weights for the two runs to differ
        for p in list(encM.parameters()) + list(encT.parameters()):
            if p.dim() > 1:
                nn.init.kaiming_uniform_(p, a=5 ** 0.5)
    Xm_t = torch.tensor(Xm, dtype=torch.float32); Xt_t = torch.tensor(Xt, dtype=torch.float32)
    opt = torch.optim.Adam(list(encM.parameters()) + list(encT.parameters()), lr=1e-3)
    N = len(Xm_t); bs = 1024
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        tperm = torch.randperm(N, generator=g) if shuffle else perm  # shuffle breaks pairing
        for i in range(0, N, bs):
            idx = perm[i:i + bs]; tidx = tperm[i:i + bs]
            zx = encM(Xm_t[idx]); zt = encT(Xt_t[tidx])
            loss = vicreg(zx, zt)
            opt.zero_grad(); loss.backward(); opt.step()
    encM.eval(); encT.eval()
    return encM, encT


def embed(encM, encT, Xm, Xt):
    with torch.no_grad():
        zx = encM(torch.tensor(Xm, dtype=torch.float32)).numpy()
        zt = encT(torch.tensor(Xt, dtype=torch.float32)).numpy()
    return np.hstack([zx, zt]).astype(np.float32)


def strat_subset(trpool, y, n, rng):
    pos = trpool[y[trpool] == 1]; neg = trpool[y[trpool] == 0]
    npos = max(2, int(round(n * y[trpool].mean())))
    npos = min(npos, len(pos)); nneg = min(n - npos, len(neg))
    return np.concatenate([rng.choice(pos, npos, False), rng.choice(neg, nneg, False)])


def auc_arm(F, y, sub, te):
    clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000, class_weight="balanced")
    if len(np.unique(y[sub])) < 2:
        return np.nan
    clf.fit(F[sub], y[sub])
    p = clf.predict_proba(F[te])[:, 1]
    return roc_auc_score(y[te], p) if len(np.unique(y[te])) > 1 else np.nan


def main():
    rep = Path(__file__).resolve().parents[1] / "reports"
    df = pd.read_csv(rep / "mimic3_features.csv")
    mean_cols = [c for c in df.columns if c.endswith("_mean")]
    n_cols = [c[:-5] + "_n" for c in mean_cols]
    z = np.load(rep / "mimic3_note_embeddings.npz")
    Earr = np.asarray(z["E"]); ids = np.asarray(z["icustay_id"])
    demb = {int(s): Earr[i] for i, s in enumerate(ids)}
    df = df[df["stay_id"].isin(demb.keys())].reset_index(drop=True)

    Xmean = df[mean_cols].to_numpy(float)
    med = np.nanmedian(Xmean, 0); nanm = np.isnan(Xmean); Xmean[nanm] = np.take(med, np.where(nanm)[1])
    miss = np.zeros_like(Xmean)
    for j, nc in enumerate(n_cols):
        miss[:, j] = (df[nc].to_numpy() == 0).astype(float) if nc in df.columns else 0.0
    Xmeas = np.hstack([Xmean, miss]).astype(np.float32)           # 22-d
    Etext = np.stack([demb[int(s)] for s in df["stay_id"]]).astype(np.float32)  # 64-d
    y = df["died"].to_numpy().astype(int)

    rng0 = np.random.default_rng(0); tem = rng0.random(len(df)) < 0.30
    te = np.where(tem)[0]; trpool = np.where(~tem)[0]
    print(f"cohort {len(df)}  trainpool {len(trpool)}  test {len(te)}  mortality {y.mean():.1%}", flush=True)

    # standardize on train pool (label-free)
    msM = zfit(Xmeas[trpool]); msT = zfit(Etext[trpool])
    Xmeas_s = zapply(Xmeas, msM); Etext_s = zapply(Etext, msT)

    print("pretraining VICReg (D correct-pair, E shuffled-pair) on 12k unlabeled pairs ...", flush=True)
    encM_D, encT_D = pretrain(Xmeas_s[trpool], Etext_s[trpool], shuffle=False, seed=0)
    encM_E, encT_E = pretrain(Xmeas_s[trpool], Etext_s[trpool], shuffle=True, seed=1)
    encM_C, encT_C = Enc(22), Enc(64)                            # random init, no training
    encM_C.eval(); encT_C.eval()

    ZD = embed(encM_D, encT_D, Xmeas_s, Etext_s)
    ZE = embed(encM_E, encT_E, Xmeas_s, Etext_s)
    ZC = embed(encM_C, encT_C, Xmeas_s, Etext_s)
    # standardize frozen embeddings on train pool
    ZD = zapply(ZD, zfit(ZD[trpool])); ZE = zapply(ZE, zfit(ZE[trpool])); ZC = zapply(ZC, zfit(ZC[trpool]))

    arms = {"A": Xmeas_s, "B": np.hstack([Xmeas_s, Etext_s]), "C": ZC, "D": ZD, "E": ZE}
    rungs = [50, 100, 250, 500, 1000]
    nres = {50: 200, 100: 200, 250: 150, 500: 100, 1000: 80}   # more resamples -> tighter CIs
    res = {a: {n: [] for n in rungs} for a in arms}
    for n in rungs:
        for r in range(nres[n]):
            rng = np.random.default_rng(10_000 + n * 100 + r)
            sub = strat_subset(trpool, y, n, rng)
            for a in arms:
                res[a][n].append(auc_arm(arms[a], y, sub, te))
        print(f"  n={n} done", flush=True)

    def mci(v):
        v = np.array([x for x in v if not np.isnan(x)])
        return v.mean(), np.percentile(v, [2.5, 97.5])

    def star(ci):
        return "*" if ci[0] > 0 else (" " if ci[1] > 0 else "-")  # * sig>0, - sig<0

    L = ["=== MIMIC-III minimal VICReg pretraining — label-scarcity learning curve ==="]
    L.append(f"cohort {len(df)}  test {len(te)}  mortality {y.mean():.1%}  "
             f"(AUROC; resamples per n: {nres})")
    L.append("")
    L.append(f"{'n':>5} | {'A meas':>7} {'B concat':>8} {'C rand':>7} {'D VICReg':>8} {'E shuf':>7}")
    L.append("-" * 52)
    gains = {k: {} for k in ("D-B", "D-E")}
    for n in rungs:
        ms = {a: mci(res[a][n])[0] for a in arms}
        d = np.array(res["D"][n])
        gains["D-B"][n] = d - np.array(res["B"][n]); gains["D-E"][n] = d - np.array(res["E"][n])
        L.append(f"{n:>5} | {ms['A']:>7.3f} {ms['B']:>8.3f} {ms['C']:>7.3f} {ms['D']:>8.3f} {ms['E']:>7.3f}")

    L.append("")
    L.append("Paired gains with 95% CI  (* CI excludes 0 in favour of D):")
    L.append(f"{'n':>5} | {'D-B (vs concat) [95% CI]':>30} | {'D-E (pairing control) [95% CI]':>32}")
    L.append("-" * 74)
    db_sig = de_sig = 0
    for n in rungs:
        gB, cB = mci(gains["D-B"][n]); gE, cE = mci(gains["D-E"][n])
        db_sig += cB[0] > 0; de_sig += cE[0] > 0
        L.append(f"{n:>5} | {gB:>+7.3f} [{cB[0]:>+6.3f},{cB[1]:>+6.3f}] {star(cB)}   "
                 f"| {gE:>+7.3f} [{cE[0]:>+6.3f},{cE[1]:>+6.3f}] {star(cE)}")

    allDB = np.concatenate([gains["D-B"][n] for n in rungs])
    allDE = np.concatenate([gains["D-E"][n] for n in rungs])
    ciDB = np.nanpercentile(allDB, [2.5, 97.5]); ciDE = np.nanpercentile(allDE, [2.5, 97.5])
    smallDB = np.concatenate([gains["D-B"][n] for n in (50, 100, 250, 500)])   # label-scarce region
    ciDBs = np.nanpercentile(smallDB, [2.5, 97.5])
    L.append("")
    L.append(f"pooled D-B (all n)      {np.nanmean(allDB):+.3f} [{ciDB[0]:+.3f},{ciDB[1]:+.3f}]"
             f"   | sig at {db_sig}/5 anchors")
    L.append(f"pooled D-B (n<=500)     {np.nanmean(smallDB):+.3f} [{ciDBs[0]:+.3f},{ciDBs[1]:+.3f}]"
             f"   (the label-scarce region)")
    L.append(f"pooled D-E (all n)      {np.nanmean(allDE):+.3f} [{ciDE[0]:+.3f},{ciDE[1]:+.3f}]"
             f"   | sig at {de_sig}/5 anchors  <- CORRECT-PAIRING control")
    L.append("")
    pairing_real = ciDE[0] > 0            # correct pairing beats shuffled -> genuine multimodal
    helps_scarce = (ciDBs[0] > 0) or (db_sig >= 2)
    if pairing_real and helps_scarce:
        L.append("VERDICT: PAIRED multimodal pretraining IMPROVES label efficiency in the scarce regime,")
        L.append("  and the benefit is GENUINE PAIRING (D>E CI excludes 0), not generic regularization.")
    elif pairing_real:
        L.append("VERDICT: correct pairing carries real structure (D>E sig), but the label-efficiency")
        L.append("  gain over concat (D-B) is not conclusive -> promising, underpowered.")
    else:
        L.append("VERDICT: NO robust pretraining benefit (pairing control D>E not significant) ->")
        L.append("  boundary result preserved; simple pretraining does not rescue label-scarce prediction.")
    txt = "\n".join(L)
    (rep / "mimic3_pretrain_vicreg.txt").write_text(txt + "\n")
    print(txt)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fg = rep / "figures"; fg.mkdir(exist_ok=True)
        plt.figure(figsize=(5.2, 3.6))
        for a, style in zip("ABCDE", ["k:", "b-", "g--", "r-o", "m--"]):
            plt.plot(rungs, [mci(res[a][n])[0] for n in rungs], style, label=f"{a}", ms=4)
        plt.xscale("log"); plt.xlabel("n labelled patients"); plt.ylabel("test AUROC")
        plt.title("VICReg pretraining vs baselines (label scarcity)")
        plt.legend(fontsize=8, ncol=5); plt.tight_layout()
        for ext in ("png", "pdf"):
            plt.savefig(fg / f"mimic3_pretrain_vicreg.{ext}", dpi=150)
        print(f"figure: {fg}/mimic3_pretrain_vicreg.png")
    except Exception as e:
        print(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
