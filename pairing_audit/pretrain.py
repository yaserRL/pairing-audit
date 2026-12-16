"""Deterministically seeded VICReg alignment of measurements and text (the paper's settings)."""
import os
import random

import numpy as np
import torch
from torch import nn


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


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Reset EVERY RNG this pipeline can touch. Call immediately before construction."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():                             # pragma: no cover
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:                                     # pragma: no cover
            pass


def pretrain(Xm, Xt, epochs=400, seed=0, lr=1e-3, bs=1024):
    """Align row i of Xm with row i of Xt. To test a control, pass Xt[permutation]."""
    seed_everything(seed)
    enc_m, enc_t = Enc(Xm.shape[1]), Enc(Xt.shape[1])
    g = torch.Generator().manual_seed(seed)
    xm, xt = (torch.tensor(a, dtype=torch.float32) for a in (Xm, Xt))
    opt = torch.optim.Adam([*enc_m.parameters(), *enc_t.parameters()], lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(xm), generator=g)
        for i in range(0, len(xm), bs):
            b = perm[i:i + bs]
            loss = vicreg(enc_m(xm[b]), enc_t(xt[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return enc_m.eval(), enc_t.eval()


def embed(enc_m, enc_t, Xm, Xt):
    with torch.no_grad():
        return np.hstack([enc_m(torch.tensor(Xm, dtype=torch.float32)).numpy(),
                          enc_t(torch.tensor(Xt, dtype=torch.float32)).numpy()])
