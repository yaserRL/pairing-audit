"""Deterministic seeding and corrected VICReg pretraining for the authoritative rerun.

This module deliberately does NOT modify scripts/mimic3_pretrain_vicreg.py: that file
produced the historical (non-authoritative) results and must stay byte-identical so the
old outputs remain reproducible for comparison.

THE DEFECT (in the historical pretrain()):

    def pretrain(Xm, Xt, shuffle=False, epochs=400, seed=0):
        g = torch.Generator().manual_seed(seed)     # local generator, used ONLY for randperm
        encM, encT = Enc(...), Enc(...)             # (1) weight init draws from the GLOBAL RNG
        if seed:                                    # (2) seed==0 skips re-init entirely
            for p in ...:
                if p.dim() > 1:
                    nn.init.kaiming_uniform_(p, ...)# (3) also draws from the GLOBAL RNG, not g

    1. Encoder construction consumes the process-global torch RNG, whose state depends on
       how many prior pretrain() calls happened => initialization is run-order dependent.
    2. `if seed:` gives seed 0 different treatment from every other seed: it keeps the
       construction-time weights and never re-initializes. This is why seed 0 alone
       appeared to reproduce the frozen result (it was the first call in a fresh process).
    3. The re-initialization loop never touches the local generator `g`, so the comment
       "re-seed weights" is inaccurate -- it redraws from a shared global stream and also
       skips biases and LayerNorm parameters (p.dim() == 1).

THE CORRECTION:

    seed_everything(seed) is called immediately before construction, and the redundant
    re-initialization block is removed. Enc() then uses PyTorch's default Linear init
    (kaiming_uniform_ with a=sqrt(5) for weights, bounded uniform for biases) drawing from
    a freshly seeded global RNG. The initialization DISTRIBUTION is therefore unchanged --
    this is a defect fix, not a redesign -- but it is now fully determined by `seed` alone
    and is invariant to call order and to batch-vs-isolated execution.

Architecture, optimizer, epochs, batch size, VICReg coefficients and the downstream
protocol are all untouched.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from mimic3_pretrain_vicreg import Enc, vicreg, zfit, zapply, strat_subset  # noqa: E402

__all__ = ["seed_everything", "pretrain_deterministic", "param_hash", "array_hash",
           "file_hash", "Enc", "vicreg", "zfit", "zapply", "strat_subset",
           "determinism_settings"]


def determinism_settings() -> dict:
    """Apply and report process-wide determinism flags. Call once per process."""
    os.environ.setdefault("PYTHONHASHSEED", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    applied = {"PYTHONHASHSEED": os.environ["PYTHONHASHSEED"],
               "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"]}
    try:
        torch.use_deterministic_algorithms(True)
        applied["use_deterministic_algorithms"] = True
    except Exception as e:                                    # pragma: no cover
        applied["use_deterministic_algorithms"] = f"unavailable: {e}"
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        applied["cudnn.deterministic"] = True
        applied["cudnn.benchmark"] = False
    else:
        applied["cudnn"] = "not available (CPU run)"
    torch.set_num_threads(1)          # thread count can alter float reduction order
    applied["torch_num_threads"] = 1
    applied["device"] = "cpu"
    return applied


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


def param_hash(*modules) -> str:
    """Order-stable SHA256 over all parameters of the given modules."""
    h = hashlib.sha256()
    for m in modules:
        for name, p in sorted(m.state_dict().items()):
            h.update(name.encode())
            h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def array_hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def pretrain_deterministic(Xm, Xt, shuffle=False, epochs=400, seed=0, lr=1e-3, bs=1024,
                           return_init_hash=False):
    """VICReg pretraining, identical protocol to the frozen pipeline but correctly seeded.

    Every stochastic element -- weight init, bias init, batch permutation -- is derived
    from `seed` alone. No process-global state leaks in, so results are invariant to call
    order and to isolated-vs-batch execution.
    """
    seed_everything(seed)                       # BEFORE any module is constructed
    encM = Enc(Xm.shape[1])
    encT = Enc(Xt.shape[1])
    init_hash = param_hash(encM, encT)

    # dedicated generator for batch order, so it cannot be perturbed by anything else
    g = torch.Generator().manual_seed(seed)

    Xm_t = torch.tensor(Xm, dtype=torch.float32)
    Xt_t = torch.tensor(Xt, dtype=torch.float32)
    opt = torch.optim.Adam(list(encM.parameters()) + list(encT.parameters()), lr=lr)
    N = len(Xm_t)
    losses = []
    for _ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        tperm = torch.randperm(N, generator=g) if shuffle else perm
        ep_loss = 0.0
        nb = 0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            tidx = tperm[i:i + bs]
            zx = encM(Xm_t[idx])
            zt = encT(Xt_t[tidx])
            loss = vicreg(zx, zt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach())
            nb += 1
        losses.append(ep_loss / max(nb, 1))
    encM.eval()
    encT.eval()
    if return_init_hash:
        return encM, encT, init_hash, losses
    return encM, encT
