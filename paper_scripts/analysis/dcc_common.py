#!/usr/bin/env python
"""Shared loaders, AUROC kernels and validation for the direct control-to-control
contrast (Phase 1).

Estimand
--------
    D = U(C_strong) - U(C_current) = Delta(C_current) - Delta(C_strong)

Positive D means the strong-control representation has higher downstream utility
than the coarse-control representation.

Scope is fixed: corrected-feature cohort (n=25,153), authoritative static-summary
VICReg representation, hospital mortality, authoritative deterministic rerun,
C_current x5 assignments, C_strong x10 assignments, 5 neural seeds, budgets
{50,100,250,500,1000}, 20 authoritative labelled subsets per budget.

READ-ONLY over all authoritative trees. No training, no head fitting, no
assignment generation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]              # cat_bridge/
AUTH = ROOT / "results_authoritative"
RH = ROOT / "rerun_hardening_v1"
GATE3B = ROOT / "rest/ts4h_2026_revision/results/pairing_robustness"
OUTD = ROOT / "reports/direct_control_contrast"

COHORT = "corrected-feature n=25,153"
ENDPOINT = "hospital mortality (HOSPITAL_EXPIRE_FLAG)"
REPRESENTATION = "authoritative deterministic static-summary VICReg"
RUNGS = [50, 100, 250, 500, 1000]
SEEDS = list(range(5))
CUR_ASSIGN = [f"a{i}" for i in range(5)]
STR_ASSIGN = [f"a{i}" for i in range(10)]
N_SUBSETS = 20
ARMS = {"C_current": CUR_ASSIGN, "C_strong": STR_ASSIGN}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arr_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def pred_path(arm: str, assignment: str | None, seed: int) -> Path:
    """Authoritative corrected-feature predictions. arm in {T, C_current, C_strong}."""
    asg = "true" if arm == "T" else assignment
    return AUTH / "predictions" / f"authoritative_{arm}_{asg}_s{seed}.npz"


# --------------------------------------------------------------- AUROC kernels
def fast_auc(y, s):
    """Reference implementation, byte-identical to scripts/authoritative/bootstrap_pairing.py.

    Sequential (non-averaged) ranks under a stable mergesort; no tie correction.
    """
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auc_rows(y, S):
    """Row-wise reference AUROC for an (m, n) score matrix; matches fast_auc exactly."""
    S = np.asarray(S)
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


def auc_from_counts(order, ysort, counts):
    """Bootstrap AUROC from multiplicity counts using a PRE-COMPUTED sort order.

    Mathematically identical to applying `fast_auc` to the expanded resample:
    copies of one patient share a score and are therefore adjacent under any sort,
    occupying ranks cum_before+1 .. cum_before+c. Summing positive ranks gives

        rank_sum_pos = sum_{k: y=1} [ c_k * cum_before_k + c_k(c_k+1)/2 ]

    order : (K, n) int, argsort(kind='mergesort') of each original score vector
    ysort : (K, n) int8, labels gathered in that order
    counts: (n,)  int,  bootstrap multiplicity per original patient

    Returns (K,) AUROC. Equality with the reference is asserted in the test-suite;
    the only possible divergence is the intra-tie ordering of two DISTINCT patients
    holding an identical float32 score, which is verified to be absent.
    """
    cs = counts[order].astype(np.float64)               # (K, n) multiplicities in sort order
    ispos = (ysort == 1)
    cum_before = np.cumsum(cs, axis=1) - cs             # exclusive prefix count of copies
    # a positive patient's c copies occupy c consecutive ranks starting at cum_before+1:
    #   sum of those ranks = c*cum_before + c(c+1)/2
    rank_sum_pos = np.where(ispos, cs * cum_before + cs * (cs + 1.0) / 2.0, 0.0).sum(axis=1)
    npos = np.where(ispos, cs, 0.0).sum(axis=1)
    nneg = np.where(ispos, 0.0, cs).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (rank_sum_pos - npos * (npos + 1.0) / 2.0) / (npos * nneg)
    auc[(npos == 0) | (nneg == 0)] = np.nan
    return auc


# ------------------------------------------------------------------ cell table
def cell_index():
    """Deterministic (arm, assignment, seed) enumeration used everywhere."""
    cells = []
    for arm in ("C_current", "C_strong"):
        for asg in ARMS[arm]:
            for sd in SEEDS:
                cells.append((arm, asg, sd))
    return cells


def load_scores():
    """Stack every prediction matrix once.

    Returns
    -------
    S     : (n_cells, n_budgets, n_subsets, n_test) float32
    y     : (n_test,) int
    sid   : (n_test,) int64
    cells : list of (arm, assignment, seed)
    """
    cells = cell_index()
    S = None
    y = sid = None
    for ci, (arm, asg, sd) in enumerate(cells):
        z = np.load(pred_path(arm, asg, sd))
        if S is None:
            n_test = len(z["y"])
            S = np.empty((len(cells), len(RUNGS), N_SUBSETS, n_test), dtype=np.float32)
            y = np.asarray(z["y"]).astype(np.int64)
            sid = np.asarray(z["stay_id"]).astype(np.int64)
        else:
            if not np.array_equal(np.asarray(z["stay_id"]).astype(np.int64), sid):
                raise AssertionError(f"patient order differs in {pred_path(arm, asg, sd)}")
            if not np.array_equal(np.asarray(z["y"]).astype(np.int64), y):
                raise AssertionError(f"labels differ in {pred_path(arm, asg, sd)}")
        for bi, nb in enumerate(RUNGS):
            M = z[f"n{nb}"]
            if M.shape != (N_SUBSETS, len(y)):
                raise AssertionError(f"unexpected shape {M.shape} in {pred_path(arm, asg, sd)}")
            S[ci, bi] = M
    return S, y, sid, cells


def load_true_scores():
    """T arm, five seeds -> (5, n_budgets, n_subsets, n_test)."""
    out = None
    for si, sd in enumerate(SEEDS):
        z = np.load(pred_path("T", None, sd))
        if out is None:
            out = np.empty((len(SEEDS), len(RUNGS), N_SUBSETS, len(z["y"])), dtype=np.float32)
        for bi, nb in enumerate(RUNGS):
            out[si, bi] = z[f"n{nb}"]
    return out


def descriptive_U(S, y):
    """Per-cell mean low-label AUROC: mean over subsets then over budgets.

    Matches the authoritative cell metric `mean_low_label_auroc`.
    """
    n_cells, n_bud, n_sub, _ = S.shape
    U = np.empty((n_cells, n_bud))
    for ci in range(n_cells):
        for bi in range(n_bud):
            U[ci, bi] = float(np.mean(auc_rows(y, S[ci, bi])))
    return U                                             # (n_cells, n_budgets)
