"""Note-reassignment controls that keep progressively more of the patient's context."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.covariance import LedoitWolf


def whiten(X, train):
    """Shrinkage-Mahalanobis whitening, fitted on the training rows only."""
    evals, evecs = np.linalg.eigh(LedoitWolf().fit(X[train]).covariance_)
    return X @ (evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-8))) @ evecs.T)


def global_derangement(n, rng):
    """Random one-to-one reassignment in which nobody keeps their own note."""
    o = rng.permutation(n)
    perm = np.empty(n, dtype=int)
    perm[o] = np.roll(o, 1)
    return perm


def block_derangement(Z, rng, block=1024):
    """Min-cost derangement inside contiguous PC1-ordered blocks of `block` rows.

    Z is the whitened context (Euclidean distance in Z is Mahalanobis distance). Larger blocks
    offer more candidate donors and therefore closer matches. The paper uses 1024 for its strongest control. Returns (permutation, method).
    """
    n = len(Z)
    if n < 2:
        return None, "infeasible"
    if n <= block:                                   # small stratum: single exact global assignment
        D = np.sqrt(np.maximum((Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None, :] - 2 * Z @ Z.T, 0))
        np.fill_diagonal(D, 1e9)
        c = linear_sum_assignment(D)[1]
        return (c, "exact_full") if np.all(c != np.arange(n)) else (None, "infeasible")
    Zc = Z - Z.mean(0)
    pc = Zc @ np.linalg.svd(Zc, full_matrices=False)[2][0]
    o = np.roll(np.argsort(pc), int(rng.integers(0, block)))     # seed-dependent block boundaries
    perm = np.empty(n, dtype=int)
    for i in range(0, n, block):
        b = o[i:i + block]
        if len(b) < 2:
            perm[b] = b; continue
        Zb = Z[b]
        D = np.sqrt(np.maximum((Zb ** 2).sum(1)[:, None] + (Zb ** 2).sum(1)[None, :] - 2 * Zb @ Zb.T, 0))
        np.fill_diagonal(D, 1e9)
        perm[b] = b[linear_sum_assignment(D)[1]]
    if np.any(perm == np.arange(n)):                 # repair any forced fixed point by a 2-swap
        bad = np.where(perm == np.arange(n))[0]
        for q in bad:
            r = int(rng.integers(0, n))
            while r == q or perm[r] == q:
                r = int(rng.integers(0, n))
            perm[q], perm[r] = perm[r], perm[q]
    return perm, "exact_block"
