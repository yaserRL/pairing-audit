#!/usr/bin/env python
"""Phases 0-2: protocol audit, matching-space precompute, and the control-strength pilot.

    python scripts/frontier/pilot_matching.py

Rebuilds the EXACT 26-dimensional context space and shrinkage-Mahalanobis whitening used by
rerun_hardening_v1/scripts/strong_match.py (same sources, same order, same clipping), then:

  1. empirically tests the control-strength mechanism the task specification proposes
     (k-nearest-candidate restriction, k in {128,64,32,16,8,4});
  2. pilots the mechanism the authoritative C_strong actually uses (exact min-cost
     derangement inside PC1-ordered blocks of size BLOCK), sweeping BLOCK;
  3. measures achieved balance for every pilot assignment and for the existing anchors.

No neural model is run. No authoritative file is written.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
M3 = ROOT.parent / "mimiciii_1.4"
OUT = ROOT / "results_pairing_frontier"
for sub in ("audit", "configs", "pilot_assignments", "metrics", "manifests", "logs"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

NOTELEN = ROOT / "ts4h_2026_revision/results/pairing_audit/gate3a_note_length.csv"
FEAT = ROOT / "reports/los12/mimic3_features_integrity_final_hospital_expire.csv"
SEEDS = [20260717, 20260718, 20260719]          # first three authoritative assignment seeds
BLOCK_GRID = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
K_GRID = [128, 64, 32, 16, 8, 4]

log = []
def p(s=""):
    print(s, flush=True)
    log.append(s)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================== Phase 0/1: context space
t0 = time.time()
p("=== Phase 0/1: rebuilding the authoritative 26-dimensional context space ===")
df = pd.read_csv(FEAT)
mc = [c for c in df.columns if c.endswith("_mean")]
nc = [c for c in df.columns if c.endswith("_n")]
p(f"cohort n={len(df):,}  measurement cols={len(mc)}")

con = duckdb.connect()
rd = lambda q: f"read_csv_auto('{q}', compression='gzip', sample_size=-1)"
icu = con.execute(f"SELECT ICUSTAY_ID stay_id, FIRST_CAREUNIT icu_unit, CAST(INTIME AS TIMESTAMP) intime FROM {rd(str(M3/'ICUSTAYS.csv.gz'))}").df()
adm = con.execute(f"SELECT HADM_ID hadm_id, ADMISSION_TYPE adm_type FROM {rd(str(M3/'ADMISSIONS.csv.gz'))}").df().drop_duplicates("hadm_id")
pat = con.execute(f"SELECT SUBJECT_ID subject_id, GENDER sex, CAST(DOB AS TIMESTAMP) dob FROM {rd(str(M3/'PATIENTS.csv.gz'))}").df()
d = df.merge(icu, on="stay_id", how="left").merge(adm, on="hadm_id", how="left").merge(pat, on="subject_id", how="left")

age = (d.intime.dt.year - d.dob.dt.year).clip(upper=90).fillna(65).to_numpy().astype(float)
nl = pd.read_csv(NOTELEN)
d = d.merge(nl, on="stay_id", how="left")
n_notes = d.n_notes.fillna(0).to_numpy().astype(float)
nchars = d.total_chars.fillna(0).to_numpy().astype(float)
era = d.dbsource.fillna("na").to_numpy()
unit = d.icu_unit.fillna("na").to_numpy()
adt = d.adm_type.fillna("na").to_numpy()
sex = (d.sex.fillna("na").to_numpy() == "M").astype(float)
trp = np.where(d.split.to_numpy() == "train")[0]
te = np.where(d.split.to_numpy() == "test")[0]

X = d[mc].to_numpy(float)
miss = np.isnan(X).astype(float)
if nc:
    miss = (d[nc].to_numpy() == 0).astype(float)
med = np.nanmedian(X[trp], 0)
nanm = np.isnan(X)
X[nanm] = np.take(med, np.where(nanm)[1])
mu, sd = X[trp].mean(0), X[trp].std(0) + 1e-9
Xz = np.clip((X - mu) / sd, -5, 5)
zc = lambda v: (v - v[trp].mean()) / (v[trp].std() + 1e-9)
FEATS = np.hstack([Xz, miss, zc(age)[:, None], zc(sex)[:, None],
                   zc(n_notes)[:, None], zc(np.log1p(nchars))[:, None]]).astype(np.float64)
p(f"context space: {FEATS.shape[1]} dims "
  f"({len(mc)} measurement | {miss.shape[1]} missingness | age | sex | note count | log note tokens)")
assert FEATS.shape[1] == 26, f"expected 26 dims, got {FEATS.shape[1]}"

lw = LedoitWolf().fit(FEATS[trp])
evals, evecs = np.linalg.eigh(lw.covariance_)
evals = np.maximum(evals, 1e-8)
W = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
FM = FEATS @ W
p(f"Ledoit-Wolf shrinkage = {lw.shrinkage_:.4f}  (authoritative strong_match reported the same fit)")

strat_fine = np.array([f"{e}|{u}|{t}" for e, u, t in zip(era, unit, adt)])
strat_mid = np.array([f"{e}|{u}" for e, u in zip(era, unit)])
LEVELS = [strat_fine, strat_mid, era]
LEVEL_NAMES = ["era x unit x admtype", "era x unit", "era"]
compl = (~nanm).sum(1).astype(float)

ss = pd.Series(strat_fine).value_counts()
pd.DataFrame({"stratum": ss.index, "n": ss.values}).to_csv(OUT / "metrics/stratum_sizes.csv", index=False)
p(f"exact strata: {len(ss)}  largest={ss.max()}  singletons={(ss==1).sum()}")

pd.DataFrame({
    "block": (["measurement"] * len(mc) + ["missingness"] * miss.shape[1]
              + ["age", "sex", "note_count", "log_note_tokens"]),
    "index": range(FEATS.shape[1]),
    "train_mean": FEATS[trp].mean(0), "train_sd": FEATS[trp].std(0),
}).to_csv(OUT / "metrics/context_feature_audit.csv", index=False)

# =============================================================== Phase 2a: k-NN feasibility
p("\n=== Phase 2a: does the specified k-nearest-candidate mechanism admit a derangement? ===")
p("The authoritative strong_match.py documents that it does not. Verifying independently.")
big = ss.index[0]
idx = np.where(strat_fine == big)[0]
Z = FM[idx]
n = len(Z)
a2 = (Z ** 2).sum(1)
D2 = np.maximum(a2[:, None] + a2[None, :] - 2 * Z @ Z.T, 0)
np.fill_diagonal(D2, np.inf)
knn_rows = []
for k in K_GRID:
    order = np.argpartition(D2, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    cols = order.ravel()
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    m = maximum_bipartite_matching(g, perm_type="column")
    matched = int((m >= 0).sum())
    feasible = matched == n
    knn_rows.append(dict(k=k, stratum=big, n=n, matched=matched,
                         unmatched=n - matched, perfect_matching=bool(feasible)))
    p(f"  k={k:>4}: {matched:,}/{n:,} matched  perfect={feasible}")
pd.DataFrame(knn_rows).to_csv(OUT / "metrics/knn_feasibility.csv", index=False)
KNN_FEASIBLE = all(r["perfect_matching"] for r in knn_rows)
p(f"  -> k-NN candidate mechanism feasible at every k: {KNN_FEASIBLE}")

# =============================================================== Phase 2b: block-size pilot
p("\n=== Phase 2b: piloting the authoritative mechanism (exact min-cost inside PC1 blocks) ===")
p("Control-strength parameter = BLOCK. Larger blocks admit more candidates and tighten balance.")

_POOL: dict = {}


def solve_block(key, idx, Fsp, rng, block):
    """Exact min-cost derangement inside PC1-ordered blocks. Identical to the authoritative
    solver except that the block size is a parameter rather than the constant 1024."""
    n = len(idx)
    if n < 2:
        return None, "infeasible"
    Z = Fsp[idx]
    if n <= block:
        D = np.sqrt(np.maximum((Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None, :] - 2 * Z @ Z.T, 0))
        np.fill_diagonal(D, 1e9)
        c = linear_sum_assignment(D)[1]
        return (c, "exact_full") if np.all(c != np.arange(n)) else (None, "infeasible")
    Zc = Z - Z.mean(0)
    pc = Zc @ np.linalg.svd(Zc, full_matrices=False)[2][0]
    o = np.roll(np.argsort(pc), int(rng.integers(0, block)))
    perm = np.empty(n, dtype=int)
    for i in range(0, n, block):
        b = o[i:i + block]
        if len(b) < 2:
            perm[b] = b
            continue
        Zb = Z[b]
        D = np.sqrt(np.maximum((Zb ** 2).sum(1)[:, None] + (Zb ** 2).sum(1)[None, :] - 2 * Zb @ Zb.T, 0))
        np.fill_diagonal(D, 1e9)
        perm[b] = b[linear_sum_assignment(D)[1]]
    if np.any(perm == np.arange(n)):
        bad = np.where(perm == np.arange(n))[0]
        for q in bad:
            r = int(rng.integers(0, n))
            while r == q or perm[r] == q:
                r = int(rng.integers(0, n))
            perm[q], perm[r] = perm[r], perm[q]
    return perm, "exact_block"


def build(positions, seed, block):
    """Derange WITHIN the given position set. The authoritative pipeline calls this once for
    train and once for test, which is what guarantees zero train/test crossings."""
    rng = np.random.default_rng(seed)
    assign, fb = {}, {}
    relax = defaultdict(int)
    remaining = list(positions)
    for lvl, strat in enumerate(LEVELS):
        groups = defaultdict(list)
        for q in remaining:
            groups[strat[q]].append(q)
        leftover = []
        for key, mem in groups.items():
            if len(mem) < 2:
                leftover.extend(mem)
                continue
            idx = np.array(mem)
            perm, level = solve_block((lvl, key), idx, FM, rng, block)
            if perm is None:
                leftover.extend(mem)
                continue
            for i, q in enumerate(mem):
                assign[q] = int(idx[perm[i]])
                fb[q] = f"L{lvl}:{level}"
            relax[f"L{lvl}"] += len(mem)
        remaining = leftover
        if not remaining:
            break
    if len(remaining) >= 2:
        mem = list(rng.permutation(remaining))
        k = len(mem)
        for i, q in enumerate(mem):
            assign[q] = mem[(i + 1) % k]
            fb[q] = "L3:cyclic"
        relax["L3"] += k
    elif len(remaining) == 1:
        pp = remaining[0]
        x = int(rng.choice(list(assign.keys())))
        yy = assign[x]
        assign[x] = pp
        assign[pp] = yy
        relax["L3"] += 1
    return assign, relax


euc = lambda i, j, F: np.sqrt(((F[i] - F[j]) ** 2).sum(1))
stay = d.stay_id.to_numpy()
split = d.split.to_numpy()


def balance(j, label, seed, block, relax, secs):
    i = np.arange(len(d))
    return dict(
        level=label, block=block, assign_seed=seed,
        mahalanobis_mean=float(euc(i, j, FM).mean()),
        mahalanobis_median=float(np.median(euc(i, j, FM))),
        mahalanobis_p90=float(np.percentile(euc(i, j, FM), 90)),
        meas_vec_dist=float(euc(i, j, np.hstack([Xz])).mean()),
        age_diff=float(np.abs(age - age[j]).mean()),
        same_sex=float((sex == sex[j]).mean()),
        compl_diff=float(np.abs(compl - compl[j]).mean()),
        note_count_diff=float(np.abs(n_notes - n_notes[j]).mean()),
        note_len_diff=float(np.abs(nchars - nchars[j]).mean()),
        same_era=float((era == era[j]).mean()),
        same_unit=float((unit == unit[j]).mean()),
        same_admtype=float((adt == adt[j]).mean()),
        self_pairs=int((j == i).sum()),
        dup_recipients=int(len(j) - len(np.unique(j))),
        split_crossings=int((split != split[j]).sum()),
        frac_fallback=float(1.0 - relax.get("L0", 0) / len(d)),
        wall_s=round(secs, 1),
    )


rows = []
for block in BLOCK_GRID:
    for seed in SEEDS:
        t = time.time()
        a_tr, r_tr = build(trp, seed, block)
        a_te, r_te = build(te, seed + 1, block)
        assign = {**a_tr, **a_te}
        relax = {k: r_tr.get(k, 0) + r_te.get(k, 0) for k in set(r_tr) | set(r_te)}
        j = np.array([assign[q] for q in range(len(d))])
        # authoritative integrity contract, asserted per split
        for posset in (trp, te):
            v = j[posset]
            assert len(set(v.tolist())) == len(posset), f"B{block} s{seed}: not one-to-one"
            assert np.all(v != posset), f"B{block} s{seed}: self-pair"
            assert np.all(split[v] == split[posset]), f"B{block} s{seed}: split crossing"
        r = balance(j, f"B{block}", seed, block, relax, time.time() - t)
        rows.append(r)
        np.savez_compressed(OUT / f"pilot_assignments/pilot_B{block}_seed{seed}.npz",
                            stay_id=stay, note_from_stay_id=stay[j])
        p(f"  B={block:>4} seed={seed}: maha {r['mahalanobis_mean']:.4f}  "
          f"meas {r['meas_vec_dist']:.3f}  age {r['age_diff']:.2f}  "
          f"self {r['self_pairs']} dup {r['dup_recipients']} cross {r['split_crossings']}  "
          f"({r['wall_s']:.0f}s)")

# -------- anchors: recompute balance for existing G, R, C_current, C_strong + references
p("\n=== anchors and references (same distance definition) ===")
pos = {int(s): i for i, s in enumerate(stay)}
ANCH = {
    "C_strong": ROOT / "rerun_hardening_v1/assignments/C_strong_observed_context_ALL.csv.gz",
    "C_current": ROOT / "ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_clinical_hard.csv",
    "G": ROOT / "ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_global.csv",
    "R": ROOT / "ts4h_2026_revision/results/pairing_robustness/gate3b_pair_assignments_ehr_matched.csv",
}
for name, src in ANCH.items():
    a = pd.read_csv(src)
    for asg, g in a.groupby("assignment"):
        g = g.set_index("stay_id").loc[stay]
        j = np.array([pos[int(s)] for s in g.note_from_stay_id])
        r = balance(j, name, asg, np.nan, {"L0": len(d)}, 0.0)
        rows.append(r)
    sub = [x for x in rows if x["level"] == name]
    p(f"  {name:<10} maha {np.mean([x['mahalanobis_mean'] for x in sub]):.4f}  "
      f"({len(sub)} assignments)")

rng = np.random.default_rng(11)
j = rng.permutation(len(d))
rows.append(balance(j, "RANDOM_reference", "-", np.nan, {"L0": len(d)}, 0.0))
nn = np.empty(len(d), dtype=int)
for lvl_idx in [0]:
    for key, mem in pd.Series(range(len(d))).groupby(strat_fine):
        m = np.array(mem)
        if len(m) < 2:
            nn[m] = m
            continue
        Zs = FM[m]
        a2s = (Zs ** 2).sum(1)
        for i0 in range(0, len(m), 1024):
            q = Zs[i0:i0 + 1024]
            dd = np.maximum((q ** 2).sum(1)[:, None] + a2s[None, :] - 2 * q @ Zs.T, 0)
            dd[np.arange(len(q)), np.arange(i0, i0 + len(q))] = np.inf
            nn[m[i0:i0 + 1024]] = m[np.argmin(dd, axis=1)]
rows.append(balance(nn, "NN_floor_reference", "-", np.nan, {"L0": len(d)}, 0.0))
p(f"  RANDOM     maha {rows[-2]['mahalanobis_mean']:.4f}")
p(f"  NN floor   maha {rows[-1]['mahalanobis_mean']:.4f}  (not a valid derangement; lower bound only)")

B = pd.DataFrame(rows)
B.to_csv(OUT / "metrics/pilot_matching_balance.csv", index=False)

# -------- assignment overlap within each pilot level
ov = []
for block in BLOCK_GRID:
    ps = [np.load(OUT / f"pilot_assignments/pilot_B{block}_seed{s}.npz")["note_from_stay_id"]
          for s in SEEDS]
    vals = [float(np.mean(ps[a] == ps[b])) for a in range(len(ps)) for b in range(a + 1, len(ps))]
    ov.append(dict(level=f"B{block}", block=block, n_assignments=len(ps),
                   mean_identical_pair_overlap=float(np.mean(vals))))
pd.DataFrame(ov).to_csv(OUT / "metrics/pilot_assignment_overlap.csv", index=False)

man = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
       "inputs": {"features": {"path": str(FEAT.relative_to(ROOT)), "sha256": sha(FEAT)},
                  "note_length": {"path": str(NOTELEN.relative_to(ROOT)), "sha256": sha(NOTELEN)}},
       "context_dims": int(FEATS.shape[1]),
       "ledoit_wolf_shrinkage": float(lw.shrinkage_),
       "feature_hash": hashlib.sha256(np.ascontiguousarray(FEATS).tobytes()).hexdigest(),
       "whitened_hash": hashlib.sha256(np.ascontiguousarray(FM).tobytes()).hexdigest(),
       "cohort_hash": hashlib.sha256(np.ascontiguousarray(stay).tobytes()).hexdigest(),
       "knn_mechanism_feasible": bool(KNN_FEASIBLE),
       "block_grid": BLOCK_GRID, "assign_seeds": SEEDS}
(OUT / "audit/input_hashes.json").write_text(json.dumps(man, indent=2) + "\n")
(OUT / "logs/pilot_matching.log").write_text("\n".join(log) + "\n")
p(f"\ntotal {time.time()-t0:.0f}s")
print("PILOT_DONE")
