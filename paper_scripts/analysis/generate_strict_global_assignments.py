#!/usr/bin/env python
"""Stage 4a: five frozen G_strict global derangements on the strict cohort.

Replicates the authoritative global-control generator verbatim
(scripts/gate3b_prep.py: levels["global"] = single stratum, order_vals=None ->
"global/EHR: random cyclic derangement"), applied to the strict cohort:

    rng = default_rng(seed); mem = rng.permutation(members); assign[mem[i]] = mem[(i+1) % k]

built separately within train (seed = assign_seed) and test (seed = assign_seed + 1),
using the same prespecified ASSIGN_SEEDS as the authoritative run. No outcome, no predicted
risk, no clinical context, no note semantics and no future variable enters the construction.

Generated BEFORE any transformer mortality model is run. Usage:
    python analysis/generate_strict_global_assignments.py
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/transformer_sensitivity"
ASG = ROOT / "assignments/strict_global"
ASG.mkdir(parents=True, exist_ok=True)

ASSIGN_SEEDS = [20260717, 20260718, 20260719, 20260720, 20260721]   # prespecified, as authoritative


def build_global_derangement(positions, seed):
    """Verbatim the authoritative single-stratum branch of build_derangement()."""
    rng = np.random.default_rng(seed)
    assign = {}
    groups = defaultdict(list)
    for q in positions:
        groups[0].append(q)                      # one global stratum
    for _key, mem in groups.items():
        mem = list(rng.permutation(mem))
        k = len(mem)
        for i, q in enumerate(mem):
            assign[q] = mem[(i + 1) % k]
    return assign


d = pd.read_csv(ROOT / "rerun_hardening_v1/timing_strict/strict_cohort.csv")
sid = d.stay_id.to_numpy()
split = d.split.to_numpy()
trp = np.where(split == "train")[0]
te = np.where(split == "test")[0]
assert len(trp) == 17585 and len(te) == 7302, (len(trp), len(te))
print(f"strict cohort {len(d)}  train {len(trp)}  test {len(te)}", flush=True)

rows, audit = [], []
for ai, asd in enumerate(ASSIGN_SEEDS):
    a_tr = build_global_derangement(trp, asd)
    a_te = build_global_derangement(te, asd + 1)
    a = {**a_tr, **a_te}
    j = np.array([a[i] for i in range(len(d))])

    self_pairs = int((j == np.arange(len(d))).sum())
    dup = int(len(j) - len(set(j.tolist())))
    cross = int((split[j] != split).sum())
    is_perm = bool(sorted(j.tolist()) == list(range(len(d))))
    frame = pd.DataFrame({"assignment": f"a{ai}", "assign_seed": asd, "stay_id": sid,
                          "split": split, "note_from_stay_id": sid[j]})
    f = ASG / f"G_strict_a{ai}_seed{asd}.csv.gz"
    frame.to_csv(f, index=False, compression="gzip")
    ah = hashlib.sha256(np.ascontiguousarray(j)).hexdigest()
    rows.append(frame)
    audit.append(dict(assignment=f"a{ai}", assign_seed=asd, n=len(d),
                      self_pairs=self_pairs, duplicate_recipients=dup,
                      split_crossings=cross, valid_permutation=is_perm,
                      assignment_sha256=ah, path=str(f.relative_to(ROOT))))
    print(f"  a{ai} seed {asd}: self={self_pairs} dup={dup} cross={cross} perm={is_perm} sha={ah[:12]}",
          flush=True)

pd.concat(rows).to_csv(ASG / "G_strict_ALL.csv.gz", index=False, compression="gzip")
A = pd.DataFrame(audit)
A.to_csv(OUT / "strict_global_assignment_audit.csv", index=False)

distinct = A.assignment_sha256.nunique() == len(A)
allok = bool((A.self_pairs == 0).all() and (A.duplicate_recipients == 0).all()
             and (A.split_crossings == 0).all() and A.valid_permutation.all() and distinct)
# pairwise overlap, descriptive only
ov = []
for i in range(len(rows)):
    for k in range(i + 1, len(rows)):
        f = float((rows[i].note_from_stay_id.to_numpy() == rows[k].note_from_stay_id.to_numpy()).mean())
        ov.append(dict(a=f"a{i}", b=f"a{k}", identical_pair_fraction=f))
pd.DataFrame(ov).to_csv(OUT / "strict_global_pairwise_overlap.csv", index=False)

json.dump(dict(n_assignments=len(A), assign_seeds=ASSIGN_SEEDS, cohort_n=len(d),
               train=int(len(trp)), test=int(len(te)), all_checks_pass=allok,
               distinct_hashes=bool(distinct),
               mean_pairwise_overlap=float(np.mean([o["identical_pair_fraction"] for o in ov])),
               generator="authoritative single-stratum random cyclic derangement "
                         "(scripts/gate3b_prep.py), train seed=s, test seed=s+1",
               frozen_before_any_transformer_mortality_model=True,
               audit=audit), open(OUT / "strict_global_assignments.json", "w"), indent=2)
print(f"\n  distinct hashes: {distinct}   ALL_CHECKS_PASS = {allok}")
print(f"  mean pairwise identical-pair overlap: {np.mean([o['identical_pair_fraction'] for o in ov]):.2e}")
