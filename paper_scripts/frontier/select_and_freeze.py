#!/usr/bin/env python
"""Phases 3-4: select three intermediate levels on balance alone, then freeze assignments.

    python scripts/frontier/select_and_freeze.py

Selection uses achieved balance and feasibility ONLY. No downstream AUROC, no utility, no
outcome is read anywhere in this file. The neural run has not been started at this point.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_pairing_frontier"
MET = OUT / "metrics"
SEEDS = [20260717, 20260718, 20260719]
SPAN_GATE = 0.60          # selected levels must span >= 60% of the C_current -> C_strong gap

B = pd.read_csv(MET / "pilot_matching_balance.csv")
pilot = B[B.level.str.startswith("B")].copy()
pilot["blk"] = pilot.block.astype(int)
# assign_seed round-trips as object dtype (pilot rows hold ints, anchor rows "a0")
pilot["seed_s"] = pilot.assign_seed.astype(str)
lvl = pilot.groupby("blk").mahalanobis_mean.mean().sort_index()

anchor = B[~B.level.str.startswith("B")].groupby("level").mahalanobis_mean.mean()
D_cur, D_str = float(anchor["C_current"]), float(anchor["C_strong"])
D_rnd, D_flr = float(anchor["RANDOM_reference"]), float(anchor["NN_floor_reference"])
gap = D_cur - D_str

log = []
def p(s=""):
    print(s, flush=True)
    log.append(s)


p("=== Phase 3: level selection (balance and feasibility only) ===")
p(f"C_current mean Mahalanobis = {D_cur:.4f}")
p(f"C_strong  mean Mahalanobis = {D_str:.4f}")
p(f"gap = {gap:.4f}   random ref = {D_rnd:.4f}   NN floor = {D_flr:.4f}\n")
p("pilot ladder (achieved balance, mean over 3 assignment seeds):")
for b, v in lvl.items():
    frac = (D_cur - v) / gap
    p(f"  B={b:>4}  maha {v:.4f}   {frac*100:5.1f}% of the way from C_current to C_strong")


def pick(targets):
    """Closest feasible block to each target position, without repetition."""
    chosen, used = [], set()
    for t in targets:
        want = D_cur - t * gap
        cand = [(abs(v - want), b) for b, v in lvl.items() if b not in used]
        _, b = min(cand)
        used.add(b)
        chosen.append(b)
    return sorted(chosen)


# The specification prefers 25/50/75% positions, but also gates on the selected levels
# spanning >= 60% of the gap. Those are inconsistent as written: 25->75 spans only 50%.
# We therefore start at 25/50/75 and widen symmetrically until the span gate is satisfied,
# recording exactly what was required.
widen = 0.0
while True:
    targets = [0.25 - widen, 0.50, 0.75 + widen]
    if targets[0] < 0.02:
        break
    sel = pick(targets)
    fr = [(D_cur - lvl[b]) / gap for b in sel]
    span = max(fr) - min(fr)
    if span >= SPAN_GATE:
        break
    widen += 0.05

p(f"\nrequested positions 25/50/75% span only "
  f"{(0.75-0.25)*100:.0f}% of the gap, below the {SPAN_GATE*100:.0f}% gate.")
p(f"widened symmetrically by {widen*100:.0f} points -> targets "
  f"{[round(t*100) for t in targets]}%")
p(f"selected blocks {sel}  achieved positions {[f'{f*100:.1f}%' for f in fr]}  "
  f"span {span*100:.1f}%")

ov = pd.read_csv(MET / "pilot_assignment_overlap.csv").set_index("block")
gates, ok = [], True
for i, b in enumerate(sel):
    sub = pilot[pilot.blk == b]
    g = dict(level=f"L{i+1}", block=int(b),
             achieved_maha=float(lvl[b]),
             position_pct=float(fr[i] * 100),
             self_pairs=int(sub.self_pairs.max()),
             dup_recipients=int(sub.dup_recipients.max()),
             split_crossings=int(sub.split_crossings.max()),
             frac_fallback=float(sub.frac_fallback.max()),
             mean_pair_overlap=float(ov.loc[b, "mean_identical_pair_overlap"]))
    g["valid"] = bool(g["self_pairs"] == 0 and g["dup_recipients"] == 0
                      and g["split_crossings"] == 0)
    ok &= g["valid"]
    gates.append(g)

sep = [abs(lvl[sel[i + 1]] - lvl[sel[i]]) for i in range(len(sel) - 1)]
distinct = all(s > 0.15 for s in sep)
p(f"\nadjacent separation in achieved Mahalanobis: {[f'{s:.3f}' for s in sep]}  distinct={distinct}")
p(f"span gate (>= {SPAN_GATE*100:.0f}%): {span >= SPAN_GATE}")
p(f"integrity gate (0 self-pairs / 0 dups / 0 crossings): {ok}")
p(f"assignment overlap per level: {[round(g['mean_pair_overlap'],4) for g in gates]}")

if not (ok and distinct and span >= SPAN_GATE):
    (OUT / "FRONTIER_NOT_FEASIBLE.md").write_text(
        "# Frontier not feasible\n\n"
        f"span={span:.3f} distinct={distinct} integrity_ok={ok}\n"
        + json.dumps(gates, indent=2) + "\n")
    p("\nFRONTIER_NOT_FEASIBLE — gates failed; stopping before any neural run.")
    raise SystemExit(1)

try:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
except Exception:
    commit = "unavailable"
hashes = json.loads((OUT / "audit/input_hashes.json").read_text())

cfg = {
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "selection_rule": "closest achieved mean shrinkage-Mahalanobis distance to target "
                      "positions between C_current and C_strong; balance and feasibility "
                      "only; no downstream outcome or utility was read",
    "requested_positions_pct": [25, 50, 75],
    "widened_by_pct": widen * 100,
    "effective_target_positions_pct": [round(t * 100, 1) for t in targets],
    "span_gate_pct": SPAN_GATE * 100,
    "achieved_span_pct": round(span * 100, 2),
    "control_strength_parameter": "BLOCK (PC1-ordered block size for the exact min-cost "
                                  "derangement); see FRONTIER_PROTOCOL_AUDIT.md for why the "
                                  "specified k-nearest-candidate mechanism was not usable",
    "adaptive_expansion_rule": "none required: the block solver is feasible by construction "
                               "at every block size; stratum relaxation follows the frozen "
                               "hierarchy era x unit x admtype -> era x unit -> era",
    "levels": [{"name": f"L{i+1}", "block": int(b),
                "achieved_mahalanobis": float(lvl[b]),
                "position_pct_from_C_current": round(fr[i] * 100, 2)}
               for i, b in enumerate(sel)],
    "assignment_seeds": SEEDS,
    "distance": "shrinkage (Ledoit-Wolf) Mahalanobis on the frozen 26-dim pre-landmark context",
    "ledoit_wolf_shrinkage": hashes["ledoit_wolf_shrinkage"],
    "exact_strata": "EHR era x ICU unit x admission type",
    "derangement_scope": "within split (train-internal and test-internal), as in the "
                         "authoritative pipeline",
    "feature_hash": hashes["feature_hash"],
    "whitened_hash": hashes["whitened_hash"],
    "cohort_hash": hashes["cohort_hash"],
    "matching_code_commit": commit,
    "anchors": {"C_current": D_cur, "C_strong": D_str,
                "G": float(anchor["G"]), "R": float(anchor["R"]),
                "RANDOM": D_rnd, "NN_floor": D_flr},
    "gates": gates,
}
def _native(o):
    """numpy scalars are not YAML-serializable; coerce the whole tree."""
    if isinstance(o, dict):
        return {k: _native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_native(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


(OUT / "configs/frontier_levels_frozen.yaml").write_text(
    yaml.safe_dump(_native(cfg), sort_keys=False))
p(f"\nfrozen -> configs/frontier_levels_frozen.yaml")

# =============================================================== Phase 4: freeze assignments
p("\n=== Phase 4: freezing final assignments ===")
rows = []
for i, b in enumerate(sel):
    for s in SEEDS:
        src = OUT / f"pilot_assignments/pilot_B{b}_seed{s}.npz"
        z = np.load(src)
        dst = OUT / f"frozen_assignments/frontier_L{i+1}_B{b}_seed{s}.npz"
        np.savez_compressed(dst, stay_id=z["stay_id"], note_from_stay_id=z["note_from_stay_id"])
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        sub = pilot[(pilot.blk == b) & (pilot.seed_s == str(s))].iloc[0]
        rows.append(dict(level=f"L{i+1}", block=int(b), assign_seed=s,
                         path=str(dst.relative_to(ROOT)), sha256=h,
                         achieved_maha=float(sub.mahalanobis_mean),
                         meas_vec_dist=float(sub.meas_vec_dist),
                         age_diff=float(sub.age_diff), same_sex=float(sub.same_sex),
                         compl_diff=float(sub.compl_diff),
                         note_count_diff=float(sub.note_count_diff),
                         note_len_diff=float(sub.note_len_diff),
                         same_era=float(sub.same_era), same_unit=float(sub.same_unit),
                         same_admtype=float(sub.same_admtype),
                         self_pairs=int(sub.self_pairs), dup_recipients=int(sub.dup_recipients),
                         split_crossings=int(sub.split_crossings)))
        p(f"  {rows[-1]['level']} B={b} seed={s}  maha {sub.mahalanobis_mean:.4f}  "
          f"sha {h[:12]}")

F = pd.DataFrame(rows)
F.to_csv(MET / "frontier_matching_balance.csv", index=False)

ovr = []
for i, b in enumerate(sel):
    ps = [np.load(OUT / f"frozen_assignments/frontier_L{i+1}_B{b}_seed{s}.npz")["note_from_stay_id"]
          for s in SEEDS]
    v = [float(np.mean(ps[a] == ps[c])) for a in range(len(ps)) for c in range(a + 1, len(ps))]
    ovr.append(dict(level=f"L{i+1}", block=int(b), n_assignments=len(ps),
                    mean_identical_pair_overlap=float(np.mean(v)),
                    min=float(np.min(v)), max=float(np.max(v))))
pd.DataFrame(ovr).to_csv(MET / "frontier_assignment_overlap.csv", index=False)
p("\nassignment overlap within each frozen level:")
for r in ovr:
    p(f"  {r['level']} B={r['block']}: {r['mean_identical_pair_overlap']:.4f}")

(OUT / "logs/select_and_freeze.log").write_text("\n".join(log) + "\n")
print("SELECT_DONE")
