#!/usr/bin/env python
"""Stage 5: the full frozen strict-cohort neural grid, one isolated process per cell.

    BiomedBERT : T x5 seeds, G_strict 5x5, C_strong_strict 5x5   = 55 cells
    TF-IDF/SVD : G_strict 5x5                                    = 25 cells
                                                          total  = 80 cells

Every cell is an isolated `python analysis/run_strict_representation_cell.py ...` invocation, so
determinism settings, RNG state and thread count are re-established per cell exactly as in the
authoritative runner. Nothing is tuned. Cells already present are skipped unless --force.

    python analysis/run_strict_representation_grid.py --repr biomedbert
    python analysis/run_strict_representation_grid.py --repr tfidf --arms G_strict
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "reports/transformer_sensitivity/grid"
SEEDS = [0, 1, 2, 3, 4]
ASG = [f"a{i}" for i in range(5)]

ap = argparse.ArgumentParser()
ap.add_argument("--repr", required=True, choices=["tfidf", "biomedbert"])
ap.add_argument("--arms", nargs="*", default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

plan = []
arms = args.arms or (["T", "G_strict", "C_strong"] if args.repr == "biomedbert" else ["G_strict"])
for arm in arms:
    if arm == "T":
        plan += [(arm, "true", s) for s in SEEDS]
    else:
        plan += [(arm, a, s) for a in ASG for s in SEEDS]

print(f"[{args.repr}] planned cells: {len(plan)}  arms={arms}", flush=True)
t0 = time.time()
done, skipped, failed = 0, 0, []
for i, (arm, asg, seed) in enumerate(plan, 1):
    key = f"{args.repr}_strict_{arm}_{asg}_s{seed}"
    log = GRID / "logs" / f"cell_{key}.json"
    pred = GRID / "predictions" / f"{key}.npz"
    if log.exists() and pred.exists() and not args.force:
        skipped += 1
        continue
    r = subprocess.run(
        [sys.executable, str(ROOT / "analysis/run_strict_representation_cell.py"),
         "--repr", args.repr, "--cohort", "strict", "--arm", arm,
         "--assignment", asg, "--seed", str(seed)],
        cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        failed.append((key, r.stderr[-800:]))
        print(f"  FAIL {key}\n{r.stderr[-800:]}", flush=True)
        continue
    done += 1
    el = time.time() - t0
    print(f"  [{i}/{len(plan)}] {r.stdout.strip().splitlines()[-1]}  "
          f"({el/60:.1f}min elapsed, eta {el/max(done,1)*(len(plan)-i)/60:.0f}min)", flush=True)

print(f"\n[{args.repr}] ran {done}  skipped {skipped}  failed {len(failed)}  "
      f"wall {(time.time()-t0)/60:.1f} min", flush=True)
json.dump(dict(representation=args.repr, planned=len(plan), ran=done, skipped=skipped,
               failed=[f[0] for f in failed], wall_minutes=round((time.time()-t0)/60, 1)),
          open(GRID / f"grid_{args.repr}_summary.json", "w"), indent=2)
print("GRID_DONE" if not failed else "GRID_HAD_FAILURES")
