#!/usr/bin/env python
"""Phase 5 driver: run the authoritative grid, one isolated process per cell.

    python scripts/authoritative/run_grid.py

Resumable: a cell whose logs/cell_<key>.json already exists is skipped. Every cell runs
in a fresh subprocess, which is what guarantees run-order invariance in practice.
Appends one row per completed cell to results_authoritative/manifests/RUN_MANIFEST.csv.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_authoritative"
LOGS = OUT / "logs"
MAN = OUT / "manifests" / "RUN_MANIFEST.csv"
PY = sys.executable
NS = 5

grid = []
# ---- corrected-feature ("authoritative") cohort
grid += [("authoritative", "T", "true", s) for s in range(NS)]
grid += [("authoritative", "C_strong", f"a{a}", s) for a in range(10) for s in range(NS)]
grid += [("authoritative", "C_current", f"a{a}", s) for a in range(5) for s in range(NS)]
grid += [("authoritative", "G", f"a{a}", s) for a in range(5) for s in range(NS)]
grid += [("authoritative", "R", f"a{a}", s) for a in range(5) for s in range(NS)]
# ---- strict-timing cohort
grid += [("strict", "T", "true", s) for s in range(NS)]
grid += [("strict", "C_strong", f"a{a}", s) for a in range(5) for s in range(NS)]

print(f"authoritative grid: {len(grid)} cells", flush=True)
t0 = time.time()
done = failed = skipped = 0

for i, (coh, arm, asg, s) in enumerate(grid, 1):
    key = f"{coh}_{arm}_{asg}_s{s}"
    if (LOGS / f"cell_{key}.json").exists():
        skipped += 1
        continue
    cmd = [PY, str(ROOT / "scripts/authoritative/run_cell.py"),
           "--cohort", coh, "--arm", arm, "--assignment", asg, "--seed", str(s)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        failed += 1
        (LOGS / f"FAILED_{key}.txt").write_text(r.stdout + "\n" + r.stderr)
        print(f"[{i}/{len(grid)}] FAILED {key}", flush=True)
        continue
    done += 1
    el = time.time() - t0
    rate = el / max(done, 1)
    left = (len(grid) - skipped - done - failed) * rate
    print(f"[{i}/{len(grid)}] {r.stdout.strip().splitlines()[-1]}  "
          f"eta {left/60:.0f}m", flush=True)

rows = [json.loads(p.read_text()) for p in sorted(LOGS.glob("cell_*.json"))]
if rows:
    pd.DataFrame(rows).to_csv(MAN, index=False)
print(f"\nGRID_DONE completed={done} skipped={skipped} failed={failed} "
      f"total_rows={len(rows)} wall={(time.time()-t0)/60:.1f}m", flush=True)
