#!/usr/bin/env python
"""Phase 6 driver: 3 levels x 3 assignment seeds x 3 neural seeds, isolated processes."""
import json, subprocess, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_pairing_frontier"
SEEDS = [20260717, 20260718, 20260719]
NEURAL = [0, 1, 2]
grid = [(l, a, s) for l in ("L1", "L2", "L3") for a in SEEDS for s in NEURAL]
print(f"frontier grid: {len(grid)} cells", flush=True)
t0 = time.time(); done = failed = skipped = 0
for i, (lv, a, s) in enumerate(grid, 1):
    key = f"{lv}_a{a}_s{s}"
    if (OUT / "logs" / f"cell_{key}.json").exists():
        skipped += 1; continue
    r = subprocess.run([sys.executable, str(ROOT / "scripts/frontier/run_frontier_cell.py"),
                        "--level", lv, "--assign_seed", str(a), "--seed", str(s)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        failed += 1
        (OUT / "logs" / f"FAILED_{key}.txt").write_text(r.stdout + "\n" + r.stderr)
        print(f"[{i}/{len(grid)}] FAILED {key}", flush=True); continue
    done += 1
    el = time.time() - t0
    print(f"[{i}/{len(grid)}] {r.stdout.strip().splitlines()[-1]}  "
          f"eta {(len(grid)-skipped-done-failed)*el/max(done,1)/60:.0f}m", flush=True)
rows = [json.loads(p.read_text()) for p in sorted((OUT / "logs").glob("cell_*.json"))]
pd.DataFrame(rows).to_csv(OUT / "manifests/FRONTIER_RUN_MANIFEST.csv", index=False)
print(f"\nFRONTIER_GRID_DONE done={done} skipped={skipped} failed={failed} rows={len(rows)} "
      f"wall={(time.time()-t0)/60:.1f}m", flush=True)
