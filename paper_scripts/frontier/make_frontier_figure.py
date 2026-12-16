#!/usr/bin/env python
"""Phase 12: the Conditional Pairing-Utility Frontier figure.

    python scripts/frontier/make_frontier_figure.py

Built only from saved CSVs under results_pairing_frontier/metrics and
results_authoritative/metrics. No value is typed in by hand.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_pairing_frontier"
MET = OUT / "metrics"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
AUTH = ROOT / "results_authoritative"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"], "font.size": 7.2, "axes.labelsize": 7.4,
    "axes.titlesize": 7.8, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
    "legend.fontsize": 6.4, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200,
})
C_FRONT, C_ANCH, C_CELL = "#1F4E9C", "#B22222", "#8FB8DE"

cells = pd.read_csv(MET / "frontier_cells.csv")
S = pd.read_csv(MET / "frontier_assignment_means.csv")
shape = json.loads((MET / "frontier_shape.json").read_text())
bal = pd.read_csv(MET / "frontier_matching_balance.csv")
ovl = pd.read_csv(MET / "frontier_assignment_overlap.csv")
pilot = pd.read_csv(MET / "pilot_matching_balance.csv")
authsum = pd.read_csv(AUTH / "metrics/pairing_assignment_means.csv")
authcells = pd.read_csv(AUTH / "metrics/pairing_cells.csv")

anch_bal = shape["anchors"]
anch_d = shape["anchor_deltas"]
D_rnd, D_flr = anch_bal["RANDOM_reference"], anch_bal["NN_floor_reference"]
cpi = lambda D: 1 - (D - D_flr) / (D_rnd - D_flr)

rows = []
ANCH = [("G", "$G$ global"), ("R", "$R$ era"), ("C_current", "$C_{cur}$"), ("C_strong", "$C_{str}$")]
anchor_pts = []
for key, lab in ANCH:
    if key not in anch_d:
        continue
    x, y = anch_bal[key], anch_d[key]
    anchor_pts.append((x, y, lab, key))
    rows.append(dict(panel="A", kind="anchor", level=key, achieved_maha=x, cpi=cpi(x),
                     delta=y, unit="pooled mean",
                     source="results_authoritative/metrics/pairing_assignment_means.csv"))

front_pts = []
for _, r in S.iterrows():
    front_pts.append((r.achieved_maha, r.cell_mean, r.level, int(r.block)))
    rows.append(dict(panel="A", kind="frontier_pooled", level=r.level,
                     achieved_maha=r.achieved_maha, cpi=cpi(r.achieved_maha),
                     delta=r.cell_mean, unit="pooled mean",
                     source="metrics/frontier_assignment_means.csv"))

lvl_x = {r.level: r.achieved_maha for _, r in S.iterrows()}
for lv, g in cells.groupby("level"):
    for a, v in g.groupby("assign_seed").delta.mean().items():
        rows.append(dict(panel="A", kind="assignment_mean", level=lv, achieved_maha=lvl_x[lv],
                         cpi=cpi(lvl_x[lv]), delta=float(v), unit=f"assign {a}",
                         source="metrics/frontier_cells.csv"))
    for _, c in g.iterrows():
        rows.append(dict(panel="A", kind="cell", level=lv, achieved_maha=lvl_x[lv],
                         cpi=cpi(lvl_x[lv]), delta=float(c.delta),
                         unit=f"a{int(c.assign_seed)}s{int(c.neural_seed)}",
                         source="metrics/frontier_cells.csv"))

# ================================================================== figure
fig = plt.figure(figsize=(5.5, 4.5))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.35, 1.0], hspace=0.62, wspace=0.32,
              left=0.10, right=0.975, top=0.90, bottom=0.11)
axA = fig.add_subplot(gs[0, :])
axB = fig.add_subplot(gs[1, 0])
axC = fig.add_subplot(gs[1, 1])

# ---- Panel A
axA.axhspan(-0.005, 0.005, color="0.85", alpha=0.55, lw=0, zorder=0)
axA.axhline(0, color="0.2", lw=0.7, zorder=1)
rng = np.random.RandomState(0)
for lv, g in cells.groupby("level"):
    x = lvl_x[lv]
    axA.plot(x + rng.uniform(-0.045, 0.045, len(g)), g.delta, ls="none", marker="o",
             ms=2.2, color=C_CELL, alpha=0.55, mew=0, zorder=2)
    am = g.groupby("assign_seed").delta.mean().to_numpy()
    axA.plot(np.full(len(am), x) + rng.uniform(-0.02, 0.02, len(am)), am, ls="none",
             marker="D", ms=3.8, color=C_FRONT, mec="white", mew=0.5, zorder=4)
fx = [p[0] for p in front_pts]
fy = [p[1] for p in front_pts]
o = np.argsort(fx)[::-1]
axA.plot(np.array(fx)[o], np.array(fy)[o], color=C_FRONT, lw=1.1, zorder=3)
for x, y, lab, key in anchor_pts:
    axA.plot(x, y, marker="s", ms=4.6, color=C_ANCH, mec="white", mew=0.5, zorder=5)
    # G and R sit almost on top of each other; stagger their labels explicitly
    off = {"G": (16, 6), "R": (18, -14), "C_current": (0, 10), "C_strong": (-4, -15)}[key]
    ha = "left" if key in ("G", "R") else "center"
    axA.annotate(f"{lab} {y:+.5f}", (x, y), textcoords="offset points", xytext=off,
                 ha=ha, va="center", fontsize=5.8, color=C_ANCH)
for x, y, lv, blk in front_pts:
    axA.annotate(f"{lv}\n{y:+.5f}", (x, y), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=5.8, color=C_FRONT, linespacing=1.2)
axA.set_xlim(6.75, 2.15)
axA.set_xlabel("achieved mean shrinkage-Mahalanobis distance   (loose $\\rightarrow$ tight)")
axA.set_ylabel("$\\Delta_{\\mathrm{pair}}$ (mean low-label AUROC)")
axA.grid(axis="y", lw=0.35, color="0.9")
axA.set_axisbelow(True)
# The Context Preservation Index secondary axis was removed: it is a derived measure that the
# manuscript does not define, and achieved Mahalanobis distance already carries the analysis.
# CPI is still recorded per point in the source CSV and manifest for provenance.
axA.legend(handles=[
    Line2D([], [], marker="s", ms=4.6, color=C_ANCH, ls="none", label="existing anchor"),
    Line2D([], [], marker="D", ms=3.8, color=C_FRONT, ls="none", label="frontier assignment mean"),
    Line2D([], [], marker="o", ms=2.6, color=C_CELL, ls="none", label="assignment$\\times$seed cell"),
    matplotlib.patches.Patch(color="0.85", label="$\\pm0.005$ practical-negligibility band"),
], loc="upper right", frameon=False, handletextpad=0.4, labelspacing=0.25,
    bbox_to_anchor=(1.005, 0.99))
axA.set_title("(A) Conditional Pairing-Utility Frontier", loc="left", fontsize=7.8,
              fontweight="bold", pad=8)

# ---- Panel B: balance diagnostics
bm = bal.groupby("level").agg(maha=("achieved_maha", "mean"), meas=("meas_vec_dist", "mean"),
                              age=("age_diff", "mean"), nlen=("note_len_diff", "mean"),
                              compl=("compl_diff", "mean")).reindex(["L1", "L2", "L3"])
metrics = [("meas", "meas. dist."), ("compl", "complete."), ("age", "age (yr)"), ("nlen", "note len.")]
w = 0.2
for j, (col, lab) in enumerate(metrics):
    v = bm[col].to_numpy()
    v = v / v[0]
    axB.bar(np.arange(3) + (j - 1.5) * w, v, width=w, label=lab,
            color=plt.cm.Blues(0.35 + 0.18 * j), edgecolor="white", lw=0.4, zorder=3)
    for _, r in bal.iterrows():
        rows.append(dict(panel="B", kind="balance", level=r.level, metric=col,
                         value=float(r[{"meas": "meas_vec_dist", "compl": "compl_diff",
                                        "age": "age_diff", "nlen": "note_len_diff"}[col]]),
                         source="metrics/frontier_matching_balance.csv"))
axB.set_xticks(range(3))
axB.set_xticklabels([f"{l}\nB={int(bal[bal.level==l].block.iloc[0])}" for l in ["L1", "L2", "L3"]],
                    fontsize=6.2, linespacing=1.3)
axB.set_ylabel("relative to L1", fontsize=6.9)
axB.grid(axis="y", lw=0.35, color="0.9")
axB.set_axisbelow(True)
axB.legend(frameon=False, fontsize=5.8, ncol=2, columnspacing=0.8, handletextpad=0.4,
           loc="upper right", bbox_to_anchor=(1.03, 1.04))
axB.set_title("(B) Matching balance across levels", loc="left", fontsize=7.6,
              fontweight="bold", pad=4)

# ---- Panel C: assignment overlap
ov_all = list(ovl[["level", "mean_identical_pair_overlap"]].itertuples(index=False, name=None))
au_ov = pd.read_csv(AUTH / "metrics/assignment_overlap.csv").set_index("arm")
for k in ("C_current", "C_strong"):
    if k in au_ov.index:
        ov_all.append((k.replace("C_", "$C_{").replace("current", "cur}$").replace("strong", "str}$"),
                       float(au_ov.loc[k, "mean_identical_pair_overlap"])))
labs = [a for a, _ in ov_all]
vals = [b for _, b in ov_all]
cols = [C_FRONT] * len(ovl) + [C_ANCH] * (len(ov_all) - len(ovl))
axC.bar(range(len(vals)), vals, color=cols, edgecolor="white", lw=0.4, zorder=3, width=0.66)
for i, v in enumerate(vals):
    axC.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 2),
                 ha="center", fontsize=5.6, color="0.25")
    rows.append(dict(panel="C", kind="overlap", level=labs[i], value=float(v),
                     source="metrics/frontier_assignment_overlap.csv"))
axC.set_xticks(range(len(labs)))
axC.set_xticklabels(labs, fontsize=6.2)
axC.set_ylabel("mean identical-pair overlap", fontsize=6.6)
axC.set_ylim(0, max(vals) * 1.30)
axC.grid(axis="y", lw=0.35, color="0.9")
axC.set_axisbelow(True)
axC.set_title("(C) Assignment dependence", loc="left", fontsize=7.6, fontweight="bold", pad=4)

f_pdf, f_png = FIG / "pairing_utility_frontier.pdf", FIG / "pairing_utility_frontier.png"
fig.savefig(f_pdf, metadata={"CreationDate": None})
fig.savefig(f_png, dpi=400)
plt.close(fig)

src = FIG / "pairing_utility_frontier_source.csv"
pd.DataFrame(rows).to_csv(src, index=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(FIG / "pairing_utility_frontier_manifest.json").write_text(json.dumps({
    "figure": "pairing_utility_frontier",
    "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "command": "python scripts/frontier/make_frontier_figure.py",
    "x_axis": "achieved mean shrinkage-Mahalanobis distance (sole plotted axis)",
    "cpi_definition": "1 - (D - D_floor)/(D_random - D_floor); retained in the source CSV for provenance only, NOT plotted",
    "cpi_refs": {"D_random": D_rnd, "D_floor": D_flr},
    "negligibility_band": 0.005,
    "uncertainty": "Panel A points are descriptive; assignment means are the primary unit "
                   "because assignments overlap. Bootstrap intervals are in "
                   "metrics/frontier_bootstrap.csv.",
    "shape": shape,
    "outputs": {p.name: sha(p) for p in [f_pdf, f_png, src]},
    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
}, indent=2) + "\n")
print(f"wrote {f_pdf.relative_to(ROOT)}  ({len(rows)} source rows)")
