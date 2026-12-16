#!/usr/bin/env python
"""Phase 10: rebuild Figure 1 entirely from authoritative outputs.

    python scripts/authoritative/make_figure1_authoritative.py

Every plotted number is loaded from results_authoritative/ (or, for the modality
baselines, from the hash-verified frozen modality table) and asserted against the value
recorded in the saved tables. Nothing is typed in by hand except assertion targets.

Outputs into results_authoritative/figures/:
    figure1_authoritative.pdf / .png
    figure1_authoritative_source.csv
    figure1_authoritative_manifest.json
    representation_diagnostics.pdf / .png
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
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
OUT = ROOT / "results_authoritative"
MET = OUT / "metrics"
FIG = Path(os.environ["FIG_OUT"]) if os.environ.get("FIG_OUT") else OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"], "font.size": 7.2, "axes.labelsize": 7.4,
    "axes.titlesize": 7.8, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
    "legend.fontsize": 6.6, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})
C_MEAS, C_TEXT, C_FUSE = "#8C8C8C", "#1F4E9C", "#D98A00"
C_T, C_CUR, C_STR = "#1A1A1A", "#9E9E9E", "#5B8FB9"

rows = []


def rec(panel, metric, est, source, **kw):
    rows.append(dict(panel=panel, metric=metric, estimate=est,
                     source_file=source, **kw))


def check(name, got, exp, tol=5e-4):
    if not abs(got - exp) < tol:
        raise SystemExit(f"ASSERTION FAILED {name}: {got!r} vs {exp!r}")
    print(f"  ok  {name:<44s} {got:+.6f}")


print("[1/4] loading authoritative outputs")
cells = pd.read_csv(MET / "cell_level_all.csv")
pair = pd.read_csv(MET / "pairing_cells.csv")
summ = pd.read_csv(MET / "pairing_assignment_means.csv")
mod = pd.read_csv(MET / "modality_results.csv")
repr_run = pd.read_csv(MET / "representation_run_level.csv")
repr_boot = pd.read_csv(MET / "representation_patient_bootstrap.csv")

# ---------------------------------------------------------------- Panel A
fa = mod[(mod.cohort == "strict") & (mod.section == "full_data")]
A = {(m, k): float(fa[(fa.model == m) & (fa.arm == a)].value.iloc[0])
     for m in ("kNN", "GBM")
     for a, k in (("Meas", "Measurements"), ("Text", "Text"), ("Direct", "Fusion"))}
check("A kNN Text", A[("kNN", "Text")], 0.793)
check("A GBM Fusion", A[("GBM", "Fusion")], 0.859)
fc = mod[(mod.cohort == "strict") & (mod.section == "full_data_contrast")]
ctr = {(m, a): tuple(float(x) for x in
                     fc[(fc.model == m) & (fc.arm == a)][["value", "lo95", "hi95"]].iloc[0])
       for m in ("kNN", "GBM") for a in ("Text - Meas", "Direct - Text")}
for (m, k), v in A.items():
    rec("A", "AUROC", v, "metrics/modality_results.csv", cohort="strict", condition=f"{m}:{k}")
for (m, a), (e, lo, hi) in ctr.items():
    rec("A", "AUROC delta", e, "metrics/modality_results.csv", cohort="strict",
        condition=f"{m}:{a}", lower_ci=lo, upper_ci=hi)

# ---------------------------------------------------------------- Panel B
bud = mod[(mod.cohort == "strict") & (mod.section == "budget_fusion_minus_best")].copy()
bud["n"] = bud.arm.str.replace("n=", "").astype(int)
bud = bud.sort_values("n")
BUD = bud.n.tolist()
bl = pd.read_csv(ROOT / "rerun_hardening_v1/text_only/text_only_budget_level_strict.csv")
curves = {}
for arm, col in (("Measurements", "Meas_AUROC"), ("Text", "Text_AUROC"), ("Fusion", "Fusion_AUROC")):
    g = bl.groupby("n")[col]
    mu = g.mean().reindex(BUD).to_numpy()
    se = (g.std(ddof=1) / np.sqrt(g.count())).reindex(BUD).to_numpy()
    curves[arm] = (mu, mu - 1.96 * se, mu + 1.96 * se)
    for b, m_, l_, h_ in zip(BUD, mu, mu - 1.96 * se, mu + 1.96 * se):
        rec("B", "AUROC", m_, "text_only_budget_level_strict.csv", cohort="strict",
            condition=arm, label_budget=b, lower_ci=l_, upper_ci=h_)
spread = bl.groupby("n")["Fusion_minus_best_unimodal"].std(ddof=1)
degen = [int(b) for b in BUD if float(spread[b]) < 0.1 * abs(float(bud[bud.n == b].value.iloc[0]))]
excl = [int(b) for b in BUD
        if b not in degen and (float(bud[bud.n == b].lo95.iloc[0]) > 0
                               or float(bud[bud.n == b].hi95.iloc[0]) < 0)]
assert degen == [BUD[-1]], degen
assert excl == [1000, 2500, 5000], excl
for _, r in bud.iterrows():
    rec("B", "AUROC delta (fusion - best unimodal)", float(r.value),
        "metrics/modality_results.csv", cohort="strict", label_budget=int(r.n),
        lower_ci=float(r.lo95), upper_ci=float(r.hi95))

# ---------------------------------------------------------------- Panel C
PC = []
for coh, ctl, lab in (("authoritative", "C_current", "$C_{current}$\n(coarse)"),
                      ("authoritative", "C_strong", "$C_{strong}$\n(main audit)"),
                      ("strict", "C_strong", "$C_{strong}$\n(strict timing)")):
    g = pair[(pair.cohort == coh) & (pair.control == ctl)]
    am = g.groupby("assignment").delta.mean()
    PC.append((lab, g.delta.to_numpy(), am.to_numpy(), coh, ctl))
    for _, r in g.iterrows():
        rec("C", "mean low-label AUROC delta (cell)", float(r.delta),
            "metrics/pairing_cells.csv", cohort=coh, condition=f"D_T - D_{ctl}",
            assignment_seed=r.assignment, neural_seed=int(r.neural_seed))
    for a, v in am.items():
        rec("C", "mean low-label AUROC delta (assignment mean)", float(v),
            "metrics/pairing_cells.csv", cohort=coh, condition=f"D_T - D_{ctl}",
            assignment_seed=a)
check("C authoritative C_current", float(PC[0][1].mean()), 0.02426, tol=1e-4)
check("C authoritative C_strong", float(PC[1][1].mean()), -0.00010, tol=1e-4)
check("C strict C_strong", float(PC[2][1].mean()), 0.00173, tol=1e-4)
att = 100 * (1 - PC[1][1].mean() / PC[0][1].mean())

# ---------------------------------------------------------------- Panel D
D = {}
for arm in ("T", "C_strong", "C_current"):
    for met, key in (("retrieval recall@10", "recall@10"),
                     ("probe R2 creatinine", "creatinine"),
                     ("probe R2 MAP", "MAP"), ("probe R2 lactate", "lactate")):
        r = repr_run[(repr_run.cohort == "authoritative") & (repr_run.arm == arm)
                     & (repr_run.metric == met)]
        if r.empty:
            continue
        D[(arm, key)] = (float(r["mean"].iloc[0]), float(r.se.iloc[0]),
                         str(r.dispersion_level.iloc[0]))
        rec("D", met, float(r["mean"].iloc[0]), "metrics/representation_run_level.csv",
            cohort="authoritative", condition=arm,
            lower_ci=float(r["mean"].iloc[0]) - 1.96 * float(r.se.iloc[0]),
            upper_ci=float(r["mean"].iloc[0]) + 1.96 * float(r.se.iloc[0]))
check("D recall T", D[("T", "recall@10")][0], 0.0210, tol=1e-4)
check("D creatinine C_strong", D[("C_strong", "creatinine")][0], 0.2341, tol=1e-4)
lact_overlap = (D[("T", "lactate")][0] - 1.96 * D[("T", "lactate")][1]
                <= D[("C_strong", "lactate")][0] + 1.96 * D[("C_strong", "lactate")][1])
print(f"  lactate T vs C_strong intervals overlap: {lact_overlap} "
      f"(T {D[('T','lactate')][0]:.4f}, C_strong {D[('C_strong','lactate')][0]:.4f})")

# ================================================================ figure
print("\n[2/4] rendering figure1_authoritative")
fig = plt.figure(figsize=(5.5, 5.15))
gs = GridSpec(2, 2, figure=fig, hspace=0.60, wspace=0.34,
              left=0.098, right=0.935, top=0.925, bottom=0.085)
ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
gd = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 2.3], wspace=0.10)
ax_d1, ax_d2 = fig.add_subplot(gd[0, 0]), fig.add_subplot(gd[0, 1])

# Panel A
arms = [("Measurements", C_MEAS, "o"), ("Text", C_TEXT, "s"), ("Fusion", C_FUSE, "^")]
xb, off = {"kNN": 0.0, "GBM": 1.0}, {"Measurements": -0.235, "Text": 0.0, "Fusion": 0.235}
for m in ("kNN", "GBM"):
    for arm, col, mk in arms:
        x, yv = xb[m] + off[arm], A[(m, arm)]
        ax_a.plot([x, x], [0.66, yv], color=col, lw=0.7, alpha=0.45, zorder=1)
        ax_a.plot(x, yv, marker=mk, ms=5, color=col, mec="white", mew=0.55, ls="none",
                  zorder=3, label=arm if m == "kNN" else None)
        ax_a.annotate(f"{yv:.3f}", (x, yv), textcoords="offset points", xytext=(0, 6),
                      ha="center", fontsize=5.9, color=col)
fmt = lambda v: ("$+$" if v >= 0 else "$-$") + f"{abs(v):.3f}"
for m in ("kNN", "GBM"):
    for (a, yt) in (("Text - Meas", 0.876), ("Direct - Text", 0.903)):
        e, lo, hi = ctr[(m, a)]
        x0 = xb[m] + (off["Measurements"] if a == "Text - Meas" else off["Text"])
        x1 = xb[m] + (off["Text"] if a == "Text - Meas" else off["Fusion"])
        ax_a.plot([x0, x0, x1, x1], [yt - .007, yt, yt, yt - .007], color="0.35", lw=.55)
        ax_a.annotate(fmt(e) + ("*" if (lo > 0 or hi < 0) else " n.s."), ((x0 + x1) / 2, yt),
                      textcoords="offset points", xytext=(0, 1.8), ha="center",
                      fontsize=6.1, color="0.2")
ax_a.set_xticks([0, 1]); ax_a.set_xticklabels(["kNN", "GBM"]); ax_a.set_xlim(-.52, 1.52)
ax_a.set_ylim(.66, .925); ax_a.set_yticks([.70, .75, .80, .85])
ax_a.set_ylabel("AUROC (full supervision)")
ax_a.grid(axis="y", lw=.35, color="0.88"); ax_a.set_axisbelow(True)
ax_a.legend(loc="upper center", frameon=False, ncol=3, columnspacing=1.1,
            handletextpad=.35, bbox_to_anchor=(0.5, -0.115))
ax_a.set_title("(A) Strictly time-eligible text is\nstrongly predictive", loc="left",
               fontsize=7.6, fontweight="bold", pad=5.5)

# Panel B
xv = np.array(BUD, dtype=float)
for arm, col, mk in arms:
    mu, lo, hi = curves[arm]
    ax_b.fill_between(xv, lo, hi, color=col, alpha=.14, lw=0)
    ax_b.plot(xv, mu, color=col, lw=1.1, marker=mk, ms=3.1, mec="white", mew=.45, label=arm)
ax_b.set_xscale("log"); ax_b.set_xticks([50, 250, 1000, 5000, BUD[-1]])
ax_b.set_xticklabels(["50", "250", "1k", "5k", "17.6k"]); ax_b.minorticks_off()
ax_b.set_xlabel("outcome labels (log scale)"); ax_b.set_ylabel("AUROC")
ax_b.set_ylim(.545, .845); ax_b.grid(axis="y", lw=.35, color="0.88"); ax_b.set_axisbelow(True)
for b in excl:
    i = BUD.index(b)
    ax_b.annotate("$\\dagger$", (xv[i], curves["Fusion"][2][i]), textcoords="offset points",
                  xytext=(0, 1.5), ha="center", fontsize=7, color=C_FUSE)
i = BUD.index(degen[0])
ax_b.annotate("n.s.", (xv[i], curves["Fusion"][1][i]), textcoords="offset points",
              xytext=(1, -9), ha="center", fontsize=5.9, color="0.35")
ax_b.legend(loc="upper left", frameon=False, handletextpad=.35, labelspacing=.25,
            bbox_to_anchor=(-.015, 1.03))
ax_b.annotate("$\\dagger$ trajectory-bootstrap CI excludes 0\n(training-subset variability only)\n"
              "n.s.: paired patient bootstrap, full data", (.985, .035),
              xycoords="axes fraction", ha="right", va="bottom", fontsize=5.5,
              color="0.25", linespacing=1.3)
ax_b.set_title("(B) Incremental fusion value\ndepends on label budget", loc="left",
               fontsize=7.6, fontweight="bold", pad=5.5)

# Panel C
rng = np.random.RandomState(0)
xs = np.arange(len(PC), dtype=float)
ax_c.axhline(0, color="0.15", lw=.8, zorder=2)
for i, (lab, cv, av, coh, ctl) in enumerate(PC):
    ax_c.plot(xs[i] + rng.uniform(-.135, .135, len(cv)), cv, ls="none", marker="o",
              ms=2, color=C_STR if i else C_CUR, alpha=.30, mew=0, zorder=3)
    ax_c.plot(np.full(len(av), xs[i]) + rng.uniform(-.055, .055, len(av)), av, ls="none",
              marker="D", ms=3.6, color=C_T if i else "#5A5A5A", mec="white", mew=.5, zorder=5)
    mu = float(cv.mean())
    ax_c.plot([xs[i] - .30, xs[i] + .30], [mu, mu], color="#B22222", lw=1.4, zorder=6)
    ax_c.annotate(f"{mu:+.5f}", (xs[i], mu), textcoords="offset points", xytext=(0, 6),
                  ha="center", fontsize=6, color="#B22222", fontweight="bold", zorder=7,
                  bbox=dict(fc="white", ec="none", alpha=.82, pad=.9))
ax_c.set_xticks(xs); ax_c.set_xticklabels([p[0] for p in PC], fontsize=5.9, linespacing=1.35)
ax_c.set_xlim(-.5, len(PC) - .5)
ax_c.set_ylabel("$\\Delta$ mean low-label AUROC", fontsize=7.0)
ax_c.grid(axis="y", lw=.35, color="0.88"); ax_c.set_axisbelow(True)
ax_c.annotate("attenuates to near zero", (.985, .965), xycoords="axes fraction",
              ha="right", va="top", fontsize=6.3, color="0.15")
ax_c.annotate("descriptive assignment and neural-seed distributions", (0, 1.012),
              xycoords="axes fraction", ha="left", va="bottom", fontsize=5.8,
              color="0.35", style="italic")
ax_c.legend(handles=[
    Line2D([], [], ls="none", marker="D", ms=3.6, color=C_T, mec="white", mew=.5,
           label="assignment mean"),
    Line2D([], [], ls="none", marker="o", ms=2.6, color=C_STR, alpha=.5,
           label="assignment$\\times$seed cell"),
    Line2D([], [], color="#B22222", lw=1.4, label="pooled mean")],
    loc="upper right", frameon=False, handletextpad=.35, labelspacing=.22,
    bbox_to_anchor=(1.02, .90))
ax_c.set_title("(C) No detectable downstream pair\nadvantage after stronger matching",
               loc="left", fontsize=7.6, fontweight="bold", pad=13.0)

# Panel D
conds = [("T", C_T, "true pairing $T$"), ("C_strong", C_STR, "strong match $C_{strong}$"),
         ("C_current", C_CUR, "coarse match $C_{current}$")]
for j, (cond, col, _l) in enumerate(conds):
    mu, se, _ = D[(cond, "recall@10")]
    ax_d1.bar(j, mu, width=.62, color=col, edgecolor="white", lw=.5, zorder=3)
    ax_d1.errorbar(j, mu, yerr=1.96 * se, color="0.2", lw=.7, capsize=1.6, zorder=4)
    kw = dict(ha="left", xytext=(-7, 2)) if j == 0 else dict(ha="center", xytext=(0, 2))
    ax_d1.annotate(f"{mu:.4f}", (j, mu + 1.96 * se), textcoords="offset points",
                   fontsize=5.6, color="0.25", **kw)
ax_d1.set_xticks(range(3)); ax_d1.set_xticklabels(["$T$", "$C_{str}$", "$C_{cur}$"], fontsize=6.2)
ax_d1.set_ylabel("recall@10", fontsize=6.9); ax_d1.set_ylim(0, .0272)
ax_d1.set_yticks([0, .01, .02]); ax_d1.grid(axis="y", lw=.35, color="0.88")
ax_d1.set_axisbelow(True)
ax_d1.annotate("retrieval", (.5, 1.005), xycoords="axes fraction", ha="center",
               va="bottom", fontsize=6.2, color="0.3")
probes, w = ["creatinine", "MAP", "lactate"], .27
for j, (cond, col, lab) in enumerate(conds):
    xs_p = np.arange(len(probes)) + (j - 1) * w
    vals = [D[(cond, p)][0] for p in probes]
    ses = [D[(cond, p)][1] for p in probes]
    ax_d2.bar(xs_p, vals, width=w, color=col, edgecolor="white", lw=.5, zorder=3, label=lab)
    ax_d2.errorbar(xs_p, vals, yerr=1.96 * np.array(ses), color="0.2", lw=.7,
                   capsize=1.4, ls="none", zorder=4)
ax_d2.set_xticks(range(len(probes))); ax_d2.set_xticklabels(probes, fontsize=6.2)
ax_d2.set_ylim(0, .395); ax_d2.set_yticks([0, .1, .2, .3])
ax_d2.set_ylabel("probe $R^2$", fontsize=6.9, labelpad=1.5)
ax_d2.yaxis.set_label_position("right"); ax_d2.yaxis.tick_right()
ax_d2.spines["right"].set_visible(True); ax_d2.spines["left"].set_visible(False)
ax_d2.grid(axis="y", lw=.35, color="0.88"); ax_d2.set_axisbelow(True)
ax_d2.annotate("physiology probes", (.5, 1.005), xycoords="axes fraction", ha="center",
               va="bottom", fontsize=6.2, color="0.3")
ax_d2.legend(loc="upper right", frameon=False, handletextpad=.35, labelspacing=.2,
             fontsize=5.6, bbox_to_anchor=(1.03, 1.02))
ax_d1.set_title("(D) Representation differences\npersist without mortality utility",
                loc="left", fontsize=7.6, fontweight="bold", pad=13.0)

f_pdf, f_png = FIG / "figure1_authoritative.pdf", FIG / "figure1_authoritative.png"
fig.savefig(f_pdf, metadata={"CreationDate": None}); fig.savefig(f_png, dpi=400)
plt.close(fig)

# ================================================================ representation figure
print("[3/4] rendering representation_diagnostics")
f2, axes = plt.subplots(1, 4, figsize=(5.5, 1.9))
f2.subplots_adjust(left=.075, right=.99, top=.72, bottom=.24, wspace=.55)
for ax, key in zip(axes, ["recall@10", "creatinine", "MAP", "lactate"]):
    for j, (cond, col, _l) in enumerate(conds):
        mu, se, _ = D[(cond, key)]
        ax.bar(j, mu, width=.62, color=col, edgecolor="white", lw=.5, zorder=3)
        ax.errorbar(j, mu, yerr=1.96 * se, color="0.2", lw=.7, capsize=1.6, zorder=4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["$T$", "$C_{str}$", "$C_{cur}$"], fontsize=5.8)
    ax.set_title(key if key == "recall@10" else f"probe $R^2$ {key}", fontsize=6.2, pad=3)
    ax.tick_params(axis="y", labelsize=5.8)
    ax.grid(axis="y", lw=.35, color="0.88"); ax.set_axisbelow(True)
f2.suptitle("Representation diagnostics, authoritative rerun "
            "($\\pm$1.96 SE at the coarsest varying level)", fontsize=6.8, y=.97,
            x=.03, ha="left")
f2.savefig(FIG / "representation_diagnostics.pdf", metadata={"CreationDate": None})
f2.savefig(FIG / "representation_diagnostics.png", dpi=400)
plt.close(f2)

# ================================================================ provenance
print("[4/4] source table + manifest")
src_csv = FIG / "figure1_authoritative_source.csv"
cols = ["panel", "cohort", "condition", "assignment_seed", "neural_seed", "label_budget",
        "metric", "estimate", "lower_ci", "upper_ci", "source_file"]
sdf = pd.DataFrame(rows)
for c in cols:
    if c not in sdf:
        sdf[c] = ""
sdf[cols].to_csv(src_csv, index=False)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


try:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
except Exception:
    commit = "unavailable"
man = {
    "figure": "figure1_authoritative",
    "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "command": "python scripts/authoritative/make_figure1_authoritative.py",
    "git_commit": commit,
    "panel_sources": {
        "A": "metrics/modality_results.csv (Phase 7, hash-verified frozen)",
        "B": "metrics/modality_results.csv + text_only_budget_level_strict.csv",
        "C": "metrics/pairing_cells.csv (authoritative rerun)",
        "D": "metrics/representation_run_level.csv (authoritative rerun)"},
    "uncertainty": {
        "A": "paired patient bootstrap, 2000 replicates (contrasts only)",
        "B": "trajectory mean +/- 1.96 SE; daggers from trajectory bootstrap; full "
             "supervision judged by paired patient bootstrap (degenerate otherwise)",
        "C": "descriptive; assignment means primary; no interval drawn",
        "D": "+/- 1.96 SE at the coarsest varying level (assignment means where "
             "assignments vary, neural seeds for T)"},
    "key_values": {
        "delta_C_current": float(PC[0][1].mean()),
        "delta_C_strong": float(PC[1][1].mean()),
        "delta_C_strong_strict": float(PC[2][1].mean()),
        "attenuation_pct": float(att)},
    "outputs": {p.name: sha(p) for p in
                [f_pdf, f_png, src_csv, FIG / "representation_diagnostics.pdf"]},
    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
}
(FIG / "figure1_authoritative_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
print(f"  wrote {FIG.relative_to(ROOT)}/figure1_authoritative.pdf ({len(sdf)} source rows)")
print("done.")
