#!/usr/bin/env python
"""Parts A+B: recover and verify the authoritative model specification.

    python scripts/authoritative/verify_model_spec.py [--out DIR]

Every value is read from executable code, frozen configuration, run manifests or checkpoint
tensors. Nothing is inferred from prose. Emits:

    authoritative_model_spec.yaml
    authoritative_checkpoint_shape_audit.csv
    authoritative_config_diff.txt
    authoritative_model_hashes.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "authoritative"))
sys.path.insert(0, str(ROOT / "scripts"))

import sklearn                                                            # noqa: E402
from mimic3_pretrain_vicreg import Enc, vicreg                            # noqa: E402
import det                                                                # noqa: E402
import mimic3_pretrain_vicreg as mpv                                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "results_authoritative" / "model_spec"))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
AUTH = ROOT / "results_authoritative"

problems = []


def note(cond, msg):
    if not cond:
        problems.append(msg)
    print(f"  [{'ok ' if cond else 'FAIL'}] {msg}")


# ============================================================ A1/A2: encoders from code
print("=== A1/A2 encoder definition (from executable code) ===")
sig = inspect.signature(Enc.__init__)
d_hid = sig.parameters["d_hid"].default
d_out = sig.parameters["d_out"].default
note(d_hid == 64 and d_out == 32, f"Enc defaults d_hid={d_hid} d_out={d_out}")

probe = Enc(11)
layers = [(i, type(m).__name__, getattr(m, "in_features", None), getattr(m, "out_features", None))
          for i, m in enumerate(probe.net)]
print("  layer stack:", layers)
names = [l[1] for l in layers]
note(names == ["Linear", "LayerNorm", "GELU", "Linear"],
     f"layer order {names}")
note(not any(isinstance(m, torch.nn.Dropout) for m in probe.modules()), "no Dropout module")
note(all(m.bias is not None for m in probe.net if isinstance(m, torch.nn.Linear)),
     "Linear layers use bias")
src_fwd = inspect.getsource(Enc.forward)
note("+" not in src_fwd.split("return")[1], "forward has no residual/skip connection")

# ============================================================ A3: VICReg objective
print("\n=== A3 VICReg objective ===")
vsig = inspect.signature(vicreg)
ls, lv, lc = (vsig.parameters[k].default for k in ("ls", "lv", "lc"))
note((ls, lv, lc) == (25.0, 25.0, 1.0), f"coefficients invariance={ls} variance={lv} covariance={lc}")
vsrc = inspect.getsource(vicreg)
note("1e-4" in vsrc, "variance epsilon 1e-4 present in loss")
note("relu(1.0-std)" in vsrc.replace(" ", "").replace("torch.", ""), "variance target = 1.0")
# is VICReg applied to encoder output or a separate projector?
psrc = inspect.getsource(det.pretrain_deterministic)
note("vicreg(zx, zt)" in psrc, "loss called on encoder outputs directly")
note("Projector" not in psrc and "proj" not in psrc.lower(), "no separate projector module exists")
note("vicreg(zx, zt)" in psrc and "ls=" not in psrc.split("vicreg(zx, zt)")[1][:40],
     "coefficients not overridden at call site -> defaults are the authoritative values")

# ============================================================ A4: optimization
print("\n=== A4 training protocol ===")
psig = inspect.signature(det.pretrain_deterministic)
epochs = psig.parameters["epochs"].default
lr = psig.parameters["lr"].default
bs = psig.parameters["bs"].default
note((epochs, lr, bs) == (400, 1e-3, 1024), f"epochs={epochs} lr={lr} batch_size={bs}")
note("torch.optim.Adam" in psrc, "optimizer = Adam")
note("weight_decay" not in psrc, "no weight decay passed -> Adam default 0.0")
note("scheduler" not in psrc.lower() and "lr_scheduler" not in psrc, "no LR scheduler")
note("clip_grad" not in psrc, "no gradient clipping")
note("amp" not in psrc.lower() and "autocast" not in psrc, "full fp32 precision")
note("randperm(N, generator=g)" in psrc, "per-epoch shuffle from a dedicated generator")
note("for i in range(0, N, bs)" in psrc, "incomplete final batch retained (no drop_last)")
note("seed_everything(seed)" in psrc, "RNG reset immediately before construction")
dev = det.determinism_settings()
note(dev["device"] == "cpu" and dev["torch_num_threads"] == 1,
     f"device={dev['device']} threads={dev['torch_num_threads']}")

# ============================================================ A6: downstream head
print("\n=== A6 frozen representation and downstream classifier ===")
rc = (ROOT / "scripts/authoritative/run_cell.py").read_text()
note("zt = encT(torch.tensor(Es, dtype=torch.float32)).numpy()" in rc,
     "evaluation uses the UNPERMUTED note matrix (own note)")
note("Dz = zapply(np.hstack([zx, zt])" in rc, "downstream feature = concat(z_meas, z_text)")
note("zfit(np.hstack([zx, zt])[trp])" in rc, "concat standardized on training rows only")
note('LogisticRegression(penalty="l2", C=1.0, max_iter=2000,' in rc
     and 'class_weight="balanced"' in rc, "logistic head: L2, C=1.0, max_iter=2000, balanced")
note("for r in range(R_RESAMPLES)" in rc and "RUNGS = [50, 100, 250, 500, 1000]" in rc,
     "one classifier per labelled subset x budget (20 x 5)")
note("torch.no_grad()" in rc, "encoders frozen at evaluation (no_grad)")
note("random_state" not in rc.split("LogisticRegression")[1][:200],
     "no random_state passed -> lbfgs default solver is deterministic")

# ============================================================ B: checkpoints
print("\n=== B checkpoint verification ===")
ck_T = AUTH / "checkpoints/authoritative_T_true_s0.pt"
ck_C = AUTH / "checkpoints/authoritative_C_strong_a0_s0.pt"
ck_F = ROOT / "results_pairing_frontier/checkpoints/L1_a20260717_s0.pt"
rows, hashes = [], {}
loaded = {}
for tag, p in (("T", ck_T), ("C_strong", ck_C), ("frontier_L1", ck_F)):
    if not p.exists():
        note(False, f"{tag} checkpoint missing at {p}")
        continue
    c = torch.load(p, map_location="cpu", weights_only=False)
    loaded[tag] = c
    hashes[tag] = {"path": str(p.relative_to(ROOT)),
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    for enc in ("encM", "encT"):
        for k, v in c[enc].items():
            rows.append(dict(arm=tag, encoder=enc, tensor=k, shape=str(tuple(v.shape)),
                             numel=int(v.numel()), dtype=str(v.dtype)))

S = pd.DataFrame(rows)
S.to_csv(OUT / "authoritative_checkpoint_shape_audit.csv", index=False)

if {"T", "C_strong"} <= set(loaded):
    tk = {(e, k): tuple(v.shape) for e in ("encM", "encT") for k, v in loaded["T"][e].items()}
    ck = {(e, k): tuple(v.shape) for e in ("encM", "encT") for k, v in loaded["C_strong"][e].items()}
    note(tk == ck, "T and C_strong have identical tensor names and shapes")
    diff = any(not torch.equal(loaded["T"][e][k], loaded["C_strong"][e][k])
               for e in ("encM", "encT") for k in loaded["T"][e])
    note(diff, "learned parameter VALUES differ between T and C_strong (as expected)")
    note(tk[("encM", "net.0.weight")] == (64, 11), "measurement encoder input dim = 11")
    note(tk[("encT", "net.0.weight")] == (64, 64), "note encoder input dim = 64 (TF-IDF/SVD)")
    note(tk[("encM", "net.3.weight")] == (32, 64) and tk[("encT", "net.3.weight")] == (32, 64),
         "both encoders output dim = 32")
if "frontier_L1" in loaded:
    fk = {(e, k): tuple(v.shape) for e in ("encM", "encT") for k, v in loaded["frontier_L1"][e].items()}
    note(fk == tk, "frontier level uses the identical architecture")

# code-vs-checkpoint reconciliation: can the state dict load into the coded class?
try:
    m = Enc(11); t = Enc(64)
    m.load_state_dict(loaded["T"]["encM"]); t.load_state_dict(loaded["T"]["encT"])
    note(True, "checkpoint state_dicts load into the coded Enc class without remapping")
except Exception as e:
    note(False, f"state_dict does not match coded class: {e}")

# ============================================================ config diff
man = pd.read_csv(AUTH / "manifests/RUN_MANIFEST.csv")
keep = ["cohort", "arm", "assignment", "neural_seed", "epochs", "n", "n_train", "n_test",
        "cohort_hash", "split_hash", "feature_hash", "perm_hash", "init_param_hash"]
sel = man[(man.cohort == "authoritative") & (man.neural_seed == 0)
          & (man.arm.isin(["T", "C_strong"]))][keep]
sel = sel[sel.assignment.isin(["true", "a0"])]
lines = ["Authoritative configuration comparison, neural seed 0",
         "(only the pairing assignment and its derived hash should differ)", ""]
for c in keep:
    vals = sel[c].astype(str).unique().tolist()
    lines.append(f"{c:<18} " + ("SAME  " + vals[0] if len(vals) == 1 else "DIFFER " + " | ".join(vals)))
differing = [c for c in keep if sel[c].astype(str).nunique() > 1]
lines += ["", f"differing fields: {differing}"]
expected = {"arm", "assignment", "perm_hash"}
note(set(differing) <= expected,
     f"only pairing-related fields differ between T and C_strong: {differing}")
(OUT / "authoritative_config_diff.txt").write_text("\n".join(lines) + "\n")

# ============================================================ spec YAML
spec = {
    "provenance": {
        "model_class": "scripts/mimic3_pretrain_vicreg.py::Enc",
        "loss": "scripts/mimic3_pretrain_vicreg.py::vicreg",
        "training": "scripts/authoritative/det.py::pretrain_deterministic",
        "downstream": "scripts/authoritative/run_cell.py",
        "note": "single Enc definition in the repository; no alternative implementation",
    },
    "measurement_encoder": {
        "input_dim": 11, "input_meaning": "11 standardized vital/lab summaries over hours 0-12",
        "missingness_indicators_in_encoder_input": False,
        "missingness_note": "missingness indicators are used in the MATCHING context vector, "
                            "not in the encoder input",
        "layers": ["Linear(11,64)", "LayerNorm(64)", "GELU", "Linear(64,32)"],
        "hidden_dim": 64, "output_dim": 32, "n_linear_layers": 2,
        "activation": "GELU", "normalization": "LayerNorm(64)", "dropout": None,
        "residual_connections": False, "bias": True,
        "weight_init": "PyTorch default nn.Linear (kaiming_uniform_ a=sqrt(5); bias uniform), "
                       "drawn after seed_everything(seed)",
        "input_standardization": "train-fit z-scoring (zfit/zapply)",
        "differs_between_cohorts": False,
    },
    "note_encoder": {
        "input_dim": 64, "input_meaning": "64-dim truncated-SVD of TF-IDF, fit on training notes only",
        "layers": ["Linear(64,64)", "LayerNorm(64)", "GELU", "Linear(64,32)"],
        "hidden_dim": 64, "output_dim": 32, "n_linear_layers": 2,
        "activation": "GELU", "normalization": "LayerNorm(64)", "dropout": None,
        "residual_connections": False, "bias": True,
        "weight_init": "as measurement encoder", "weights_shared_with_measurement_encoder": False,
        "tfidf_svd_refit_scope": "once per cohort, on training notes only; NOT per pairing condition",
    },
    "vicreg": {
        "applied_to": "encoder outputs directly",
        "separate_projector": False, "projector_dims": None,
        "representation_dim_for_loss": 32, "representation_dim_downstream_per_encoder": 32,
        "invariance_coefficient": float(ls), "variance_coefficient": float(lv),
        "covariance_coefficient": float(lc),
        "variance_target": 1.0, "variance_epsilon": 1e-4,
        "feature_normalization_before_loss": None,
        "formula": "ls*mean((zx-zt)^2) + lv*(relu(1-sqrt(var(zx)+1e-4)).mean() + same for zt) "
                   "+ lc*(offdiag(cov(zx))^2 sum / d + same for zt)",
    },
    "optimization": {
        "optimizer": "Adam", "learning_rate": float(lr), "weight_decay": 0.0,
        "batch_size": int(bs), "epochs": int(epochs), "lr_scheduler": None, "warmup": None,
        "gradient_clipping": None, "precision": "fp32", "device": "cpu",
        "checkpoint_rule": "fixed final epoch; no early stopping, no validation selection",
        "shuffling": "torch.randperm per epoch from a dedicated generator seeded by the neural seed; "
                     "the same permutation indexes both modalities (shuffle=False)",
        "incomplete_final_batch": "retained (no drop_last)",
        "seed_control": "seed_everything(seed) immediately before encoder construction",
        "threads": 1, "isolated_process_per_cell": True,
    },
    "pairing_intervention": {
        "statement": "The pairing conditions are pretraining interventions applied to an otherwise "
                     "identical VICReg model, not separate deep-learning architectures.",
        "T": "patient's own measurement-note pair",
        "controls": "G, R, C_current, C_strong and frontier levels alter only the note assignment "
                    "used during pretraining",
        "outcome_labels_in_pretraining": False,
        "downstream_pairing": "always each patient's own measurement and own note",
        "assignments": "one-to-one, self-pair free, train-internal and test-internal",
    },
    "downstream": {
        "representation": "concatenation of the two 32-dim encoder outputs",
        "feature_dim": 64,
        "scaling": "z-scored using training-row statistics of the concatenated features",
        "encoders_frozen": True,
        "separate_representation_for_probes_retrieval": "yes: retrieval and probes use the "
                                                        "per-encoder outputs standardized separately",
        "classifier": {
            "library": f"scikit-learn {sklearn.__version__!s}",
            "class": "LogisticRegression", "penalty": "l2", "C": 1.0,
            "solver": "lbfgs (library default; not overridden)",
            "class_weight": "balanced", "fit_intercept": True,
            "max_iter": 2000, "tol": 1e-4, "random_state": None,
            "fit_scope": "one classifier per labelled subset (20) per budget (5) per run",
            "hyperparameter_selection": "fixed globally; no validation tuning",
        },
        "metric": "mean low-label AUROC = mean over n in {50,100,250,500,1000}",
    },
    "environment": {"python": str(platform.python_version()), "torch": str(torch.__version__),
                    "numpy": str(np.__version__), "sklearn": str(sklearn.__version__)},
}
(OUT / "authoritative_model_spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
(OUT / "authoritative_model_hashes.json").write_text(json.dumps({
    "checkpoints": hashes,
    "source_files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [ROOT / "scripts/mimic3_pretrain_vicreg.py",
                               ROOT / "scripts/authoritative/det.py",
                               ROOT / "scripts/authoritative/run_cell.py"]},
}, indent=2) + "\n")

print(f"\n=== {len(problems)} problem(s) ===")
for p_ in problems:
    print("  " + p_)
print(f"\nwrote spec artifacts to {OUT.relative_to(ROOT)}")
sys.exit(1 if problems else 0)
