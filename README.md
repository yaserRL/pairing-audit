# Beyond Global Shuffles

Code for "Beyond Global Shuffles: Auditing the Construct Validity of Clinical Measurement-Text Pairing Evaluations"
(TAE Workshop, NeurIPS 2026). [Paper page](https://neurips.cc/virtual/2026/178297)

**Question.** Models that align clinical measurements with notes are often tested by shuffling the notes across all
patients. A global shuffle changes more than patient identity: it also breaks the shared clinical context. How much of
the apparent benefit is really patient-specific?

**Main result** (MIMIC-III, n = 24,887). With VICReg, the advantage of true pairs falls from +0.158 AUROC against a global
shuffle to +0.024 under coarse context matching, and is unresolved under the strictest control
(+0.0024, 95% CI -0.0085 to +0.0164). With a symmetric InfoNCE objective a small advantage remains
(+0.0207, 95% CI +0.0062 to +0.0301).

## Try it without clinical data

```bash
pip install -r requirements.txt
python examples/synthetic_demo.py
python -m pytest -q
```

## Contents

| Path | What it is |
|---|---|
| `pairing_audit/` | Small reusable library: context-matched derangements and deterministic VICReg pretraining |
| `examples/` | Synthetic demonstration of what each control keeps and breaks |
| `paper_scripts/` | The study's own scripts, for reference |

`paper_scripts/` is a record of the analysis. In the study, notes are reassigned during pretraining only;
every patient is evaluated with their own note. It expects intermediate files built from MIMIC-III that cannot be shared,
and it does not run from this repository alone.

## Data

No data are included: no patient-level rows, identifiers, derived features, predictions, note text or model files.
The studies use MIMIC-III v1.4 from [PhysioNet](https://physionet.org), available to credentialed users under its data use
agreements. Do not open issues or pull requests that contain PhysioNet data.

Research code. Not for clinical use.
