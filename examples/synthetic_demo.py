"""What does each shuffle control keep, and what does it break? Synthetic data only.

    python examples/synthetic_demo.py

A useful control for patient-specific pairing should break the link to the patient but keep the shared clinical context.
The table shows how strongly a recipient's values correlate with those of the note donor. It illustrates the controls
only: it does not train a model and does not reproduce the paper's results.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pairing_audit import block_derangement, global_derangement, whiten  # noqa: E402


def kept(values, perm):
    """Mean correlation between recipients and their note donors, over columns."""
    return np.mean([np.corrcoef(v, v[perm])[0, 1] for v in values.T])


def main(n=2000):
    rng = np.random.default_rng(0)
    context = rng.normal(size=(n, 4))        # observed before the landmark, used for matching
    own = rng.normal(size=(n, 2))            # patient-specific, never seen by the matching
    z = whiten(context, np.arange(n))
    controls = {"true pairs": np.arange(n), "global shuffle": global_derangement(n, rng)}
    for block in (32, 256, 1024):
        controls[f"matched, block {block}"] = block_derangement(z, rng, block=block)[0]
    print(f"{'control':<20}{'context kept':>14}{'patient signal kept':>22}")
    for name, perm in controls.items():
        print(f"{name:<20}{kept(context, perm):>14.2f}{kept(own, perm):>22.2f}")


if __name__ == "__main__":
    main()
