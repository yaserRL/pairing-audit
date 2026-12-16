import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pairing_audit import block_derangement, global_derangement, pretrain, whiten


@pytest.mark.parametrize("n", [2, 3, 50, 128, 129, 700])
def test_controls_are_derangements(n):
    z = np.random.default_rng(1).normal(size=(n, 5))
    for perm in (global_derangement(n, np.random.default_rng(2)), block_derangement(z, np.random.default_rng(2))[0]):
        assert sorted(perm) == list(range(n))
        assert np.all(perm != np.arange(n))


def test_matched_donors_are_closer_than_random_donors():
    rng = np.random.default_rng(3)
    z = whiten(rng.normal(size=(600, 6)), np.arange(400))
    dist = lambda p: np.linalg.norm(z - z[p], axis=1).mean()
    assert dist(block_derangement(z, rng)[0]) < dist(global_derangement(600, rng))


def test_pretraining_depends_only_on_the_seed():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(64, 5)), rng.normal(size=(64, 7))
    first = pretrain(a, b, epochs=2, seed=5)[0].state_dict()
    torch.rand(10)
    second = pretrain(a, b, epochs=2, seed=5)[0].state_dict()
    assert all(torch.equal(first[k], second[k]) for k in first)
