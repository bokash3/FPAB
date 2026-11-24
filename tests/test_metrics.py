import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import metrics  # noqa: E402


def test_eer_separable_and_random():
    assert metrics.eer([2, 3, 4], [0, 1]) == 0.0
    rng = np.random.default_rng(0)
    s = rng.normal(size=20000)
    assert abs(metrics.eer(s[:10000], s[10000:]) - 50) < 2


def test_eer_gaussian():
    # d' = 2: EER = Phi(-1) = 15.87%
    rng = np.random.default_rng(1)
    g, i = rng.normal(2, 1, 200_000), rng.normal(0, 1, 200_000)
    assert abs(metrics.eer(g, i) - 15.87) < 0.3


def test_weighted_matches_unweighted():
    rng = np.random.default_rng(2)
    s = np.r_[rng.normal(1.5, 1, 3000), rng.normal(0, 1, 30000)]
    y = np.r_[np.ones(3000, bool), np.zeros(30000, bool)]
    r = metrics.rates(s, y, fmrs=(1e-2, 1e-3))
    assert abs(r[0] - metrics.eer(s[y], s[~y])) < 1e-9
    w2 = metrics.weighted(np.argsort(-s, kind="mergesort"), y, np.full(len(y), 2.0), fmrs=(1e-2, 1e-3))
    assert np.allclose(r, w2)


def test_cllr():
    y = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    assert abs(metrics.cllr(np.zeros(1000), y) - 1.0) < 1e-12
    llr = np.where(y, 5.0, -5.0)
    assert metrics.cllr(llr, y) < 0.01
    assert metrics.cllr_min(llr, y) <= metrics.cllr(llr, y) + 1e-9
