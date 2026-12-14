import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from jigsaws import evaluate as ev

SURGEONS = np.repeat(list("ABCDEF"), 4)
TRIALS = np.tile(np.arange(1, 5), 6)


class Spy(RegressorMixin, BaseEstimator):
    """Records the surgeon ids (stored in X) seen by every fit and predict."""
    log = []

    def __init__(self, a=0):
        self.a = a

    def fit(self, X, y):
        self.train_ = set(X[:, 0])
        return self

    def predict(self, X):
        Spy.log.append((self.train_, set(X[:, 0])))
        return np.zeros(len(X))


def test_nested_louo_never_fits_on_the_predicted_surgeon():
    Spy.log = []
    X = np.repeat(np.arange(6), 4)[:, None].astype(float)
    ev.nested_predict(Spy(), {"a": [0, 1]}, X, np.arange(24.0), SURGEONS, TRIALS,
                      "LOUO", ev.TUNING_SCORE["grs"])
    assert len(Spy.log) == 6 * (2 * 5 + 1)
    assert all(train.isdisjoint(test) for train, test in Spy.log)
    # In each outer fold, the outer test surgeon is absent from all inner fits.
    for k in range(6):
        fold = Spy.log[11 * k: 11 * (k + 1)]
        held_out = fold[-1][1]
        assert all(held_out.isdisjoint(tr | te) for tr, te in fold[:-1])


def test_surgeon_identity_signal_helps_loso_only():
    """Features that only identify the surgeon look predictive under LOSO."""
    rng = np.random.default_rng(1)
    X = np.repeat(np.eye(6), 4, axis=0) + rng.normal(0, 0.01, (24, 6))
    y = np.repeat([10.0, 25, 12, 28, 15, 22], 4)
    est, grid = ev.models("grs")["Ridge"]
    run = lambda s: ev.mae(y, ev.nested_predict(est, grid, X, y, SURGEONS, TRIALS, s,
                                                ev.TUNING_SCORE["grs"]))
    assert run("LOSO") < 0.75 * run("LOUO")


def test_bootstrap_resamples_whole_surgeons_and_is_reproducible():
    a = ev.surgeon_resamples(SURGEONS, n_boot=20)
    b = ev.surgeon_resamples(SURGEONS, n_boot=20)
    for i, j in zip(a, b):
        assert np.array_equal(i, j)
        counts = np.bincount(i, minlength=24).reshape(6, 4)
        assert (counts == counts[:, :1]).all() and counts[:, 0].sum() == 6


def test_level_metrics_ignore_absent_classes():
    y = np.array(["N", "N", "E", "E"])
    p = np.array(["N", "I", "E", "E"])
    assert ev.balanced_accuracy(y, p) == pytest.approx(0.75)
    assert ev.macro_f1(y, p) == pytest.approx((2 / 3 + 1) / 2)
