import numpy as np
import pytest

from jigsaws.data import DATA_DIR, TASKS, load_meta
from jigsaws.splits import loso_splits, louo_splits


def synthetic():
    """8 surgeons x 5 trials with two trials missing, like the real data."""
    pairs = [(s, k) for s in "BCDEFGHI" for k in range(1, 6)]
    pairs = [p for p in pairs if p not in {("H", 2), ("B", 5)}]
    surgeons, numbers = zip(*pairs)
    return np.array(surgeons), np.array(numbers)


def real(task):
    if not (DATA_DIR / task).is_dir():
        pytest.skip("JIGSAWS data not available")
    meta = load_meta(tasks=[task])
    return meta["surgeon"].to_numpy(), meta["trial_number"].to_numpy()


@pytest.fixture(params=["synthetic", *TASKS])
def groups(request):
    return synthetic() if request.param == "synthetic" else real(request.param)


def test_louo_never_shares_a_surgeon(groups):
    surgeons, _ = groups
    folds = list(louo_splits(surgeons))
    assert len(folds) == len(set(surgeons))
    for train, test in folds:
        assert set(surgeons[train]).isdisjoint(surgeons[test])
        assert len(set(surgeons[test])) == 1


@pytest.mark.parametrize("scheme", ["louo", "loso"])
def test_every_trial_is_tested_exactly_once(groups, scheme):
    surgeons, numbers = groups
    folds = list(louo_splits(surgeons) if scheme == "louo" else loso_splits(numbers))
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested) == list(range(len(surgeons)))
    for train, test in folds:
        assert sorted(np.concatenate([train, test])) == list(range(len(surgeons)))


def test_loso_leaks_surgeons(groups):
    """Documents the leak: under LOSO every tested surgeon is also in train."""
    surgeons, numbers = groups
    for train, test in loso_splits(numbers):
        assert set(surgeons[test]) <= set(surgeons[train])
