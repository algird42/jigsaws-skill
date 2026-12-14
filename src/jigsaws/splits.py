"""Cross-validation schemes.

LOUO (leave-one-user-out): each fold holds out every trial of one surgeon, so
the score measures generalisation to an unseen surgeon.

LOSO (leave-one-supertrial-out): fold k holds out trial number k of every
surgeon. The same surgeons are then in train and test, so a model can profit
from recognising the surgeon. It is included only to quantify that leak.
"""
import numpy as np


def _leave_one_value_out(values):
    values = np.asarray(values)
    for v in np.unique(values):
        test = values == v
        yield np.flatnonzero(~test), np.flatnonzero(test)


def louo_splits(surgeons):
    """Yield (train_idx, test_idx), one fold per surgeon."""
    yield from _leave_one_value_out(surgeons)


def loso_splits(trial_numbers):
    """Yield (train_idx, test_idx), one fold per trial number."""
    yield from _leave_one_value_out(trial_numbers)
