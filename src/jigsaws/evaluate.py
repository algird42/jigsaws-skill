"""Nested cross-validation and surgeon-level bootstrap.

Outer loop: LOUO or LOSO. Inner loop (hyperparameters): always LOUO over the
surgeons present in the outer training set. Scaling is part of the pipeline,
so it is refitted on every training fold, inner and outer.
"""
import warnings

import numpy as np
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, recall_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .splits import loso_splits, louo_splits

SEED = 0
N_BOOT = 2000


# --- metrics ---------------------------------------------------------------

def spearman(y, p):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        return float(spearmanr(y, p).statistic)


def mae(y, p):
    return float(mean_absolute_error(y, p))


# Both classification metrics average over the classes present in y_true, so
# they stay defined in bootstrap resamples where a class has no surgeon.
def balanced_accuracy(y, p):
    return float(recall_score(y, p, labels=np.unique(y), average="macro", zero_division=0))


def macro_f1(y, p):
    return float(f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0))


METRICS = {
    "grs": {"spearman": spearman, "mae": mae},
    "level": {"balanced_accuracy": balanced_accuracy, "macro_f1": macro_f1},
}
# Inner-loop criterion, higher is better.
TUNING_SCORE = {"grs": lambda y, p: -mae(y, p), "level": balanced_accuracy}


# --- models ----------------------------------------------------------------

def models(target):
    """{name: (estimator, parameter grid)}; an empty grid means no tuning."""
    if target == "grs":
        return {
            "Baseline (train mean)": (DummyRegressor(strategy="mean"), {}),
            "Ridge": (
                make_pipeline(StandardScaler(), Ridge()),
                {"ridge__alpha": np.logspace(-1, 3, 9)},
            ),
            "Gradient boosting": (
                make_pipeline(
                    StandardScaler(),
                    GradientBoostingRegressor(
                        learning_rate=0.05, subsample=0.8, min_samples_leaf=3,
                        max_features="sqrt", random_state=SEED,
                    ),
                ),
                {
                    "gradientboostingregressor__n_estimators": [50, 150],
                    "gradientboostingregressor__max_depth": [1, 2, 3],
                },
            ),
        }
    if target == "level":
        return {
            "Baseline (majority class)": (DummyClassifier(strategy="most_frequent"), {}),
            "Logistic regression": (
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(class_weight="balanced", max_iter=5000),
                ),
                # alpha = 1/C (renamed in scikit-learn 1.10). Strongest first, so
                # that ties in the tuning score go to the simpler model.
                {"logisticregression__alpha": np.logspace(3, -2, 11)},
            ),
        }
    raise ValueError(target)


# --- nested CV -------------------------------------------------------------

def cv_predict(estimator, X, y, splits):
    """Pooled out-of-fold predictions."""
    pred = np.empty(len(y), dtype=y.dtype if y.dtype.kind in "OUS" else float)
    for train, test in splits:
        pred[test] = clone(estimator).fit(X[train], y[train]).predict(X[test])
    return pred


def tune(estimator, grid, X, y, surgeons, score):
    """Pick parameters by inner LOUO, scoring the pooled inner predictions.

    Pooling matters for the level target: a held-out surgeon has a single
    level, so per-fold balanced accuracy would not be meaningful.
    """
    best, best_score = None, -np.inf
    for params in ParameterGrid(grid):
        candidate = clone(estimator).set_params(**params)
        s = score(y, cv_predict(candidate, X, y, louo_splits(surgeons)))
        if s > best_score:
            best, best_score = candidate, s
    return best


def nested_predict(estimator, grid, X, y, surgeons, trial_numbers, scheme, score):
    """Trial-level out-of-fold predictions of the whole tuning procedure."""
    outer = {"LOUO": louo_splits(surgeons), "LOSO": loso_splits(trial_numbers)}[scheme]
    pred = np.empty(len(y), dtype=y.dtype if y.dtype.kind in "OUS" else float)
    for train, test in outer:
        model = clone(estimator)
        if grid:
            model = tune(model, grid, X[train], y[train], surgeons[train], score)
        pred[test] = model.fit(X[train], y[train]).predict(X[test])
    return pred


# --- bootstrap -------------------------------------------------------------

def surgeon_resamples(surgeons, n_boot=N_BOOT, seed=SEED):
    """Trial indices of bootstrap samples drawn surgeon by surgeon.

    The same resamples are used for every model and scheme of a task, which
    makes differences between them paired.
    """
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(surgeons == s) for s in np.unique(surgeons)]
    return [
        np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        for _ in range(n_boot)
    ]


def bootstrap_values(metric, y, pred, resamples):
    return np.array([metric(y[i], pred[i]) for i in resamples])


def interval(values, level=0.95):
    """Percentile interval; undefined resamples (e.g. constant input) are skipped."""
    tail = 100 * (1 - level) / 2
    if np.isnan(values).all():
        return np.nan, np.nan
    lo, hi = np.nanpercentile(values, [tail, 100 - tail])
    return float(lo), float(hi)
