"""Noise-aware training utilities.

Real soil/weather sensors are noisy, but the Kaggle dataset is clean, so models fit
on it degrade fast on realistic readings. `NoiseAugmentedClassifier` fixes this by
training on the original data plus noisy copies of it.

Because augmentation happens inside `fit`, it composes correctly with
cross-validation: only the training folds are augmented, validation folds stay clean.

This module is imported by both train.py and app.py (joblib needs it to unpickle).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class NoiseAugmentedClassifier(ClassifierMixin, BaseEstimator):
    """Fit `estimator` on X plus `copies` Gaussian-noised copies of X per noise level.

    Noise std for each feature = level * that feature's std in the training data.
    """

    def __init__(self, estimator, levels=(0.25, 0.5), copies=2, random_state=0):
        self.estimator = estimator
        self.levels = levels
        self.copies = copies
        self.random_state = random_state

    def fit(self, X, y):
        cols = getattr(X, "columns", None)
        Xa = np.asarray(X, dtype=float)
        ya = np.asarray(y)
        sd = Xa.std(axis=0, ddof=1)
        rng = np.random.default_rng(self.random_state)
        xs, ys = [Xa], [ya]
        for level in self.levels:
            for _ in range(self.copies):
                xs.append(Xa + rng.normal(size=Xa.shape) * sd * level)
                ys.append(ya)
        Xf = np.vstack(xs)
        if cols is not None:
            Xf = pd.DataFrame(Xf, columns=cols)
        self.estimator_ = clone(self.estimator).fit(Xf, np.concatenate(ys))
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def add_noise(X, level: float, std, rng) -> pd.DataFrame:
    """Return a noisy copy of X (DataFrame) with noise std = level * std per feature."""
    X = pd.DataFrame(X)
    return pd.DataFrame(
        X.values + rng.normal(size=X.shape) * (np.asarray(std) * level), columns=X.columns
    )


def noisy_accuracy_scorer(levels=(0.25, 0.5), draws=3, seed=0):
    """sklearn-style scorer: mean accuracy on validation data corrupted by noise."""

    def scorer(estimator, X, y):
        std = pd.DataFrame(X).std().values
        rng = np.random.default_rng(seed)
        accs = [
            (estimator.predict(add_noise(X, lv, std, rng)) == np.asarray(y)).mean()
            for lv in levels
            for _ in range(draws)
        ]
        return float(np.mean(accs))

    return scorer
