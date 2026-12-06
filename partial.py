"""Predicting with missing inputs.

Farmers rarely have all seven measurements (a lab potassium test costs money). For a
Gaussian Naive Bayes model, missing features can be handled *exactly*: features are
conditionally independent given the class, so marginalising a feature out just means
dropping its likelihood term. For any other model we fall back to mean imputation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from noise_aug import NoiseAugmentedClassifier


def find_gnb(model):
    """Return the underlying GaussianNB (unwrapping noise augmentation), else None."""
    if isinstance(model, NoiseAugmentedClassifier):
        model = model.estimator_
    return model if isinstance(model, GaussianNB) else None


def nb_proba_partial(gnb: GaussianNB, X) -> np.ndarray:
    """Class probabilities from observed features only (NaN = not measured)."""
    X = np.asarray(X, dtype=float)
    observed = ~np.isnan(X)
    Xf = np.where(observed, X, 0.0)
    theta, var = gnb.theta_, gnb.var_  # (classes, features)
    ll = -0.5 * (
        np.log(2 * np.pi * var)[None, :, :] + (Xf[:, None, :] - theta[None, :, :]) ** 2 / var[None, :, :]
    )
    ll = (ll * observed[:, None, :]).sum(axis=2) + np.log(gnb.class_prior_)[None, :]
    ll -= ll.max(axis=1, keepdims=True)
    p = np.exp(ll)
    return p / p.sum(axis=1, keepdims=True)


def proba_with_missing(model, X, feature_means) -> np.ndarray:
    """predict_proba that tolerates NaN inputs."""
    X = pd.DataFrame(X)
    if not X.isna().values.any():
        return model.predict_proba(X)
    gnb = find_gnb(model)
    if gnb is not None:
        return nb_proba_partial(gnb, X.values)
    return model.predict_proba(X.fillna(pd.Series(feature_means)))


def random_mask(X, k: int, rng) -> pd.DataFrame:
    """Set k random features per row to NaN."""
    X = pd.DataFrame(X).copy()
    if k <= 0:
        return X
    vals = X.values.astype(float)
    idx = rng.random(vals.shape).argsort(axis=1)[:, :k]
    np.put_along_axis(vals, idx, np.nan, axis=1)
    return pd.DataFrame(vals, columns=X.columns, index=X.index)
