"""Split/cross-conformal prediction sets.

Instead of a single "best crop", return the set of crops that are plausible while
keeping a target coverage (e.g. 90%): the true crop is inside the set about 90% of
the time, as long as inputs resemble the data used for calibration.

Nonconformity score of a sample = 1 - P(true class). The threshold q is the
ceil((n+1)(1-alpha))/n quantile of calibration scores; the prediction set for a new
input is every class whose score 1 - P(class) is <= q.

Calibration scores come from out-of-fold predictions, so no sample is scored by a
model that saw it during training.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from noise_aug import add_noise
from partial import proba_with_missing, random_mask


def conformal_threshold(scores, alpha: float = 0.1) -> float:
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(scores[min(k, n) - 1])


def prediction_set(proba, classes, q: float) -> list[tuple[str, float]]:
    """Classes with 1 - p <= q, most likely first. Never empty (top-1 is always kept)."""
    order = np.argsort(proba)[::-1]
    chosen = [(str(classes[i]), float(proba[i])) for i in order if 1 - proba[i] <= q]
    return chosen or [(str(classes[order[0]]), float(proba[order[0]]))]


def oof_true_class_scores(estimator, X, y, settings, feat_std, feature_means, seed=42, n_splits=5):
    """Out-of-fold nonconformity scores for each (noise_level, n_missing) setting.

    Validation rows are optionally corrupted with Gaussian noise (level > 0) and then
    have `n_missing` random features removed, so thresholds can be calibrated per
    condition (a Mondrian / group-conditional split: coverage holds within each group).
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    out = {st: [] for st in settings}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in cv.split(X, y):
        m = clone(estimator).fit(X.iloc[tr], y[tr])
        idx = {c: i for i, c in enumerate(m.classes_)}
        true_idx = np.array([idx[c] for c in y[va]])
        for lv, k in settings:
            Xv = X.iloc[va] if lv == 0 else add_noise(X.iloc[va], lv, feat_std, rng)
            Xv = random_mask(Xv, k, rng)
            p = proba_with_missing(m, Xv, feature_means)
            out[(lv, k)].append(1 - p[np.arange(len(va)), true_idx])
    return {st: np.concatenate(v) for st, v in out.items()}


def evaluate_sets(proba, y_true, classes, q: float) -> dict:
    """Empirical coverage and mean set size on labelled data."""
    classes = [str(c) for c in classes]
    covered, sizes = [], []
    for p, t in zip(proba, np.asarray(y_true)):
        s = {c for c, _ in prediction_set(p, classes, q)}
        covered.append(str(t) in s)
        sizes.append(len(s))
    return {"coverage": float(np.mean(covered)), "mean_set_size": float(np.mean(sizes))}
