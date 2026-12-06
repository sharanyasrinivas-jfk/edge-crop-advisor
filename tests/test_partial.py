import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from noise_aug import NoiseAugmentedClassifier
from partial import find_gnb, nb_proba_partial, proba_with_missing, random_mask


def toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        np.vstack([rng.normal(0, 1, (80, 4)), rng.normal(3, 1, (80, 4))]), columns=list("abcd")
    )
    return X, np.array(["x"] * 80 + ["y"] * 80)


def test_no_missing_equals_sklearn():
    X, y = toy()
    g = GaussianNB().fit(X, y)
    assert np.allclose(nb_proba_partial(g, X.values), g.predict_proba(X))


def test_marginalising_equals_fitting_on_remaining_features():
    # Exact marginalisation: dropping features == a model that never saw them.
    X, y = toy()
    full = GaussianNB().fit(X, y)
    sub = GaussianNB().fit(X[["a", "c"]], y)
    Xm = X.copy()
    Xm[["b", "d"]] = np.nan
    assert np.allclose(nb_proba_partial(full, Xm.values), sub.predict_proba(X[["a", "c"]]))


def test_unwrap_and_fallback():
    X, y = toy()
    aug = NoiseAugmentedClassifier(GaussianNB()).fit(X, y)
    assert find_gnb(aug) is aug.estimator_
    Xm = X.copy()
    Xm.iloc[0, 1] = np.nan
    p = proba_with_missing(aug, Xm, X.mean().to_dict())
    assert p.shape == (len(X), 2) and np.allclose(p.sum(1), 1)

    from sklearn.ensemble import RandomForestClassifier

    rf = RandomForestClassifier(20, random_state=0).fit(X, y)
    assert find_gnb(rf) is None
    p = proba_with_missing(rf, Xm, X.mean().to_dict())  # mean-imputation fallback
    assert np.allclose(p.sum(1), 1)


def test_random_mask_counts():
    X, _ = toy()
    m = random_mask(X, 2, np.random.default_rng(1))
    assert (m.isna().sum(axis=1) == 2).all() and not X.isna().any().any()
    assert (random_mask(X, 0, np.random.default_rng(1)).isna().sum().sum()) == 0
