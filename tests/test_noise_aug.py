import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB

from noise_aug import NoiseAugmentedClassifier, add_noise, noisy_accuracy_scorer


def toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        np.vstack([rng.normal(0, 1, (60, 3)), rng.normal(4, 1, (60, 3))]), columns=list("abc")
    )
    return X, np.array(["x"] * 60 + ["y"] * 60)


def test_fit_predict_and_classes():
    X, y = toy()
    m = NoiseAugmentedClassifier(GaussianNB()).fit(X, y)
    assert list(m.classes_) == ["x", "y"]
    assert (m.predict(X) == y).mean() > 0.95
    assert np.allclose(m.predict_proba(X).sum(1), 1)


def test_training_set_is_augmented():
    X, y = toy()
    seen = {}

    class Spy(GaussianNB):
        def fit(self, X, y):
            seen["n"] = len(X)
            return super().fit(X, y)

    NoiseAugmentedClassifier(Spy(), levels=(0.1, 0.5), copies=2).fit(X, y)
    assert seen["n"] == len(X) * (1 + 2 * 2)


def test_deterministic_and_clonable():
    X, y = toy()
    a = NoiseAugmentedClassifier(GaussianNB(), random_state=3).fit(X, y)
    b = clone(a).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))


def test_add_noise_scales_with_level():
    X, _ = toy()
    std = X.std().values
    rng = np.random.default_rng(1)
    d_small = (add_noise(X, 0.1, std, rng) - X).abs().mean().mean()
    d_big = (add_noise(X, 1.0, std, rng) - X).abs().mean().mean()
    assert d_big > 5 * d_small
    assert (add_noise(X, 0.0, std, rng) == X).all().all()


def test_noisy_scorer_in_unit_interval():
    X, y = toy()
    m = GaussianNB().fit(X, y)
    assert 0.5 <= noisy_accuracy_scorer()(m, X, y) <= 1.0
