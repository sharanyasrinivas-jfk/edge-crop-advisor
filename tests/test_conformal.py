import numpy as np

from conformal import conformal_threshold, evaluate_sets, prediction_set


def test_threshold_is_finite_sample_quantile():
    scores = np.arange(1, 101) / 100  # 0.01 .. 1.00
    assert conformal_threshold(scores, alpha=0.1) == 0.91  # ceil(101*0.9)=91st value


def test_prediction_set_ordering_and_nonempty():
    classes = np.array(["a", "b", "c"])
    s = prediction_set(np.array([0.2, 0.7, 0.1]), classes, q=0.5)
    assert [c for c, _ in s] == ["b"]
    s = prediction_set(np.array([0.2, 0.7, 0.1]), classes, q=0.85)
    assert [c for c, _ in s] == ["b", "a"]
    # even q=0 keeps the top class
    assert [c for c, _ in prediction_set(np.array([0.2, 0.7, 0.1]), classes, q=0.0)] == ["b"]


def test_coverage_guarantee_on_synthetic_data():
    rng = np.random.default_rng(0)
    k, n = 5, 4000
    logits = rng.normal(size=(n, k))
    y = np.array([rng.choice(k, p=np.exp(l) / np.exp(l).sum()) for l in logits])
    proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)  # calibrated by construction
    classes = list(range(k))
    cal, test = slice(0, 2000), slice(2000, None)
    scores = 1 - proba[cal][np.arange(2000), y[cal]]
    q = conformal_threshold(scores, 0.1)
    res = evaluate_sets(proba[test], y[test], classes, q)
    assert 0.87 <= res["coverage"] <= 0.95
