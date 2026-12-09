import numpy as np

from pnplo.metrics import bootstrap_ci, mcnemar, summarize


def test_summarize_counts_false_pedestrians():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    p = np.array([1, 1, 0, 1, 0, 0, 0])
    s = summarize(y, p)
    assert s["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 3}
    assert s["false_pedestrian_rate"] == 1 / 4
    assert s["miss_rate"] == 1 / 3
    assert np.isclose(s["accuracy"], 5 / 7)
    assert np.isclose(s["balanced_accuracy"], (2 / 3 + 3 / 4) / 2)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.8, y, 1 - y)
    lo, hi = bootstrap_ci(y, p, n_boot=500)
    acc = np.mean(p == y)
    assert lo < acc < hi and hi - lo < 0.15


def test_mcnemar_identical_models():
    y = np.array([0, 1, 0, 1])
    assert mcnemar(y, y, y)["p_value"] == 1.0


def test_mcnemar_detects_one_sided_disagreement():
    y = np.ones(40, int)
    a = np.ones(40, int)
    b = np.r_[np.zeros(20, int), np.ones(20, int)]
    r = mcnemar(y, a, b)
    assert r["only_a_correct"] == 20 and r["only_b_correct"] == 0
    assert r["p_value"] < 1e-4
