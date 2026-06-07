from fina_algo_lib.algorithms.ml import (
    kmeans_1d,
    shap_linear_contribution,
    weighted_ensemble,
    xgboost_stub_score,
)


def test_kmeans_1d_clusters():
    centroids, labels = kmeans_1d([1.0, 1.2, 9.0, 9.2], 2)
    assert len(centroids) == 2
    assert len(labels) == 4


def test_shap_linear_contribution():
    out = shap_linear_contribution([2.0, 3.0], [1.5, 2.0])
    assert out == [3.0, 6.0]


def test_xgboost_stub_score():
    score = xgboost_stub_score({"a": 5, "b": 1}, {"a": 4, "b": 2})
    assert score == 0.0


def test_weighted_ensemble():
    out = weighted_ensemble({"m1": 0.8, "m2": 0.4}, {"m1": 2.0, "m2": 1.0})
    assert round(out, 6) == round((0.8 * 2 + 0.4) / 3, 6)