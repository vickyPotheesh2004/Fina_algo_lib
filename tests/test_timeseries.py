from fina_algo_lib.algorithms.timeseries import (
    anomaly_zscore,
    corr_cov_matrix,
    exponential_smoothing,
    outlier_iqr,
    trend_slope,
)


def test_smoothing_trend():
    values = [1, 2, 3, 4]
    sm = exponential_smoothing(values, alpha=0.5)
    assert len(sm) == 4
    assert trend_slope(values) > 0


def test_outlier_anomaly_corr_cov():
    values = [10, 11, 12, 13, 100]
    assert outlier_iqr(values) == [4]
    assert anomaly_zscore(values, threshold=1.5) == [4]
    corr, cov = corr_cov_matrix({"a": [1, 2, 3], "b": [2, 4, 6]})
    assert round(corr["a"]["b"], 6) == 1.0
    assert cov["a"]["b"] > 0