from fina_algo_lib.algorithms.stats import (
    cagr,
    irr,
    linregress,
    mean_std,
    optimize_newton,
    polyfit_degree1,
    z_scores,
)


def test_mean_std():
    mean, std = mean_std([1, 2, 3, 4])
    assert mean == 2.5
    assert round(std, 6) == 1.118034


def test_linregress_polyfit():
    slope, intercept = linregress([1, 2, 3], [2, 4, 6])
    assert slope == 2
    assert intercept == 0
    slope2, _ = polyfit_degree1([1, 2, 3], [2, 4, 6])
    assert slope2 == 2


def test_optimize_newton():
    root = optimize_newton(lambda x: x * x - 4, lambda x: 2 * x, 3.0)
    assert round(root, 6) == 2.0


def test_cagr_irr_zscore():
    assert round(cagr(100, 121, 2), 6) == 0.1
    r = irr([-1000, 600, 600])
    assert 0.13 < r < 0.14
    z = z_scores([10, 10, 10])
    assert z == [0.0, 0.0, 0.0]