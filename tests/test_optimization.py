from fina_algo_lib.algorithms.optimization import (
    mean_variance_score,
    projected_gradient_descent,
    risk_parity_weights,
)


def test_pgd_and_risk_parity():
    w = projected_gradient_descent([0.4, 0.6], [0.1, -0.2], lr=0.1)
    assert abs(sum(w) - 1.0) < 1e-9
    rp = risk_parity_weights([0.2, 0.1])
    assert round(sum(rp), 6) == 1.0
    assert rp[1] > rp[0]


def test_mean_variance_score():
    assert round(mean_variance_score(0.12, 0.04, 2.0), 6) == 0.04