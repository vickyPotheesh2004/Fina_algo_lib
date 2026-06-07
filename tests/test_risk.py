from fina_algo_lib.algorithms.risk import (
    cvar_historical,
    ewma_volatility,
    max_drawdown,
    rolling_volatility,
    sharpe_ratio,
    sortino_ratio,
    var_historical,
)


def test_risk_metrics_core():
    returns = [0.01, -0.02, 0.015, -0.005, 0.02]
    rv = rolling_volatility(returns, 3)
    assert len(rv) == 3
    assert ewma_volatility(returns) > 0
    assert sharpe_ratio(returns) != 0
    assert sortino_ratio(returns) != 0


def test_drawdown_var_cvar():
    prices = [100, 110, 90, 120, 80]
    assert round(max_drawdown(prices), 6) == round((120 - 80) / 120, 6)
    returns = [-0.10, -0.05, 0.01, 0.02, -0.2]
    assert var_historical(returns, 0.8) >= 0
    assert cvar_historical(returns, 0.8) >= var_historical(returns, 0.8)