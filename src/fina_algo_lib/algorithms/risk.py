"""Risk and performance algorithms."""

from __future__ import annotations

import math

from .stats import mean_std


def rolling_volatility(returns: list[float], window: int) -> list[float]:
    if window <= 1 or window > len(returns):
        raise ValueError("window must be in range [2, len(returns)]")
    out = []
    for i in range(window, len(returns) + 1):
        _, std = mean_std(returns[i - window : i])
        out.append(std)
    return out


def ewma_volatility(returns: list[float], lam: float = 0.94) -> float:
    if not returns:
        raise ValueError("returns cannot be empty")
    var = returns[0] ** 2
    for r in returns[1:]:
        var = lam * var + (1 - lam) * (r**2)
    return math.sqrt(var)


def sharpe_ratio(returns: list[float], risk_free_rate: float = 0.0) -> float:
    mean, std = mean_std(returns)
    if std == 0:
        return 0.0
    return (mean - risk_free_rate) / std


def sortino_ratio(returns: list[float], target: float = 0.0) -> float:
    downside = [min(0.0, r - target) for r in returns]
    downside_var = sum(d * d for d in downside) / len(downside)
    downside_dev = math.sqrt(downside_var)
    if downside_dev == 0:
        return 0.0
    mean = sum(returns) / len(returns)
    return (mean - target) / downside_dev


def max_drawdown(prices: list[float]) -> float:
    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        peak = max(peak, p)
        dd = (peak - p) / peak
        max_dd = max(max_dd, dd)
    return max_dd


def var_historical(returns: list[float], alpha: float = 0.95) -> float:
    s = sorted(returns)
    idx = int((1 - alpha) * len(s))
    idx = max(0, min(idx, len(s) - 1))
    return -s[idx]


def cvar_historical(returns: list[float], alpha: float = 0.95) -> float:
    s = sorted(returns)
    idx = int((1 - alpha) * len(s))
    tail = s[: max(1, idx + 1)]
    return -sum(tail) / len(tail)