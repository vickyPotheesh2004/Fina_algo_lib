"""G03 Statistics & Numeric algorithms."""

from __future__ import annotations

import math
from collections.abc import Callable


def mean_std(values: list[float]) -> tuple[float, float]:
    """Rule G03.mean_std: population mean/std."""
    if not values:
        raise ValueError("values must be non-empty")
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)


def linregress(x: list[float], y: list[float]) -> tuple[float, float]:
    """Rule G03.linregress: slope/intercept via OLS closed form."""
    if len(x) != len(y) or not x:
        raise ValueError("x and y must be non-empty and same length")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    denom = sum((xi - mx) ** 2 for xi in x)
    if denom == 0:
        raise ValueError("x variance cannot be zero")
    slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / denom
    intercept = my - slope * mx
    return slope, intercept


def polyfit_degree1(x: list[float], y: list[float]) -> tuple[float, float]:
    """Rule G03.polyfit: degree-1 fit alias."""
    return linregress(x, y)


def optimize_newton(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    *,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Rule G03.optimize: Newton root solver."""
    x = x0
    for _ in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x
        dfx = df(x)
        if dfx == 0:
            raise ZeroDivisionError("derivative is zero")
        x -= fx / dfx
    raise RuntimeError("newton method did not converge")


def cagr(start_value: float, end_value: float, periods: int) -> float:
    """Rule G03.cagr: compound annual growth rate."""
    if start_value <= 0 or end_value <= 0 or periods <= 0:
        raise ValueError("start/end must be >0 and periods must be >0")
    return float((end_value / start_value) ** (1 / periods) - 1)


def irr(cashflows: list[float], *, guess: float = 0.1) -> float:
    """Rule G03.irr: internal rate of return via Newton iterations."""
    if len(cashflows) < 2:
        raise ValueError("need at least 2 cashflows")

    def npv(rate: float) -> float:
        return sum(cf / ((1 + rate) ** t) for t, cf in enumerate(cashflows))

    def d_npv(rate: float) -> float:
        return sum(
            -t * cf / ((1 + rate) ** (t + 1))
            for t, cf in enumerate(cashflows)
            if t > 0
        )

    return float(optimize_newton(npv, d_npv, guess, tol=1e-9, max_iter=200))


def z_scores(values: list[float]) -> list[float]:
    """Rule G03.zscore: standardized z-scores."""
    mean, std = mean_std(values)
    if std == 0:
        return [0.0 for _ in values]
    return [(v - mean) / std for v in values]