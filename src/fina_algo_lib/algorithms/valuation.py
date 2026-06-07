"""Valuation algorithms for corporate finance."""

from __future__ import annotations


def npv(rate: float, cashflows: list[float]) -> float:
    if rate <= -1:
        raise ValueError("rate must be > -1")
    return sum(cf / ((1 + rate) ** t) for t, cf in enumerate(cashflows))


def dcf_valuation(
    free_cashflows: list[float],
    discount_rate: float,
    terminal_growth: float,
) -> float:
    if discount_rate <= terminal_growth:
        raise ValueError("discount_rate must be greater than terminal_growth")
    pv = npv(discount_rate, [0.0] + free_cashflows)
    terminal_cf = free_cashflows[-1] * (1 + terminal_growth)
    terminal_value = terminal_cf / (discount_rate - terminal_growth)
    terminal_pv = terminal_value / ((1 + discount_rate) ** len(free_cashflows))
    return pv + terminal_pv


def wacc(
    market_value_equity: float,
    market_value_debt: float,
    cost_of_equity: float,
    cost_of_debt: float,
    tax_rate: float,
) -> float:
    total = market_value_equity + market_value_debt
    if total <= 0:
        raise ValueError("total capital must be positive")
    we = market_value_equity / total
    wd = market_value_debt / total
    return we * cost_of_equity + wd * cost_of_debt * (1 - tax_rate)


def sensitivity_1d(base_value: float, shocks: list[float]) -> list[float]:
    return [base_value * (1 + s) for s in shocks]


def scenario_analysis(
    base_case: dict[str, float], scenarios: dict[str, dict[str, float]]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, overrides in scenarios.items():
        merged = dict(base_case)
        merged.update(overrides)
        revenue = merged.get("revenue", 0.0)
        margin = merged.get("margin", 0.0)
        out[name] = revenue * margin
    return out