"""Fixed income algorithms."""

from __future__ import annotations

from .stats import optimize_newton


def bond_price(face: float, coupon_rate: float, ytm: float, periods: int) -> float:
    coupon = face * coupon_rate
    pv_coupons = sum(coupon / ((1 + ytm) ** t) for t in range(1, periods + 1))
    pv_face = face / ((1 + ytm) ** periods)
    return pv_coupons + pv_face


def ytm_from_price(
    price: float,
    face: float,
    coupon_rate: float,
    periods: int,
    guess: float = 0.05,
) -> float:
    def f(rate: float) -> float:
        return bond_price(face, coupon_rate, rate, periods) - price

    def df(rate: float) -> float:
        coupon = face * coupon_rate
        a = sum(-t * coupon / ((1 + rate) ** (t + 1)) for t in range(1, periods + 1))
        b = -periods * face / ((1 + rate) ** (periods + 1))
        return a + b

    return optimize_newton(f, df, guess)


def macaulay_duration(face: float, coupon_rate: float, ytm: float, periods: int) -> float:
    coupon = face * coupon_rate
    price = bond_price(face, coupon_rate, ytm, periods)
    weighted = sum(t * coupon / ((1 + ytm) ** t) for t in range(1, periods + 1))
    weighted += periods * face / ((1 + ytm) ** periods)
    return weighted / price


def modified_duration(face: float, coupon_rate: float, ytm: float, periods: int) -> float:
    return macaulay_duration(face, coupon_rate, ytm, periods) / (1 + ytm)


def convexity(face: float, coupon_rate: float, ytm: float, periods: int) -> float:
    coupon = face * coupon_rate
    price = bond_price(face, coupon_rate, ytm, periods)
    s = sum(coupon * t * (t + 1) / ((1 + ytm) ** (t + 2)) for t in range(1, periods + 1))
    s += face * periods * (periods + 1) / ((1 + ytm) ** (periods + 2))
    return s / price