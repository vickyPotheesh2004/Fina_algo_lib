"""Optimization algorithms."""

from __future__ import annotations


def projected_gradient_descent(
    weights: list[float], gradients: list[float], lr: float = 0.01
) -> list[float]:
    if len(weights) != len(gradients):
        raise ValueError("weights/gradients length mismatch")
    updated = [max(0.0, w - lr * g) for w, g in zip(weights, gradients)]
    s = sum(updated)
    if s == 0:
        return [1 / len(updated) for _ in updated]
    return [w / s for w in updated]


def mean_variance_score(
    expected_return: float,
    variance: float,
    risk_aversion: float = 1.0,
) -> float:
    return expected_return - risk_aversion * variance


def risk_parity_weights(vols: list[float]) -> list[float]:
    inv = [1 / v if v > 0 else 0.0 for v in vols]
    s = sum(inv)
    if s == 0:
        raise ValueError("all vols are zero")
    return [v / s for v in inv]