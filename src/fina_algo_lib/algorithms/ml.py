"""G02 ML & Attribution algorithms."""

from __future__ import annotations


def kmeans_1d(values: list[float], k: int, *, max_iter: int = 100) -> tuple[list[float], list[int]]:
    """Rule G02.kmeans: simple 1D k-means clustering."""
    if k <= 0 or k > len(values):
        raise ValueError("k must be in range [1, len(values)]")
    centroids = sorted(values)[:k]
    labels = [0] * len(values)
    for _ in range(max_iter):
        new_labels = [min(range(k), key=lambda c: abs(v - centroids[c])) for v in values]
        if new_labels == labels:
            break
        labels = new_labels
        for ci in range(k):
            members = [v for v, li in zip(values, labels) if li == ci]
            if members:
                centroids[ci] = sum(members) / len(members)
    return centroids, labels


def shap_linear_contribution(
    weights: list[float], features: list[float], baseline: float = 0.0
) -> list[float]:
    """Rule G02.shap: linear-model contribution approximation."""
    if len(weights) != len(features):
        raise ValueError("weights/features size mismatch")
    return [w * x + baseline / len(weights) for w, x in zip(weights, features)]


def xgboost_stub_score(features: dict[str, float], thresholds: dict[str, float]) -> float:
    """Rule G02.xgboost: branch-score proxy for arbiter style gating."""
    score = 0.0
    for name, threshold in thresholds.items():
        score += 1.0 if features.get(name, 0.0) >= threshold else -1.0
    return score


def weighted_ensemble(scores: dict[str, float], weights: dict[str, float]) -> float:
    """Rule G02.ensemble: weighted model score aggregation."""
    if not scores:
        raise ValueError("scores cannot be empty")
    weighted_sum = 0.0
    weight_total = 0.0
    for name, score in scores.items():
        w = weights.get(name, 1.0)
        weighted_sum += score * w
        weight_total += w
    if weight_total == 0:
        raise ValueError("weight total cannot be zero")
    return weighted_sum / weight_total