"""Time-series and anomaly algorithms."""

from __future__ import annotations

from .stats import mean_std, z_scores


def exponential_smoothing(values: list[float], alpha: float = 0.2) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1 - alpha) * out[-1])
    return out


def trend_slope(values: list[float]) -> float:
    x = list(range(1, len(values) + 1))
    mx = sum(x) / len(x)
    my = sum(values) / len(values)
    denom = sum((xi - mx) ** 2 for xi in x)
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, values)) / denom


def outlier_iqr(values: list[float]) -> list[int]:
    s = sorted(values)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return [i for i, v in enumerate(values) if v < low or v > high]


def anomaly_zscore(values: list[float], threshold: float = 3.0) -> list[int]:
    z = z_scores(values)
    return [i for i, zi in enumerate(z) if abs(zi) >= threshold]


def corr_cov_matrix(
    series: dict[str, list[float]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    keys = list(series.keys())
    means = {k: sum(series[k]) / len(series[k]) for k in keys}
    cov: dict[str, dict[str, float]] = {k: {} for k in keys}
    corr: dict[str, dict[str, float]] = {k: {} for k in keys}
    stds = {k: mean_std(series[k])[1] for k in keys}
    n = len(next(iter(series.values())))

    for i in keys:
        for j in keys:
            c = sum((series[i][t] - means[i]) * (series[j][t] - means[j]) for t in range(n)) / n
            cov[i][j] = c
            denom = stds[i] * stds[j]
            corr[i][j] = 0.0 if denom == 0 else c / denom
    return corr, cov