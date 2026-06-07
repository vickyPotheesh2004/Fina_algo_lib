"""G04 Strings, Graph, General algorithms."""

from __future__ import annotations

from collections import Counter


def fuzzy_ratio(a: str, b: str) -> float:
    """Rule G04.fuzzy_match: normalized Levenshtein similarity [0,1]."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    dist = dp[m][n]
    return 1.0 - dist / max(m, n)


def sort_search_dedup(values: list[int], target: int) -> tuple[list[int], bool]:
    """Rule G04.sort_search: dedup + sorted + binary-search."""
    uniq = sorted(set(values))
    lo, hi = 0, len(uniq) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if uniq[mid] == target:
            return uniq, True
        if uniq[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return uniq, False


def benford_distribution(numbers: list[int]) -> dict[int, float]:
    """Rule G04.benford: first-digit empirical distribution."""
    leads = [int(str(abs(n))[0]) for n in numbers if n != 0]
    c = Counter(leads)
    total = sum(c.values())
    if total == 0:
        return {d: 0.0 for d in range(1, 10)}
    return {d: c.get(d, 0) / total for d in range(1, 10)}


def moving_average(values: list[float], window: int) -> list[float]:
    """Rule G04.moving_avg: trailing simple moving average."""
    if window <= 0 or window > len(values):
        raise ValueError("window must be in range [1, len(values)]")
    return [sum(values[i - window : i]) / window for i in range(window, len(values) + 1)]


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Rule G04.jaccard: set overlap similarity."""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)