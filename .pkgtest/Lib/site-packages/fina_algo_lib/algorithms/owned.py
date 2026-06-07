"""G05 custom algorithms owned by specific logic/rule families."""

from __future__ import annotations


def cell_scoring_resolver(candidates: list[dict[str, float]]) -> dict[str, float]:
    """Rule G05.cell_scoring: pick highest weighted candidate cell."""
    if not candidates:
        raise ValueError("candidates cannot be empty")
    return max(candidates, key=lambda c: (c.get("score", 0.0), c.get("confidence", 0.0)))


def header_row_detection(table_rows: list[list[str]]) -> int:
    """Rule G05.header_detect: row with highest alpha-token density as header."""
    if not table_rows:
        raise ValueError("table_rows cannot be empty")

    def density(row: list[str]) -> float:
        cells = [c for c in row if c]
        if not cells:
            return 0.0
        alpha = sum(1 for c in cells if any(ch.isalpha() for ch in c))
        return alpha / len(cells)

    return max(range(len(table_rows)), key=lambda i: density(table_rows[i]))


def cell_clustering(
    points: list[tuple[float, float]], threshold: float = 1.0
) -> list[list[tuple[float, float]]]:
    """Rule G05.cell_cluster: greedy distance-threshold clustering."""
    clusters: list[list[tuple[float, float]]] = []
    for p in points:
        placed = False
        for cluster in clusters:
            if any(
                abs(p[0] - q[0]) <= threshold and abs(p[1] - q[1]) <= threshold
                for q in cluster
            ):
                cluster.append(p)
                placed = True
                break
        if not placed:
            clusters.append([p])
    return clusters


def anti_pattern_reject(text: str, decoys: list[str]) -> bool:
    """Rule G05.anti_pattern: reject text if decoy signature found."""
    t = text.lower()
    return any(d.lower() in t for d in decoys)


def cross_check_agreement(outputs: list[float], tolerance: float = 1e-6) -> bool:
    """Rule G05.cross_check: all outputs agree within tolerance."""
    if not outputs:
        return False
    baseline = outputs[0]
    return all(abs(o - baseline) <= tolerance for o in outputs[1:])


def question_taxonomy_classifier(question: str) -> str:
    """Rule G05.question_classify: lightweight financial question routing."""
    q = question.lower()
    if any(k in q for k in ["wacc", "dcf", "irr", "ytm"]):
        return "valuation"
    if any(k in q for k in ["ratio", "margin", "roe", "roa"]):
        return "ratio_analysis"
    if any(k in q for k in ["trend", "growth", "forecast"]):
        return "time_series"
    return "general"