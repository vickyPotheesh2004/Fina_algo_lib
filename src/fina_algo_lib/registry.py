"""Registry for PDR-aligned algo library with concrete implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

from .algorithms.fixed_income import (
    bond_price,
    convexity,
    macaulay_duration,
    modified_duration,
    ytm_from_price,
)
from .algorithms.general import (
    benford_distribution,
    fuzzy_ratio,
    jaccard_similarity,
    moving_average,
    sort_search_dedup,
)
from .algorithms.ml import (
    kmeans_1d,
    shap_linear_contribution,
    weighted_ensemble,
    xgboost_stub_score,
)
from .algorithms.optimization import (
    mean_variance_score,
    projected_gradient_descent,
    risk_parity_weights,
)
from .algorithms.owned import (
    anti_pattern_reject,
    cell_clustering,
    cell_scoring_resolver,
    cross_check_agreement,
    header_row_detection,
    question_taxonomy_classifier,
)
from .algorithms.retrieval import (
    bm25_score,
    cosine_similarity,
    cross_encoder_overlap_score,
    rrf_fuse,
)
from .algorithms.risk import (
    cvar_historical,
    ewma_volatility,
    max_drawdown,
    rolling_volatility,
    sharpe_ratio,
    sortino_ratio,
    var_historical,
)
from .algorithms.stats import (
    cagr,
    irr,
    linregress,
    mean_std,
    optimize_newton,
    polyfit_degree1,
    z_scores,
)
from .algorithms.timeseries import (
    anomaly_zscore,
    corr_cov_matrix,
    exponential_smoothing,
    outlier_iqr,
    trend_slope,
)
from .algorithms.valuation import dcf_valuation, npv, scenario_analysis, sensitivity_1d, wacc

AlgorithmFn = Callable[..., object]


class DomainEntry(TypedDict):
    title: str
    algos: dict[str, AlgorithmFn]


DOMAINS: dict[str, DomainEntry] = {
    "G01_retrieval": {
        "title": "Retrieval & Ranking",
        "algos": {
            "bm25": bm25_score,
            "rrf": rrf_fuse,
            "cosine_sim": cosine_similarity,
            "cross_encoder": cross_encoder_overlap_score,
        },
    },
    "G02_ml": {
        "title": "ML & Attribution",
        "algos": {
            "kmeans": kmeans_1d,
            "shap": shap_linear_contribution,
            "xgboost": xgboost_stub_score,
            "ensemble": weighted_ensemble,
        },
    },
    "G03_stats": {
        "title": "Statistics & Numeric",
        "algos": {
            "mean_std": mean_std,
            "linregress": linregress,
            "polyfit": polyfit_degree1,
            "optimize": optimize_newton,
            "cagr": cagr,
            "irr": irr,
            "zscore": z_scores,
        },
    },
    "G04_general": {
        "title": "Strings, Graph, General",
        "algos": {
            "fuzzy_match": fuzzy_ratio,
            "sort_search": sort_search_dedup,
            "benford": benford_distribution,
            "moving_avg": moving_average,
            "jaccard": jaccard_similarity,
        },
    },
    "G05_owned_elsewhere": {
        "title": "Custom Algos",
        "algos": {
            "cell_scoring": cell_scoring_resolver,
            "header_detect": header_row_detection,
            "cell_cluster": cell_clustering,
            "anti_pattern": anti_pattern_reject,
            "cross_check": cross_check_agreement,
            "question_classify": question_taxonomy_classifier,
        },
    },
    "G06_valuation": {
        "title": "Valuation",
        "algos": {
            "npv": npv,
            "dcf": dcf_valuation,
            "wacc": wacc,
            "sensitivity": sensitivity_1d,
            "scenario": scenario_analysis,
        },
    },
    "G07_fixed_income": {
        "title": "Fixed Income",
        "algos": {
            "bond_price": bond_price,
            "ytm": ytm_from_price,
            "duration": macaulay_duration,
            "mod_duration": modified_duration,
            "convexity": convexity,
        },
    },
    "G08_risk": {
        "title": "Risk & Performance",
        "algos": {
            "rolling_vol": rolling_volatility,
            "ewma_vol": ewma_volatility,
            "sharpe": sharpe_ratio,
            "sortino": sortino_ratio,
            "max_drawdown": max_drawdown,
            "var": var_historical,
            "cvar": cvar_historical,
        },
    },
    "G09_timeseries": {
        "title": "Time Series & Anomaly",
        "algos": {
            "exp_smoothing": exponential_smoothing,
            "trend_slope": trend_slope,
            "outlier_iqr": outlier_iqr,
            "anomaly_z": anomaly_zscore,
            "corr_cov": corr_cov_matrix,
        },
    },
    "G10_optimization": {
        "title": "Optimization",
        "algos": {
            "pgd": projected_gradient_descent,
            "mean_variance": mean_variance_score,
            "risk_parity": risk_parity_weights,
        },
    },
}


def all_algos() -> dict[str, AlgorithmFn]:
    out: dict[str, AlgorithmFn] = {}
    for domain in DOMAINS.values():
        out.update(domain["algos"])
    return out


def get_algorithm(name: str) -> AlgorithmFn:
    algos = all_algos()
    if name not in algos:
        raise KeyError(f"Unknown algorithm: {name}")
    return algos[name]


def count_summary() -> dict[str, int]:
    return {name: len(meta["algos"]) for name, meta in DOMAINS.items()}