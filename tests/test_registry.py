from fina_algo_lib.registry import all_algos, count_summary, get_algorithm


def test_registry_counts_and_lookup():
    summary = count_summary()
    assert summary["G01_retrieval"] == 4
    assert summary["G02_ml"] == 4
    assert summary["G03_stats"] == 7
    assert summary["G04_general"] == 5
    assert summary["G06_valuation"] == 5
    assert summary["G07_fixed_income"] == 5
    assert summary["G08_risk"] == 7
    assert summary["G09_timeseries"] == 5
    assert summary["G10_optimization"] == 3
    assert "bm25" in all_algos()
    assert callable(get_algorithm("bm25"))
    assert callable(get_algorithm("irr"))
    assert callable(get_algorithm("wacc"))
    assert callable(get_algorithm("ytm"))