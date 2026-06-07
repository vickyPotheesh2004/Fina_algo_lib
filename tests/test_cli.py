from fina_algo_lib.cli import registry_snapshot


def test_registry_snapshot_shape():
    snap = registry_snapshot()
    assert snap["total_domains"] >= 10
    assert snap["total_algorithms"] >= 50
    assert "wacc" in snap["algorithm_names"]