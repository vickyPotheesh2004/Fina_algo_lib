from fina_algo_lib.algorithms.general import (
    benford_distribution,
    fuzzy_ratio,
    jaccard_similarity,
    moving_average,
    sort_search_dedup,
)


def test_fuzzy_ratio_exact():
    assert fuzzy_ratio("alpha", "alpha") == 1.0


def test_sort_search_dedup():
    uniq, found = sort_search_dedup([5, 2, 2, 8], 8)
    assert uniq == [2, 5, 8]
    assert found is True


def test_benford_distribution_shape():
    dist = benford_distribution([123, 245, 387, 999, 0])
    assert len(dist) == 9
    assert abs(sum(dist.values()) - 1.0) < 1e-9


def test_moving_average_jaccard():
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
    assert jaccard_similarity({"a", "b"}, {"b", "c"}) == 1 / 3