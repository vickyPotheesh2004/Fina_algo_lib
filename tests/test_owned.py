from fina_algo_lib.algorithms.owned import (
    anti_pattern_reject,
    cell_clustering,
    cell_scoring_resolver,
    cross_check_agreement,
    header_row_detection,
    question_taxonomy_classifier,
)


def test_cell_scoring_resolver():
    winner = cell_scoring_resolver([
        {"score": 0.8, "confidence": 0.7},
        {"score": 0.8, "confidence": 0.9},
    ])
    assert winner["confidence"] == 0.9


def test_header_row_detection():
    idx = header_row_detection([["2024", "100"], ["Revenue", "Profit"]])
    assert idx == 1


def test_cell_clustering():
    clusters = cell_clustering([(0, 0), (0.4, 0.3), (5, 5)], threshold=1.0)
    assert len(clusters) == 2


def test_anti_pattern_reject_and_cross_check_and_classifier():
    assert anti_pattern_reject("This is a fake value", ["fake"])
    assert cross_check_agreement([10.0, 10.0, 10.0000001], tolerance=1e-5)
    assert question_taxonomy_classifier("calculate wacc for project") == "valuation"