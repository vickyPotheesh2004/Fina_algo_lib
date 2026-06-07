from fina_algo_lib.algorithms.retrieval import (
    bm25_score,
    cosine_similarity,
    cross_encoder_overlap_score,
    rrf_fuse,
)


def test_bm25_positive():
    score = bm25_score(
        ["net", "income"],
        ["net", "income", "growth"],
        n_docs=10,
        df={"net": 4, "income": 3},
    )
    assert score > 0


def test_rrf_fuse_order():
    fused = rrf_fuse([["a", "b"], ["b", "a", "c"]])
    assert fused[0][0] in {"a", "b"}


def test_cosine_similarity():
    assert round(cosine_similarity([1, 0], [1, 0]), 6) == 1.0


def test_cross_encoder_overlap_score():
    assert cross_encoder_overlap_score(["wacc", "dcf"], ["dcf", "model"]) == 0.5