"""RRF 融合的纯函数单元测试"""

from src.service.vector_store import reciprocal_rank_fusion


def test_rrf_prefers_documents_hit_by_both_retrievers():
    dense = {"a": 0, "b": 1, "c": 2}
    bm25 = {"c": 0, "a": 1}

    fused = reciprocal_rank_fusion(dense, bm25, k=60)

    assert fused["a"] > fused["b"]
    assert fused["a"] > fused["c"]
    # b 只被稠密检索命中，c 同时被两路命中
    assert fused["c"] > fused["b"]


def test_rrf_handles_empty_inputs():
    assert reciprocal_rank_fusion({}, {}, 60) == {}


def test_rrf_scores_are_reciprocal_ranks():
    fused = reciprocal_rank_fusion({"doc": 0}, {}, k=60)
    assert abs(fused["doc"] - 1 / 61) < 1e-12
