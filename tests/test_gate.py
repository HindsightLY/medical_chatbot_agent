"""门控决策纯函数测试"""

from src.service.vector_store import decide_gate


def test_ce_takes_priority_over_dense_rrf():
    passed, reason = decide_gate(
        dense_top=0.1, rrf_top=0.001, ce_top=2.0, min_dense=0.35, min_rrf=0.012, min_ce=-1.0
    )
    assert passed and reason == "ce_pass"


def test_low_ce_rejects_even_with_high_dense():
    passed, reason = decide_gate(
        dense_top=0.9, rrf_top=0.03, ce_top=-5.0, min_dense=0.35, min_rrf=0.012, min_ce=-1.0
    )
    assert not passed and reason == "ce_low"


def test_without_ce_requires_both_dense_and_rrf():
    assert decide_gate(0.9, 0.03, None, 0.35, 0.012, -1.0)[0]
    assert not decide_gate(0.2, 0.03, None, 0.35, 0.012, -1.0)[0]
    assert not decide_gate(0.9, 0.001, None, 0.35, 0.012, -1.0)[0]


def test_reason_identifies_failing_signal():
    _, reason = decide_gate(0.2, 0.001, None, 0.35, 0.012, -1.0)
    assert reason == "dense_low"
