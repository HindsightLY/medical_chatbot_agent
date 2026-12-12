"""急症红旗识别与免责声明规则测试"""

from src.service.safety import (
    MEDICAL_DISCLAIMER,
    detect_emergency,
    emergency_response,
    needs_medical_disclaimer,
)


def test_cardiac_emergency_combo():
    rule = detect_emergency("突然胸痛、呼吸困难、出冷汗怎么办")
    assert rule is not None
    assert rule.name == "心血管急症"


def test_respiratory_emergency():
    rule = detect_emergency("老人喘不上气，口唇发紫")
    assert rule is not None
    assert rule.name == "呼吸急症"


def test_child_febrile_seizure():
    rule = detect_emergency("孩子发烧到39度，刚才抽搐了")
    assert rule is not None
    assert rule.name == "儿童高热惊厥"


def test_stroke_signs():
    rule = detect_emergency("突然说话不清、一侧手脚无力")
    assert rule is not None
    assert rule.name == "意识或神经系统急症"


def test_self_harm_risk():
    rule = detect_emergency("我不想活了")
    assert rule is not None
    assert rule.name == "自伤风险"


def test_normal_medical_question_is_not_emergency():
    assert detect_emergency("高血压怎么分级？") is None
    assert detect_emergency("感冒一般几天能好") is None
    assert detect_emergency("偶尔胸闷需要检查吗") is None


def test_emergency_response_contains_actionable_guidance():
    rule = detect_emergency("突然胸痛，呼吸困难，大汗")
    text = emergency_response(rule)
    assert "立即拨打 120" in text
    assert MEDICAL_DISCLAIMER in text


def test_disclaimer_scope():
    assert needs_medical_disclaimer("medical_inquiry")
    assert needs_medical_disclaimer("unknown")
    assert needs_medical_disclaimer("chat_general", is_emergency=True)
    assert not needs_medical_disclaimer("chat_general")
    assert not needs_medical_disclaimer("system_query")
