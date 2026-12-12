"""文本工具单元测试"""

from src.utils.text_utils import (
    clean_text,
    extract_city_from_text,
    is_weather_query,
    truncate_text,
)


def test_extract_city_with_weather_suffix():
    assert extract_city_from_text("北京天气怎么样") == "北京"


def test_extract_city_by_list_fallback():
    assert extract_city_from_text("帮我看看上海今天热不热") == "上海"


def test_extract_city_returns_none_for_unknown():
    assert extract_city_from_text("今天吃什么") is None


def test_weather_query_detection():
    assert is_weather_query("明天天气如何")
    assert is_weather_query("What's the WEATHER like")
    assert not is_weather_query("头痛怎么办")


def test_clean_text_collapses_whitespace():
    assert clean_text("  a\n\n b\t") == "a b"


def test_truncate_text_keeps_sentence_boundary():
    text = "第一句。第二句。第三句。"
    result = truncate_text(text, max_length=6)
    assert result.endswith("...")
    assert "第一句。" in result
