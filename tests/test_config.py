"""配置层测试：默认值、环境变量覆盖、密钥默认不外置"""

import pytest
from pydantic import ValidationError

from config.app_config import AppConfig


def test_env_override_for_llm_base_url(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://ollama.internal:11434")
    cfg = AppConfig(_env_file=None)
    assert cfg.llm_base_url == "http://ollama.internal:11434"


def test_legacy_ollama_env_alias(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://legacy:11434")
    cfg = AppConfig(_env_file=None)
    assert cfg.llm_base_url == "http://legacy:11434"


def test_secrets_default_to_empty(monkeypatch):
    for name in ("AMAP_API_KEY", "NEWS_API_KEY", "JUHE_NEWS_API_KEY", "API_KEY"):
        monkeypatch.delenv(name, raising=False)
    cfg = AppConfig(_env_file=None)
    assert cfg.amap_api_key == ""
    assert cfg.news_api_key == ""
    assert cfg.api_key == ""


def test_news_api_key_legacy_alias(monkeypatch):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    monkeypatch.setenv("JUHE_NEWS_API_KEY", "legacy-key")
    cfg = AppConfig(_env_file=None)
    assert cfg.news_api_key == "legacy-key"


def test_rate_limit_validation(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "-1")
    with pytest.raises(ValidationError):
        AppConfig(_env_file=None)
