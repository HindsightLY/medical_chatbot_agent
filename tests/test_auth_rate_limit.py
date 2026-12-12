"""鉴权与限流单元测试（不依赖 Redis）"""

import asyncio

import pytest
from fastapi import HTTPException

from config.app_config import APP_CONFIG
from src.api.deps import _InMemoryRateLimiter, verify_api_key


def test_auth_dev_mode_allows_without_key(monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "api_key", "")
    asyncio.run(verify_api_key(None))


def test_auth_rejects_missing_key(monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "api_key", "secret")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(verify_api_key(None))
    assert exc.value.status_code == 401


def test_auth_rejects_wrong_key(monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "api_key", "secret")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(verify_api_key("wrong"))
    assert exc.value.status_code == 401


def test_auth_accepts_correct_key(monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "api_key", "secret")
    asyncio.run(verify_api_key("secret"))


def test_in_memory_rate_limiter_blocks_after_limit():
    limiter = _InMemoryRateLimiter()
    assert limiter.allow("client", 2)
    assert limiter.allow("client", 2)
    assert not limiter.allow("client", 2)
    assert limiter.allow("another-client", 2)
