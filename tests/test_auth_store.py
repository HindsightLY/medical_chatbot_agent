"""认证存储测试：注册、登录、令牌生命周期（使用临时 SQLite）"""

import pytest

from config.app_config import APP_CONFIG
from src.service import db
from src.service.auth_store import AuthError, AuthStore, hash_password, verify_password


@pytest.fixture
def auth(tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "db_path", str(tmp_path / "app.db"))
    db.reset_init_flag()
    db.init_db()
    yield AuthStore()
    db.reset_init_flag()


def test_password_hash_roundtrip():
    stored = hash_password("secret123")
    assert stored.startswith("scrypt$")
    assert verify_password("secret123", stored)
    assert not verify_password("wrong-pass", stored)


def test_register_and_authenticate(auth):
    user = auth.register("alice", "password123")
    assert user["username"] == "alice"
    assert auth.authenticate("alice", "password123")["id"] == user["id"]


def test_duplicate_username_rejected(auth):
    auth.register("bob", "password123")
    with pytest.raises(AuthError, match="已存在"):
        auth.register("BOB", "password456")


def test_invalid_username_and_password(auth):
    with pytest.raises(AuthError, match="用户名"):
        auth.register("ab", "password123")
    with pytest.raises(AuthError, match="密码"):
        auth.register("carol", "short")


def test_wrong_password_rejected(auth):
    auth.register("dave", "password123")
    with pytest.raises(AuthError, match="用户名或密码错误"):
        auth.authenticate("dave", "password999")


def test_token_resolve_and_revoke(auth):
    user = auth.register("erin", "password123")
    token = auth.create_token(user["id"])

    resolved = auth.resolve_token(token)
    assert resolved["id"] == user["id"]

    auth.revoke_token(token)
    assert auth.resolve_token(token) is None
    assert auth.resolve_token("not-a-token") is None


def test_expired_token_rejected(auth, monkeypatch):
    user = auth.register("frank", "password123")
    token = auth.create_token(user["id"])
    monkeypatch.setattr(APP_CONFIG, "auth_token_ttl_days", -1)
    expired = auth.create_token(user["id"])
    assert auth.resolve_token(expired) is None
    # 旧令牌仍有效
    assert auth.resolve_token(token)["id"] == user["id"]


def test_service_user_is_not_loginable(auth):
    service = auth.ensure_service_user()
    assert service["username"] == "__service__"
    with pytest.raises(AuthError):
        auth.authenticate("__service__", "!")
