"""
用户认证存储 — 注册、登录、密码哈希与访问令牌

安全设计:
  - 密码使用 hashlib.scrypt（stdlib）加随机盐，格式 scrypt$n$r$p$salt$hash
  - 令牌为 secrets.token_urlsafe(32)，数据库只存 sha256(token)
  - 令牌有效期默认 7 天，过期在查询时清理
  - 保留系统服务账号（API Key 模式使用），用户名 __service__
"""

import hashlib
import re
import secrets
from datetime import datetime, timedelta, timezone

from config.app_config import APP_CONFIG
from src.service.db import get_conn, init_db
from src.utils.logger_config import logger

USERNAME_RE = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fa5]{3,32}$")

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32

SERVICE_USERNAME = "__service__"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


def hash_password(password: str) -> str:
    """生成 scrypt 密码哈希"""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """校验密码；格式异常一律返回 False"""
    try:
        algo, n, r, p, salt_hex, digest_hex = stored.split("$")
        if algo != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(bytes.fromhex(digest_hex)),
        )
        return secrets.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


class AuthError(ValueError):
    """认证相关业务错误（由路由映射为 400/401/409）"""


class AuthStore:
    """用户与令牌存储"""

    def __init__(self) -> None:
        init_db()

    # ── 用户 ──

    def register(self, username: str, password: str) -> dict:
        username = (username or "").strip()
        if not USERNAME_RE.match(username):
            raise AuthError("用户名需为 3–32 位字母、数字、下划线或中文")
        if not password or len(password) < 8 or len(password) > 128:
            raise AuthError("密码长度需为 8–128 位")

        now = _iso(_now())
        try:
            with get_conn() as conn:
                cur = conn.execute(
                    "INSERT INTO users(username, password_hash, is_service, created_at) "
                    "VALUES (?, ?, 0, ?)",
                    (username, hash_password(password), now),
                )
                user_id = cur.lastrowid
        except Exception as e:
            if "UNIQUE" in str(e).upper():
                raise AuthError("用户名已存在") from e
            raise

        logger.info(f"👤 新用户注册: {username}")
        return {"id": user_id, "username": username}

    def authenticate(self, username: str, password: str) -> dict:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, is_service FROM users "
                "WHERE username = ? COLLATE NOCASE",
                ((username or "").strip(),),
            ).fetchone()
        if not row or row["is_service"] or not verify_password(password, row["password_hash"]):
            raise AuthError("用户名或密码错误")
        return {"id": row["id"], "username": row["username"]}

    def get_user(self, user_id: int) -> dict | None:
        with get_conn() as conn:
            row = conn.execute("SELECT id, username FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def ensure_service_user(self) -> dict:
        """API Key 模式下使用的系统账号（用户名不可登录）"""
        with get_conn() as conn:
            row = conn.execute(
                "SELECT id, username FROM users WHERE username = ?",
                (SERVICE_USERNAME,),
            ).fetchone()
            if row:
                return dict(row)
            cur = conn.execute(
                "INSERT INTO users(username, password_hash, is_service, created_at) "
                "VALUES (?, ?, 1, ?)",
                (SERVICE_USERNAME, "!", _iso(_now())),
            )
            logger.info("👤 创建系统服务账号")
            return {"id": cur.lastrowid, "username": SERVICE_USERNAME}

    # ── 令牌 ──

    def create_token(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        now = _now()
        expires = now + timedelta(days=APP_CONFIG.auth_token_ttl_days)
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO auth_tokens(token_hash, user_id, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (token_hash, user_id, _iso(now), _iso(expires)),
            )
        return token

    def resolve_token(self, token: str | None) -> dict | None:
        """令牌 → 用户；过期/无效返回 None"""
        if not token:
            return None
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        now_iso = _iso(_now())
        with get_conn() as conn:
            conn.execute("DELETE FROM auth_tokens WHERE expires_at < ?", (now_iso,))
            row = conn.execute(
                "SELECT u.id, u.username, u.is_service FROM auth_tokens t "
                "JOIN users u ON u.id = t.user_id "
                "WHERE t.token_hash = ? AND t.expires_at >= ?",
                (token_hash, now_iso),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "is_service": bool(row["is_service"]),
        }

    def revoke_token(self, token: str | None) -> None:
        if not token:
            return
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with get_conn() as conn:
            conn.execute("DELETE FROM auth_tokens WHERE token_hash = ?", (token_hash,))

    def revoke_all_tokens(self, user_id: int) -> None:
        with get_conn() as conn:
            conn.execute("DELETE FROM auth_tokens WHERE user_id = ?", (user_id,))


auth_store = AuthStore()
