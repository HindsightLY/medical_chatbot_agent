"""
API 依赖 — 用户认证、服务鉴权与限流

认证优先级:
  1. 有效 X-API-Key（服务账号，用于脚本/机器调用）
  2. Cookie（HttpOnly，Web 前端）或 Authorization: Bearer
  3. AUTH_REQUIRED=false 时允许匿名（本地调试）

限流:
  - 业务接口按用户 / API Key / IP 每分钟限流
  - 登录注册接口按 IP 单独限流（防暴力破解）
  - Redis 优先，不可用时降级进程内滑动窗口
"""

import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Optional

import redis
from fastapi import Depends, Header, HTTPException, Request

from config.app_config import APP_CONFIG
from src.service.auth_store import auth_store
from src.utils.logger_config import logger

_redis_client: Optional[redis.Redis] = None
_redis_lock = threading.Lock()


@dataclass(frozen=True)
class Principal:
    """当前请求主体"""

    user_id: int
    username: str
    is_service: bool = False


def _bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def extract_token(request: Request, authorization: Optional[str] = None) -> Optional[str]:
    """从 Cookie 或 Authorization 头提取 token"""
    return request.cookies.get(APP_CONFIG.cookie_name) or _bearer_token(authorization)


async def require_principal(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> Principal:
    """认证依赖：返回当前用户主体"""
    # 1. 服务 API Key
    if APP_CONFIG.api_key:
        if x_api_key:
            if not secrets.compare_digest(x_api_key, APP_CONFIG.api_key):
                raise HTTPException(
                    status_code=401,
                    detail="无效的 API Key",
                    headers={"WWW-Authenticate": "ApiKey"},
                )
            service = auth_store.ensure_service_user()
            return Principal(service["id"], service["username"], is_service=True)

    # 2. 用户 token（Cookie / Bearer）
    token = extract_token(request, authorization)
    user = auth_store.resolve_token(token)
    if user:
        return Principal(user["id"], user["username"], user["is_service"])

    # 3. 开发模式匿名
    if not APP_CONFIG.auth_required:
        return Principal(0, "anonymous")

    raise HTTPException(
        status_code=401,
        detail="请先登录",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """兼容旧接口：仅校验 API Key（新代码请使用 require_principal）"""
    if not APP_CONFIG.api_key:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, APP_CONFIG.api_key):
        raise HTTPException(
            status_code=401,
            detail="无效或缺失的 API Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def _get_rate_limit_redis() -> Optional[redis.Redis]:
    """限流专用 Redis 连接"""
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    with _redis_lock:
        if _redis_client is None:
            try:
                client = redis.Redis(
                    host=APP_CONFIG.redis_host,
                    port=APP_CONFIG.redis_port,
                    db=APP_CONFIG.redis_db,
                    password=APP_CONFIG.redis_password or None,
                    decode_responses=True,
                    socket_timeout=1,
                    socket_connect_timeout=1,
                )
                client.ping()
                _redis_client = client
            except Exception:
                _redis_client = None
    return _redis_client


class _InMemoryRateLimiter:
    """进程内滑动窗口限流（Redis 不可用时降级）"""

    def __init__(self) -> None:
        self._events: dict = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, identity: str, limit: int) -> bool:
        now = time.time()
        cutoff = now - 60
        with self._lock:
            bucket: Deque[float] = self._events[identity]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(now)
            return True


_memory_limiter = _InMemoryRateLimiter()


def _redis_allow(identity: str, limit: int, prefix: str) -> Optional[bool]:
    """Redis 固定窗口计数；不可用返回 None"""
    client = _get_rate_limit_redis()
    if client is None:
        return None
    window = int(time.time() // 60)
    key = f"ratelimit:{prefix}:{identity}:{window}"
    count = client.incr(key)
    if count == 1:
        client.expire(key, 65)
    return count <= limit


def _check_limit(identity: str, limit: int, prefix: str) -> None:
    if limit <= 0:
        return
    allowed: Optional[bool]
    try:
        allowed = _redis_allow(identity, limit, prefix)
    except Exception as e:
        logger.warning(f"⚠️ Redis 限流失败，降级为进程内限流: {e}")
        allowed = None
    if allowed is None:
        allowed = _memory_limiter.allow(f"{prefix}:{identity}", limit)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"请求过于频繁，请稍后重试（限制 {limit} 次/分钟）",
            headers={"Retry-After": "60"},
        )


async def rate_limit(
    request: Request,
    principal: Principal = Depends(require_principal),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """业务接口限流：已登录按用户，否则按 API Key / IP"""
    identity = (
        f"u:{principal.user_id}"
        if principal.user_id
        else (x_api_key or (request.client.host if request.client else "anonymous"))
    )
    _check_limit(identity, APP_CONFIG.rate_limit_per_minute, "api")


async def login_rate_limit(request: Request) -> None:
    """登录/注册接口按 IP 限流"""
    identity = request.client.host if request.client else "anonymous"
    _check_limit(identity, APP_CONFIG.login_rate_limit_per_minute, "login")
