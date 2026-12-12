"""
认证路由 — 注册、登录、登出、当前用户

令牌同时支持两种传递方式:
  - HttpOnly Cookie（Web 前端，SameSite=Lax）
  - Authorization: Bearer <token>（脚本 / 移动端）
"""

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from config.app_config import APP_CONFIG
from src.api.deps import Principal, extract_token, login_rate_limit, require_principal
from src.service.auth_store import AuthError, auth_store

router = APIRouter(prefix="/api/auth", tags=["auth"])

_COOKIE_MAX_AGE = APP_CONFIG.auth_token_ttl_days * 86400


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: int
    username: str
    authenticated: bool = True


def _set_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=APP_CONFIG.cookie_name,
        value=token,
        max_age=_COOKIE_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=APP_CONFIG.cookie_secure,
        path="/",
    )


def _issue_token(response: Response, user: dict) -> UserResponse:
    token = auth_store.create_token(user["id"])
    _set_cookie(response, token)
    return UserResponse(id=user["id"], username=user["username"])


@router.post("/register", response_model=UserResponse, dependencies=[Depends(login_rate_limit)])
def register(credentials: Credentials, response: Response):
    try:
        user = auth_store.register(credentials.username, credentials.password)
    except AuthError as e:
        status = 409 if "已存在" in str(e) else 400
        raise HTTPException(status_code=status, detail=str(e)) from e
    return _issue_token(response, user)


@router.post("/login", response_model=UserResponse, dependencies=[Depends(login_rate_limit)])
def login(credentials: Credentials, response: Response):
    try:
        user = auth_store.authenticate(credentials.username, credentials.password)
    except AuthError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    return _issue_token(response, user)


@router.post("/logout")
def logout(request: Request, response: Response):
    token = extract_token(request)
    auth_store.revoke_token(token)
    response.delete_cookie(APP_CONFIG.cookie_name, path="/")
    return {"ok": True}


@router.get("/me", response_model=UserResponse)
def me(principal: Principal = Depends(require_principal)):
    return UserResponse(
        id=principal.user_id,
        username=principal.username,
        authenticated=principal.user_id != 0,
    )
