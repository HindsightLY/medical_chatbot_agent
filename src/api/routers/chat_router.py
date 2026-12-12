"""
聊天 API 路由器 — 认证、多会话与流式问答

路由:
  POST /api/chat                       同步问答
  POST /api/chat/stream                SSE 流式问答
  GET  /api/chat/conversations         会话列表
  POST /api/chat/conversations         新建会话
  PATCH/DELETE /api/chat/conversations/{id}
  GET  /api/chat/conversations/{id}/messages
  POST /api/chat/feedback              回答反馈
  POST /api/chat/daily_news            新闻
  GET  /api/chat/health                健康检查（公开）

多会话:
  - 请求可传 conversation_id；不带则自动创建（标题取首条问题）
  - 旧字段 session_id 作为 conversation_id 的兼容别名
  - 所有会话读写都校验归属（403 / 404）
"""

import asyncio
import json
import os
import threading
from datetime import datetime
from functools import partial

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config.app_config import APP_CONFIG
from src.api.deps import Principal, rate_limit, require_principal
from src.service.conversation_store import conversation_store
from src.service.system_initializer import system_initializer
from src.tools.news_tool import NewsRequest, NewsResponse, get_daily_news
from src.utils.logger_config import logger

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class ChatRequest(BaseModel):
    """聊天请求体"""

    query: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)
    session_id: str | None = Field(default=None, max_length=64, description="兼容旧字段")

    def resolve_conversation_id(self) -> str | None:
        return self.conversation_id or self.session_id


class ChatResponse(BaseModel):
    """聊天响应体"""

    intent: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    conversation_id: str
    title: str


class FeedbackRequest(BaseModel):
    """回答反馈"""

    conversation_id: str | None = Field(default=None, max_length=64)
    session_id: str | None = Field(default=None, max_length=64)
    rating: int = Field(ge=-1, le=1)
    query: str = Field(default="", max_length=2000)
    answer: str = Field(default="", max_length=8000)
    comment: str = Field(default="", max_length=500)


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=60)


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=60)


class ConversationInfo(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class MessageInfo(BaseModel):
    id: int
    role: str
    content: str
    created_at: str


_feedback_lock = threading.Lock()

router = APIRouter(prefix="/api/chat", tags=["chat"])
_protected = [Depends(require_principal), Depends(rate_limit)]


def _get_conversation(principal: Principal, conversation_id: str | None) -> dict | None:
    """按归属获取会话；不存在返回 None，无权访问抛 403"""
    if not conversation_id:
        return None
    try:
        return conversation_store.get(principal.user_id, conversation_id)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail="无权访问该会话") from e


def _create_conversation(principal: Principal, query: str) -> dict:
    return conversation_store.create(principal.user_id, query[:24])


@router.get("/health")
async def api_health():
    """健康检查（公开）：组件状态 + 索引配置"""
    si = system_initializer
    return {
        "status": "ok" if si.initialized else "initializing",
        "components": {
            "vector_store": si.vector_store is not None,
            "memory_store": si.memory_store is not None,
            "intent_classifier": si.intent_classifier is not None,
            "tool_manager": si.tool_manager is not None,
            "agent": si.agent is not None,
        },
        "index": {
            "embedding_model": APP_CONFIG.embedding_model_name,
            "reranker": APP_CONFIG.reranker_model_name if APP_CONFIG.use_reranking else None,
        },
        "errors": si.init_errors if si.init_errors else [],
    }


# ══════════════════════════════════════════
#  会话管理
# ══════════════════════════════════════════


@router.get("/conversations", response_model=list[ConversationInfo], dependencies=_protected)
def list_conversations(principal: Principal = Depends(require_principal)):
    return conversation_store.list_conversations(principal.user_id)


@router.post("/conversations", response_model=ConversationInfo, dependencies=_protected)
def create_conversation(
    payload: ConversationCreate,
    principal: Principal = Depends(require_principal),
):
    conv = conversation_store.create(principal.user_id, payload.title)
    conv.setdefault("message_count", 0)
    return conv


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationInfo,
    dependencies=_protected,
)
def rename_conversation(
    conversation_id: str,
    payload: ConversationRename,
    principal: Principal = Depends(require_principal),
):
    try:
        conv = conversation_store.rename(principal.user_id, conversation_id, payload.title)
    except LookupError as e:
        raise HTTPException(status_code=404, detail="会话不存在") from e
    except PermissionError as e:
        raise HTTPException(status_code=403, detail="无权访问该会话") from e
    conv.setdefault("message_count", conversation_store.message_count(conversation_id))
    return conv


@router.delete("/conversations/{conversation_id}", dependencies=_protected)
def delete_conversation(conversation_id: str, principal: Principal = Depends(require_principal)):
    try:
        conversation_store.delete(principal.user_id, conversation_id)
    except LookupError as e:
        raise HTTPException(status_code=404, detail="会话不存在") from e
    except PermissionError as e:
        raise HTTPException(status_code=403, detail="无权访问该会话") from e
    return {"ok": True}


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageInfo],
    dependencies=_protected,
)
def list_messages(
    conversation_id: str,
    limit: int = 50,
    before_id: int | None = None,
    principal: Principal = Depends(require_principal),
):
    conv = _get_conversation(principal, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation_store.get_messages(conversation_id, limit=limit, before_id=before_id)


# ══════════════════════════════════════════
#  问答
# ══════════════════════════════════════════


@router.post("", response_model=ChatResponse, dependencies=_protected)
def api_chat(request: ChatRequest, principal: Principal = Depends(require_principal)):
    """同步问答（线程池执行）"""
    agent = system_initializer.agent
    if not agent:
        raise HTTPException(status_code=503, detail="系统未就绪，请检查 Ollama / 向量库状态")

    conv = _get_conversation(principal, request.resolve_conversation_id())
    if conv is None:
        conv = _create_conversation(principal, request.query)

    try:
        result = agent.run(user_input=request.query, session_id=conv["id"])
        latest = conversation_store.get(principal.user_id, conv["id"]) or conv
        return ChatResponse(
            intent=result["intent"],
            answer=result["answer"],
            sources=result.get("sources", []),
            conversation_id=conv["id"],
            title=latest["title"],
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("API 处理错误")
        raise HTTPException(status_code=500, detail="处理请求时发生内部错误") from e


@router.post("/stream", dependencies=_protected)
async def api_chat_stream(
    request: ChatRequest,
    http_request: Request,
    principal: Principal = Depends(require_principal),
):
    """SSE 流式问答；首个事件返回 conversation_id/title"""
    agent = system_initializer.agent
    if not agent:
        raise HTTPException(status_code=503, detail="系统未就绪，请检查 Ollama / 向量库状态")

    conv = _get_conversation(principal, request.resolve_conversation_id())
    if conv is None:
        conv = _create_conversation(principal, request.query)

    async def event_stream():
        loop = asyncio.get_running_loop()
        gen = agent.run_stream(user_input=request.query, session_id=conv["id"])
        yield ": connected\n\n"
        yield (
            "data: "
            + json.dumps(
                {"conversation_id": conv["id"], "title": conv["title"]},
                ensure_ascii=False,
            )
            + "\n\n"
        )

        try:
            while True:
                if await http_request.is_disconnected():
                    logger.info("🔌 客户端已断开，停止生成")
                    break
                try:
                    event = await loop.run_in_executor(None, partial(next, gen))
                except StopIteration:
                    break

                if event["type"] == "intent":
                    yield (
                        "data: "
                        + json.dumps({"intent": event["content"]}, ensure_ascii=False)
                        + "\n\n"
                    )
                elif event["type"] == "sources":
                    yield (
                        "data: "
                        + json.dumps({"sources": event["content"]}, ensure_ascii=False)
                        + "\n\n"
                    )
                elif event["type"] == "token":
                    yield "data: " + json.dumps(event["content"], ensure_ascii=False) + "\n\n"
                elif event["type"] == "done":
                    break
        except Exception:
            logger.exception("流式处理错误")
            yield (
                "data: " + json.dumps({"error": "生成过程中发生错误"}, ensure_ascii=False) + "\n\n"
            )
        finally:
            try:
                gen.close()
            except Exception:
                pass

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/feedback", dependencies=_protected)
def submit_feedback(request: FeedbackRequest, principal: Principal = Depends(require_principal)):
    """记录回答反馈（校验会话归属）"""
    cid = request.conversation_id or request.session_id
    if not cid:
        raise HTTPException(status_code=400, detail="缺少 conversation_id")
    conv = _get_conversation(principal, cid)
    if not conv:
        raise HTTPException(status_code=404, detail="会话不存在")

    record = {
        "timestamp": datetime.now().isoformat(),
        "user_id": principal.user_id,
        "conversation_id": cid,
        "rating": request.rating,
        "query": request.query,
        "answer": request.answer,
        "comment": request.comment,
    }
    path = os.path.join(APP_CONFIG.data_dir, "feedback.jsonl")
    try:
        with _feedback_lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning(f"⚠️ 反馈写入失败: {e}")
        return {"ok": False}
    return {"ok": True}


@router.post("/daily_news", response_model=NewsResponse, dependencies=_protected)
def daily_news(request: NewsRequest = None):
    """每日新闻查询（同步 def，走线程池）"""
    if request is None:
        request = NewsRequest()
    news_type = request.news_type
    if news_type not in APP_CONFIG.valid_news_types:
        news_type = "top"
    try:
        news_result = get_daily_news(news_type)
        if news_result["success"]:
            return NewsResponse(success=True, news=news_result["news"], total=news_result["total"])
        return NewsResponse(success=False, error=news_result.get("reason", "获取新闻失败"))
    except Exception:
        logger.exception("获取新闻时发生错误")
        return NewsResponse(success=False, error="获取新闻时发生错误")
