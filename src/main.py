"""
主应用入口 — 医疗咨询 AI 系统

运行模式:
  python src/main.py --api   → FastAPI 服务（默认端口 8000）
  python src/main.py         → CLI 交互界面

启动流程:
  1. 设置 HuggingFace 国内镜像 + 强制本地缓存
  2. 确保 data/disease/chroma_db 目录存在
  3. API 模式: lifespan 初始化组件 → 中间件注入 trace_id → uvicorn 启动
  4. CLI 模式: run_cli() 直接触发初始化
"""

import os
import sys

# 直接运行 `python src/main.py` 时，sys.path[0] 是 src/，需先把项目根目录加入路径
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config.app_config import APP_CONFIG

# 强制 HuggingFace 从镜像加载；离线模式可通过 HF_OFFLINE=false 关闭（首次下载模型时使用）
os.environ.setdefault("HF_ENDPOINT", APP_CONFIG.hf_mirror)
os.environ.setdefault("HF_HUB_OFFLINE", "1" if APP_CONFIG.hf_offline else "0")

import argparse
import threading
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.auth_router import router as auth_router
from src.api.routers.chat_router import router as chat_router
from src.api.routers.cli_router import run_cli
from src.service.system_initializer import system_initializer
from src.utils.logger_config import logger, set_trace_id

APP_CONFIG.ensure_data_dirs()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时初始化组件；关闭时仅记录日志"""
    logger.info("🚀 正在初始化医疗AI系统...")
    if not APP_CONFIG.api_key:
        if APP_CONFIG.auth_required:
            logger.info(
                "ℹ️ 未设置 API_KEY：Web 通过用户登录鉴权；脚本调用需登录 Cookie 或配置 API_KEY"
            )
        else:
            logger.warning("⚠️ AUTH_REQUIRED=false 且未设置 API_KEY：服务处于匿名模式，请勿暴露公网")
    missing = APP_CONFIG.missing_secrets()
    if missing:
        logger.warning(f"⚠️ 未配置第三方 API Key: {', '.join(missing)}（相关功能将不可用）")

    try:
        system_initializer.initialize_system()
    except Exception:
        logger.exception("❌ 系统初始化异常，API 将以降级模式运行")

    logger.info(f"📁 ChromaDB: {APP_CONFIG.chroma_persist_dir} | 文档: {APP_CONFIG.disease_dir}")
    yield
    logger.info("👋 服务已停止")


app = FastAPI(
    title="医疗咨询AI API",
    description="基于 RAG + LangGraph 的医疗问答接口",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=APP_CONFIG.cors_origins,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    """为每个请求注入 trace_id，并回写响应头"""
    trace_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    set_trace_id(trace_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = trace_id
    return response


app.include_router(auth_router)
app.include_router(chat_router)

static_dir = Path(__file__).parent / "static"
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


def open_browser(host: str, port: int):
    """延迟 1.5s 后自动打开浏览器"""
    import time

    time.sleep(1.5)
    url = f"http://{host if host != '0.0.0.0' else '127.0.0.1'}:{port}"
    webbrowser.open(url)
    logger.info(f"🌐 浏览器已打开: {url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="医疗咨询AI启动器")
    parser.add_argument("--api", action="store_true", help="以 API 模式启动 (FastAPI)")
    parser.add_argument("--host", default=APP_CONFIG.api_host, help="API 监听地址")
    parser.add_argument("--port", type=int, default=APP_CONFIG.api_port, help="API 监听端口")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")

    args = parser.parse_args()

    if args.api:
        if not args.no_browser and args.host in ("127.0.0.1", "localhost", "0.0.0.0"):
            threading.Thread(target=open_browser, args=(args.host, args.port), daemon=True).start()
        uvicorn.run(app, host=args.host, port=args.port, lifespan="on")
    else:
        run_cli()
