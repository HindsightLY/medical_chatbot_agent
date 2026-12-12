"""
日志配置模块 — 统一日志输出、请求链路 ID 与性能监控

功能:
  - 统一格式（时间、级别、模块、trace_id、消息）
  - 可选 JSON 输出（LOG_JSON=true，便于接采集/检索）
  - contextvars 传递 trace_id，跨线程日志可关联同一请求
  - @monitor_performance 装饰器记录函数耗时

所有模块通过 from src.utils.logger_config import logger 获取日志实例。
"""

import contextvars
import functools
import json
import logging
import os
import sys
import time
from logging import Formatter, StreamHandler

_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")


def set_trace_id(value: str) -> None:
    """设置当前上下文的 trace_id（由 API 中间件 / CLI 调用）"""
    _trace_id.set(value)


def get_trace_id() -> str:
    """读取当前上下文的 trace_id"""
    return _trace_id.get()


class _TraceIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = get_trace_id()
        return True


class _JsonFormatter(Formatter):
    """结构化 JSON 日志格式"""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": getattr(record, "trace_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logger() -> logging.Logger:
    """配置根日志记录器（防止重复添加 handler）"""
    fmt = "%(asctime)s [%(levelname)s] [%(trace_id)s] [%(name)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    root_logger = logging.getLogger()
    root_logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

    if not root_logger.handlers:
        handler = StreamHandler(sys.stdout)
        if os.getenv("LOG_JSON", "false").lower() in ("1", "true", "yes"):
            handler.setFormatter(_JsonFormatter())
        else:
            handler.setFormatter(Formatter(fmt=fmt, datefmt=datefmt))
        handler.addFilter(_TraceIdFilter())
        root_logger.addHandler(handler)

    return logging.getLogger("MedicalAI")


logger = setup_logger()


def monitor_performance(func):
    """函数性能监控装饰器：记录开始、耗时与异常"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger.info(f"🚀 开始执行: {func.__name__}")
        try:
            result = func(*args, **kwargs)
            logger.info(f"🏁 完成执行: {func.__name__} | 耗时: {time.time() - start_time:.2f}s")
            return result
        except Exception as e:
            logger.error(
                f"💥 异常退出: {func.__name__} | 耗时: {time.time() - start_time:.2f}s | 错误: {e}"
            )
            raise

    return wrapper
