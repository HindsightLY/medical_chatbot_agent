"""
Redis 对话记忆模块 — 按 session_id 存储/读取对话历史

存储结构:
  key:  chat:{session_id}:messages（Redis List）
  value: {"role": "user"|"assistant", "content": str, "timestamp": str}（JSON）

过期策略: 每次 rpush 后重新设置 TTL（默认 86400 秒）
降级策略: Redis 不可用时退化为进程内 deque（仅当前进程可见），并在恢复后继续尝试重连
"""

import json
from collections import defaultdict, deque
from datetime import datetime
from typing import Deque, Dict, List

import redis

from config.app_config import APP_CONFIG
from src.utils.logger_config import logger


class MemoryStore:
    """Redis 对话记忆存储（带进程内降级缓冲）"""

    def __init__(self):
        self.max_history_turns = APP_CONFIG.memory_max_history_messages
        self._client = None
        self._fallback: Dict[str, Deque[Dict]] = defaultdict(
            lambda: deque(maxlen=self.max_history_turns * 2)
        )
        _ = self.client

    @property
    def client(self):
        """Redis 连接懒加载；失败时返回 None（读写走内存降级）"""
        if self._client is None:
            self._connect()
        return self._client

    def _connect(self) -> None:
        try:
            self._client = redis.Redis(
                host=APP_CONFIG.redis_host,
                port=APP_CONFIG.redis_port,
                db=APP_CONFIG.redis_db,
                password=APP_CONFIG.redis_password or None,
                decode_responses=True,
                socket_timeout=APP_CONFIG.redis_socket_timeout,
                socket_connect_timeout=APP_CONFIG.redis_socket_timeout,
                health_check_interval=30,
            )
            self._client.ping()
            logger.info(f"✅ Redis 连接成功: {APP_CONFIG.redis_host}:{APP_CONFIG.redis_port}")
        except redis.ConnectionError as e:
            logger.warning(f"⚠️ Redis 连接失败，对话记忆降级为进程内缓冲: {e}")
            self._client = None
        except Exception as e:
            logger.warning(f"⚠️ Redis 初始化异常，对话记忆降级为进程内缓冲: {e}")
            self._client = None

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:{session_id}:messages"

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """追加一条消息（Redis 失败时写入进程内缓冲）"""
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        self._fallback[session_id].append(message)

        rc = self.client
        if not rc:
            return
        try:
            key = self._key(session_id)
            rc.rpush(key, json.dumps(message, ensure_ascii=False))
            rc.expire(key, APP_CONFIG.redis_ttl)
        except Exception as e:
            logger.warning(f"⚠️ Redis 写入失败，本条消息仅保留在进程内: {e}")
            self._client = None

    def get_recent_messages(self, session_id: str, n: int = None) -> List[Dict]:
        """获取最近 N 条消息（最早 → 最晚）"""
        if n is None:
            n = self.max_history_turns

        rc = self.client
        if rc:
            try:
                messages = rc.lrange(self._key(session_id), -n, -1)
                return [json.loads(m) for m in messages]
            except Exception as e:
                logger.warning(f"⚠️ Redis 读取失败，使用进程内缓冲: {e}")
                self._client = None

        return list(self._fallback.get(session_id, []))[-n:]

    def get_history_text(self, session_id: str, n: int = None) -> str:
        """将最近 N 条消息格式化为 prompt 可用的文本"""
        messages = self.get_recent_messages(session_id, n)
        if not messages:
            return "无历史对话记录"

        lines = []
        for i, msg in enumerate(messages):
            role = "用户" if msg["role"] == "user" else "助手"
            lines.append(f"对话 {i + 1}:")
            lines.append(f"{role}: {msg['content']}")
            lines.append("-" * 30)
        return "\n".join(lines)

    def clear_session(self, session_id: str) -> None:
        """清除指定会话的全部历史消息"""
        self._fallback.pop(session_id, None)
        rc = self.client
        if not rc:
            return
        try:
            rc.delete(self._key(session_id))
            logger.info(f"🧹 清除会话 {session_id} 的记忆")
        except Exception as e:
            logger.warning(f"⚠️ 清除会话 {session_id} 失败: {e}")
            self._client = None
