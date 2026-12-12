"""
会话与消息存储 — SQLite 持久化的多会话管理

职责:
  - 会话 CRUD（按 user_id 强制归属校验）
  - 消息追加、最近消息、历史分页
  - 首条用户消息自动生成会话标题
  - 分层记忆摘要表读写与「已摘要」标记

Agent 依赖的接口（add_message / get_recent_messages / get_history_text）
保持与旧 MemoryStore 一致，便于直接注入。
"""

import uuid
from datetime import datetime, timezone

from src.service.db import get_conn, init_db

DEFAULT_TITLE = "新对话"
MAX_TITLE_LEN = 60


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_title(text: str, limit: int = MAX_TITLE_LEN) -> str:
    collapsed = " ".join((text or "").split())
    collapsed = collapsed.strip()
    if not collapsed:
        return DEFAULT_TITLE
    trimmed = collapsed[:limit]
    return trimmed + "…" if len(collapsed) > limit else trimmed


class ConversationStore:
    """会话/消息/摘要存储"""

    def __init__(self) -> None:
        init_db()

    # ── 会话 ──

    def create(self, user_id: int, title: str | None = None) -> dict:
        cid = uuid.uuid4().hex
        now = _now_iso()
        title = _clean_title(title) if title else DEFAULT_TITLE
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO conversations(id, user_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (cid, user_id, title, now, now),
            )
        return {"id": cid, "title": title, "created_at": now, "updated_at": now}

    def list_conversations(self, user_id: int, limit: int = 50) -> list[dict]:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT c.id, c.title, c.created_at, c.updated_at, "
                "  (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
                "FROM conversations c WHERE c.user_id = ? "
                "ORDER BY c.updated_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, user_id: int, conversation_id: str) -> dict | None:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT id, user_id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        if row["user_id"] != user_id:
            raise PermissionError("无权访问该会话")
        return dict(row)

    def rename(self, user_id: int, conversation_id: str, title: str) -> dict:
        conv = self.get(user_id, conversation_id)
        if not conv:
            raise LookupError("会话不存在")
        new_title = _clean_title(title)
        now = _now_iso()
        with get_conn() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, now, conversation_id),
            )
        conv.update({"title": new_title, "updated_at": now})
        return conv

    def delete(self, user_id: int, conversation_id: str) -> None:
        conv = self.get(user_id, conversation_id)
        if not conv:
            raise LookupError("会话不存在")
        with get_conn() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM summaries WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    # ── 消息 ──

    def add_message(self, conversation_id: str, role: str, content: str) -> int:
        now = _now_iso()
        with get_conn() as conn:
            row = conn.execute(
                "SELECT title FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not row:
                raise LookupError("会话不存在")

            cur = conn.execute(
                "INSERT INTO messages(conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, now),
            )
            updates = ["updated_at = ?"]
            params = [now]
            if role == "user" and row["title"] == DEFAULT_TITLE:
                count = conn.execute(
                    "SELECT COUNT(*) AS n FROM messages "
                    "WHERE conversation_id = ? AND role = 'user'",
                    (conversation_id,),
                ).fetchone()["n"]
                if count == 1:
                    updates.append("title = ?")
                    params.append(_clean_title(content, 24))
            params.append(conversation_id)
            conn.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", params)
            return int(cur.lastrowid)

    def get_recent_messages(self, conversation_id: str, n: int | None = None) -> list[dict]:
        n = n or 10
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, n),
            ).fetchall()
        return [
            {"role": r["role"], "content": r["content"], "timestamp": r["created_at"]}
            for r in reversed(rows)
        ]

    def get_history_text(self, conversation_id: str, n: int | None = None) -> str:
        messages = self.get_recent_messages(conversation_id, n)
        if not messages:
            return "无历史对话记录"
        lines = []
        for i, msg in enumerate(messages):
            role = "用户" if msg["role"] == "user" else "助手"
            lines.append(f"对话 {i + 1}:")
            lines.append(f"{role}: {msg['content']}")
            lines.append("-" * 30)
        return "\n".join(lines)

    def get_messages(
        self, conversation_id: str, limit: int = 50, before_id: int | None = None
    ) -> list[dict]:
        limit = max(1, min(limit, 200))
        with get_conn() as conn:
            if before_id:
                rows = conn.execute(
                    "SELECT id, role, content, created_at FROM messages "
                    "WHERE conversation_id = ? AND id < ? ORDER BY id DESC LIMIT ?",
                    (conversation_id, before_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, role, content, created_at FROM messages "
                    "WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                    (conversation_id, limit),
                ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def message_count(self, conversation_id: str) -> int:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return int(row["n"])

    def clear_session(self, conversation_id: str) -> None:
        """兼容旧接口：清空消息与摘要（保留会话本身）"""
        with get_conn() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM summaries WHERE conversation_id = ?", (conversation_id,))

    # ── 摘要（分层记忆） ──

    def get_unsummarized_messages(self, conversation_id: str, limit: int) -> list[dict]:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE conversation_id = ? AND summarized = 0 "
                "ORDER BY id ASC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "timestamp": r["created_at"],
            }
            for r in rows
        ]

    def mark_summarized(self, message_ids: list[int]) -> None:
        if not message_ids:
            return
        placeholders = ",".join("?" for _ in message_ids)
        with get_conn() as conn:
            conn.execute(
                f"UPDATE messages SET summarized = 1 WHERE id IN ({placeholders})",
                message_ids,
            )

    def add_summary(
        self,
        conversation_id: str,
        summary: str,
        start_time: str,
        end_time: str,
        turn_count: int,
    ) -> None:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO summaries(conversation_id, summary, start_time, end_time, "
                "turn_count, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (conversation_id, summary, start_time, end_time, turn_count, _now_iso()),
            )

    def list_summaries(self, conversation_id: str) -> list[dict]:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT summary, start_time, end_time, turn_count FROM summaries "
                "WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary_count(self, conversation_id: str) -> int:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return int(row["n"])


conversation_store = ConversationStore()
