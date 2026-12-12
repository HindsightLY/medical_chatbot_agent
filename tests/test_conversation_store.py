"""会话存储测试：CRUD、归属校验、标题、消息与摘要"""

import pytest

from config.app_config import APP_CONFIG
from src.service import db
from src.service.conversation_store import ConversationStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "db_path", str(tmp_path / "app.db"))
    db.reset_init_flag()
    db.init_db()
    yield ConversationStore()
    db.reset_init_flag()


def test_create_list_and_ownership(store):
    conv = store.create(1, "第一个会话")
    assert conv["title"] == "第一个会话"
    assert store.list_conversations(1)[0]["id"] == conv["id"]
    assert store.list_conversations(2) == []
    assert store.get(1, conv["id"])["id"] == conv["id"]
    with pytest.raises(PermissionError):
        store.get(2, conv["id"])


def test_first_user_message_becomes_title(store):
    conv = store.create(1)
    assert conv["title"] == "新对话"
    store.add_message(conv["id"], "user", "感冒一般几天能好？附加说明")
    updated = store.get(1, conv["id"])
    assert updated["title"].startswith("感冒一般几天能好")


def test_messages_and_history(store):
    conv = store.create(1)
    store.add_message(conv["id"], "user", "头痛")
    store.add_message(conv["id"], "assistant", "建议休息")
    messages = store.get_recent_messages(conv["id"], 10)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert "头痛" in store.get_history_text(conv["id"])
    assert store.message_count(conv["id"]) == 2
    assert len(store.get_messages(conv["id"], limit=10)) == 2


def test_rename_and_delete(store):
    conv = store.create(1)
    renamed = store.rename(1, conv["id"], "改名后的会话")
    assert renamed["title"] == "改名后的会话"
    store.add_message(conv["id"], "user", "你好")
    store.delete(1, conv["id"])
    assert store.get(1, conv["id"]) is None
    assert store.message_count(conv["id"]) == 0


def test_missing_conversation_errors(store):
    with pytest.raises(LookupError):
        store.add_message("missing", "user", "hi")
    with pytest.raises(LookupError):
        store.rename(1, "missing", "x")
    with pytest.raises(LookupError):
        store.delete(1, "missing")


def test_summary_lifecycle(store):
    conv = store.create(1)
    ids = [store.add_message(conv["id"], "user", f"问题{i}") for i in range(3)]
    unsummarized = store.get_unsummarized_messages(conv["id"], 10)
    assert len(unsummarized) == 3

    store.add_summary(conv["id"], "摘要内容", "t0", "t1", 3)
    store.mark_summarized(ids)
    assert store.get_unsummarized_messages(conv["id"], 10) == []
    assert store.list_summaries(conv["id"])[0]["summary"] == "摘要内容"
    assert store.summary_count(conv["id"]) == 1


def test_clear_session_removes_messages_and_summaries(store):
    conv = store.create(1)
    store.add_message(conv["id"], "user", "hi")
    store.add_summary(conv["id"], "s", "t", "t", 1)
    store.clear_session(conv["id"])
    assert store.message_count(conv["id"]) == 0
    assert store.summary_count(conv["id"]) == 0
