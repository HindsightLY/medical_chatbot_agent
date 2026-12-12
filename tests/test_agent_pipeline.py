"""Agent 单一管线的行为测试（使用桩组件，不依赖 Ollama / Redis）"""

from langchain_core.documents import Document

from src.service.agent import MedicalAgent
from src.service.safety import MEDICAL_DISCLAIMER, REFUSAL_MESSAGE
from src.service.vector_store import RetrievalOutcome


class FakeLLM:
    def __init__(self):
        self.prompts = []
        self.rewrite_result = '{"query": "感冒一般几天能好？"}'

    def stream(self, messages, config=None):
        self.prompts.append(messages[0].content)
        for token in ("根据资料，", "感冒多由病毒引起。", "[1]"):
            yield type("Chunk", (), {"content": token})()

    def invoke(self, messages, config=None):
        self.prompts.append(messages[0].content)
        return type("Msg", (), {"content": self.rewrite_result})()


class FakeClassifier:
    def __init__(self, intent="medical_inquiry"):
        self.intent = intent
        self.calls = 0

    def classify(self, query):
        self.calls += 1
        return self.intent


class FakeVectorStore:
    def __init__(self, gate_passed=True):
        self.queries = []
        self.gate_passed = gate_passed

    def hybrid_search(self, query, k=6, filters=None):
        self.queries.append(query)
        return [
            Document(
                page_content="感冒多由病毒感染引起，一般 5～7 天自愈。",
                metadata={"source": "感冒.txt", "chunk_index": 0},
            )
        ]

    def retrieve_with_gate(self, query, k=6, filters=None):
        docs = self.hybrid_search(query, k)
        return RetrievalOutcome(docs, 0.9, 0.03, None, self.gate_passed, "test")


class FakeMemoryStore:
    def __init__(self, history=None):
        self.messages = []
        self.history = history or []

    def add_message(self, session_id, role, content):
        self.messages.append((session_id, role, content))

    def get_history_text(self, session_id, n=None):
        return "无历史对话记录"

    def get_recent_messages(self, session_id, n=None):
        return self.history


def build_agent(intent="medical_inquiry", gate_passed=True, history=None):
    agent = MedicalAgent(
        vector_store=FakeVectorStore(gate_passed=gate_passed),
        memory_store=FakeMemoryStore(history=history),
        intent_classifier=FakeClassifier(intent),
        tool_manager=None,
    )
    agent.hyde = None
    agent.memory_summarizer = None
    agent.llm = FakeLLM()
    return agent


def _token_text(events):
    return "".join(e["content"] for e in events if e["type"] == "token")


def test_stream_emits_intent_once_then_sources_and_tokens():
    agent = build_agent()
    events = list(agent.run_stream("感冒怎么办", "s1"))

    assert events[0] == {"type": "intent", "content": "medical_inquiry"}
    assert {"type": "sources", "content": ["感冒.txt"]} in events
    assert events[-1] == {"type": "done"}
    assert agent.intent_classifier.calls == 1
    assert _token_text(events) == ("根据资料，感冒多由病毒引起。[1]\n\n---\n" + MEDICAL_DISCLAIMER)


def test_medical_intent_uses_retrieved_context_and_citations():
    agent = build_agent()
    list(agent.run_stream("感冒怎么办", "s1"))

    prompt = agent.llm.prompts[0]
    assert "[1] （来源：感冒.txt）" in prompt
    assert "感冒多由病毒感染引起" in prompt
    assert agent.vector_store.queries == ["感冒怎么办"]


def test_general_intent_does_not_trigger_retrieval_or_disclaimer():
    agent = build_agent(intent="chat_general")
    events = list(agent.run_stream("你好", "s1"))

    assert agent.vector_store.queries == []
    assert "医学资料" not in agent.llm.prompts[0]
    assert MEDICAL_DISCLAIMER not in _token_text(events)


def test_sync_run_returns_intent_answer_and_sources():
    agent = build_agent()
    result = agent.run("感冒怎么办", "s1")

    assert result["intent"] == "medical_inquiry"
    assert result["sources"] == ["感冒.txt"]
    assert result["answer"].endswith(MEDICAL_DISCLAIMER)


def test_emergency_query_bypasses_llm_and_retrieval():
    agent = build_agent()
    events = list(agent.run_stream("突然胸痛、呼吸困难、出冷汗怎么办", "s1"))

    assert agent.vector_store.queries == []
    assert agent.llm.prompts == []
    text = _token_text(events)
    assert "心血管急症" in text
    assert "立即拨打 120" in text
    assert MEDICAL_DISCLAIMER in text
    assert {"type": "sources", "content": []} in events


def test_low_confidence_triggers_deterministic_refusal():
    agent = build_agent(gate_passed=False)
    events = list(agent.run_stream("帮我写一段快速排序", "s1"))

    assert agent.llm.prompts == []
    text = _token_text(events)
    assert text == REFUSAL_MESSAGE
    assert "知识库暂未收录" in text
    assert MEDICAL_DISCLAIMER in text
    assert {"type": "sources", "content": []} in events


def test_query_rewrite_uses_history_for_retrieval():
    history = [
        {"role": "user", "content": "我感冒了"},
        {"role": "assistant", "content": "感冒多由病毒引起。"},
    ]
    agent = build_agent(history=history)
    list(agent.run_stream("它几天能好", "s1"))

    assert agent.vector_store.queries == ["感冒一般几天能好？"]
    assert any("检索查询改写器" in p for p in agent.llm.prompts)


def test_query_rewrite_skipped_without_history():
    agent = build_agent()
    list(agent.run_stream("感冒怎么办", "s1"))

    assert agent.vector_store.queries == ["感冒怎么办"]
    assert not any("检索查询改写器" in p for p in agent.llm.prompts)


def test_memory_persisted_once_per_turn():
    agent = build_agent()
    agent.run("感冒怎么办", "s1")

    assert ("s1", "user", "感冒怎么办") in agent.memory_store.messages
    assert any(role == "assistant" for _, role, _ in agent.memory_store.messages)
