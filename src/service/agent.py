"""
LangGraph 智能体模块 — 单一状态图管线（同步 / 流式共用）

节点流转:
  classify_intent → prepare_context → generate → save_memory → END

设计要点:
  - 意图分类只执行一次（路由层不再预设意图）
  - prepare_context 按意图准备 prompt：
      medical_inquiry / unknown → HyDE（可选）+ 混合检索 + 编号引用
      chat_general + 天气关键词 → 高德天气 API
      chat_general / system_query → 通用对话
  - generate 通过 get_stream_writer() 逐 token 输出；
    run() 只是收集 run_stream() 的事件，两条入口行为完全一致
  - 记忆摘要放到后台线程，避免命中阈值的请求被额外 LLM 调用拖慢
  - 上下文按字符预算截断，避免超长 prompt
"""

import json
import threading
from typing import Dict, Generator, List, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from config.app_config import APP_CONFIG
from src.service.hyde_transformer import HyDEQueryTransformer
from src.service.memory_summarizer import MemorySummarizer
from src.service.safety import (
    MEDICAL_DISCLAIMER,
    REFUSAL_MESSAGE,
    detect_emergency,
    emergency_response,
    needs_medical_disclaimer,
)
from src.service.vector_store import RetrievalOutcome
from src.utils.logger_config import logger
from src.utils.text_utils import is_weather_query

EMPTY_CONTEXT_NOTICE = "知识库中未检索到与该问题直接相关的资料。"


class AgentState(TypedDict, total=False):
    """图状态（total=False 允许节点只返回增量字段）"""

    messages: List[BaseMessage]
    session_id: str
    intent: str
    prompt: str
    context_text: str
    sources: List[str]
    answer: str
    emergency_message: str
    refusal_message: str


def _extract_content(msg) -> str:
    """从消息对象或字典中提取 content 字段"""
    if hasattr(msg, "content"):
        return msg.content
    if isinstance(msg, dict):
        return msg.get("content", "")
    return ""


def _last_user_input(state: AgentState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            return _extract_content(msg)
        if isinstance(msg, dict) and msg.get("role") == "user":
            return _extract_content(msg)
    return ""


def _chunk_text(text: str, size: int = 24):
    """把确定性文案切片，复用流式 token 通道"""
    for i in range(0, len(text), size):
        yield text[i : i + size]


class MedicalAgent:
    """医疗咨询智能体：统一管线 + 意图感知检索 + 流式输出"""

    def __init__(self, vector_store, memory_store, intent_classifier, tool_manager):
        self.vector_store = vector_store
        self.memory_store = memory_store
        self.intent_classifier = intent_classifier
        self.tool_manager = tool_manager

        self.llm = ChatOllama(
            model=APP_CONFIG.llm_model_name,
            temperature=APP_CONFIG.llm_temperature,
            base_url=APP_CONFIG.llm_base_url,
            client_kwargs={"timeout": APP_CONFIG.llm_request_timeout},
        )
        self._callbacks = self._build_callbacks()

        self.hyde = HyDEQueryTransformer(llm=self.llm) if APP_CONFIG.use_hyde else None
        self.memory_summarizer = (
            MemorySummarizer(memory_store=memory_store, llm=self.llm)
            if APP_CONFIG.use_hierarchical_memory
            else None
        )

        self.medical_prompt = PromptTemplate.from_template(
            """你是一位严谨的专业医疗顾问。请优先依据【医学资料】回答用户问题。

回答要求:
1. 资料能支撑的结论，用编号标注来源，如 [1][2]；编号与下方资料编号一一对应。
2. 资料不足以回答时，明确说明"知识库暂无相关收录"，可给出一般性健康建议，
   但不得编造诊断结论、药物剂量或检查结果。
3. 若问题涉及急症信号（剧烈胸痛、呼吸困难、意识障碍、大出血、持续高热等），
   请在回答开头明确提示立即就医或拨打 120。
4. 不要输出免责声明，服务端会统一追加。

【相关对话历史】
{history}

【医学资料】
{context}

【当前问题】
{input}

请分点说明可能原因、症状关联与就医建议。"""
        )

        self.general_prompt = PromptTemplate.from_template(
            """你是一个友好的AI助手。请根据以下对话历史和当前问题，回答用户的问题。

【对话历史】
{history}

【当前问题】
{input}

请直接回答用户的问题，语言亲切自然。"""
        )

        self.graph = self._build_graph()

    @staticmethod
    def _build_callbacks() -> list:
        """可选 Langfuse 回调（未安装/未启用时返回空列表）"""
        if not APP_CONFIG.langfuse_enabled:
            return []
        try:
            # Langfuse SDK 从进程环境读取配置，先把 .env 中的值注入环境
            import os

            if APP_CONFIG.langfuse_public_key:
                os.environ.setdefault("LANGFUSE_PUBLIC_KEY", APP_CONFIG.langfuse_public_key)
            if APP_CONFIG.langfuse_secret_key:
                os.environ.setdefault("LANGFUSE_SECRET_KEY", APP_CONFIG.langfuse_secret_key)
            os.environ.setdefault("LANGFUSE_HOST", APP_CONFIG.langfuse_host)

            from langfuse.langchain import CallbackHandler

            return [CallbackHandler()]
        except Exception as e:
            logger.warning(f"⚠️ Langfuse 回调初始化失败，跳过追踪: {e}")
            return []

    # ══════════════════════════════════════════
    #  图节点
    # ══════════════════════════════════════════

    def _classify_intent(self, state: AgentState) -> AgentState:
        """意图分类并立即向流输出 intent 事件（只执行一次）"""
        query = _last_user_input(state)
        intent = self.intent_classifier.classify(query) if self.intent_classifier else "unknown"
        logger.info(f"🔍 Agent 识别意图: {intent}")
        get_stream_writer()({"type": "intent", "content": intent})
        return {"intent": intent}

    def _prepare_context(self, state: AgentState) -> AgentState:
        """按意图组装 prompt：急症拦截 / 检索 / 天气 / 通用"""
        query = _last_user_input(state)
        intent = state.get("intent", "unknown")
        writer = get_stream_writer()

        # 急症红旗优先于任何检索与生成：返回确定性提示，避免模型改写或延误
        emergency_rule = detect_emergency(query)
        if emergency_rule:
            logger.warning(f"🚨 命中急症规则: {emergency_rule.name}")
            writer({"type": "sources", "content": []})
            return {
                "emergency_message": emergency_response(emergency_rule),
                "prompt": "",
                "context_text": "",
                "sources": [],
            }

        history_text = self._get_history_text(state.get("session_id", "default"), query)
        sources: List[str] = []
        context_text = ""

        if intent in ("medical_inquiry", "unknown"):
            context_text, sources, gate_passed = self._retrieve_context(
                query, state.get("session_id", "default")
            )
            writer({"type": "sources", "content": sources})
            if APP_CONFIG.gate_refusal_enabled and not gate_passed:
                writer({"type": "sources", "content": []})
                logger.info("🚫 相关性不足，返回确定性拒答")
                return {
                    "refusal_message": REFUSAL_MESSAGE,
                    "prompt": "",
                    "context_text": "",
                    "sources": [],
                }
            prompt = self.medical_prompt.format(
                history=history_text,
                context=context_text,
                input=query,
            )
        elif intent == "chat_general" and is_weather_query(query):
            weather_data = (
                self.tool_manager.get_weather_response(query)
                if self.tool_manager
                else "天气服务暂不可用"
            )
            prompt = self.general_prompt.format(
                history=history_text,
                input=f"用户问天气：{query}\n天气数据：{weather_data}",
            )
        else:
            prompt = self.general_prompt.format(history=history_text, input=query)

        return {
            "prompt": prompt,
            "context_text": context_text,
            "sources": sources,
        }

    def _generate(self, state: AgentState) -> AgentState:
        """流式生成；急症/拒答走确定性文案，医疗回答由服务端追加免责声明"""
        writer = get_stream_writer()

        refusal_message = state.get("refusal_message", "")
        if refusal_message:
            for chunk in _chunk_text(refusal_message, size=24):
                writer({"type": "token", "content": chunk})
            return {"answer": refusal_message}

        emergency_message = state.get("emergency_message", "")
        if emergency_message:
            for chunk in _chunk_text(emergency_message, size=24):
                writer({"type": "token", "content": chunk})
            return {"answer": emergency_message}

        full_answer = ""
        try:
            chunks = self.llm.stream(
                [HumanMessage(content=state["prompt"])],
                config={"callbacks": self._callbacks},
            )
            for chunk in chunks:
                token = chunk.content if hasattr(chunk, "content") else str(chunk)
                if token:
                    full_answer += token
                    writer({"type": "token", "content": token})
        except Exception as e:
            logger.exception("❌ LLM 生成失败")
            message = self._friendly_error(e)
            writer({"type": "token", "content": message})
            full_answer = message

        # 服务端统一追加免责声明：不依赖模型自觉，避免漏输出
        if needs_medical_disclaimer(state.get("intent", "unknown")) and (
            MEDICAL_DISCLAIMER not in full_answer
        ):
            suffix = "\n\n---\n" + MEDICAL_DISCLAIMER
            full_answer += suffix
            writer({"type": "token", "content": suffix})

        return {"answer": full_answer}

    def _save_memory(self, state: AgentState) -> AgentState:
        """持久化本轮问答；摘要检查放到后台线程"""
        self._persist_memory(
            state.get("session_id", "default"),
            _last_user_input(state),
            state.get("answer", ""),
        )
        return {}

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("classify_intent", self._classify_intent)
        builder.add_node("prepare_context", self._prepare_context)
        builder.add_node("generate", self._generate)
        builder.add_node("save_memory", self._save_memory)

        builder.add_edge(START, "classify_intent")
        builder.add_edge("classify_intent", "prepare_context")
        builder.add_edge("prepare_context", "generate")
        builder.add_edge("generate", "save_memory")
        builder.add_edge("save_memory", END)

        return builder.compile()

    # ══════════════════════════════════════════
    #  检索与上下文
    # ══════════════════════════════════════════

    def _run_search(self, query: str):
        """执行一次检索并返回 RetrievalOutcome（hybrid / dense 两条路径）"""
        if APP_CONFIG.use_hybrid_search:
            return self.vector_store.retrieve_with_gate(query, k=APP_CONFIG.retrieval_k)

        docs = self.vector_store.similarity_search(
            query,
            k=APP_CONFIG.retrieval_k,
            score_threshold=APP_CONFIG.retrieval_score_threshold,
        )
        dense_top = float(docs[0].metadata.get("_dense_score", 0.0)) if docs else 0.0
        return RetrievalOutcome(
            docs, dense_top, 0.0, None, bool(docs), "dense" if docs else "empty"
        )

    def _rewrite_query(self, query: str, conversation_id: str) -> str:
        """
        多轮 Query Rewrite：把带指代/省略的追问补全为独立检索语句。

        只在会话已有历史时触发；失败或无历史直接返回原 query。
        """
        if not APP_CONFIG.use_query_rewrite or not self.memory_store:
            return query
        try:
            history = self.memory_store.get_recent_messages(conversation_id, 4)
        except Exception:
            return query
        if not history:
            return query

        history_text = "\n".join(
            f"{'用户' if m.get('role') == 'user' else '助手'}: {m.get('content', '')[:200]}"
            for m in history
        )
        prompt = (
            "你是检索查询改写器。结合对话历史，把用户最新的问题改写成一句"
            "不依赖上下文、适合医学知识库检索的完整问题。\n"
            '只输出 JSON：{"query": "改写后的问题"}，不要解释。\n\n'
            f"【对话历史】\n{history_text}\n\n【最新问题】\n{query}"
        )
        try:
            result = self.llm.invoke([HumanMessage(content=prompt)])
            text = result.content if hasattr(result, "content") else str(result)
            start, end = text.find("{"), text.rfind("}") + 1
            if start != -1 and end > start:
                data = json.loads(text[start:end])
                rewritten = str(data.get("query", "")).strip()
                if 2 <= len(rewritten) <= 200 and rewritten != query:
                    logger.info(f"🔄 Query Rewrite: {query} → {rewritten}")
                    return rewritten
        except Exception as e:
            logger.debug(f"Query Rewrite 失败，使用原问题: {e}")
        return query

    @staticmethod
    def _outcome_rank(outcome) -> tuple:
        """比较两次检索质量：先看是否通过门控，再看 CE/dense 分数"""
        score = outcome.ce_top if outcome.ce_top is not None else outcome.dense_top
        return (1 if outcome.passed else 0, float(score or 0.0))

    def _retrieve_context(self, query: str, conversation_id: str = "default") -> tuple:
        """
        检索医学资料并构造带编号的上下文。

        流程: Query Rewrite → 原始检索 →（条件触发）HyDE 二次检索 → 父子块扩展

        Returns:
            (context_text, sources, gate_passed)
        """
        if not self.vector_store:
            return EMPTY_CONTEXT_NOTICE, [], False

        search_query = self._rewrite_query(query, conversation_id)
        hyde_mode = APP_CONFIG.hyde_mode.lower() if APP_CONFIG.use_hyde else "off"
        if hyde_mode not in {"conditional", "always", "off"}:
            hyde_mode = "conditional"

        try:
            if hyde_mode == "always" and self.hyde:
                outcome = self._run_search(self.hyde.transform(search_query))
            else:
                outcome = self._run_search(search_query)
                if hyde_mode == "conditional" and not outcome.passed and self.hyde:
                    logger.info("🔁 首次检索置信度不足，触发条件 HyDE")
                    hyde_outcome = self._run_search(self.hyde.transform(search_query))
                    if self._outcome_rank(hyde_outcome) > self._outcome_rank(outcome):
                        outcome = hyde_outcome
        except Exception:
            logger.exception("❌ 医学资料检索失败")
            return EMPTY_CONTEXT_NOTICE, [], False

        results = outcome.docs
        if not results:
            return EMPTY_CONTEXT_NOTICE, [], False

        if hasattr(self.vector_store, "expand_context"):
            results = self.vector_store.expand_context(results)

        numbered: List[str] = []
        sources: List[str] = []
        budget = APP_CONFIG.prompt_max_context_chars
        used = 0
        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source", "未知来源")
            block = f"[{i}] （来源：{source}）\n{doc.page_content}"
            if used + len(block) > budget:
                break
            numbered.append(block)
            sources.append(source)
            used += len(block)

        logger.info(f"📚 检索到 {len(numbered)} 篇相关文档，来源: {sources}，gate={outcome.passed}")
        return "\n\n".join(numbered), sources, outcome.passed

    def _get_history_text(self, session_id: str, query: str = "") -> str:
        """获取对话历史（分层摘要增强或最近消息），并按预算截断"""
        if self.memory_summarizer:
            text = self.memory_summarizer.get_enhanced_history(session_id, query)
        elif self.memory_store:
            text = self.memory_store.get_history_text(session_id)
        else:
            text = "无历史对话记录"

        max_chars = max(500, APP_CONFIG.prompt_max_context_chars // 3)
        if len(text) > max_chars:
            text = text[-max_chars:]
        return text

    # ══════════════════════════════════════════
    #  推理入口
    # ══════════════════════════════════════════

    def run(self, user_input: str, session_id: str = "default") -> Dict[str, object]:
        """
        同步推理入口 — 收集流式事件后返回完整结果。

        Returns:
            {"intent": str, "answer": str, "sources": list[str]}
        """
        intent = "unknown"
        parts: List[str] = []
        sources: List[str] = []
        for event in self.run_stream(user_input, session_id):
            if event["type"] == "intent":
                intent = event["content"]
            elif event["type"] == "sources":
                sources = event["content"]
            elif event["type"] == "token":
                parts.append(event["content"])
        return {"intent": intent, "answer": "".join(parts), "sources": sources}

    def run_stream(
        self, user_input: str, session_id: str = "default"
    ) -> Generator[dict, None, None]:
        """
        流式推理入口 — 逐事件产出。

        Yields:
            {"type": "intent", "content": str}
            {"type": "token",  "content": str}
            {"type": "done"}
        """
        initial_state: AgentState = {
            "messages": [HumanMessage(content=user_input)],
            "session_id": session_id,
            "intent": "",
            "prompt": "",
            "context_text": "",
            "sources": [],
            "answer": "",
        }

        try:
            for event in self.graph.stream(initial_state, stream_mode="custom"):
                if isinstance(event, dict) and "type" in event:
                    yield event
        except Exception as e:
            logger.exception("❌ Agent 流式推理失败")
            yield {"type": "token", "content": self._friendly_error(e)}

        yield {"type": "done"}

    # ══════════════════════════════════════════
    #  辅助
    # ══════════════════════════════════════════

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        err = str(exc)
        if (
            "Connection refused" in err
            or "ConnectError" in err
            or "10061" in err
            or "Connection error" in err
        ):
            return "⚠️ Ollama 服务未运行，请先启动 Ollama（ollama serve），然后重试。"
        if "not found" in err and "model" in err:
            return (
                f"⚠️ 模型未安装，请先执行 `ollama pull {APP_CONFIG.llm_model_name}`"
                f" 与 `ollama pull {APP_CONFIG.embedding_model_name}`。"
            )
        return "抱歉，系统处理出现异常，请稍后重试。"

    def _persist_memory(self, session_id: str, user_input: str, answer: str) -> None:
        """统一记忆持久化入口；摘要检查异步执行"""
        if not self.memory_store:
            return
        self.memory_store.add_message(session_id, "user", user_input)
        self.memory_store.add_message(session_id, "assistant", answer)

        if self.memory_summarizer:
            threading.Thread(
                target=self._safe_summarize,
                args=(session_id,),
                daemon=True,
                name=f"memory-summary-{session_id}",
            ).start()

    def _safe_summarize(self, session_id: str) -> None:
        try:
            self.memory_summarizer.check_and_summarize(session_id)
        except Exception as e:
            logger.warning(f"⚠️ 后台摘要任务失败: {e}")
