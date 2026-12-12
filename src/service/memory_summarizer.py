"""
分层记忆模块 — 长对话历史摘要与语义检索（SQLite 存储）

核心机制:
  1. 未摘要消息数达到阈值后，取最旧一批交给 LLM 生成医学摘要
  2. 摘要写入 summaries 表，并将对应消息标记 summarized=1
  3. 新查询时对历史摘要做 embedding 余弦检索，取 Top-K 拼入上下文

存储:
  - ConversationStore.summaries / messages.summarized
  - 不再依赖 Redis List
"""

import numpy as np
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings

from config.app_config import APP_CONFIG
from src.utils.logger_config import logger

SUMMARY_PROMPT_CN = """请对以下对话进行医学摘要，保留所有关键医疗信息：

【对话记录】
{conversation}

【摘要要求】
- 保留症状描述、诊断意见、用药建议、检查结果等关键医疗信息
- 保留用户的主诉和病史
- 语言简洁，每条摘要控制在 100 字以内
- 如果对话中不包含医疗信息，仅输出"无医疗相关信息"

【医学摘要】"""


class MemorySummarizer:
    """分层记忆管理器（摘要持久化到 SQLite）"""

    def __init__(self, memory_store, llm: ChatOllama = None):
        self.memory_store = memory_store
        self.llm = llm or ChatOllama(
            model=APP_CONFIG.llm_model_name,
            temperature=0.1,
            base_url=APP_CONFIG.llm_base_url,
        )
        self._embedding = None

    @property
    def embedding(self):
        if self._embedding is None:
            try:
                self._embedding = OllamaEmbeddings(
                    model=APP_CONFIG.embedding_model_name,
                    base_url=APP_CONFIG.llm_base_url,
                )
            except Exception as e:
                logger.warning(f"⚠️ MemorySummarizer 嵌入模型加载失败: {e}")
        return self._embedding

    def summarize_conversation(self, messages: list[dict]) -> str:
        """调用 LLM 生成对话摘要；失败返回空字符串"""
        if not messages:
            return ""
        conversation_text = ""
        for msg in messages:
            role = "用户" if msg.get("role") == "user" else "助手"
            conversation_text += f"{role}: {msg.get('content', '')}\n"

        try:
            prompt = SUMMARY_PROMPT_CN.format(conversation=conversation_text)
            result = self.llm.invoke([HumanMessage(content=prompt)])
            summary = result.content if hasattr(result, "content") else str(result)
            logger.info(f"📝 对话摘要生成完成，长度: {len(summary)} 字")
            return summary
        except Exception as e:
            logger.warning(f"⚠️ 对话摘要生成失败: {e}")
            return ""

    def store_summary(self, conversation_id: str, messages: list[dict]) -> None:
        """摘要一批消息并写入 summaries 表（不回写消息标记）"""
        if not messages:
            return
        summary_text = self.summarize_conversation(messages)
        if not summary_text:
            return
        self.memory_store.add_summary(
            conversation_id=conversation_id,
            summary=summary_text,
            start_time=messages[0].get("timestamp", ""),
            end_time=messages[-1].get("timestamp", ""),
            turn_count=len(messages),
        )
        logger.info(f"✅ 摘要已存储，conversation_id={conversation_id}")

    def get_all_summaries(self, conversation_id: str) -> list[dict]:
        return self.memory_store.list_summaries(conversation_id)

    def retrieve_relevant_summaries(
        self, conversation_id: str, query: str, k: int = None
    ) -> list[str]:
        """按查询语义检索 Top-K 摘要"""
        if k is None:
            k = APP_CONFIG.memory_retrieval_k

        summaries = self.get_all_summaries(conversation_id)
        if not summaries:
            return []

        embed_model = self.embedding
        if embed_model:
            try:
                query_vec = embed_model.embed_query(query)
                summary_texts = [s["summary"] for s in summaries]
                summary_vecs = embed_model.embed_documents(summary_texts)

                query_np = np.array(query_vec)
                scores = []
                for sv in summary_vecs:
                    sv_np = np.array(sv)
                    sim = np.dot(query_np, sv_np) / (
                        np.linalg.norm(query_np) * np.linalg.norm(sv_np) + 1e-10
                    )
                    scores.append(sim)

                ranked = sorted(
                    zip(summary_texts, scores, strict=False),
                    key=lambda x: x[1],
                    reverse=True,
                )
                top_k = ranked[:k]
                logger.info(f"📚 语义检索到 {len(top_k)} 条相关摘要")
                return [item[0] for item in top_k]
            except Exception as e:
                logger.warning(f"⚠️ 摘要语义检索失败，回退最近摘要: {e}")

        return [s["summary"] for s in summaries[-k:]]

    def get_enhanced_history(self, conversation_id: str, query: str, recent_n: int = None) -> str:
        """近期对话 + 相关历史摘要"""
        recent_text = self.memory_store.get_history_text(conversation_id, recent_n)

        if not APP_CONFIG.use_hierarchical_memory:
            return recent_text

        relevant_summaries = self.retrieve_relevant_summaries(conversation_id, query)
        if not relevant_summaries:
            return recent_text

        summary_section = "\n\n【历史对话摘要（与当前问题相关）】\n"
        for i, summary_text in enumerate(relevant_summaries, 1):
            summary_section += f"摘要 {i}: {summary_text}\n"
        return recent_text + summary_section

    def check_and_summarize(self, conversation_id: str) -> None:
        """未摘要消息达到阈值时生成摘要并标记"""
        threshold = APP_CONFIG.memory_summary_turns
        if threshold <= 0:
            return

        messages = self.memory_store.get_unsummarized_messages(conversation_id, threshold + 1)
        if len(messages) < threshold:
            return

        batch = messages[:threshold]
        summary_text = self.summarize_conversation(batch)
        if not summary_text:
            return

        self.memory_store.add_summary(
            conversation_id=conversation_id,
            summary=summary_text,
            start_time=batch[0].get("timestamp", ""),
            end_time=batch[-1].get("timestamp", ""),
            turn_count=len(batch),
        )
        self.memory_store.mark_summarized([m["id"] for m in batch])
        logger.info(f"🗑️ 已摘要 {len(batch)} 条消息")


memory_summarizer = None
