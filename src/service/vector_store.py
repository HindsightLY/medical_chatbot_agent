"""
向量存储管理模块 — ChromaDB 创建、加载、混合检索、重排序

混合检索流水线（各阶段可由 APP_CONFIG 独立开关）:
  1. 稠密检索: ChromaDB 余弦相似度（Top-N，N = hybrid_prefetch_k）
  2. 稀疏检索: BM25 关键词匹配（jieba 分词 + BM25Okapi，Top-N）
  3. RRF 融合: Reciprocal Rank Fusion 合并稠密和稀疏排序结果
  4. Cross-Encoder 重排序（可选）: BAAI/bge-reranker-v2-m3 逐对打分

外部依赖:
  - ChromaDB（持久化向量库）
  - OllamaEmbeddings（文本转向量）
  - jieba（中文分词）
  - sentence-transformers（可选，重排序用）

被 system_initializer.py 调用，通过 system_initializer.vector_store 暴露给 agent.py。
"""

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import jieba
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from rank_bm25 import BM25Okapi

from config.app_config import APP_CONFIG
from src.utils.logger_config import logger


def reciprocal_rank_fusion(
    dense_ranks: dict,
    bm25_ranks: dict,
    k: int = 60,
) -> dict:
    """
    Reciprocal Rank Fusion — 合并两路排序结果。

    每个文档得分 = Σ 1 / (k + rank + 1)，只在出现过的排序列表中计分。

    Args:
        dense_ranks: doc_id → dense 排序位置（0-based）
        bm25_ranks:  doc_id → BM25 排序位置（0-based）
        k:           平滑常数（默认 60）

    Returns:
        doc_id → 融合得分
    """
    fused: dict = {}
    for ranks in (dense_ranks, bm25_ranks):
        for doc_id, rank in ranks.items():
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return fused


@dataclass(frozen=True)
class RetrievalOutcome:
    """一次检索的置信度结果"""

    docs: list
    dense_top: float
    rrf_top: float
    ce_top: Optional[float]
    passed: bool
    reason: str = ""


def decide_gate(
    dense_top: float,
    rrf_top: float,
    ce_top: Optional[float],
    min_dense: float,
    min_rrf: float,
    min_ce: float,
) -> tuple[bool, str]:
    """
    相关性门控决策（纯函数，便于校准与单测）。

    优先使用 Cross-Encoder 分数；未触发重排时用 dense + RRF 双阈值。
    """
    if ce_top is not None:
        passed = ce_top >= min_ce
        return passed, ("ce_pass" if passed else "ce_low")
    passed = dense_top >= min_dense and rrf_top >= min_rrf
    if passed:
        return True, "dense_rrf_pass"
    return False, ("dense_low" if dense_top < min_dense else "rrf_low")


class VectorStoreManager:
    """
    向量存储管理器

    职责:
      - 创建/加载 ChromaDB 集合（懒加载，磁盘持久化）
      - 构建 BM25 倒排索引（用于稀疏检索）
      - 提供混合检索（稠密 + 稀疏 + RRF 融合 + 可选重排序）
      - 提供纯稠密检索接口（兼容旧接口）

    RRF 计算说明:
      每个文档的最终得分 = Σ 1/(rrf_k + rank)
      稠密和稀疏分别在 rank 位置上给分。
      对于只在 BM25 中命中的文档，稠密 rank 为 None，不贡献稠密分数。
    """

    def __init__(self, persist_dir: str = None):
        self.persist_dir = persist_dir if persist_dir is not None else APP_CONFIG.chroma_persist_dir
        self.embedding = self._create_embedding_model()

        os.makedirs(self.persist_dir, exist_ok=True)
        logger.info(f"📁 ChromaDB 存储目录: {self.persist_dir}")

        self._vector_store = None  # Chroma 实例（懒加载）
        self._bm25_index = None  # BM25Okapi 实例
        self._bm25_docs: List[Tuple[str, str, dict]] = []  # [(doc_id, text, metadata)]
        self._reranker = None  # Cross-Encoder 模型实例
        self._reranker_unavailable = False  # 加载失败后不再重试
        self._disease_vocab_cache: List[str] | None = None

    # ══════════════════════════════════════════
    #  ChromaDB 懒加载
    # ══════════════════════════════════════════

    @property
    def vector_store(self):
        """懒加载 ChromaDB：首次访问时从磁盘加载"""
        if self._vector_store is None:
            self._vector_store = self.load_vector_store()
        return self._vector_store

    def _create_embedding_model(self) -> OllamaEmbeddings:
        return OllamaEmbeddings(
            model=APP_CONFIG.embedding_model_name, base_url=APP_CONFIG.llm_base_url
        )

    @staticmethod
    def _index_signature() -> dict:
        """
        索引指纹 — 用于判断磁盘索引是否与当前配置兼容。

        更换 embedding 模型或分块策略后，旧索引的向量空间已失效，
        必须重建，否则检索结果会静默劣化。
        """
        return {
            "embedding_model": APP_CONFIG.embedding_model_name,
            "chunk_method": "semantic" if APP_CONFIG.use_semantic_chunking else "fixed",
            "chunk_size": APP_CONFIG.chunk_size,
            "chunk_overlap": APP_CONFIG.chunk_overlap,
        }

    def _collection_name(self) -> str:
        """
        集合名带上索引指纹，避免旧索引与新向量空间混用。

        例: medical_docs__bge_m3_semantic_500
        切换 embedding / 分块参数后会自动落到新集合，旧集合保持只读不受影响。
        """
        sig = self._index_signature()
        raw = f"{APP_CONFIG.chroma_collection_name}__{sig['embedding_model']}_{sig['chunk_method']}_{sig['chunk_size']}"
        return re.sub(r"[^A-Za-z0-9_-]+", "_", raw)

    # ══════════════════════════════════════════
    #  ChromaDB 加载/创建
    # ══════════════════════════════════════════

    def load_vector_store(self) -> Optional[Chroma]:
        """
        从磁盘加载已持久化的 ChromaDB 集合

        若 persist_dir 存在且非空，尝试加载已有 ChromaDB；
        加载成功后自动确保 BM25 索引已构建。
        """
        try:
            if os.path.exists(self.persist_dir) and os.listdir(self.persist_dir):
                logger.info(f"🔄 尝试加载 ChromaDB 从: {self.persist_dir}")
                vector_store = Chroma(
                    persist_directory=self.persist_dir,
                    embedding_function=self.embedding,
                    collection_name=self._collection_name(),
                )

                # 索引指纹校验：集合名已携带指纹，此处校验防止元数据被手工改动
                expected = self._index_signature()
                actual = vector_store._collection.metadata or {}
                stale_fields = [key for key, value in expected.items() if actual.get(key) != value]
                if stale_fields:
                    logger.warning(
                        f"⚠️ 磁盘索引指纹异常（{', '.join(stale_fields)}），"
                        f"将使用新集合重建，旧集合保留。"
                    )
                    self._vector_store = None
                    return None

                count = vector_store._collection.count()
                logger.info(f"✅ 成功加载 ChromaDB，包含 {count} 个文档")
                self._vector_store = vector_store
                self._ensure_bm25()
                return vector_store
            else:
                logger.info(f"📁 ChromaDB 目录不存在或为空: {self.persist_dir}")
                return None
        except Exception:
            logger.exception("❌ 加载 ChromaDB 失败")
            return None

    def _delete_collection_if_exists(self) -> None:
        """删除当前指纹对应的集合（用于重建前清理空集合/残缺集合）"""
        try:
            existing = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding,
                collection_name=self._collection_name(),
            )
            existing.delete_collection()
            logger.info("🧹 已清理旧集合，准备重建")
        except Exception:
            # 集合不存在时 Chroma 会抛异常，属正常情况
            pass

    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """
        创建新的 ChromaDB 集合并持久化到磁盘

        重建前会删除同名集合，避免上次失败留下的空集合导致
        metadata 无法写入、下次启动再次误判为"指纹异常"而重复重建。

        Args:
            documents: Document 列表（已分块）

        Returns:
            Chroma 实例（同时构建了 BM25 索引）
        """
        if not documents:
            raise ValueError("文档列表为空，无法创建向量库")

        logger.info(f"🔄 开始创建 ChromaDB，文档数量: {len(documents)}")
        self._delete_collection_if_exists()

        try:
            vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embedding,
                persist_directory=self.persist_dir,
                collection_name=self._collection_name(),
                collection_metadata=self._index_signature(),
            )
            # 显式写入指纹，确保加载时能正确识别索引版本
            try:
                vector_store._collection.modify(metadata=self._index_signature())
            except Exception as e:
                logger.warning(f"⚠️ 写入索引指纹失败: {e}")

            count = vector_store._collection.count()
            logger.info(f"✅ ChromaDB 创建成功并保存到: {self.persist_dir}")
            logger.info(f"📊 ChromaDB 统计: 总文档数 = {count}")

            self._vector_store = vector_store
            self._build_bm25_index(documents)
            return vector_store

        except Exception:
            logger.exception("❌ 创建 ChromaDB 失败")
            # 清理可能创建了一半的空集合，避免下次启动误以为是可用索引
            self._delete_collection_if_exists()
            raise

    # ══════════════════════════════════════════
    #  BM25 索引
    # ══════════════════════════════════════════

    def _build_bm25_index(self, documents: List[Document] = None):
        """
        构建 BM25 倒排索引

        使用 jieba 中文分词后创建 BM25Okapi 实例。
        优先使用传入的 Document 列表（create 时），否则从已加载的 ChromaDB 集合中读取。

        Args:
            documents: 可选的 Document 列表，不传则从已加载的 ChromaDB 读取
        """
        try:
            if documents is not None:
                raw_texts = [d.page_content for d in documents]
                metadatas = [d.metadata for d in documents]
            else:
                if not self._vector_store:
                    logger.warning("⚠️ ChromaDB 未加载，无法构建 BM25 索引")
                    return
                collection = self._vector_store._collection
                all_data = collection.get(include=["documents", "metadatas"])
                if not all_data or not all_data.get("documents"):
                    return
                raw_texts = all_data["documents"]
                metadatas = all_data["metadatas"]

            tokenized_corpus = []
            self._bm25_docs = []

            for i, text in enumerate(raw_texts):
                tokens = list(jieba.cut(text))
                tokenized_corpus.append(tokens)
                meta = metadatas[i] if i < len(metadatas) else {}
                doc_id = f"{meta.get('source', '')}_{meta.get('chunk_index', i)}"
                self._bm25_docs.append((doc_id, text, meta))

            self._bm25_index = BM25Okapi(tokenized_corpus)
            logger.info(f"✅ BM25 索引构建完成，共 {len(tokenized_corpus)} 个文档")

        except Exception as e:
            logger.warning(f"⚠️ BM25 索引构建失败，降级为纯稠密检索: {e}")
            self._bm25_index = None

    def _ensure_bm25(self):
        """确保 BM25 索引已构建（懒加载触发器）"""
        if self._bm25_index is None and self._vector_store is not None:
            self._build_bm25_index()

    # ══════════════════════════════════════════
    #  Cross-Encoder 重排序
    # ══════════════════════════════════════════

    @property
    def reranker(self):
        """
        懒加载 Cross-Encoder 重排序模型

        模型: BAAI/bge-reranker-v2-m3（可配置）
        依赖: sentence-transformers 库（可选，未安装时静默跳过）

        加载失败后设置 `_reranker_unavailable`，后续检索不再重复尝试与告警。
        """
        if self._reranker is None and APP_CONFIG.use_reranking and not self._reranker_unavailable:
            try:
                from sentence_transformers import CrossEncoder

                # 支持 HF 仓库名或本地目录（相对路径按项目根目录解析）
                model_ref = APP_CONFIG.reranker_model_name
                if not os.path.isabs(model_ref) and (
                    model_ref.startswith(".") or os.path.sep in model_ref
                ):
                    model_ref = os.path.join(APP_CONFIG.project_root, model_ref)

                # local_files_only 保证离线模式下不会触发网络下载；
                # 未缓存时立即抛错并降级为 RRF 排序结果。
                self._reranker = CrossEncoder(
                    model_ref,
                    device=APP_CONFIG.reranker_device,
                    local_files_only=APP_CONFIG.hf_offline,
                    max_length=APP_CONFIG.reranker_max_length,
                )
                logger.info(
                    f"✅ Cross-Encoder 重排序模型加载完成: {APP_CONFIG.reranker_model_name}"
                )
            except ImportError:
                self._reranker_unavailable = True
                logger.warning("⚠️ sentence-transformers 未安装，跳过 Cross-Encoder 重排序")
            except Exception as e:
                self._reranker_unavailable = True
                logger.warning(
                    f"⚠️ Cross-Encoder 加载失败（本次进程内不再重试）: {e}。"
                    f"如需启用，请先设置 HF_OFFLINE=false 完成模型下载。"
                )
        return self._reranker

    # ══════════════════════════════════════════
    #  相似度搜索（纯稠密）
    # ══════════════════════════════════════════

    def similarity_search(
        self, query: str, k: int = None, score_threshold: float = None
    ) -> List[Document]:
        """
        纯稠密向量检索（兼容旧接口）

        内部调用 ChromaDB 的 similarity_search_with_relevance_scores()，
        然后按 score_threshold 过滤。

        Args:
            query: 查询文本
            k: 返回文档数（默认 APP_CONFIG.retrieval_k）
            score_threshold: 相似度阈值（默认 APP_CONFIG.retrieval_score_threshold）

        Returns:
            过滤后的 Document 列表
        """
        if k is None:
            k = APP_CONFIG.retrieval_k
        if score_threshold is None:
            score_threshold = APP_CONFIG.retrieval_score_threshold

        if not self._vector_store:
            logger.warning("⚠️ ChromaDB 未加载，无法执行搜索")
            return []

        try:
            results = self._vector_store.similarity_search_with_relevance_scores(query, k=k)
            filtered = [doc for doc, score in results if score >= score_threshold]
            logger.info(f"🔍 稠密检索: 共 {len(results)} 个，过滤后 {len(filtered)} 个")
            return filtered
        except Exception:
            logger.exception(f"❌ 搜索失败（query前50字: {query[:50]}）")
            return []

    # ══════════════════════════════════════════
    #  混合检索 + 重排序（主入口）
    # ══════════════════════════════════════════

    def hybrid_search(
        self, query: str, k: int = None, filters: dict | None = None
    ) -> List[Document]:
        """
        混合检索 (BM25 + Dense + RRF) → 可选 Cross-Encoder 重排序 → 返回 Top-K

        Args:
            query: 查询文本
            k: 返回文档数
            filters: 元数据过滤（如 {"disease": "感冒"}）；BM25 路径同步过滤
        """
        if k is None:
            k = APP_CONFIG.retrieval_k

        if not self._vector_store:
            logger.warning("⚠️ ChromaDB 未加载，无法执行检索")
            return []

        prefetch_k = APP_CONFIG.hybrid_prefetch_k
        doc_map: dict = {}  # doc_id → Document
        dense_rank_map: dict = {}  # doc_id → dense 排序位置
        dense_score_map: dict = {}  # doc_id → dense 相关性分数

        # ── Step 1: 稠密检索 ──
        try:
            dense_kwargs = {"k": prefetch_k}
            if filters:
                dense_kwargs["filter"] = filters
            dense_results = self._vector_store.similarity_search_with_relevance_scores(
                query, **dense_kwargs
            )
            for rank, (doc, score) in enumerate(dense_results):
                doc_id = self._doc_id(doc)
                doc_map[doc_id] = doc
                dense_rank_map[doc_id] = rank
                dense_score_map[doc_id] = float(score)
            logger.info(f"🔍 稠密检索完成: {len(dense_results)} 个结果")
        except Exception as e:
            logger.warning(f"⚠️ 稠密检索失败: {e}")

        # ── Step 2: BM25 稀疏检索 ──
        self._ensure_bm25()
        bm25_rank_map: dict = {}
        if self._bm25_index and self._bm25_docs:
            try:
                query_tokens = list(jieba.cut(query))
                bm25_scores = self._bm25_index.get_scores(query_tokens)
                bm25_ranked = sorted(
                    range(len(bm25_scores)),
                    key=lambda i: bm25_scores[i],
                    reverse=True,
                )
                for idx in bm25_ranked:
                    _doc_id, text, meta = self._bm25_docs[idx]
                    if filters and any(meta.get(key) != value for key, value in filters.items()):
                        continue
                    if len(bm25_rank_map) >= prefetch_k:
                        break
                    rank = len(bm25_rank_map)
                    bm25_rank_map[_doc_id] = rank
                    if _doc_id not in doc_map:
                        doc_map[_doc_id] = Document(page_content=text, metadata=meta)
                logger.info(f"🔍 BM25 检索完成: {len(bm25_rank_map)} 个结果")
            except Exception as e:
                logger.warning(f"⚠️ BM25 检索失败: {e}")

        if not doc_map:
            logger.warning("⚠️ 检索结果为空")
            return []

        # ── Step 3: RRF 融合 ──
        fused = reciprocal_rank_fusion(dense_rank_map, bm25_rank_map, APP_CONFIG.rrf_k)
        rrf_score_map = dict(fused)
        scored_docs = [(doc_map[doc_id], score) for doc_id, score in fused.items()]
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        logger.info(f"🔀 RRF 融合完成: {len(scored_docs)} 个结果")

        # ── Step 4: Cross-Encoder 重排序（仅在 RRF 排序不够明确时触发） ──
        reranker_model = self.reranker
        ce_score_map: dict = {}
        top_ratio = (
            scored_docs[0][1] / scored_docs[1][1]
            if len(scored_docs) > 1 and scored_docs[1][1] > 0
            else float("inf")
        )
        if reranker_model and APP_CONFIG.use_reranking and len(scored_docs) > 1:
            if top_ratio >= APP_CONFIG.rerank_skip_ratio:
                logger.info(f"⏭️ RRF 头部差异明显（ratio={top_ratio:.2f}），跳过重排序")
            else:
                try:
                    # 只重排 RRF 前 N 个候选，控制 CPU 延迟；剩余结果保持原顺序
                    candidate_count = min(len(scored_docs), APP_CONFIG.rerank_candidates)
                    candidates = scored_docs[:candidate_count]
                    pairs = [[query, doc.page_content] for doc, _ in candidates]
                    ce_scores = reranker_model.predict(pairs)
                    reranked = sorted(
                        zip([d for d, _ in candidates], ce_scores, strict=False),
                        key=lambda x: x[1],
                        reverse=True,
                    )
                    for doc, score in reranked:
                        ce_score_map[self._doc_id(doc)] = float(score)
                    scored_docs = reranked + scored_docs[candidate_count:]
                    logger.info(f"🎯 Cross-Encoder 重排序完成（候选 {candidate_count}）")
                except Exception as e:
                    logger.warning(f"⚠️ Cross-Encoder 重排序失败: {e}")

        # ── Step 5: 返回 Top-K（分数写入 metadata 供门控/调试） ──
        final_docs: List[Document] = []
        for doc, _score in scored_docs[:k]:
            doc_id = self._doc_id(doc)
            doc.metadata["_rerank_score"] = _score
            doc.metadata["_rrf_score"] = float(rrf_score_map.get(doc_id, 0.0))
            doc.metadata["_dense_score"] = float(dense_score_map.get(doc_id, 0.0))
            if doc_id in ce_score_map:
                doc.metadata["_ce_score"] = ce_score_map[doc_id]
            final_docs.append(doc)
        logger.info(f"📚 最终返回 {len(final_docs)} 个文档")
        return final_docs

    def retrieve_with_gate(
        self, query: str, k: int = None, filters: dict | None = None
    ) -> RetrievalOutcome:
        """
        带相关性门控（+ 病种过滤）的检索。

        - 查询命中病名时先按 disease metadata 过滤
        - 过滤后结果过少时自动回退无过滤检索，避免召回饥饿
        """
        effective_filters = filters
        detected = None
        if effective_filters is None and APP_CONFIG.use_disease_filter:
            detected = self.detect_disease(query)
            if detected:
                effective_filters = {"disease": detected}
                logger.info(f"🦠 病种过滤: {detected}")

        docs = self.hybrid_search(query, k=k, filters=effective_filters)

        if detected and len(docs) < min(k or APP_CONFIG.retrieval_k, 2):
            logger.info(f"↩️ 病种过滤结果不足（{len(docs)}），回退无过滤检索")
            docs = self.hybrid_search(query, k=k)

        if not docs:
            return RetrievalOutcome([], 0.0, 0.0, None, False, "empty")

        top_meta = docs[0].metadata
        dense_top = float(top_meta.get("_dense_score", 0.0))
        rrf_top = float(top_meta.get("_rrf_score", 0.0))
        ce_top = top_meta.get("_ce_score")
        ce_top = float(ce_top) if ce_top is not None else None

        passed, reason = decide_gate(
            dense_top,
            rrf_top,
            ce_top,
            APP_CONFIG.retrieval_min_dense_score,
            APP_CONFIG.retrieval_min_rrf,
            APP_CONFIG.retrieval_min_ce_score,
        )
        log = logger.info if passed else logger.warning
        log(
            f"🧭 相关性门控: passed={passed} reason={reason} "
            f"dense={dense_top:.3f} rrf={rrf_top:.4f} ce={ce_top}"
        )
        return RetrievalOutcome(docs, dense_top, rrf_top, ce_top, passed, reason)

    # ── 病种识别 / 父子块扩展 ──

    def _disease_vocab(self) -> List[str]:
        """从知识库文件名生成病种词表（按长度降序，优先长匹配）"""
        if self._disease_vocab_cache is None:
            try:
                stems = [
                    os.path.splitext(name)[0]
                    for name in os.listdir(APP_CONFIG.disease_dir)
                    if os.path.splitext(name)[1].lower() in {".txt", ".md", ".mdx"}
                ]
                self._disease_vocab_cache = sorted(
                    {s for s in stems if len(s) >= 2}, key=len, reverse=True
                )
            except OSError:
                self._disease_vocab_cache = []
        return self._disease_vocab_cache

    def detect_disease(self, query: str) -> str | None:
        """查询中是否出现明确的病种名称"""
        if not query:
            return None
        for disease in self._disease_vocab():
            if disease in query:
                return disease
        return None

    def expand_context(self, docs: List[Document], radius: int | None = None) -> List[Document]:
        """
        父子块扩展：把命中 chunk 的相邻块合并进来，改善上下文完整性。

        每个原始命中仍对应一个 Document（同一来源合并），引用编号不变。
        """
        if radius is None:
            radius = APP_CONFIG.context_expand_neighbors
        if radius <= 0 or not docs or not self._vector_store:
            return docs

        cache: dict[str, dict[int, Document]] = {}
        expanded: List[Document] = []
        for doc in docs:
            source = doc.metadata.get("source")
            chunk_index = doc.metadata.get("chunk_index")
            if not source or chunk_index is None:
                expanded.append(doc)
                continue
            try:
                chunk_index = int(chunk_index)
            except (TypeError, ValueError):
                expanded.append(doc)
                continue

            if source not in cache:
                try:
                    data = self._vector_store._collection.get(
                        where={"source": source}, include=["documents", "metadatas"]
                    )
                    mapping: dict[int, Document] = {}
                    for text, meta in zip(
                        data.get("documents") or [], data.get("metadatas") or [], strict=False
                    ):
                        idx = meta.get("chunk_index")
                        if idx is not None:
                            mapping[int(idx)] = Document(page_content=text, metadata=meta)
                    cache[source] = mapping
                except Exception as e:
                    logger.warning(f"⚠️ 父子块读取失败: {e}")
                    cache[source] = {}

            mapping = cache[source]
            indices = sorted(
                i for i in range(chunk_index - radius, chunk_index + radius + 1) if i in mapping
            )
            if len(indices) <= 1:
                expanded.append(doc)
                continue
            merged_text = "\n".join(mapping[i].page_content for i in indices)
            meta = dict(doc.metadata)
            meta["_expanded_chunks"] = len(indices)
            expanded.append(Document(page_content=merged_text, metadata=meta))

        logger.info(f"🧩 父子块扩展: {len(docs)} → {len(expanded)} 个上下文块")
        return expanded

    # ══════════════════════════════════════════
    #  工具方法
    # ══════════════════════════════════════════

    @staticmethod
    def _doc_id(doc: Document) -> str:
        """生成文档的唯一标识（source + chunk_index）"""
        return f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_index', '')}"

    def get_retriever(self, k: int = None, score_threshold: float = None):
        """
        获取 LangChain Retriever 对象（兼容旧接口）

        返回 ChromaDB 的 as_retriever() 包装，支持 LangChain 原生链调用。
        """
        if not self._vector_store:
            return None
        return self._vector_store.as_retriever(
            search_kwargs={
                "k": k or APP_CONFIG.retrieval_k,
                "score_threshold": score_threshold or APP_CONFIG.retrieval_score_threshold,
            }
        )
