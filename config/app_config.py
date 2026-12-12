"""
应用配置模块 — 基于 pydantic-settings 统一管理配置与密钥

配置来源优先级:
  1. 进程环境变量
  2. 项目根目录 .env 文件
  3. 本文件中的默认值

敏感信息（第三方 API Key、服务鉴权 Key）不再写入代码，
请复制 .env.example 为 .env 后填写。

全局单例 APP_CONFIG 被各业务模块引用；所有值均由环境变量 / .env 覆盖。
"""

import os
from typing import List, Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.utils.logger_config import logger

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AppConfig(BaseSettings):
    """
    应用配置类。

    字段名即环境变量名（大小写不敏感），并兼容部分历史变量名：
      - LLM_BASE_URL 兼容 OLLAMA_BASE_URL
      - NEWS_API_KEY 兼容 JUHE_NEWS_API_KEY
    """

    model_config = SettingsConfigDict(
        env_file=(os.path.join(_PROJECT_ROOT, ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── 路径 ──
    project_root: str = _PROJECT_ROOT
    data_dir: str = Field(default_factory=lambda: os.path.join(_PROJECT_ROOT, "data"))
    disease_dir: str = Field(default_factory=lambda: os.path.join(_PROJECT_ROOT, "data", "disease"))
    chroma_persist_dir: str = Field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, "data", "chroma_db")
    )

    # ── LLM（生成 / 分类 / 闲聊） ──
    llm_model_name: str = "qwen3:8b"
    llm_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("LLM_BASE_URL", "OLLAMA_BASE_URL"),
    )
    llm_temperature: float = 0.1
    llm_request_timeout: int = 120

    # ── 嵌入模型 ──
    # bge-m3 对中文医疗语料召回显著优于 nomic-embed-text（1024 维）
    embedding_model_name: str = "bge-m3"

    # ── API 服务 ──
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])

    # ── 服务安全 ──
    # 为空表示开发模式（不校验），生产环境务必在 .env 中设置
    api_key: str = ""
    rate_limit_per_minute: int = 30
    login_rate_limit_per_minute: int = 10

    # ── 用户登录 / 会话持久化 ──
    auth_required: bool = True
    auth_token_ttl_days: int = 7
    cookie_name: str = "medical_session"
    cookie_secure: bool = False
    db_path: str = Field(default_factory=lambda: os.path.join(_PROJECT_ROOT, "data", "app.db"))

    # ── 文档分块 ──
    chunk_size: int = 500
    chunk_overlap: int = 100
    use_semantic_chunking: bool = True  # 是否使用语义分块
    semantic_chunk_min_size: int = 200  # 语义块最小字符数
    semantic_chunk_max_size: int = 800  # 语义块最大字符数
    semantic_chunk_breakpoint_percentile: int = 80  # 断点百分位阈值

    # ── Hugging Face 镜像 / 离线模式 ──
    hf_mirror: str = "https://hf-mirror.com"
    # 首次下载 BERT / 重排序模型时设为 false，下载完成后改回 true
    hf_offline: bool = True

    # ── 意图分类器 ──
    use_bert_classifier: bool = True
    bert_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    bert_classifier_threshold: float = 0.45  # 余弦相似度阈值，低于此值返回 unknown

    # ── HyDE 查询转换 ──
    use_hyde: bool = True
    hyde_temperature: float = 0.1

    # ── 检索 ──
    retrieval_k: int = 6
    retrieval_score_threshold: float = 0.3
    use_hybrid_search: bool = True  # 是否启用混合检索（向量 + BM25）
    use_reranking: bool = True  # 是否启用 Cross-Encoder 重排序
    hybrid_prefetch_k: int = 20  # 混合检索预取数
    rrf_k: int = 60  # RRF 融合常数
    rerank_top_k: int = 6  # 重排序后返回数
    # 送入 Cross-Encoder 的候选数（CPU 上重排成本与候选数近似线性）
    rerank_candidates: int = 6
    # 自适应重排：RRF Top1 / Top2 得分比 ≥ 该值时视为排序已明确，跳过重排
    rerank_skip_ratio: float = 1.5
    # Cross-Encoder 输入截断长度（CPU 延迟与序列长度近似平方关系）
    reranker_max_length: int = 256

    # ── 相关性门控 / 拒答 ──
    gate_refusal_enabled: bool = True
    retrieval_min_dense_score: float = 0.52
    retrieval_min_rrf: float = 0.031
    # bge-reranker 输出为 0–1 相关性分数；校准结果：误拒 4.8% / 拒答召回 88%
    retrieval_min_ce_score: float = 0.36

    # ── RAG 增强 ──
    use_disease_filter: bool = True
    context_expand_neighbors: int = 1
    use_query_rewrite: bool = True
    hyde_mode: str = "conditional"  # conditional | always | off
    # 多语言 Cross-Encoder（中文效果远好于英文 ms-marco 模型）
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"

    # ── Redis 对话记忆 ──
    redis_host: str = "127.0.0.1"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    redis_ttl: int = 86400  # Redis key 过期时间（秒）
    redis_socket_timeout: int = 3

    # ── 分层记忆 ──
    use_hierarchical_memory: bool = True
    memory_summary_turns: int = 20  # 超过多少条消息触发摘要
    memory_summary_max_age: int = 30  # 保留的最大摘要数
    memory_retrieval_k: int = 3  # 检索返回的相关摘要数
    memory_max_history_messages: int = 10  # 注入 prompt 的最近消息数

    # ── 上下文预算（按字符估算，防止超长 prompt） ──
    prompt_max_context_chars: int = 6000

    # ── ChromaDB ──
    chroma_collection_name: str = "medical_docs"
    index_manifest_path: str = Field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, "data", "index_manifest.json")
    )

    # ── 可观测性 ──
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"
    log_json: bool = False

    # ── 城市列表（天气查询正则匹配用） ──
    common_cities: List[str] = Field(
        default_factory=lambda: [
            "北京",
            "上海",
            "广州",
            "深圳",
            "杭州",
            "南京",
            "苏州",
            "天津",
            "重庆",
            "成都",
            "武汉",
            "西安",
            "青岛",
            "大连",
            "厦门",
            "宁波",
            "长沙",
            "郑州",
            "济南",
            "福州",
            "合肥",
            "太原",
            "石家庄",
            "沈阳",
            "长春",
            "哈尔滨",
            "昆明",
            "南宁",
            "海口",
            "兰州",
            "银川",
            "西宁",
            "乌鲁木齐",
            "拉萨",
            "呼和浩特",
            "香港",
            "澳门",
            "台北",
        ]
    )

    # ── 高德天气 API ──
    amap_api_key: str = Field(default="", validation_alias=AliasChoices("AMAP_API_KEY"))
    amap_weather_url: str = "https://restapi.amap.com/v3/weather/weatherInfo"

    # ── 新闻 API ──
    news_api_key: str = Field(
        default="", validation_alias=AliasChoices("NEWS_API_KEY", "JUHE_NEWS_API_KEY")
    )
    valid_news_types: List[str] = Field(
        default_factory=lambda: [
            "top",
            "shehui",
            "guonei",
            "guoji",
            "yule",
            "tiyu",
            "junshi",
            "keji",
            "caijing",
            "shishang",
        ]
    )

    @field_validator("rate_limit_per_minute")
    @classmethod
    def _validate_rate_limit(cls, v: int) -> int:
        if v < 0:
            raise ValueError("rate_limit_per_minute 不能为负数")
        return v

    def ensure_data_dirs(self):
        """创建 data/disease/chroma_db 目录（首次运行必需）"""
        for attr in ["data_dir", "disease_dir", "chroma_persist_dir"]:
            path = getattr(self, attr)
            if not os.path.exists(path):
                os.makedirs(path, exist_ok=True)
                logger.info(f"✅ 创建目录: {path}")

    def missing_secrets(self) -> List[str]:
        """返回缺失的可选第三方密钥名（用于启动日志，不阻塞运行）"""
        missing = []
        if not self.amap_api_key:
            missing.append("AMAP_API_KEY")
        if not self.news_api_key:
            missing.append("NEWS_API_KEY")
        return missing


APP_CONFIG = AppConfig()

# HuggingFace 运行时环境统一在此注入，保证 API / CLI / 评测脚本行为一致。
# 首次下载 BERT / 重排序模型时设置 HF_OFFLINE=false。
os.environ.setdefault("HF_ENDPOINT", APP_CONFIG.hf_mirror)
os.environ.setdefault("HF_HUB_OFFLINE", "1" if APP_CONFIG.hf_offline else "0")


def get_app_config() -> AppConfig:
    """获取全局配置单例"""
    return APP_CONFIG
