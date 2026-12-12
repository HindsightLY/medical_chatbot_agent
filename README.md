# Medical Chatbot - 智能医疗健康咨询系统

基于 **RAG + LangGraph 1.x** 的智能医疗问答系统，支持 SSE 流式实时对话。
同步接口与流式接口共用同一条 Agent 管线；检索增强生成结合中文医学知识库，提供可溯源的医疗信息咨询。

## 快速开始

### 前置条件

- Python 3.12+
- [Ollama](https://ollama.ai) 服务已启动（默认 `http://localhost:11434`）
- Redis 服务已启动（默认 `127.0.0.1:6379`；不可用时自动降级为进程内记忆）

```bash
# 1. 拉取模型（bge-m3 为中文检索模型，qwen3 为生成模型）
ollama pull bge-m3
ollama pull qwen3:8b

# 2. 安装依赖
pip install -r requirements.txt

# 3. 初始化配置（按需填写第三方密钥与服务鉴权）
cp .env.example .env

# 4. 重排序模型（HF 网络受限时推荐 ModelScope）
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3', local_dir='models/bge-reranker-v2-m3')"
# 在 .env 中设置 RERANKER_MODEL_NAME=./models/bge-reranker-v2-m3

# 5. 构建/更新索引（可选，启动时也会自动差分同步）
python -m src.ingest

# 6. 启动 API
python src/main.py --api
```

> 首次启动会用 `bge-m3` 建立索引；之后按文件 sha256 增量更新，只重嵌变更文档。
> 重排序模型也可直接用 HF 仓库名，设置 `HF_OFFLINE=false` 首次下载；
> 低配机器可改用 `BAAI/bge-reranker-base` 或 `USE_RERANKING=false`。
> 启动后打开页面注册账号即可开始多会话对话；`AUTH_REQUIRED=false` 可临时关闭登录。

### CLI 模式

```bash
python src/main.py
```

### Docker Compose

```bash
# 首次启动后拉取模型
docker compose up -d
docker compose exec ollama ollama pull qwen3:8b
docker compose exec ollama ollama pull bge-m3
docker compose exec app python -m src.ingest
# http://localhost:8000
```

`data/`（SQLite + 索引）与 `models/`（重排序权重）通过 volume 挂载，不打进镜像。

## 项目结构

```
medical_chatbot/
├── config/
│   └── app_config.py           # pydantic-settings 配置（.env / 环境变量覆盖）
├── data/
│   ├── disease/                # 医疗知识文档（.txt / .md）
│   ├── chroma_db/              # ChromaDB 持久化索引（不入库）
│   ├── index_manifest.json     # 增量索引文件指纹
│   └── app.db                  # SQLite：用户 / 会话 / 消息 / 摘要
├── eval/
│   ├── golden_set.jsonl        # 检索/回答评测集
│   ├── negative_set.jsonl      # 门控负样本 + 边缘正样本
│   ├── run_eval.py             # retrieval / answers / gate 三种模式
│   └── calibrate_gate.py       # 门控阈值校准
├── tests/                      # pytest 单元测试（无需 Ollama）
├── src/
│   ├── main.py                 # 入口：API / CLI + trace_id 中间件
│   ├── ingest.py               # 索引差分同步命令
│   ├── api/
│   │   ├── deps.py             # 登录鉴权 / API Key / 限流
│   │   ├── auth_router.py      # 注册 / 登录 / 退出 / me
│   │   └── routers/
│   │       ├── chat_router.py  # 问答 + 多会话 + SSE
│   │       └── cli_router.py   # 命令行交互
│   ├── service/
│   │   ├── agent.py            # 单一 LangGraph 管线（同步/流式共用）
│   │   ├── vector_store.py     # 混合检索 + RRF + 门控 + 父子块
│   │   ├── index_manager.py    # 增量索引（sha256 差分）
│   │   ├── db.py               # SQLite 连接与建表
│   │   ├── auth_store.py       # scrypt 密码 + 令牌
│   │   ├── conversation_store.py# 会话 / 消息 / 摘要
│   │   ├── memory_summarizer.py# 分层记忆（后台摘要）
│   │   ├── document_loader.py  # 语义分块 + disease metadata
│   │   ├── hyde_transformer.py # HyDE（条件触发）
│   │   ├── intent_classifier.py# 三引擎意图分类
│   │   ├── safety.py           # 急症红旗 + 拒答 + 免责声明
│   │   ├── bert_classifier.py  # 语义示例匹配
│   │   └── tool_manager.py     # 天气 / 闲聊
│   │   └── system_initializer.py
│   ├── tools/                  # LangChain 工具 & 第三方 API
│   ├── static/index.html       # 前端：安全 markdown / 引用 chip / 停止 / 反馈 / API Key
│   └── utils/                  # 日志（可选 JSON）/ 文本工具
├── pyproject.toml              # ruff / pytest 配置
├── requirements.txt
└── requirements-dev.txt
```

## 核心流程

```
登录用户 → 会话（conversation_id）
用户输入
  → IntentClassifier.classify()           (一次分类，路由层不再重复)
  → prepare_context
      ├─ 急症红旗命中 → 确定性 120 提示（跳过检索与 LLM）
      ├─ medical_inquiry / unknown
      │    → Query Rewrite（有历史时）
      │    → 病种 metadata 过滤 + 混合检索（BM25+Dense+RRF+Reranker）
      │    → 相关性门控不足 → 条件触发 HyDE 二次检索
      │    → 仍不足 → 确定性拒答；通过 → 父子块扩展 → 编号引用上下文
      ├─ chat_general + 天气       → 高德 API → 通用模板
      └─ chat_general / system     → 通用模板
  → generate（流式逐 token；服务端追加免责声明）
  → save_memory（SQLite messages/summaries；摘要检查后台线程）
```

- **同步 `/api/chat`** 与 **流式 `/api/chat/stream`** 走同一张状态图，行为一致
- 医疗回答要求标注资料编号 `[1][2]`，资料不足时明确说明而非编造
- **急症红旗**（胸痛+呼吸困难、意识障碍、大出血等）命中后跳过检索与 LLM，
  直接返回确定性急救提示（立即拨打 120）
- **相关性门控**：检索置信度不足时返回确定性拒答，不让模型拿无关资料硬答
- 医疗类回答的免责声明由**服务端统一追加**，不依赖模型自觉

### SSE 协议

```
: connected                                      ← 连接建立
data: {"conversation_id":"...","title":"..."}    ← 会话事件（自动创建时）
data: {"intent":"medical_inquiry"}               ← 意图事件
data: {"sources":["感冒.txt"]}                   ← 检索来源（医疗意图）
data: "头痛"                                      ← 逐 token
...
data: [DONE]                                     ← 终止信号
```

## API 接口

默认 `AUTH_REQUIRED=true`：需先注册/登录（HttpOnly Cookie），或使用 `X-API-Key` 服务账号。
除 `/api/chat/health` 外均需认证。

### 认证

```bash
# 注册（自动登录并写入 Cookie）
curl -c cookies.txt -X POST http://localhost:8000/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"password123"}'

# 登录
curl -c cookies.txt -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"password123"}'

# 当前用户 / 退出
curl -b cookies.txt http://localhost:8000/api/auth/me
curl -b cookies.txt -X POST http://localhost:8000/api/auth/logout
```

### 多会话

```bash
GET    /api/chat/conversations                  # 会话列表
POST   /api/chat/conversations {"title": "..."} # 新建
PATCH  /api/chat/conversations/{id} {"title": "..."}
DELETE /api/chat/conversations/{id}
GET    /api/chat/conversations/{id}/messages?limit=50
```

### `POST /api/chat/stream` — 流式对话

```bash
curl -N -b cookies.txt -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "头痛怎么办", "conversation_id": "已有会话ID可选"}'
```

### `POST /api/chat` — 普通对话

```bash
curl -b cookies.txt -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "头痛怎么办"}'

# 响应: {"intent":"...","answer":"...","sources":["感冒.txt"],"conversation_id":"...","title":"..."}
```

> 旧字段 `session_id` 仍可作为 `conversation_id` 的兼容别名。

### `POST /api/chat/daily_news` — 新闻

需要 `NEWS_API_KEY`；未配置时返回失败原因。

### `POST /api/chat/feedback` — 回答反馈

```bash
curl -X POST http://localhost:8000/api/chat/feedback \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"session_id":"user-001","rating":1,"query":"感冒几天能好","answer":"..."}'
```

反馈追加写入 `data/feedback.jsonl`（已 gitignore），可用于扩充评测集。

### `GET /api/chat/health` — 健康检查（公开）

```json
{
  "status": "ok",
  "components": {"vector_store": true, "memory_store": true, "agent": true},
  "index": {"embedding_model": "bge-m3", "reranker": "BAAI/bge-reranker-v2-m3"},
  "errors": []
}
```

## 评测与测试

```bash
# 单元测试（不依赖 Ollama / Redis）
pytest

# 静态检查
ruff check src config tests eval

# 检索评测：Hit@K / MRR
python eval/run_eval.py --mode retrieval --k 6

# 门控评测：负样本拒答召回率 / 正样本误拒率
python eval/run_eval.py --mode gate

# 门控阈值校准（输出分数分布与建议阈值）
python eval/calibrate_gate.py

# 端到端回答评测（需要 Ollama）
python eval/run_eval.py --mode answers --limit 10
```

基线结果归档在 `eval/results/`：当前检索 Hit@6/MRR = 1.000，
门控拒答召回 88.2%、误拒 4.8%（阈值 `RETRIEVAL_MIN_CE_SCORE=0.36`）。

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| Web 框架 | FastAPI | 同步接口走线程池，SSE 支持断开取消 |
| LLM | Qwen3 (Ollama) | 本地部署，可经 `.env` 切换模型 |
| 嵌入模型 | BGE-M3 (Ollama) | 1024 维，中文检索 |
| 向量数据库 | ChromaDB | 索引指纹 + 增量同步 |
| 用户与会话 | SQLite | scrypt 密码、令牌、会话/消息/摘要持久化 |
| 对话记忆 | SQLite + 可选 Redis 限流 | 多会话历史持久化 |
| Agent 框架 | LangGraph 1.x | 单一 StateGraph，同步/流式共用 |
| 文档分块 | SemanticChunker | 余弦距离断点，可回退固定分块 |
| 检索策略 | BM25 + Dense + RRF + Cross-Encoder | 病种过滤 → 融合 → 重排 → 门控 |
| 重排序 | BGE Reranker v2 m3 | 多语言 Cross-Encoder |
| 查询增强 | Query Rewrite + 条件 HyDE + 父子块 | 均可配置开关 |
| 意图分类 | BERT / LLM / 关键词 | 三引擎级联降级 |
| 前端 | 原生 HTML + Fetch ReadableStream | 登录、会话侧栏、引用、停止、反馈 |
| 可观测性 | trace_id 日志 / 可选 Langfuse | `LOG_JSON=true` 输出结构化日志 |
| 外部 API | 高德天气 / 聚合数据新闻 | 需在 `.env` 配置密钥 |

## 配置

所有配置见 `.env.example`，关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `LLM_MODEL_NAME` | `qwen3:8b` | 生成模型 |
| `EMBEDDING_MODEL_NAME` | `bge-m3` | 嵌入模型（变更后自动重建索引） |
| `RERANKER_MODEL_NAME` | `BAAI/bge-reranker-v2-m3` | 重排序模型（建议本地路径） |
| `AUTH_REQUIRED` | `true` | 是否强制登录；false 为匿名开发模式 |
| `AUTH_TOKEN_TTL_DAYS` | `7` | 登录令牌有效期 |
| `COOKIE_SECURE` | `false` | HTTPS 部署时设为 true |
| `DB_PATH` | `data/app.db` | SQLite 路径 |
| `RETRIEVAL_K` | `6` | 检索文档数 |
| `RETRIEVAL_MIN_CE_SCORE` | `0.36` | 门控 CE 阈值（校准值） |
| `GATE_REFUSAL_ENABLED` | `true` | 置信度不足时确定性拒答 |
| `USE_DISEASE_FILTER` | `true` | 病种 metadata 过滤 |
| `CONTEXT_EXPAND_NEIGHBORS` | `1` | 父子块扩展半径 |
| `USE_QUERY_REWRITE` | `true` | 多轮问题改写 |
| `HYDE_MODE` | `conditional` | conditional / always / off |
| `API_KEY` | 空 | 服务账号鉴权（可选） |
| `RATE_LIMIT_PER_MINUTE` | `30` | 每用户 / Key / IP 每分钟请求数 |
| `PROMPT_MAX_CONTEXT_CHARS` | `6000` | 注入 prompt 的上下文字符预算 |

## 安全说明

- 第三方密钥与服务鉴权 Key 只从 `.env` / 环境变量读取，不再写入代码
- `.env`、`data/app.db`、`models/` 均已加入 `.gitignore`
- 密码使用 scrypt 加盐哈希，令牌仅以 sha256 形式存库；Cookie 为 HttpOnly + SameSite=Lax
- HTTPS 部署时设置 `COOKIE_SECURE=true`；跨域前端需改用 Bearer Token
- 医疗回答仅供参考，不能替代专业医生诊断；出现急症请立即就医

---

> **⚠️ 免责声明**: 本系统提供的医疗信息仅供参考，不能替代专业医疗建议。
> 如有健康问题，请咨询专业医生。
