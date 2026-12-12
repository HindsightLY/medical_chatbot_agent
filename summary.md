# 医疗咨询 AI — 项目现状总结

> 更新时间：2026-12-12
> 本轮完成：第 4 步（相关性门控）+ 第 5 步（增量索引/部署）+ 用户登录与多会话 + 6.5 四项 RAG 优化

---

## 1. 一句话概览

医疗 RAG + LangGraph 1.x 问答系统，现已具备**主流应用形态**：
用户名密码登录、SQLite 持久化多会话、引用/反馈/停止生成前端；
检索侧有**病种过滤、父子块、Query Rewrite、条件 HyDE、相关性门控与拒答**；
索引按文件 sha256 增量更新；提供 docker-compose 部署骨架。

运行时：Ollama（qwen3:8b + bge-m3）、本地 bge-reranker-v2-m3、Redis（限流可选）、SQLite（用户/会话）。

---

## 2. 当前架构

### 2.1 请求链路

```
浏览器（登录 → 会话侧栏 → SSE）
   │ Cookie / API Key
   ▼
FastAPI
   ├─ /api/auth/*            注册 / 登录 / 退出 / me
   ├─ /api/chat/conversations 会话 CRUD + 历史消息
   └─ /api/chat[/stream]     问答
        │  归属校验 → 自动建会话
        ▼
LangGraph StateGraph
   ├─ classify_intent
   ├─ prepare_context
   │    ├─ 急症规则命中 → 确定性 120 提示
   │    ├─ Query Rewrite（有历史）
   │    ├─ 病种 metadata 过滤 → BM25+Dense+RRF+Reranker
   │    ├─ 门控不足 → 条件 HyDE 二次检索
   │    ├─ 仍不足 → 确定性拒答
   │    └─ 通过 → 父子块扩展 → 编号引用上下文
   ├─ generate（流式 + 服务端免责声明）
   └─ save_memory（SQLite）
```

### 2.2 数据模型（SQLite `data/app.db`）

| 表 | 用途 |
|----|------|
| `users` | 用户名、scrypt 密码哈希、服务账号 |
| `auth_tokens` | sha256(token)、有效期（默认 7 天） |
| `conversations` | 归属用户、标题、创建/更新时间 |
| `messages` | 角色、内容、`summarized` 标记 |
| `summaries` | 分层记忆摘要 |

---

## 3. 技术栈

| 层 | 选型 | 状态 |
|----|------|------|
| Web | FastAPI + Uvicorn | 保留 |
| 认证 | scrypt + 随机令牌 + HttpOnly Cookie / Bearer | **新增** |
| 会话存储 | SQLite（WAL，短连接） | **新增** |
| Agent | LangGraph 1.0 StateGraph | 保留 |
| LLM | Qwen3 8B（Ollama） | 升级 |
| 嵌入 | BGE-M3 | 升级 |
| 重排 | bge-reranker-v2-m3（ModelScope 本地权重） | 升级 |
| 向量库 | ChromaDB（索引指纹 + 增量） | 升级 |
| 检索 | BM25 + Dense + RRF + CE + 门控 | 升级 |
| RAG 增强 | 病种过滤 / 父子块 / Query Rewrite / 条件 HyDE | **新增** |
| 记忆 | SQLite 摘要 + 最近消息 | 升级 |
| 前端 | 原生 HTML/JS：登录、侧栏、markdown、引用、停止、反馈 | 升级 |
| 工程 | pytest 60 / ruff / GitHub Actions / compose | 升级 |

---

## 4. 本轮新增/升级清单

| 项 | 实现 |
|----|------|
| 用户注册/登录/退出 | `auth_store.py` + `auth_router.py`；密码 scrypt，令牌入库哈希 |
| 多会话 | `conversation_store.py`；列表/新建/改名/删除/历史分页，强制归属校验 |
| 前端登录 + 侧栏 | 登录/注册遮罩、会话列表、新建、切换恢复历史、退出、移动端折叠 |
| 相关性门控 | dense/RRF/CE 分数保留到 metadata，`decide_gate()` 纯函数 |
| 确定性拒答 | 门控失败跳过 LLM，返回固定说明 + 免责声明 |
| 门控评测/校准 | `negative_set.jsonl`、`--mode gate`、`calibrate_gate.py` |
| 增量索引 | sha256 manifest、按文件增删改、`python -m src.ingest` |
| 病种过滤 | 文件名推导 `disease` metadata，命中病名时过滤并自动回退 |
| 父子块 | 命中 chunk 扩展相邻块合并上下文（预算内） |
| Query Rewrite | 有历史时把追问改写为独立检索语句 |
| 条件 HyDE | 首次检索门控失败才触发第二次 HyDE 检索 |
| 部署 | 单阶段 Dockerfile（非 root）+ docker-compose（ollama/redis/app） |

---

## 5. 验证基线（2026-12-12）

| 项目 | 结果 |
|------|------|
| 单元测试 | **60 passed** |
| 静态检查 | ruff 全绿 |
| 检索 | Hit@6 = **1.000**，MRR = **1.000**（含病种过滤/父子块/条件 HyDE） |
| 门控 | 负样本拒答召回 **88.2%**，正样本误拒 **4.8%**（CE 阈值 0.36） |
| 增量索引 | noop 跳过 embedding；新增 1 文件仅重嵌 1  chunk；删除清理成功 |
| 浏览器 E2E | 注册→自动登录→2 个会话→刷新后会话仍在→切换恢复历史→退出登录 ✅ |
| 急症路径 | 51ms 返回 120 提示，不调用 LLM |
| 部署 | 本机无 Docker，`docker compose` 未实际运行（配置已提供） |

结果文件：`eval/results/retrieval_20261212_183512.json`、
`gate_20261212_183250.json`、`gate_calibration_20261212_182940.json`。

---

## 6. 已知限制

| # | 限制 | 建议 |
|---|------|------|
| 1 | 改名使用原生 prompt，自动化测试中会被浏览器自动关闭 | 换成内联模态框（体验更主流） |
| 2 | 无邮箱验证、找回密码、OAuth | 公网产品化时补 |
| 3 | CSRF 仅依赖 SameSite=Lax + JSON | 跨站场景加 CSRF token |
| 4 | BM25 每次增量后全量重建 | 文档上千后持久化 tokenized corpus |
| 5 | 仍使用 Chroma 私有 `_collection` API | 封装稳定接口 |
| 6 | SQLite 每次操作短连接 | 高并发换连接池/异步驱动 |
| 7 | Query Rewrite / HyDE 为额外 LLM 调用 | 已条件触发，可按延迟关闭 |
| 8 | 限流 Redis 不可用时仅单进程有效 | 多 worker 统一 Redis |
| 9 | 无 PII 脱敏与审计日志 | Presidio/正则 + 日志分级 |
| 10 | 新闻正文未做注入清洗 | `<context>` 隔离 + 长度限制 |
| 11 | Docker 镜像未实测 | 有 Docker 环境时构建验证 |
| 12 | 旧 Redis `memory_store.py` 保留但不再承载历史 | 下线或仅作降级 |

---

## 7. 下一步建议

**短期（1–2 天）**
1. 改名改为内联模态框，补前端自动化测试。
2. `--mode answers` 跑 10 条生成基线，记录关键词覆盖率。
3. Docker 环境构建镜像并跑 compose 冒烟。

**中期（1–2 周）**
1. Ragas/DeepEval 接入（faithfulness / context recall），夜间跑 Ollama，CI 跑 BM25 检索。
2. 语义缓存（无历史问题、非拒答、非急症）。
3. 全链路 async（redis.asyncio / httpx / sse-starlette）。
4. Langfuse 自托管 + Prometheus 指标（检索耗时、拒答率、缓存命中）。
5. BM25 持久化、Chroma 稳定接口封装、PII 脱敏。
6. 内部 admin 页：用户/会话/反馈查看与清理。

---

## 8. 运行速查

```bash
pip install -r requirements-dev.txt
ollama pull bge-m3 && ollama pull qwen3:8b
python -m src.ingest              # 差分同步（首次全量）
python src/main.py --api          # http://localhost:8000
pytest && ruff check src config tests eval

# 浏览器打开后注册账号即可
# 语言脚本可用 API Key 模式：.env 设置 API_KEY 且请求带 X-API-Key
```

---

> **免责声明**：本系统输出仅为健康信息参考，不能替代专业医生诊断；
> 出现急症请立即就医或拨打 120。
