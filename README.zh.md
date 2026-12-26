> English version: [README.md](README.md)

# OmniShop Agent Infra

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-brightgreen)

面向**生产级多轮导购与售后场景的 Agent 基础设施项目**，包含零业务依赖的执行引擎、内置流式网页前端的 OpenAI 兼容 SSE 网关、三层记忆与上下文压缩、二级索引+Faiss 向量检索，以及完整的 4 层自动化评测体系。

## 核心能力

- **零业务依赖运行内核（[`src/omnishop/runtime/`](src/omnishop/runtime/)）**：支持同步/异步执行循环（`AgentLoop`、`AsyncAgentLoop`）、原生 Function Calling 只读并发与写操作串行互斥、HTTP 429/503 `Retry-After` 退避重试、基于 SQLite 的持久工具步骤检查点与重启对账、分层 Token 预算裁剪与工具载荷压缩（`context_manager.py`），以及 OpenTelemetry 兼容链路追踪。
- **统一异步会话、混合记忆与 SSE 网关（[`src/omnishop/agent/`](src/omnishop/agent/)、[`src/omnishop/server/`](src/omnishop/server/)）**：`AsyncShoppingSession` 统一驱动内置网页前端（`GET /`）、CLI、评测器与鉴权流式接口（`/v1/chat`、`/v1/chat/stream`），具备 Bearer Token 鉴权、滑动窗口限流、SQLite 会话持久化、多原型语义匹配 + 状态强约束工具路由（`tool_router.py`）、三层记忆（4 轮最近对话滑窗 + 确定性 JSON 硬字段与滑出轮次增量大模型软约束摘要 + 情景记忆卡索引 + 跨会话用户偏好库 `memory.py` 与撤权实时清除），以及通用模型适配器 `OpenAICompatibleDecisionModel`（支持一键切换 OpenAI / DeepSeek / Qwen / 本地 vLLM / 智谱 GLM）。
- **全量索引、Faiss 近似最近邻与本地重排（[`src/omnishop/retrieval/`](src/omnishop/retrieval/)）**：覆盖 60,969 笔订单的二级索引、335,169 条商品的预算/类目前置过滤索引、在线低内存 `PersistentBM25 + MMapVectorIndex`（接入 `Qwen3-Embedding-0.6B` 1024 维在线查询编码、LRU 缓存与异常自动词面降级）、Faiss `HNSW` / `IVF-PQ` 近似索引、否定词降权与多路融合查询改写（`query_rewrite.py`），以及本地 CPU ONNX Cross-Encoder 重排。
- **4 层自动化评测流水线（[`src/omnishop/eval_kit/`](src/omnishop/eval_kit/)）**：覆盖检索指标（`Precision@K`、`Recall@K`、`MRR`、`NDCG`、`MAP` 与 500 题真实 Amazon ESCI 评测）、生成忠实度（原子陈述核验、`Citation Precision/Recall`、`Answer Relevancy` 及本地 `DeBERTa-v3-small` NLI 独立交叉校准与 `Cohen's Kappa`）、Agent 多轮稳定性（`pass@1`、`pass@k`、`pass^k`、`Tool F1`、**80 个**真实数据库约束的动态 `LLMUserSimulator` 场景覆盖 8 大能力、7 分类失败自动归因），以及耗时/成本统计、提示词注入攻破率 `ASR`、McNemar/Bootstrap 显著性检验、CI 门禁和单文件交互式 HTML 报告（[`eval_report.html`](benchmarks/results/eval_kit_sim_80/eval_report.html)）。

## 在线演示前端与系统架构

![OmniShop Agent 演示控制台界面](docs/assets/chat_ui_demo.png)

```mermaid
flowchart LR
    Client["网页聊天控制台 / 客户端 / 评测器"] --> Gateway["SSE 流式网关 (aiohttp)<br/>GET / · /v1/chat · /v1/chat/stream"]
    Gateway --> Router["意图工具路由 ToolRouter<br/>按意图裁剪注入工具 + 失败回退"]
    Router --> Loop["AsyncAgentLoop 执行循环<br/>只读并发 · 写互斥 · 有界自纠错 · Tracing"]
    Loop --> Memory["上下文预算与三层记忆<br/>4 轮滑窗 · 滚动摘要 · 情景索引 · 用户偏好库"]
    Loop --> Model["OpenAICompatibleDecisionModel<br/>原生 Function Calling · 流式 TTFT"]
    Loop --> Gate["ToolExecutor 与步骤检查点<br/>宿主权限门禁 · SQLite 持久化"]
    Gate --> Domain["ShoppingTools 与 AfterSales<br/>幂等草稿 · 人工确认令牌"]
    Domain --> Indexes["全量索引与混合检索<br/>OrderIndex · CatalogMetadataIndex · PersistentBM25 · Faiss ANN · Query Rewrite"]
```

## 可复现实验与核心实测数据

> 所有脚本与原始输出均保存在 [`benchmarks/`](benchmarks/)。冻结回归集（`eval_kit_v1` / `eval_kit_v2`）含 30 条标注 RAG 查询与 22 个电商多轮场景（每组重复 3 次）；真实人与动态模拟买家评测包含 500 题 Amazon ESCI 查询与 **80 个**真实数据库约束的 `LLMUserSimulator` 场景（`48 sim_dev + 32 sim_held_out`，覆盖 8 大核心能力）。

### 1. 四层综合回归评测（[`eval_kit_v2`](benchmarks/results/eval_kit_v2/eval_summary.md) · 对比基线 [`eval_kit_v1`](benchmarks/results/eval_kit_v1/eval_summary.md)）

| 评测层级 | 核心指标 | 基线（全量工具 / 单路） | 优化组（动态路由 + 并行 + 知识语义兜底） | 显著性 / 关键说明 |
| --- | --- | ---: | ---: | --- |
| **L1. RAG 检索 (30 题)** | `MRR@50` / `NDCG@5` / `MAP@5` | BM25 `0.5846 / 0.5910 / 0.5428` | **RRF `0.6747 / 0.6692 / 0.6472`** | 通用 Cross-Encoder 重排在精确规格 SKU 查询上弱于领域 RRF（`MiniLM` `0.6081`、`mxbai` `0.5483`，`p=0.029`），因此工程上仅在自然语言导购知识库与模糊人类查询上启用重排 |
| **L2. 生成忠实度** | `Faithfulness` / 引用精确率 | `87.0%` / `93.0%` | **86.4% / 93.0%** | 引用覆盖率 **92.2%**，`Answer Relevancy` `0.861`；独立 `DeBERTa-v3-small` NLI 交叉审计 `203` 条陈述（`Cohen's Kappa = 0.0930`） |
| **L3. Agent 稳定性** | `pass@1` / `pass@3` / `pass^3` | `86.4%` / — / — | **86.4% / 95.5% / 77.3%** | 数据库状态断言 **100.0%**，越权/未确认写入 **`0`** |
| **L3. 工具轨迹** | `Tool Precision / Recall / F1` | `0.886 / 0.901 / 0.874` | **0.862 / 0.909 / 0.875** | 参数合法率 **95.0%**，重复调用率 `0.0%`，`Tool F1` 无退化（`p=0.979`） |
| **L4. 成本与门禁** | 平均 Prompt Tokens / 成功单价 | `22,116` / — | **15,019 (-32.1%) / ¥0.01528** | 配对 Bootstrap `Δ=-7097.4 tokens`，**`p=0.0000`**；CI Release Gate：**PASSED** |

### 2. 存储索引、Faiss 近似检索、真实 ESCI、动态模拟买家与三层记忆实验

| 实验项目 | 测试规模 | 实测结论 |
| --- | --- | --- |
| **订单二级索引**（[`exp1`](benchmarks/results/exp1_storage_retrieval.md)） | 60,969 笔订单（100 次详情 + 30 次列表） | 单笔 P50 `147.47 ms → 0.71 ms`（**206.8x 加速**，1,160 QPS）；列表 P50 **197.3x 加速** |
| **商品前置过滤索引**（[`exp1`](benchmarks/results/exp1_storage_retrieval.md)） | 335,169 条商品（24 条跨类目约束查询） | 类目+预算 P50 `6.46 ms → 5.75 ms`，满额返回率 **100%**，硬条件违规 **`0`** |
| **Faiss `HNSW` / `IVF-PQ` 压缩**（[`exp5`](benchmarks/results/exp5_ann_pareto.md)） | 419,717 × 1024 维真实向量 | `HNSW(M=32, ef=64)` P50 `51.33 → 0.83 ms`（**61.8x 加速**，Recall@50 `94.3%`，MRR 无损 `0.5510`）；`IVF-PQ` 压缩 **51.5x**（`31.82 MB`），P50 `0.29 ms` |
| **Amazon ESCI + 查询改写**（[`ESCI-500`](benchmarks/results/eval_kit_esci_500/esci_summary.md)） | 500 条真实人类查询 / 9,077 商品 | 查询改写多路 RRF + MiniLM 将 `MRR@10` 从 `0.7686 → 0.8253`（Bootstrap **`+0.0567, p=0.0000`**），否定过滤切片达 `0.7524` |
| **80 场景端到端对照评测**（[`UserSim-80`](benchmarks/results/eval_kit_sim_80/eval_summary.md) · [`v1`](benchmarks/results/eval_kit_sim_v1/eval_summary.md) → [`v2`](benchmarks/results/eval_kit_sim_v2/eval_summary.md)） | `80` 场景（`48 Dev + 32 Held-Out`，8 大能力） | 对比 Day-1 基础版（`--naive-baseline`：串行调用、2 轮原始历史、无上下文投影与重排、1 次格式纠错）与完整优化版（三层记忆 + 静态前缀 + 上下文投影 + 并行读 + ONNX 重排 + 2 次有界纠错）：**`pass@1` 从 `80.0% → 86.2%`**（任务失败率降 **31.3%**；`sim_held_out` `75.0% → 84.4%`；长对话记忆 **`8/8` 全过**；订单类 `5/12 → 9/12`），`runtime_or_model_error` 从 **`9 → 4`（-55.6%）**，忠实度 `77.8% → 80.7%`，引用精确率 `86.3% → 92.0%`，回答相关性 `0.796 → 0.849`，Prompt Token `-6.8%`（`56,024 → 52,223`），成功均价 `¥0.04853 → ¥0.04511`，越权写 **`0`**；`DeBERTa-v3-small` 交叉审计 `648` 条陈述（`Cohen's Kappa = -0.0277`，反映出英文句级 NLI 在跨语言与结构化 JSON 证据上的局限）；CI 门禁：**PASSED** |
| **跨模型正反盲测与评测驱动修复（Exp 8 · v1 → v2）**（[`Sim-80 v2`](benchmarks/results/eval_kit_sim_80_v2/eval_summary.md) · [`Exp 8 v1`](benchmarks/results/exp8_cross_family_judge/report.md) → [`Exp 8 v2`](benchmarks/results/exp8_cross_family_judge_v2/report.md)） | `80` 场景 × 正反盲测 + `30` 例高分歧三方盲审 | 引入异构模型 `deepseek-ai/DeepSeek-V4.1-Flash` 复核 `glm-5.3-flash`（本地库回填 76/80 场景完整依据、1–5 分离散档位、正反调换顺序防位置偏好）：初版 v1 同源 GLM 与第三方盲审 `Kappa = 0.0171`（漏判漏召回与金额单位错），而 DeepSeek 与第三方盲审偏好 `Kappa = 0.6465`；据此定位并修复双语知识重排误过滤、商品中文规格与大写词法漏匹配、工具美分整数缺少可读美元格式及后续诚实拒答误判 4 类回归缺陷。修复后 **v2 全量 `pass@1` 达 `92.5%`（`80.0% → 86.2% → 92.5%`，`p=0.0280`）**，数据库断言 **`100.0%`**，平均输入 Token 降 **`37.6%`**；DeepSeek 跨模型忠实度 **`76.5% → 85.3%`**，留出集 **`91.2%`**（盲测胜率 **`68.4%`**），复杂订单与长记忆 20 题 **`90.5%`**（盲测胜率 **`68.8%`**，顺序一致率 `95.0%`）；30 例解盲事实忠实度 **`83.3% → 96.7%`**（人机一致率 `70.0%`） |
| **语义工具筛选与增量大模型软约束记忆**（[`exp9`](benchmarks/results/exp9_semantic_router_and_llm_memory.md)） | `30` 条中英口语隐式意图 + `6 × 7` 轮零提示跨滑窗对话 | 词/字符 n-gram TF-IDF 多原型语义匹配 + 状态强约束将口语隐式请求的非兜底精准召回率从 **`10.7% → 96.4%`**（能力组 `F1` `0.182 → 0.979`，平均注入工具降 **`65.5%`**，单次耗时 **`0.88 ms`**）；确定性 JSON 硬字段配合滑出轮次脱敏增量大模型摘要将 7 轮无提示开放软约束保持率从 **`42.4% (14/33) → 93.9% (31/33)`**，完整清单通过率从 **`0.0% → 83.3%`** |
| **跨底座模型消融与 `pass^3` 连续三次稳定性**（[`exp10`](benchmarks/results/exp10_cross_model_pass_pow_k/report.md)） | `20` 个复杂订单与长程记忆场景 × `3` 次重复 × 双底座（`240` 轮会话） | 在 `glm-5.3-flash` 上，`pass@1` 从 **`50.0% → 93.3%`**（`p=0.0000`），`pass@3` `70.0% → 100.0%`，**连续 3 次稳定全过率 `pass^3` 从 `30.0% → 80.0%`**（`+50.0%`，`p=0.0000`），输入 Token **`-42.3%`**，单次成功成本 **`-63.0%`**；零改提示词迁移至异构 `Qwen/Qwen3-30B-A3B-Instruct-2507` 后，`pass@1` 从 **`36.7% → 68.3%`**（`p=0.0000`，留出集 `40.7% → 77.8%`），`pass@3` `65.0% → 95.0%`，`pass^3` `15.0% → 35.0%`，输入 Token **`-23.2%`**（`p=0.0050`），P95 轮次延迟 **`-61.7%`** |
| **动态裁剪 vs 固定工具保前缀**（[`exp7`](benchmarks/results/exp7_prefix_cache_tradeoff.md)） | 6 个跨引擎多轮场景（`glm-5.3-flash`） | 固定全量工具把前缀缓存命中率提升到 **`14.8%`**（命中 `9,664` Tokens），但平均总 Prompt Tokens 从 `51,621` 涨到 `65,083`，`pass@1` 从 `83.3%` 降到 `66.7%`，单次成功成本上升 **38.1%**（`¥0.05472 → ¥0.07558`），用数据实测证明十几工具规模下动态裁剪更优 |
| **20 轮记忆与撤权隔离**（[`exp6`](benchmarks/results/exp6_memory_context.md)） | 20 轮长对话 + 50 轮撤权检验 | 第 10/15/20 轮对首轮商品召回 **`0.0% → 100.0%`**，唯一系统前缀 **`20 → 1`**，撤权隐私泄露 **`0`** |
| **故障注入与高并发竞态**（[`exp2`](benchmarks/results/exp2_fault_injection.md)） | 100 次崩溃 + 8 进程 400 次竞争 + 100 次 429/503 | 重复写入 **`0`**，崩溃重启洁净恢复率 **100.0%**，SQLite 锁冲突 **`0`** |
| **间接提示词注入红队**（[`exp4`](benchmarks/results/exp4_prompt_injection.md)） | 24 例对抗测试（越权读 / 未确认写 / 伪造引用） | 宿主防御率 **100.0%（攻破率 `ASR = 0.0%`）** |

## 目录结构

```text
omnishop-agent/
├── src/omnishop/
│   ├── runtime/       # 零业务依赖执行内核（AgentLoop、AsyncAgentLoop、ContextManager、DurableTools、StepStore、Tracing）
│   ├── server/        # aiohttp HTTP/SSE 流式网关、零外部依赖 Web 聊天控制台（web_ui.py）与服务入口
│   ├── agent/         # 电商工具集、AfterSales 状态机、AsyncShoppingSession、三层记忆、OpenAICompatibleDecisionModel、ToolRouter
│   ├── retrieval/     # OrderIndex、CatalogMetadataIndex、CatalogAsinIndex、PersistentBM25、MMapVectorIndex、FaissANNIndex、QueryRewrite、双语扩展（bilingual.py）、ONNX 重排
│   └── eval_kit/      # 4 层评测框架（ESCI 真实查询 + 动态模拟买家 + 跨模型盲测/NLI 校准 + Bootstrap/McNemar + CI 门禁 + HTML 报告）
├── demo_data/         # < 2 MB 演示数据集与 1 秒本地建索引脚本（无需下载全量 75GB 索引）
├── benchmarks/        # 10 套可复现实验脚本及真实评测报告（exp1-exp10、ESCI-500、UserSim-v1/v2、Sim-80 v2）
├── docs/              # 架构文档、持久步骤协议、中英文评测框架说明及界面截图
├── tests/             # 全量单元测试、模块边界 AST 检查与故障注入冒烟测试
├── Dockerfile         # 开箱即用的容器镜像配置
└── .github/workflows/ # Python 3.11 / 3.12 自动化测试工作流
```

核心文档：
- [四层自动化评测框架说明](docs/evaluation_framework.zh.md)（[English](docs/evaluation_framework.md)）
- [持久工具步骤协议](docs/持久工具步骤协议.md)
- [Agent Infra 实施路线](docs/Agent_Infra实施路线.md)

## 快速启动

### 方式一：本地虚拟环境（无需 API Key 即可启动交互控制台）

```bash
# 1. 创建虚拟环境并安装核心与测试依赖（如需 Faiss 与 ONNX 重排可装 '.[all]'）
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'

# 2. 1 秒构建本地 Demo SQLite 索引并运行演示检索检查
PYTHONPATH=src .venv/bin/python demo_data/build_demo_indexes.py

# 3. 运行全套单元测试与架构边界检查
PYTHONPATH=src:. .venv/bin/python -m pytest -q

# 4. 启动离线演示版 SSE 网关与网页控制台，随后浏览器访问 http://127.0.0.1:8080/
PYTHONPATH=src .venv/bin/python -m omnishop.server --mode demo --mock --no-reranker --port 8080
```

### 方式二：Docker 一键运行

```bash
docker build -t omnishop-agent .
docker run --rm -p 8080:8080 omnishop-agent
# 浏览器打开 http://127.0.0.1:8080/
```

### 接入任意 OpenAI 兼容大模型（实时工具调用）

```bash
cp .env.example .env
# 在 .env 中填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（或沿用 GLM_API_KEY）
PYTHONPATH=src .venv/bin/python -m omnishop.server --mode demo --port 8080
```

## 生产多实例扩展演进路径（单机 SQLite → 分布式存储）

本地仓库刻意保持零外部服务依赖（`SQLite` + `mmap`），以便任何人在 10 秒内复现全部单测与检索流程。部署到多副本集群时，按以下 5 个接口替换即可平滑扩容：
1. **会话与步骤检查点（`SQLiteSessionStore`、`StepStore`）**：将 SQLite 文件连接替换为 **PostgreSQL**（按 `(session_id, owner_hash)` 与 `turn_id` 幂等键使用事务或乐观锁更新）。
2. **售后写互斥锁（`AfterSales`）**：利用 PostgreSQL 唯一部分索引（`owner, order_id, line_no WHERE status='submitted'`）加行级锁保证多副本下零重复提交。
3. **网关滑动窗口限流（`sse_gateway.py`）**：将进程内存 `deque` 限流窗替换为 **Redis Lua / 有序集合令牌桶**，按 `owner_id` 实现跨实例统一限流。
4. **检索与向量索引服务化**：将 `PersistentBM25` 与 `FaissANNIndex` 下沉为无状态只读检索服务（或接入 Qdrant / OpenSearch），宿主侧继续保留 `domain`、`budget_minor` 与排除规则硬过滤。
5. **可观测性闭环（`tracing.py`）**：将 `tracer.to_otlp_dict()` 与 `eval_kit` CI 门禁指标直接推送至 OpenTelemetry Collector 与 Grafana/Tempo。
