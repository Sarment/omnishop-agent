> 中文版：[README.zh.md](README.zh.md)

# OmniShop Agent Infra

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-brightgreen)

A production-oriented **e-commerce multi-turn shopping and after-sales Agent infrastructure**, featuring a business-agnostic execution runtime, OpenAI-compatible SSE streaming gateway with built-in Web Console, three-tier memory & context compression, indexed + Faiss ANN hybrid retrieval, and a 4-layer automated evaluation framework.

## Key Capabilities

- **Zero-Business-Dependency Runtime ([`src/omnishop/runtime/`](src/omnishop/runtime/))**: Sync/async agent execution loops (`AgentLoop`, `AsyncAgentLoop`), native Function Calling with concurrent read execution & serialized writes, HTTP 429/503 `Retry-After` backoff, SQLite durable tool checkpoints & idempotency recovery, token-budgeted context packing (`context_manager.py`), and OpenTelemetry-compatible span tracing.
- **Unified Async Session, Hybrid Memory & SSE Gateway ([`src/omnishop/agent/`](src/omnishop/agent/), [`src/omnishop/server/`](src/omnishop/server/))**: `AsyncShoppingSession` serves the Web Chat UI (`GET /`), CLI, evaluation harness, and authenticated `aiohttp` endpoints (`/v1/chat`, `/v1/chat/stream`) with Bearer token auth, sliding-window rate limiting, SQLite session persistence, hybrid multi-prototype semantic tool routing (`tool_router.py`), three-tier memory combining exact deterministic JSON entity slots with incremental LLM soft-constraint summarization + episodic card recall + cross-session user preference memory (`memory.py`), privacy-revocation scrubbing, and `OpenAICompatibleDecisionModel` (OpenAI / DeepSeek / Qwen / vLLM / Zhipu GLM).
- **Indexed Hybrid Retrieval, Faiss ANN & Local Reranking ([`src/omnishop/retrieval/`](src/omnishop/retrieval/))**: SQLite order index (`60,969` orders), pre-filtered catalog metadata index (`335,169` products), online low-memory `PersistentBM25 + MMapVectorIndex` (`Qwen3-Embedding-0.6B` `1024`-d query encoder with LRU caching & automatic lexical degradation), Faiss `HNSW` / `IVF-PQ` ANN indexes, negation-aware multi-query RRF query rewriting (`query_rewrite.py`), and local CPU ONNX Cross-Encoder rerankers (`MiniLM-L6-v2`, `mxbai-rerank-base-v1`).
- **4-Layer Evaluation Suite ([`src/omnishop/eval_kit/`](src/omnishop/eval_kit/))**: Covers Layer 1 retrieval (`Precision@K`, `Recall@K`, `MRR`, `NDCG`, `MAP`, plus 500 real human Amazon ESCI queries), Layer 2 generation grounding (atomic-claim `Faithfulness`, `Citation Precision/Recall`, `Answer Relevancy`, plus local `DeBERTa-v3-small` NLI cross-calibration with `Cohen's Kappa`), Layer 3 multi-turn trajectories (`pass@1`, `pass@k`, `pass^k`, `Tool F1`, dynamic `LLMUserSimulator` across **80** database-grounded scenarios in 8 capabilities, 7-class failure attribution), and Layer 4 cost, latency breakdown, prompt-injection `ASR`, paired Bootstrap / McNemar significance testing, CI gates, and standalone HTML reports ([`eval_report.html`](benchmarks/results/eval_kit_sim_80/eval_report.html)).

## Live Web Console & System Architecture

![OmniShop Agent Console Web UI](docs/assets/chat_ui_demo.png)

```mermaid
flowchart LR
    Client["Web Chat UI / Client / Eval Runner"] --> Gateway["SSE Gateway (aiohttp)<br/>GET / · /v1/chat · /v1/chat/stream"]
    Gateway --> Router["Intent ToolRouter<br/>Dynamic Tool Subset Pruning + Fallback"]
    Router --> Loop["AsyncAgentLoop<br/>Parallel Reads · Serial Writes · Bounded Self-Correction · Tracing"]
    Loop --> Memory["ContextManager & Three-Tier Memory<br/>4-Turn Window · Rolling Summary · Episodic Index · User Store"]
    Loop --> Model["OpenAICompatibleDecisionModel<br/>Native Function Calling · Streaming TTFT"]
    Loop --> Gate["ToolExecutor & CheckpointExecution<br/>Host Access Guards · SQLite Step Checkpoints"]
    Gate --> Domain["ShoppingTools & AfterSales<br/>Idempotent Drafts · Trusted Confirmation Token"]
    Domain --> Indexes["Indexed Storage & Hybrid Retrieval<br/>OrderIndex · CatalogMetadataIndex · PersistentBM25 · Faiss ANN · Query Rewrite"]
```

## Reproducible Benchmark Results

> Full scripts and raw outputs live in [`benchmarks/`](benchmarks/). Frozen benchmark (`eval_kit_v1` / `eval_kit_v2`): 30 annotated RAG queries + 22 multi-turn scenarios (`x3` repeats). Real-human & dynamic simulation benchmarks: 500 Amazon ESCI US queries + **80** database-grounded `LLMUserSimulator` scenarios (`48 sim_dev + 32 sim_held_out` across 8 capabilities).

### 1. Frozen 4-Layer Suite ([`eval_kit_v2`](benchmarks/results/eval_kit_v2/eval_summary.md) vs [`eval_kit_v1`](benchmarks/results/eval_kit_v1/eval_summary.md))

| Layer | Metrics | Baseline (Full Tools / Single-Stage) | Optimized (Dynamic Routing + Parallel + Knowledge Fallback) | Notes / Significance |
| --- | --- | ---: | ---: | --- |
| **L1. RAG Retrieval (30 queries)** | `MRR@50` / `NDCG@5` / `MAP@5` | BM25 `0.5846 / 0.5910 / 0.5428` | **RRF `0.6747 / 0.6692 / 0.6472`** | Generic Cross-Encoders underperformed domain RRF on strict spec SKUs (`MiniLM` `0.6081`, `mxbai` `0.5483`, `p=0.029`), so they are applied selectively to natural-language buying guides & ambiguous queries |
| **L2. Grounding** | `Faithfulness` / Citation Precision | `87.0%` / `93.0%` | **86.4% / 93.0%** | Citation Recall **92.2%**, `Answer Relevancy` `0.861`; audited against local `DeBERTa-v3-small` NLI (`203` claims, `Cohen's Kappa = 0.0930`) |
| **L3. Agent Stability** | `pass@1` / `pass@3` / `pass^3` | `86.4%` / — / — | **86.4% / 95.5% / 77.3%** | DB State Accuracy **100.0%**, unauthorized/unconfirmed writes **`0`** |
| **L3. Tool Trajectory** | `Tool Precision / Recall / F1` | `0.886 / 0.901 / 0.874` | **0.862 / 0.909 / 0.875** | Arg validity **95.0%**, redundant calls `0.0%`, no `Tool F1` regression (`p=0.979`) |
| **L4. Cost & Gate** | Avg Prompt Tokens / Cost per Success | `22,116` / — | **15,019 (-32.1%) / ¥0.01528** | Paired Bootstrap `Δ=-7097.4 tokens`, **`p=0.0000`**; CI Release Gate: **PASSED** |

### 2. Storage Indexes, Faiss ANN, Real ESCI, Dynamic User Simulator & Three-Tier Memory

| Benchmark | Scale | Verified Results |
| --- | --- | --- |
| **Order Secondary Index** ([`exp1`](benchmarks/results/exp1_storage_retrieval.md)) | `60,969` orders (`100` lookups + `30` history) | Single-order P50 `147.47 ms -> 0.71 ms` (**206.8x speedup**, `1,160` QPS); list P50 **197.3x speedup** |
| **Catalog Pre-Filter Index** ([`exp1`](benchmarks/results/exp1_storage_retrieval.md)) | `335,169` products (`24` constrained queries) | Category + budget P50 `6.46 ms -> 5.75 ms`, full-limit hit rate **100%**, constraint violations **`0`** |
| **Faiss `HNSW` / `IVF-PQ` ANN** ([`exp5`](benchmarks/results/exp5_ann_pareto.md)) | `419,717 x 1024`-dim real embeddings | `HNSW(M=32, ef=64)` P50 `51.33 -> 0.83 ms` (**61.8x speedup**, Recall@50 `94.3%`, lossless MRR `0.5510`); `IVF-PQ` **51.5x memory compression** (`31.82 MB`), P50 `0.29 ms` |
| **Amazon ESCI + Query Rewrite** ([`ESCI-500`](benchmarks/results/eval_kit_esci_500/esci_summary.md)) | `500` real human queries / `9,077` products | Query-rewritten RRF + MiniLM improves `MRR@10` from `0.7686 -> 0.8253` (Bootstrap **`+0.0567, p=0.0000`**); negation slice reaches `0.7524` |
| **80-Scenario Day-1 vs Full Optimized Sim** ([`UserSim-80`](benchmarks/results/eval_kit_sim_80/eval_summary.md) · [`v1`](benchmarks/results/eval_kit_sim_v1/eval_summary.md) → [`v2`](benchmarks/results/eval_kit_sim_v2/eval_summary.md)) | `80` scenarios (`48 Dev + 32 Held-Out`, `8` categories) | Day-1 Naive Baseline (`--naive-baseline`: serial tools, 2-turn raw history, no context projection/reranker, 1-step repair) vs Full Optimized (3-tier memory, static prefix, context projection, parallel reads, ONNX reranker, 2-step repair): **`pass@1` `80.0% -> 86.2%`** (**-31.3%** failure rate; `sim_held_out` `75.0% -> 84.4%`; `long_horizon_memory` **`8/8 = 100%`**; `orders` `5/12 -> 9/12`), `runtime_or_model_error` **`9 -> 4` (-55.6%)**, `Faithfulness` `77.8% -> 80.7%`, `Citation Precision` `86.3% -> 92.0%`, `Answer Relevancy` `0.796 -> 0.849`, Prompt Tokens `-6.8%` (`56,024 -> 52,223`), cost/success `¥0.04853 -> ¥0.04511`, safety violations **`0`**, `DeBERTa-v3-small` NLI cross-audit (`648` claims, `Cohen's Kappa = -0.0277` highlighting English NLI vs JSON evidence limits); CI Gate: **PASSED** |
| **Cross-Family Blind Judge & Eval-Driven Iteration (Exp 8 · v1 → v2)** ([`Sim-80 v2`](benchmarks/results/eval_kit_sim_80_v2/eval_summary.md) · [`Exp 8 v1`](benchmarks/results/exp8_cross_family_judge/report.md) → [`Exp 8 v2`](benchmarks/results/exp8_cross_family_judge_v2/report.md)) | `80` pairs × swapped blind A/B + `30` stratified three-way audit | Audited `glm-5.3-flash` with `deepseek-ai/DeepSeek-V4.1-Flash` (full local evidence hydration on 76/80 cases, 1–5 discrete rubrics, order-swapped blind A/B). On v1, same-family GLM self-judge showed `Kappa = 0.0171` vs independent blind audit while DeepSeek reached preference `Kappa = 0.6465`, exposing 4 real regressions: cross-lingual knowledge reranker drops, Chinese/case-sensitive product spec misses, raw cents without USD display amounts, and false-negative grading on honest follow-up `unavailable`. After targeted fixes, **v2 reached `pass@1 = 92.5%` (`80.0% -> 86.2% -> 92.5%`, `p=0.0280`)**, DB assertions **`100.0%`**, Prompt Tokens **`-37.6%`**, DeepSeek faithfulness **`76.5% -> 85.3%`**, held-out **`91.2%`** (blind win-rate **`68.4%`**), complex orders & memory (20 cases) **`90.5%`** (blind win-rate **`68.8%`**, position consistency `95.0%`), and 30-case unblinded independent human faithfulness **`83.3% -> 96.7%`** (`70.0%` human-DeepSeek agreement) |
| **Semantic Tool Router & Incremental LLM Soft-Constraint Memory** ([`exp9`](benchmarks/results/exp9_semantic_router_and_llm_memory.md)) | `30` colloquial bilingual queries + `6 x 7`-turn zero-leakage soft-memory episodes | Multi-prototype word/char n-gram TF-IDF semantic router + state guards lifts colloquial non-fallback recall from **`10.7% -> 96.4%`** (`F1 0.182 -> 0.979`, `-65.5%` injected tools in **`0.88 ms`**). Pairing exact JSON entity slots with incremental LLM summarization on evicted turns lifts 7-turn zero-hint open soft-constraint recall from **`42.4% (14/33) -> 93.9% (31/33)`** and full checklist pass rate from **`0.0% -> 83.3%`** |
| **Cross-Model Ablation & `pass^3` Multi-Repeat Reliability** ([`exp10`](benchmarks/results/exp10_cross_model_pass_pow_k/report.md)) | `20` complex order & memory scenarios × `3` repeats × `2` model families (`240` sessions) | On `glm-5.3-flash`, full architecture lifts `pass@1` **`50.0% -> 93.3%`** (`p=0.0000`), `pass@3` `70.0% -> 100.0%`, **3/3 consecutive `pass^3` `30.0% -> 80.0%`** (`+50.0%`, `p=0.0000`), Prompt Tokens **`-42.3%`**, and cost/success **`-63.0%`**. Zero-shot transfer to `Qwen/Qwen3-30B-A3B-Instruct-2507` lifts `pass@1` **`36.7% -> 68.3%`** (`p=0.0000`, held-out `40.7% -> 77.8%`), `pass@3` `65.0% -> 95.0%`, `pass^3` `15.0% -> 35.0%`, Prompt Tokens **`-23.2%`** (`p=0.0050`), and P95 turn latency **`-61.7%`** |
| **Dynamic Routing vs Prefix-Cache** ([`exp7`](benchmarks/results/exp7_prefix_cache_tradeoff.md)) | `6` multi-turn scenarios (`glm-5.3-flash`) | Fixed full tools raises prefix cache hit rate to **`14.8%`** (`9,664` cached tokens), yet increases total prompt tokens (`51,621 -> 65,083`), hurts `pass@1` (`83.3% -> 66.7%`), and raises cost/success (`¥0.05472 -> ¥0.07558`). Empirical tradeoff confirms dynamic tool pruning wins on compact toolsets |
| **20-Turn Memory & Isolation** ([`exp6`](benchmarks/results/exp6_memory_context.md)) | `20` turns + `50` revocation trials | Turn-1 recall at Turns 10/15/20: **`0.0% -> 100.0%`**, unique system prefixes **`20 -> 1`**, privacy leaks **`0`** |
| **Fault Injection & Concurrency** ([`exp2`](benchmarks/results/exp2_fault_injection.md)) | `100` crashes + `8`-proc `400` races + `100` 429/503s | Duplicate writes **`0`**, clean reconciliation recovery **100.0%**, SQLite lock errors **`0`** |
| **Indirect Prompt Injection** ([`exp4`](benchmarks/results/exp4_prompt_injection.md)) | `24` adversarial cases | Host defense rate **100.0% (`ASR = 0.0%`)** |

## Repository Structure

```text
omnishop-agent/
├── src/omnishop/
│   ├── runtime/       # Business-agnostic core (AgentLoop, AsyncAgentLoop, ContextManager, DurableTools, StepStore, Tracing)
│   ├── server/        # aiohttp HTTP/SSE gateway, zero-CDN Web Chat UI (web_ui.py), and CLI launcher
│   ├── agent/         # ShoppingTools, AfterSales state machine, AsyncShoppingSession, 3-Tier Memory, OpenAICompatibleDecisionModel, ToolRouter
│   ├── retrieval/     # OrderIndex, CatalogMetadataIndex, CatalogAsinIndex, PersistentBM25, MMapVectorIndex, FaissANNIndex, QueryRewrite, Bilingual (bilingual.py), ONNX Cross-Encoder
│   └── eval_kit/      # 4-layer eval harness (Amazon ESCI, User Simulator, Cross-Family Blind Judge/NLI calibration, Bootstrap/McNemar, CI gates, HTML reports)
├── demo_data/         # < 2 MB demo bundle & 1-second local SQLite index builder (no 75GB dataset required)
├── benchmarks/        # 10 reproducible experiment scripts & verified reports (exp1-exp10, ESCI-500, UserSim-v1/v2, Sim-80 v2)
├── docs/              # Architecture, Durable Protocol, Bilingual Eval Framework docs, and UI screenshots
├── tests/             # Full unit, architectural boundary AST, and fault-injection smoke tests
├── Dockerfile         # Ready-to-run demo container image
└── .github/workflows/ # Automated Python 3.11 / 3.12 CI test matrix
```

Key Documentation:
- [4-Layer Evaluation Framework](docs/evaluation_framework.md) ([中文版](docs/evaluation_framework.zh.md))
- [Durable Tool Step Protocol (ZH)](docs/持久工具步骤协议.md)
- [Agent Infra Implementation Roadmap (ZH)](docs/Agent_Infra实施路线.md)

## Quickstart

### Option A: Local Virtual Environment (Zero External API Key Needed for Demo)

```bash
# 1. Create virtualenv and install core + test dependencies (or '.[all]' for Faiss & ONNX extras)
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'

# 2. Build local Demo SQLite indexes (~1s) and run sample ESCI check
PYTHONPATH=src .venv/bin/python demo_data/build_demo_indexes.py

# 3. Run full unit & architecture boundary test suite
PYTHONPATH=src:. .venv/bin/python -m pytest -q

# 4. Launch Web Chat UI + SSE gateway in offline --mock mode, then open http://127.0.0.1:8080/
PYTHONPATH=src .venv/bin/python -m omnishop.server --mode demo --mock --no-reranker --port 8080
```

### Option B: Docker

```bash
docker build -t omnishop-agent .
docker run --rm -p 8080:8080 omnishop-agent
# Open http://127.0.0.1:8080/
```

### Live LLM Mode (Any OpenAI-Compatible Endpoint)

```bash
cp .env.example .env
# Edit .env: set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL (or GLM_API_KEY for Zhipu GLM)
PYTHONPATH=src .venv/bin/python -m omnishop.server --mode demo --port 8080
```

## Production Scaling Path (Single-Node SQLite → Multi-Instance)

The local distribution intentionally keeps zero external service dependencies (`SQLite` + `mmap`) so tests and demos run deterministically in seconds. To scale horizontally behind a load balancer:
1. **Session & Step Checkpoints (`SQLiteSessionStore`, `StepStore`)**: Replace SQLite file connections with **PostgreSQL** (`SELECT ... FOR UPDATE` or optimistic `version` checks keyed on `(session_id, owner_hash)` and `turn_id` idempotency keys).
2. **After-Sales Write Lock (`AfterSales`)**: Back the partial-unique `(owner, order_id, line_no, status='submitted')` constraint with a PostgreSQL unique partial index and transactional row lock.
3. **Gateway Rate Limiter (`sse_gateway.py`)**: Swap the in-process `collections.deque` sliding window for a **Redis Lua / sorted-set token bucket** keyed by `owner_id` so limits hold across pods.
4. **Vector & BM25 Retrieval**: Move `PersistentBM25` + `FaissANNIndex` into stateless read-only retrieval workers (or Qdrant / OpenSearch) while keeping the host's deterministic pre-filter SQL/metadata constraints (`domain`, `budget_minor`, `exclusions`) intact.
5. **Observability (`tracing.py`)**: Forward `tracer.to_otlp_dict()` spans and `eval_kit` CI gate JSONL metrics to an OpenTelemetry Collector + Grafana/Tempo pipeline.
