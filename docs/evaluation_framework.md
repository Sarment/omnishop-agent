> 中文版：[evaluation_framework.zh.md](evaluation_framework.zh.md)

# OmniShop 4-Layer RAG & Agent Evaluation Framework (`eval_kit`)

`src/omnishop/eval_kit/` unifies retrieval evaluation, semantic grounding, agentic trajectory scoring, and CI release gating:

1. **Layer 1 — RAG Retrieval (`metrics.py`, `datasets.py`, `esci_builder.py`, `runner.py`, `retrieval/cross_encoder.py`, `retrieval/faiss_ann.py`, `retrieval/query_rewrite.py`)**:
   - Deterministic `Precision@K`, `Recall@K`, `Hit@K`, `MRR@K`, `NDCG@K` (supports binary & Amazon ESCI `0/1/2/3` graded relevance), `MAP@K`, `Context Precision`, and `Context Recall` across BM25, Dense, RRF, two-stage ONNX Cross-Encoder rerankers (`MiniLM-L6-v2`, `mxbai-rerank-base-v1`), Faiss ANN (`HNSW` / `IVF-PQ`), and negation-aware multi-query RRF rewriting, plus 500-query real Amazon ESCI benchmarks (`build-esci`, `run-esci`) with paired Bootstrap 95% CIs.
   - Split-aware aggregation (`Dev` vs `Held-Out`, and 4 ESCI human query slices).
2. **Layer 2 — Generation Grounding (`graders.py`)**:
   - Structured atomic-claim decomposition (`Faithfulness`, `Hallucination Rate`, `Citation Precision`, `Citation Recall`, `Answer Relevancy`) via `LLMSemanticGrader` (configurable via `JUDGE_API_KEY` / `JUDGE_BASE_URL` / `JUDGE_MODEL`), paired with independent local `DeBERTa-v3-small` ONNX NLI cross-verification (`calibrate-nli`) and `Cohen's Kappa` calibration.
3. **Layer 3 — Agentic Trajectory, Dynamic User Simulator & Three-Tier Memory (`user_simulator.py`, `graders.py`, `attribution.py`, `runner.py`, `agent/memory.py`, `runtime/context_manager.py`)**:
   - Supports both frozen multi-turn scenarios (`run-full`) and goal-driven dynamic `LLMUserSimulator` episodes (`run-sim`, 30 scenarios covering progressive disclosure, mid-turn revisions, typos, bilingual Chinese-English queries, social engineering, and dynamic host confirmation triggers): `pass@1`, `pass@k`, `pass^k`, `DB State Accuracy`, `Tool Selection Precision/Recall/F1`, `Tool Argument Accuracy`, `Redundant Call Rate`, and deterministic 7-class `failure_attribution`. Also supports `--legacy-memory` ablation against the three-tier memory & static-prefix layout.
4. **Layer 4 — Infra, Prefix Caching, Statistical Testing, Security & CI Release Gate (`compare.py`, `report.py`)**:
   - Stage latency breakdown (`route`, `TTFT`, `LLM`, `tool_exec`), cost per successful task, `avg_cached_input_tokens` & `prefix_cache_hit_rate`, prompt-injection `ASR`, paired Bootstrap 95% CIs + exact McNemar test in `compare_runs`, JSONL incremental checkpoint resume, cost budget circuit breaker, CI gate exit code enforcement (`--gate`), and zero-CDN interactive HTML report (`eval_report.html`).
