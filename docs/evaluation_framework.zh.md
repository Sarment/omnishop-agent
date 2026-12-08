> English version: [evaluation_framework.md](evaluation_framework.md)

# OmniShop 四层 RAG 与 Agent 自动化评测框架（`eval_kit`）

`src/omnishop/eval_kit/` 将检索评测、语义忠实度校验、Agent 轨迹稳定性评分以及 CI 发布门禁统一到同一套评测流水线中：

1. **第一层 — RAG 检索与查询改写评测（`metrics.py`、`datasets.py`、`esci_builder.py`、`runner.py`、`retrieval/{cross_encoder,faiss_ann,query_rewrite}.py`）**：
   - 确定性计算 `Precision@K`、`Recall@K`、`Hit@K`、`MRR@K`、`NDCG@K`（支持二值标签及 Amazon ESCI `0/1/2/3` 四级相关性评分）、`MAP@K`、`Context Precision` 和 `Context Recall`，横向评测纯 BM25、纯稠密向量、RRF 融合、Faiss `HNSW` / `IVF-PQ`、查询改写多路 RRF 以及两阶段 ONNX Cross-Encoder 重排，并支持一键流式抽取 500 题真实 Amazon ESCI 查询（`build-esci`、`run-esci`）按 4 大查询切片输出配对 Bootstrap 95% 置信区间。
   - 支持按数据集划分分别汇总（`Dev` / `Held-Out` 及 `ESCI` 4 大切片）。
2. **第二层 — 生成忠实度与独立交叉校准（`graders.py`）**：
   - 通过 `LLMSemanticGrader` 做结构化原子陈述拆解，评估 `Faithfulness`（忠实度）、`Hallucination Rate`（幻觉率）、`Citation Precision`（引用精确率）、`Citation Recall`（引用覆盖率）与 `Answer Relevancy`（回答相关性）（支持 `JUDGE_API_KEY` / `JUDGE_BASE_URL` / `JUDGE_MODEL` 配置独立裁判模型），并接入本地 `DeBERTa-v3-small` ONNX NLI 独立交叉验证（`calibrate-nli`）与 `Cohen's Kappa` 一致性统计。
3. **第三层 — Agent 轨迹、80 场景动态模拟买家与三层记忆消融（`user_simulator.py`、`scenario_builder.py`、`graders.py`、`attribution.py`、`runner.py`、`agent/memory.py`、`runtime/context_manager.py`）**：
   - 同时支持固定用例回归（`run-full`）与基于真实数据库约束的动态 `LLMUserSimulator` 多轮交互评测（`run-sim`，通过 `build-sim80` 生成 **80** 个 `simulated_commerce_scenarios_v2.json` 场景：`48 sim_dev + 32 sim_held_out`，覆盖导购比价、订单极值、退换货确认与拦截、价保、指南问答、店铺上新、跨用户安全隔离与长对话记忆）：统计 `pass@1`、`pass@k`、`pass^k`、`DB State Accuracy`、`Tool Selection P/R/F1`、`Tool Argument Accuracy`、`Redundant Call Rate` 与 7 分类失败归因，并支持通过 `--naive-baseline`、`--legacy-memory`、`--no-route-tools` 和 `--baseline-jsonl` 一键完成配对 A/B 消融实验。
4. **第四层 — 工程成本、前缀缓存、统计检验、安全红队与 CI 发布门禁（`compare.py`、`report.py`）**：
   - 分阶段耗时拆解（`route` 意图路由、`TTFT` 首字延迟、`LLM` 模型推理、`tool_exec` 工具执行）、单次成功任务成本、`avg_cached_input_tokens` 与前缀缓存命中率、间接提示词注入攻击成功率 `ASR`、McNemar 精确检验与配对 Bootstrap 95% 置信区间、基于 JSONL 的断点续跑、费用上限熔断、CI 退出码门禁（`--gate`）以及零外部 CDN 依赖的单文件交互式 HTML 报告（`eval_report.html`）。
