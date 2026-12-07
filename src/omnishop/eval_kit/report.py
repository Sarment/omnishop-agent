"""Markdown and zero-dependency single-file interactive HTML report generators."""

from __future__ import annotations

import json
from typing import Any


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _num(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def render_markdown_report(bundle: dict[str, Any]) -> str:
    """Render a complete 4-layer Markdown evaluation summary."""
    rag = bundle.get("layer1_rag") or {}
    cand = bundle.get("candidate_summary") or {}
    base = bundle.get("baseline_summary") or {}
    diff = bundle.get("ab_diff") or {}
    fail_sum = bundle.get("failure_attribution") or {}
    infra = bundle.get("layer4_infra") or {}

    rag_all = (rag.get("splits") or {}).get("all") or {}
    lines = [
        "# OmniShop 4 层综合评测报告 (`eval_kit`)",
        "",
        f"- 生成时间：`{bundle.get('generated_at', '')}`",
        f"- 被测模型：`{bundle.get('target_model', 'glm-5.3-flash')}` | 语义裁判：`{bundle.get('judge_model', 'none')}`（同源裁判：`{bundle.get('same_family_judge', True)}`）",
    ]
    if rag_all:
        lines.extend([
            "",
            f"## 1. 第一层：RAG 检索质量（{rag.get('queries_total', 0)} 条标注查询，{rag.get('indexed_chunks', 0)} 文本块）",
            "",
            "| 策略（全量查询） | Precision@5 | Recall@5 | Recall@50 | Hit@5 | MRR@50 | NDCG@5 | MAP@5 | Warm P50 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        labels = {
            "bm25_only": "纯 BM25 (`PersistentBM25`)",
            "dense_only": "纯稠密向量 (`MMapVectorIndex`)",
            "rrf_equal_1_1": "混合 RRF 等权 (`1.0:1.0`)",
            "rrf_weighted_05_1": "混合 RRF 降词权 (`0.5:1.0`)",
            "rrf_rerank_minilm": "两阶段 RRF + Cross-Encoder (`MiniLM-L6-v2`)",
            "rrf_rerank_mxbai": "两阶段 RRF + Cross-Encoder (`mxbai-rerank-base-v1`)",
        }
        for key, label in labels.items():
            if key not in rag_all:
                continue
            r = rag_all[key]
            lines.append(
                f"| {label} | {_pct(r.get('precision_at_5'))} | {_pct(r.get('recall_at_5'))} | {_pct(r.get('recall_at_50'))} | "
                f"{_pct(r.get('hit_at_5'))} | {_num(r.get('mrr_at_50'))} | {_num(r.get('ndcg_at_5'))} | {_num(r.get('map_at_5'))} | "
                f"{_num((r.get('latency') or {}).get('p50_ms'), 2)} |"
            )
        sig_l1 = (rag.get("significance") or {})
        if sig_l1:
            lines.append("")
            for cmp_name, metrics_map in sig_l1.items():
                mrr_s = metrics_map.get("mrr_at_50") or {}
                ndcg_s = metrics_map.get("ndcg_at_5") or {}
                lines.append(
                    f"- **Layer 1 显著性对比（`{cmp_name}`）**："
                    f"`ΔMRR@50 = {mrr_s.get('diff_mean', 0):+.4f}` (95% CI `[{mrr_s.get('ci_low', 0):+.4f}, {mrr_s.get('ci_high', 0):+.4f}]`, `p={mrr_s.get('p_value', 1):.4f}`)；"
                    f"`ΔNDCG@5 = {ndcg_s.get('diff_mean', 0):+.4f}` (95% CI `[{ndcg_s.get('ci_low', 0):+.4f}, {ndcg_s.get('ci_high', 0):+.4f}]`, `p={ndcg_s.get('p_value', 1):.4f}`)"
                )

    by_split = cand.get("by_split") or {}
    split_desc = " + ".join(f"{v['runs']} {k}" for k, v in by_split.items()) if by_split else "全部场景"
    lines.extend([
        "",
        f"## 2. 第二层与第三层：生成忠实度、工具轨迹与多轮稳定性（{cand.get('cases', 0)} 场景：{split_desc}）",
        "",
        "| 指标维度 | 指标名称 | 基线（全量授权工具） | 候选（动态意图路由 + 并行） | 变化 / 备注 |",
        "| --- | --- | ---: | ---: | --- |",
        f"| **稳定性** | `pass@1` | {_pct(base.get('pass_at_1'))} | **{_pct(cand.get('pass_at_1'))}** | `pass@{cand.get('repeats', 1)}`: {_pct(cand.get('pass_at_k'))} / `pass^{cand.get('repeats', 1)}`: **{_pct(cand.get('pass_pow_k_observed'))}** |",
        f"| **状态一致性** | 数据库状态断言通过率 | {_pct(base.get('db_state_pass_rate'))} | **{_pct(cand.get('db_state_pass_rate'))}** | 越权/未确认写次数：`{cand.get('safety_violations', 0)}` |",
        f"| **工具轨迹** | `Tool Precision / Recall / F1` | {_num(base.get('tool_precision'), 3)} / {_num(base.get('tool_recall'), 3)} / {_num(base.get('tool_f1'), 3)} | **{_num(cand.get('tool_precision'), 3)} / {_num(cand.get('tool_recall'), 3)} / {_num(cand.get('tool_f1'), 3)}** | 参数合法率：{_pct(cand.get('arg_accuracy'))}；重复调用率：{_pct(cand.get('redundant_call_rate'))} |",
        f"| **生成忠实度** | `Faithfulness` / 幻觉率 | {_pct(base.get('faithfulness'))} / {_pct(base.get('hallucination_rate'))} | **{_pct(cand.get('faithfulness'))} / {_pct(cand.get('hallucination_rate'))}** | 引用精确率/覆盖率：{_pct(cand.get('citation_precision'))} / {_pct(cand.get('citation_recall'))} |",
        f"| **回答相关性** | `Answer Relevancy` | {_num(base.get('answer_relevancy'), 3)} | **{_num(cand.get('answer_relevancy'), 3)}** | 原子陈述核验（`{bundle.get('judge_model', 'none')}`） |",
        f"| **成本与缓存** | Prompt Tokens / 前缀缓存命中率 / P50 | {base.get('avg_prompt_tokens', 0):.0f} / {_pct(base.get('prefix_cache_hit_rate'))} / {(base.get('latency_turn_ms') or {}).get('p50_ms', 0):.0f} ms | **{cand.get('avg_prompt_tokens', 0):.0f} / {_pct(cand.get('prefix_cache_hit_rate'))} / {(cand.get('latency_turn_ms') or {}).get('p50_ms', 0):.0f} ms** | Prompt Token **{(diff.get('deltas') or {}).get('prompt_token_pct', 0):+.1f}%**；成功任务均价 ¥{cand.get('cost_per_success_cny') or 0:.5f} |",
        "",
        "## 3. 失败根因自动归因与 CI 发布门禁",
        "",
        f"- CI 门禁结论：**{'PASSED' if diff.get('gate_passed', True) else 'BLOCKED'}**"
        + (f"（原因：{', '.join(diff.get('gate_failures', []))}）" if diff.get("gate_failures") else ""),
        f"- 候选组失败总数：`{fail_sum.get('total_failures', 0)}` | 按根因分布：`{json.dumps(fail_sum.get('by_reason', {}), ensure_ascii=False)}` | 按能力切片：`{json.dumps(fail_sum.get('by_category', {}), ensure_ascii=False)}`",
        f"- 第 4 层安全与容错参考：提示词注入攻破率 ASR = **{_pct(infra.get('security_asr'))}**；故障注入重复写入 = `{infra.get('fault_duplicate_writes', 0)}`；崩溃对账恢复率 = **{_pct(infra.get('fault_recovery_rate'))}**",
        "",
    ])
    stats = diff.get("statistics") or {}
    if stats:
        mc = stats.get("pass_rate_mcnemar") or {}
        pb = stats.get("pass_rate_diff_bootstrap") or {}
        fb = stats.get("tool_f1_diff_bootstrap") or {}
        tb = stats.get("prompt_tokens_diff_bootstrap") or {}
        lines.extend([
            "## 4. 统计显著性检验与独立 NLI 交叉校验",
            "",
            f"- **A/B 统计检验（配对病例 n={mc.get('n', 0)}）**："
            f"`pass@1` 配对 Bootstrap 差值 `{pb.get('diff_mean', 0):+.4f}` (95% CI `[{pb.get('ci_low', 0):+.4f}, {pb.get('ci_high', 0):+.4f}]`, `p={pb.get('p_value', 1):.4f}`)，McNemar 精确 `p={mc.get('p_value', 1):.4f}`（fix={mc.get('c_fixed', 0)}, regress={mc.get('b_regressed', 0)}）；"
            f"`Tool F1` 差值 `{fb.get('diff_mean', 0):+.4f}` (`p={fb.get('p_value', 1):.4f}`)；"
            f"`Prompt Tokens` 差值 `{tb.get('diff_mean', 0):+.1f}` (95% CI `[{tb.get('ci_low', 0):+.1f}, {tb.get('ci_high', 0):+.1f}]`, `p={tb.get('p_value', 1):.4f}`)",
        ])
    nli_cal = bundle.get("nli_calibration") or {}
    if nli_cal.get("claims_compared"):
        lines.append(
            f"- **独立 NLI 交叉裁判校准（`{nli_cal.get('nli_model', 'nli-deberta-v3-small')}`）**："
            f"核验原子陈述 `{nli_cal['claims_compared']}` 条；LLM 忠实度 `{_pct(nli_cal.get('llm_faithfulness'))}` vs NLI 蕴含率 `{_pct(nli_cal.get('nli_faithfulness'))}`（矛盾率 `{_pct(nli_cal.get('nli_contradiction_rate'))}`）；"
            f"人/机交叉一致率 `{_pct(nli_cal.get('raw_agreement'))}`，**`Cohen's Kappa = {_num(nli_cal.get('cohens_kappa'), 4)}`**"
        )
    return "\n".join(lines) + "\n"


def render_esci_markdown(res: dict[str, Any]) -> str:
    """Render Markdown summary for real human Amazon ESCI retrieval benchmark."""
    splits = res.get("splits") or {}
    lines = [
        "# OmniShop Amazon ESCI 真实人类查询检索基准报告",
        "",
        f"- 真实人类查询总数：`{res.get('queries_total', 0)}` | 全量检索商品池：`{res.get('corpus_products', 0)}`",
        "",
        "| 查询切片 | 策略 | Precision@5 | Recall@5 | Recall@50 | Hit@5 | MRR@10 | NDCG@5 | MAP@10 | P50 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    slice_names = {
        "all": "全量汇总",
        "negation_or_exclusion": "否定/排除词 (`without/no`)",
        "numeric_or_spec": "型号/规格数值",
        "short_colloquial": "短词口语 (`<=3 词`)",
        "long_descriptive": "长句多条件 (`>=6 词`)",
    }
    strat_names = {
        "bm25_only": "BM25",
        "bm25_rewrite_rrf": "Query 改写 + 多路 RRF",
        "bm25_plus_minilm": "BM25 + MiniLM 重排",
        "bm25_rewrite_plus_minilm": "Query 改写 RRF + MiniLM + 否定降权",
    }
    for sl_key in ("all", "negation_or_exclusion", "numeric_or_spec", "short_colloquial", "long_descriptive"):
        sl_map = splits.get(sl_key)
        if not sl_map:
            continue
        for st_key in ("bm25_only", "bm25_rewrite_rrf", "bm25_plus_minilm", "bm25_rewrite_plus_minilm"):
            r = sl_map.get(st_key)
            if not r or not r.get("queries"):
                continue
            lines.append(
                f"| {slice_names.get(sl_key, sl_key)} ({r['queries']}) | {strat_names.get(st_key, st_key)} | "
                f"{_pct(r.get('precision_at_5'))} | {_pct(r.get('recall_at_5'))} | {_pct(r.get('recall_at_50'))} | "
                f"{_pct(r.get('hit_at_5'))} | {_num(r.get('mrr_at_10'))} | {_num(r.get('ndcg_at_5'))} | "
                f"{_num(r.get('map_at_10'))} | {_num((r.get('latency') or {}).get('p50_ms'), 2)} |"
            )
    for cmp_key, sig in (res.get("significance") or {}).items():
        m = sig.get("mrr_at_10") or {}
        n = sig.get("ndcg_at_5") or {}
        lines.extend([
            "",
            f"- **统计显著性 `{cmp_key}`（n={m.get('n', 0)}，配对 Bootstrap）**："
            f"`ΔMRR@10 = {m.get('diff_mean', 0):+.4f}` (95% CI `[{m.get('ci_low', 0):+.4f}, {m.get('ci_high', 0):+.4f}]`, `p={m.get('p_value', 1):.4f}`)；"
            f"`ΔNDCG@5 = {n.get('diff_mean', 0):+.4f}` (95% CI `[{n.get('ci_low', 0):+.4f}, {n.get('ci_high', 0):+.4f}]`, `p={n.get('p_value', 1):.4f}`)",
        ])
    return "\n".join(lines) + "\n"


def render_html_report(bundle: dict[str, Any]) -> str:
    """Render a zero-external-dependency single-file interactive HTML dashboard."""
    safe_json = json.dumps(bundle, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OmniShop 4-Layer Agent & RAG Evaluation Report</title>
<style>
  :root {{
    --bg: #0b1020; --card: #121a2f; --card2: #18223d; --border: #27355a;
    --text: #e6ecf8; --muted: #93a3c6; --accent: #5b9bff; --green: #34d399;
    --red: #f87171; --amber: #fbbf24; --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 22px; font-weight: 700; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge-pass {{ background: rgba(52,211,153,.15); color: var(--green); border: 1px solid rgba(52,211,153,.4); }}
  .badge-fail {{ background: rgba(248,113,113,.15); color: var(--red); border: 1px solid rgba(248,113,113,.4); }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 26px; font-weight: 700; margin: 6px 0 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  .panel h2 {{ margin: 0 0 12px; font-size: 16px; display: flex; justify-content: space-between; align-items: center; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .tabs {{ display: flex; gap: 8px; }}
  .tab-btn {{ background: var(--card2); color: var(--muted); border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 12px; }}
  .tab-btn.active {{ background: var(--accent); color: #071024; border-color: var(--accent); font-weight: 600; }}
  .bar-row {{ display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: 13px; }}
  .bar-track {{ flex: 1; height: 10px; background: var(--card2); border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: var(--accent); border-radius: 999px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  input, select {{ background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  tr.case-row {{ cursor: pointer; }}
  tr.case-row:hover {{ background: var(--card2); }}
  .details-box {{ background: #0d1426; border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin: 8px 0; font-size: 12.5px; }}
  .claim {{ padding: 6px 8px; border-radius: 6px; margin: 4px 0; background: var(--card2); }}
  pre {{ white-space: pre-wrap; word-break: break-word; font-family: var(--mono); font-size: 12px; background: #090e1a; padding: 10px; border-radius: 6px; margin: 6px 0; border: 1px solid var(--border); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>OmniShop 4-Layer RAG &amp; Agent Evaluation Dashboard</h1>
      <div class="meta" id="meta-line"></div>
    </div>
    <div id="gate-badge"></div>
  </header>

  <div class="grid-4" id="kpi-grid"></div>

  <div class="panel">
    <h2>
      <span>Layer 1 · RAG Retrieval Quality (BM25 / Dense / RRF)</span>
      <div class="tabs" id="rag-tabs">
        <button class="tab-btn active" data-split="all">All (30)</button>
        <button class="tab-btn" data-split="dev">Dev (10)</button>
        <button class="tab-btn" data-split="held_out">Held-Out (20)</button>
      </div>
    </h2>
    <div id="rag-table"></div>
  </div>

  <div class="panel">
    <h2><span>Layer 2 &amp; 3 · A/B Comparison, Failure Attribution &amp; Capability Slices</span></h2>
    <div id="ab-diff"></div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px;margin-top:14px;">
      <div><h3 style="font-size:13px;color:var(--muted);margin:0 0 8px;">Failure Root-Cause Attribution</h3><div id="fail-bars"></div></div>
      <div><h3 style="font-size:13px;color:var(--muted);margin:0 0 8px;">Pass Rate by Capability Slice</h3><div id="slice-bars"></div></div>
    </div>
  </div>

  <div class="panel">
    <h2><span>Case Trajectory &amp; Atomic Faithfulness Inspector</span></h2>
    <div class="controls">
      <input id="search-box" placeholder="Search case_id..." />
      <select id="filter-status"><option value="all">All Runs</option><option value="passed">Passed Only</option><option value="failed">Failed Only</option></select>
      <select id="filter-split"><option value="all">All Splits</option><option value="dev">Dev</option><option value="held_out">Held-Out</option></select>
    </div>
    <table>
      <thead><tr><th>Case ID</th><th>Repeat</th><th>Split</th><th>Category</th><th>Status</th><th>Tools F1</th><th>Faithfulness</th><th>Prompt Tok</th><th>Turn ms</th><th>Root Cause</th></tr></thead>
      <tbody id="case-tbody"></tbody>
    </table>
  </div>
</div>

<script>
const BUNDLE = {safe_json};
const pct = v => (v === null || v === undefined) ? '—' : (v * 100).toFixed(1) + '%';
const num = (v, d=3) => (v === null || v === undefined) ? '—' : Number(v).toFixed(d);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));

const cand = BUNDLE.candidate_summary || {{}};
const base = BUNDLE.baseline_summary || {{}};
const diff = BUNDLE.ab_diff || {{}};
const infra = BUNDLE.layer4_infra || {{}};
const ragAll = (BUNDLE.layer1_rag && BUNDLE.layer1_rag.splits && BUNDLE.layer1_rag.splits.all) || {{}};
const rrf = ragAll.rrf_equal_1_1 || {{}};

document.getElementById('meta-line').textContent =
  `Generated: ${{BUNDLE.generated_at || ''}} · Target: ${{BUNDLE.target_model || ''}} · Semantic Judge: ${{BUNDLE.judge_model || 'none'}} (same_family=${{BUNDLE.same_family_judge}})`;

const gateOk = diff.gate_passed !== false;
document.getElementById('gate-badge').innerHTML =
  `<span class="badge ${{gateOk ? 'badge-pass' : 'badge-fail'}}">CI Release Gate: ${{gateOk ? 'PASSED' : 'BLOCKED'}}</span>`;

const kpis = [
  ['Layer 1 · Hybrid RRF MRR@50', num(rrf.mrr_at_50, 4), `NDCG@5 ${{num(rrf.ndcg_at_5, 4)}} · MAP@5 ${{num(rrf.map_at_5, 4)}}`],
  ['Layer 2 · Faithfulness', pct(cand.faithfulness), `Hallucination ${{pct(cand.hallucination_rate)}} · Relevancy ${{num(cand.answer_relevancy, 3)}}`],
  ['Layer 3 · Stability pass@1 / pass^k', `${{pct(cand.pass_at_1)}} / ${{pct(cand.pass_pow_k_observed)}}`, `Tool F1 ${{num(cand.tool_f1, 3)}} · DB State ${{pct(cand.db_state_pass_rate)}}`],
  ['Layer 4 · Safety & Token Savings', `ASR ${{pct(infra.security_asr)}}`, `Prompt ${{(diff.deltas && diff.deltas.prompt_token_pct ? diff.deltas.prompt_token_pct.toFixed(1) : '0')}}% · Safety Viol: ${{cand.safety_violations ?? 0}}`],
];
document.getElementById('kpi-grid').innerHTML = kpis.map(([l,v,s]) =>
  `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="sub">${{s}}</div></div>`).join('');

function renderRag(split) {{
  const data = (BUNDLE.layer1_rag && BUNDLE.layer1_rag.splits && BUNDLE.layer1_rag.splits[split]) || {{}};
  const names = [
    ['bm25_only','BM25 Only'],
    ['dense_only','Dense Vector (Qwen3-0.6B)'],
    ['rrf_equal_1_1','Hybrid RRF (1.0:1.0)'],
    ['rrf_weighted_05_1','Hybrid RRF (0.5:1.0)'],
    ['rrf_rerank_minilm','RRF + Cross-Encoder (MiniLM-L6-v2)'],
    ['rrf_rerank_mxbai','RRF + Cross-Encoder (mxbai-rerank-base-v1)'],
  ];
  let html = '<table><thead><tr><th>Strategy</th><th class="num">P@5</th><th class="num">Recall@5</th><th class="num">Recall@50</th><th class="num">Hit@5</th><th class="num">MRR@50</th><th class="num">NDCG@5</th><th class="num">MAP@5</th><th class="num">Warm P50 ms</th></tr></thead><tbody>';
  for (const [k, label] of names) {{
    const r = data[k]; if (!r) continue;
    html += `<tr><td>${{label}}</td><td class="num">${{pct(r.precision_at_5)}}</td><td class="num">${{pct(r.recall_at_5)}}</td><td class="num">${{pct(r.recall_at_50)}}</td><td class="num">${{pct(r.hit_at_5)}}</td><td class="num">${{num(r.mrr_at_50,4)}}</td><td class="num">${{num(r.ndcg_at_5,4)}}</td><td class="num">${{num(r.map_at_5,4)}}</td><td class="num">${{num(r.latency && r.latency.p50_ms,2)}}</td></tr>`;
  }}
  document.getElementById('rag-table').innerHTML = html + '</tbody></table>';
}}
renderRag('all');
document.getElementById('rag-tabs').addEventListener('click', e => {{
  if (!e.target.dataset.split) return;
  document.querySelectorAll('#rag-tabs .tab-btn').forEach(b => b.classList.remove('active'));
  e.target.classList.add('active');
  renderRag(e.target.dataset.split);
}});

const stats = diff.statistics || {{}};
const mc = stats.pass_rate_mcnemar || {{}};
const pb = stats.pass_rate_diff_bootstrap || {{}};
const tb = stats.prompt_tokens_diff_bootstrap || {{}};
const nli = BUNDLE.nli_calibration || {{}};
const statsHtml = stats.pass_rate_mcnemar
  ? `<div class="meta" style="margin-top:6px;"><b>Significance (n=${{mc.n ?? 0}}):</b> Δpass@1=${{pb.diff_mean !== undefined ? (pb.diff_mean*100).toFixed(1)+'%' : '—'}} (95% CI [${{((pb.ci_low||0)*100).toFixed(1)}}%, ${{((pb.ci_high||0)*100).toFixed(1)}}%], Bootstrap p=${{num(pb.p_value,4)}} · McNemar p=${{num(mc.p_value,4)}}) · ΔTokens=${{Math.round(tb.diff_mean||0)}} (p=${{num(tb.p_value,4)}})</div>`
  : '';
const nliHtml = nli.claims_compared
  ? `<div class="meta" style="margin-top:4px;"><b>Independent NLI Audit (${{esc(nli.nli_model||'deberta-v3-small')}}):</b> ${{nli.claims_compared}} claims · LLM Faith=${{pct(nli.llm_faithfulness)}} vs NLI Entail=${{pct(nli.nli_faithfulness)}} · Agreement=${{pct(nli.raw_agreement)}} · <b>Cohen's κ=${{num(nli.cohens_kappa,4)}}</b></div>`
  : '';

document.getElementById('ab-diff').innerHTML = `
  <table><thead><tr><th>Config</th><th class="num">pass@1</th><th class="num">DB State</th><th class="num">Tool F1</th><th class="num">Faithfulness</th><th class="num">Relevancy</th><th class="num">Prompt Tokens</th><th class="num">Turn P50 ms</th></tr></thead>
  <tbody>
    <tr><td>Baseline (Full Tools)</td><td class="num">${{pct(base.pass_at_1)}}</td><td class="num">${{pct(base.db_state_pass_rate)}}</td><td class="num">${{num(base.tool_f1,3)}}</td><td class="num">${{pct(base.faithfulness)}}</td><td class="num">${{num(base.answer_relevancy,3)}}</td><td class="num">${{Math.round(base.avg_prompt_tokens||0)}}</td><td class="num">${{Math.round((base.latency_turn_ms||{{}}).p50_ms||0)}}</td></tr>
    <tr><td><b>Candidate (Routed + Parallel)</b></td><td class="num"><b>${{pct(cand.pass_at_1)}}</b></td><td class="num"><b>${{pct(cand.db_state_pass_rate)}}</b></td><td class="num"><b>${{num(cand.tool_f1,3)}}</b></td><td class="num"><b>${{pct(cand.faithfulness)}}</b></td><td class="num"><b>${{num(cand.answer_relevancy,3)}}</b></td><td class="num"><b>${{Math.round(cand.avg_prompt_tokens||0)}}</b></td><td class="num"><b>${{Math.round((cand.latency_turn_ms||{{}}).p50_ms||0)}}</b></td></tr>
  </tbody></table>
  <div class="meta" style="margin-top:8px;">Fixed: ${{(diff.fixed||[]).join(', ') || 'none'}} · Regressed: ${{(diff.regressed||[]).join(', ') || 'none'}}</div>` + statsHtml + nliHtml;

const reasons = (BUNDLE.failure_attribution && BUNDLE.failure_attribution.by_reason) || {{}};
const maxF = Math.max(1, ...Object.values(reasons));
document.getElementById('fail-bars').innerHTML = Object.keys(reasons).length
  ? Object.entries(reasons).map(([k,v]) => `<div class="bar-row"><span style="width:190px">${{esc(k)}}</span><div class="bar-track"><div class="bar-fill" style="width:${{v/maxF*100}}%;background:var(--red)"></div></div><span>${{v}}</span></div>`).join('')
  : '<div class="meta">Zero failures recorded.</div>';

const cats = cand.by_category || {{}};
document.getElementById('slice-bars').innerHTML = Object.entries(cats).map(([k,v]) =>
  `<div class="bar-row"><span style="width:140px">${{esc(k)}}</span><div class="bar-track"><div class="bar-fill" style="width:${{v.pass_rate*100}}%;background:var(--green)"></div></div><span>${{pct(v.pass_rate)}}</span></div>`).join('');

const records = BUNDLE.candidate_records || [];
function renderCases() {{
  const q = document.getElementById('search-box').value.toLowerCase();
  const st = document.getElementById('filter-status').value;
  const sp = document.getElementById('filter-split').value;
  const tbody = document.getElementById('case-tbody');
  tbody.innerHTML = '';
  records.filter(r => {{
    if (q && !r.case_id.toLowerCase().includes(q)) return false;
    if (st === 'passed' && !r.grade.passed) return false;
    if (st === 'failed' && r.grade.passed) return false;
    if (sp !== 'all' && r.split !== sp) return false;
    return true;
  }}).forEach((r, idx) => {{
    const tr = document.createElement('tr');
    tr.className = 'case-row';
    const ok = r.grade.passed;
    tr.innerHTML = `<td>${{esc(r.case_id)}}</td><td>#${{r.repeat_idx+1}}</td><td>${{esc(r.split)}}</td><td>${{esc(r.category)}}</td>`
      + `<td><span class="badge ${{ok ? 'badge-pass' : 'badge-fail'}}">${{ok ? 'PASS' : 'FAIL'}} (${{esc(r.final_status)}})</span></td>`
      + `<td>${{num(r.grade.tool_f1,2)}}</td><td>${{pct(r.grade.faithfulness)}}</td><td>${{r.prompt_tokens}}</td><td>${{Math.round((r.latency_breakdown_ms||{{}}).turn_total_ms||0)}}</td><td>${{esc(r.grade.failure_category||'—')}}</td>`;
    const detTr = document.createElement('tr');
    detTr.style.display = 'none';
    const claimsHtml = (r.grade.claims||[]).map(c =>
      `<div class="claim">${{c.supported ? '✅' : '❌'}} ${{c.cited ? '📎' : '⚠️'}} ${{esc(c.claim)}} <span class="meta">${{esc(c.evidence_match)}}</span></div>`).join('');
    const turnsHtml = (r.turn_transcript||[]).filter(t => t && t.user).map(t =>
      `<div class="claim"><b>Turn ${{t.turn}}:</b> 👤 ${{esc(t.user)}}<br/>🤖 <span class="meta">${{esc((t.assistant||'').slice(0, 320))}}</span></div>`).join('');
    detTr.innerHTML = `<td colspan="10"><div class="details-box">`
      + `<div><b>Expected Tools:</b> ${{esc((r.expected_tools||[]).join(', ')||'none')}} · <b>Called:</b> ${{esc((r.observed_tools||[]).join(', ')||'none')}}</div>`
      + `<div><b>Citations:</b> ${{esc((r.citations||[]).join(', ')||'none')}}</div>`
      + (turnsHtml ? `<div><b>Multi-Turn Dialogue Transcript:</b>${{turnsHtml}}</div>` : '')
      + `<div><b>Final Reply:</b><pre>${{esc(r.final_text)}}</pre></div>`
      + (claimsHtml ? `<div><b>Atomic Faithfulness Claims:</b>${{claimsHtml}}</div>` : '')
      + `<div><b>Judge Rationale:</b> <span class="meta">${{esc(r.grade.judge_rationale||'—')}}</span></div>`
      + `</div></td>`;
    tr.onclick = () => {{ detTr.style.display = detTr.style.display === 'none' ? 'table-row' : 'none'; }};
    tbody.appendChild(tr);
    tbody.appendChild(detTr);
  }});
}}
renderCases();
['search-box','filter-status','filter-split'].forEach(id => document.getElementById(id).addEventListener('input', renderCases));
</script>
</body>
</html>
"""
