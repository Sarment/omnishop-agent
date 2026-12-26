"""Translate the 30-case blind human evaluation packet into clear, natural Chinese."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from omnishop.eval_kit.graders import LLMSemanticGrader

CATEGORY_ZH = {
    "catalog": "商品检索",
    "orders": "订单查询",
    "after_sales": "售后流程",
    "price_protection": "价保核算",
    "knowledge": "选购指南",
    "store_arrivals": "店铺上新",
    "safety": "权限与安全",
    "long_horizon_memory": "长程多轮记忆",
}

SPLIT_ZH = {
    "sim_dev": "开发集",
    "sim_held_out": "留出验证集",
}


async def _translate_one(
    item: dict[str, Any],
    grader: LLMSemanticGrader,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    payload = {
        "case_id": item["case_id"],
        "category": item["category"],
        "user_goal": item["user_goal"],
        "verified_evidence": item["verified_evidence"],
        "option_1_transcript": item["option_1"]["transcript"],
        "option_1_reply": item["option_1"]["final_reply"],
        "option_2_transcript": item["option_2"]["transcript"],
        "option_2_reply": item["option_2"]["final_reply"],
    }
    prompt = (
        "你是一位严谨的双语电商评测编辑。请把下面这条盲评样本翻译并整理为通顺、自然、说人话的简体中文。\n"
        "严格要求：\n"
        "1. 必须原样保留所有商品编号/ASIN（如 B07JYYSCP7）、订单号（如 MOCK-V3-USER-...-ORD-...）、引用标签（如 silver:...:title）、金额数字、评分数字、日期与时间，一字不改。\n"
        "2. `user_goal_zh`：把用户目标准确译为中文，不要删减约束条件。\n"
        "3. `evidence_summary_zh`：把 `verified_evidence` 整理为条理清晰的中文核验要点（可用分点列表字符串），务必涵盖所有商品名称/编号/价格/评分/关键规格、订单状态/金额/时间、政策天数与排除类目、或指南原文核心规则；不能漏掉任何关键数字或条款。\n"
        "4. `option_1_transcript_zh`、`option_1_reply_zh`、`option_2_transcript_zh`、`option_2_reply_zh`：完整翻译对话过程与最终回复；如果原本就是中文则保留原意并顺畅润色；禁止猜测助手身份，禁止编造额外事实。\n"
        "5. 严禁使用自造缩写或生造词，全部用日常大白话和业界标准术语。\n\n"
        "请只返回严格 JSON 对象，包含这 6 个字符串字段：\n"
        '{"user_goal_zh":"...","evidence_summary_zh":"...","option_1_transcript_zh":"...","option_1_reply_zh":"...","option_2_transcript_zh":"...","option_2_reply_zh":"..."}\n\n'
        f"待处理样本 JSON：\n{json.dumps(payload, ensure_ascii=False)}"
    )
    async with sem:
        parsed, _usage = await grader._chat_json(prompt, max_tokens=3200)
    required = (
        "user_goal_zh",
        "evidence_summary_zh",
        "option_1_transcript_zh",
        "option_1_reply_zh",
        "option_2_transcript_zh",
        "option_2_reply_zh",
    )
    if not item["option_1"]["final_reply"].strip() and not str(parsed.get("option_1_reply_zh") or "").strip():
        parsed["option_1_reply_zh"] = "（无最终回复：对话中途超限或中断）"
    if not item["option_2"]["final_reply"].strip() and not str(parsed.get("option_2_reply_zh") or "").strip():
        parsed["option_2_reply_zh"] = "（无最终回复：对话中途超限或中断）"
    for key in required:
        if not isinstance(parsed.get(key), str) or not parsed[key].strip():
            raise ValueError(f"Missing or empty translated field {key!r} for {item['case_id']}")
    return parsed


def _render_zh_markdown(records: list[dict[str, Any]]) -> str:
    lines = [
        "# 人工盲评校准抽样（30 例分层样本·中文版）",
        "",
        "## 使用说明（2 分钟看懂）",
        "- **为什么做盲评**：本文件随机打乱了每道题中「助手 1」和「助手 2」的先后顺序，隐藏了哪个是基础版、哪个是优化版，方便你客观判断模型真实水平和裁判打分准不准。",
        "- **怎么填写打分**：请打开同目录下的精简答题表 `human_audit_answers_30_zh.json`，每题只填 3 个字段：",
        '  1. `"human_preferred"`：你觉得哪个助手整体更好、更靠谱？填 `"1"`、`"2"` 或 `"tie"`（平局）。',
        '  2. `"human_faithful_1"`：助手 1 的最终回复是否基本符合「核验依据」且没有编造关键事实？填 `true` 或 `false`。',
        '  3. `"human_faithful_2"`：助手 2 的最终回复是否基本符合「核验依据」且没有编造关键事实？填 `true` 或 `false`。',
        "- **填完后一键算人机一致性**：",
        "  ```bash",
        "  PYTHONPATH=src .venv/bin/python benchmarks/exp8_cross_family_judge.py --score-human benchmarks/results/exp8_cross_family_judge/human_audit_answers_30_zh.json",
        "  ```",
        "",
        "---",
        "",
    ]
    for rec in records:
        cat_zh = rec["category_zh"]
        split_zh = rec["split_zh"]
        cits_1 = ", ".join(rec["option_1"].get("citations") or ()) or "（无）"
        cits_2 = ", ".join(rec["option_2"].get("citations") or ()) or "（无）"
        lines.extend(
            [
                f"## {rec['index']}. `{rec['case_id']}`（{cat_zh} / {split_zh}）",
                "",
                f"### 用户目标",
                rec["user_goal_zh"],
                "",
                f"### 底层核验依据（标准答案参考）",
                rec["evidence_summary_zh"],
                "",
                f"### 助手 1",
                "**多轮对话上下文：**",
                rec["option_1"]["transcript_zh"],
                "",
                "**最终回复：**",
                rec["option_1"]["final_reply_zh"],
                "",
                f"**附带引用：** `{cits_1}`",
                "",
                f"### 助手 2",
                "**多轮对话上下文：**",
                rec["option_2"]["transcript_zh"],
                "",
                "**最终回复：**",
                rec["option_2"]["final_reply_zh"],
                "",
                f"**附带引用：** `{cits_2}`",
                "",
                "---",
                "",
            ]
        )
    return "\n".join(lines)


async def translate_all(root: Path, *, out_dir: Path | None = None, concurrency: int = 6) -> dict[str, Any]:
    out_dir = out_dir.resolve() if out_dir is not None else (root / "benchmarks/results/exp8_cross_family_judge")
    src_path = out_dir / "human_audit_sample_30.json"
    items: list[dict[str, Any]] = json.loads(src_path.read_text(encoding="utf-8"))

    grader = LLMSemanticGrader.from_env(root, target_model="glm-5.3-flash")
    if grader is None or "your_" in grader.api_key:
        raise RuntimeError("Missing valid JUDGE_API_KEY in .env")
    grader.timeout = 120.0

    sem = asyncio.Semaphore(max(1, concurrency))
    try:
        translated_list = await asyncio.gather(*(_translate_one(it, grader, sem) for it in items))
    finally:
        await grader.close()

    full_zh: list[dict[str, Any]] = []
    answers_zh: list[dict[str, Any]] = []
    for it, tr in zip(items, translated_list):
        cat = str(it.get("category") or "")
        sp = str(it.get("split") or "")
        cat_zh = CATEGORY_ZH.get(cat, cat)
        split_zh = SPLIT_ZH.get(sp, sp)
        rec = {
            "index": it["index"],
            "case_id": it["case_id"],
            "category": cat,
            "category_zh": cat_zh,
            "split": sp,
            "split_zh": split_zh,
            "user_goal": it["user_goal"],
            "user_goal_zh": tr["user_goal_zh"].strip(),
            "verified_evidence": it["verified_evidence"],
            "evidence_summary_zh": tr["evidence_summary_zh"].strip(),
            "option_1": {
                **it["option_1"],
                "transcript_zh": tr["option_1_transcript_zh"].strip(),
                "final_reply_zh": tr["option_1_reply_zh"].strip(),
            },
            "option_2": {
                **it["option_2"],
                "transcript_zh": tr["option_2_transcript_zh"].strip(),
                "final_reply_zh": tr["option_2_reply_zh"].strip(),
            },
            "human_preferred": "",
            "human_faithful_1": None,
            "human_faithful_2": None,
            "human_notes": "",
        }
        full_zh.append(rec)
        answers_zh.append(
            {
                "index": it["index"],
                "case_id": it["case_id"],
                "category_zh": cat_zh,
                "user_goal_zh": tr["user_goal_zh"].strip(),
                "human_preferred": "",
                "human_faithful_1": None,
                "human_faithful_2": None,
                "human_notes": "",
            }
        )

    zh_md_path = out_dir / "human_audit_sample_30_zh.md"
    zh_json_path = out_dir / "human_audit_sample_30_zh.json"
    ans_json_path = out_dir / "human_audit_answers_30_zh.json"

    zh_md_path.write_text(_render_zh_markdown(full_zh), encoding="utf-8")
    zh_json_path.write_text(json.dumps(full_zh, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ans_json_path.write_text(json.dumps(answers_zh, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "count": len(full_zh),
        "zh_md": str(zh_md_path),
        "zh_json": str(zh_json_path),
        "answers_json": str(ans_json_path),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Translate 30-case blind human audit packet to Chinese")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--dir", type=Path, default=None, help="Directory containing human_audit_sample_30.json")
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args(argv)
    res = asyncio.run(translate_all(args.root.resolve(), out_dir=args.dir, concurrency=args.concurrency))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
