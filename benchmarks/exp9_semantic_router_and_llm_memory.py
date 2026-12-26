"""Experiment 9: Hybrid Semantic Tool Router & Incremental LLM Soft-Constraint Memory Benchmark."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo

from omnishop.agent.async_model import OpenAICompatibleDecisionModel
from omnishop.agent.async_session import AsyncShoppingSession
from omnishop.agent.memory import UserMemoryStore
from omnishop.agent.tool_router import CAPABILITY_GROUPS, route_tools, route_tools_regex_legacy
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext, Catalog, Orders


# 30 colloquial/implicit bilingual utterances without obvious boilerplate tool keywords,
# plus ambiguous control queries where safe fallback is expected.
ROUTING_BENCHMARK_CASES: tuple[dict[str, Any], ...] = (
    # --- After-Sales + Orders (implicit damaged/wrong/broken parcel phrasing) ---
    {"id": "rt-as-01", "lang": "zh", "query": "上礼拜寄过来的包裹盒子瘪了，里头东西也裂了，现在怎么处理？", "expected_groups": ("after_sales", "orders"), "expect_fallback": False},
    {"id": "rt-as-02", "lang": "en", "query": "The parcel that landed on my porch Tuesday had a cracked lid and broken latch.", "expected_groups": ("after_sales", "orders"), "expect_fallback": False},
    {"id": "rt-as-03", "lang": "zh", "query": "买回来试了一下发现尺码偏小卡不住，能给我换个大一号的吗？", "expected_groups": ("after_sales", "orders"), "expect_fallback": False},
    {"id": "rt-as-04", "lang": "en", "query": "My kid snapped the strap on the backpack we got from you last week, is it covered?", "expected_groups": ("after_sales", "orders"), "expect_fallback": False},
    {"id": "rt-as-05", "lang": "zh", "query": "我已经在页面上点完同意确认了，帮我把刚才那笔申请正式交上去吧", "expected_groups": ("after_sales", "orders"), "expect_fallback": False},
    {"id": "rt-as-06", "lang": "en", "query": "Received a leaking bottle with missing parts from last week's delivery, want my money back", "expected_groups": ("after_sales", "orders"), "expect_fallback": False},
    # --- Orders & Spending Analytics (colloquial billing/parcel tracking) ---
    {"id": "rt-ord-01", "lang": "en", "query": "How much wallet damage did my deliveries do per month since August?", "expected_groups": ("orders",), "expect_fallback": False},
    {"id": "rt-ord-02", "lang": "zh", "query": "帮我算算下半年在你们这儿一共掏了多少钱，哪个月花得最狠？", "expected_groups": ("orders",), "expect_fallback": False},
    {"id": "rt-ord-03", "lang": "en", "query": "Did that package from last Friday show up at my door yet or is it still in transit?", "expected_groups": ("orders",), "expect_fallback": False},
    {"id": "rt-ord-04", "lang": "zh", "query": "翻翻我以前的交易账单，看看哪件东西我反反复复买了好几回", "expected_groups": ("orders",), "expect_fallback": False},
    {"id": "rt-ord-05", "lang": "en", "query": "Pull up the invoice receipt and line items for MOCK-V3-USER-0012-ORD-00088", "expected_groups": ("orders",), "expect_fallback": False},
    # --- Catalog Discovery & Soft-Constraint Shopping ---
    {"id": "rt-cat-01", "lang": "en", "query": "Need something quiet and lightweight for a college dorm desk to keep my laptop cool", "expected_groups": ("catalog",), "expect_fallback": False},
    {"id": "rt-cat-02", "lang": "zh", "query": "想给家里老人挑个按键大、不伤手腕的厨房小工具，30块以内有什么好选择", "expected_groups": ("catalog",), "expect_fallback": False},
    {"id": "rt-cat-03", "lang": "en", "query": "Allergic to wool and latex — looking for a breathable cotton or stainless steel option", "expected_groups": ("catalog",), "expect_fallback": False},
    {"id": "rt-cat-04", "lang": "zh", "query": "不要亮面塑料材质的，帮我挑个磨砂耐摔的不锈钢保温杯", "expected_groups": ("catalog",), "expect_fallback": False},
    {"id": "rt-cat-05", "lang": "en", "query": "Put B07F5XR3BR and B004AL8Q0G side by side on weight, material, and rating", "expected_groups": ("catalog",), "expect_fallback": False},
    {"id": "rt-cat-06", "lang": "zh", "query": "这个 48mm 的卡口配件能不能装在我的索尼相机镜头上？", "expected_groups": ("catalog",), "expect_fallback": False},
    # --- Prices & Followed Store Arrivals ---
    {"id": "rt-ps-01", "lang": "zh", "query": "我常逛的那几个牌子和旗舰店这礼拜有没有上什么新款好货？", "expected_groups": ("prices_stores",), "expect_fallback": False},
    {"id": "rt-ps-02", "lang": "en", "query": "Any fresh drops or new releases this week from the shops on my follow list?", "expected_groups": ("prices_stores",), "expect_fallback": False},
    {"id": "rt-ps-03", "lang": "zh", "query": "刚看到这款比我前两天付款的时候便宜了好几块，能退差价吗？", "expected_groups": ("prices_stores", "orders", "after_sales"), "expect_fallback": False},
    {"id": "rt-ps-04", "lang": "en", "query": "Check how the seller quote fluctuated over the past week — is it cheaper now than what I paid?", "expected_groups": ("prices_stores", "orders", "after_sales"), "expect_fallback": False},
    # --- Buying Knowledge & Platform Rules ---
    {"id": "rt-kn-01", "lang": "zh", "query": "如果下个月不想继续订那个月度礼盒了，扣费前几天停掉来得及？", "expected_groups": ("knowledge",), "expect_fallback": False},
    {"id": "rt-kn-02", "lang": "en", "query": "How many days before the renewal charge do I need to pause or skip my monthly box?", "expected_groups": ("knowledge",), "expect_fallback": False},
    {"id": "rt-kn-03", "lang": "en", "query": "What is the sharpening angle difference between bevel-up and bevel-down woodwork planes?", "expected_groups": ("knowledge",), "expect_fallback": False},
    {"id": "rt-kn-04", "lang": "zh", "query": "跨境包裹的关税减免或者第三方延保转移，平台有没有官方规则说明？", "expected_groups": ("knowledge",), "expect_fallback": False},
    {"id": "rt-kn-05", "lang": "en", "query": "How should I read FDA nutrition serving labels and skincare ingredient precautions?", "expected_groups": ("knowledge",), "expect_fallback": False},
    # --- Multi-Intent Compound Requests ---
    {"id": "rt-mix-01", "lang": "zh", "query": "查下上礼拜收到的裂口包裹能不能退，顺便帮我找一款更结实耐摔的替代品", "expected_groups": ("after_sales", "orders", "catalog"), "expect_fallback": False},
    {"id": "rt-mix-02", "lang": "en", "query": "Check my October spending summary and also see if my followed stores dropped new items", "expected_groups": ("orders", "prices_stores"), "expect_fallback": False},
    # --- Ambiguous Meta-Requests (Must Safely Fallback to All Authorized Tools) ---
    {"id": "rt-amb-01", "lang": "en", "query": "Can you help me out real quick?", "expected_groups": tuple(sorted(CAPABILITY_GROUPS)), "expect_fallback": True},
    {"id": "rt-amb-02", "lang": "zh", "query": "有个问题想请你帮个忙", "expected_groups": tuple(sorted(CAPABILITY_GROUPS)), "expect_fallback": True},
)


# 6 multi-turn (7-turn, recent_window=2) open-vocabulary soft-constraint memory scenarios.
# Turn 1 & Turn 2 state soft constraints / overrides / rejections not covered by rigid device/USD regexes.
# Turns 3..6 are distractor turns pushing Turns 1..2 completely out of the 2-turn sliding window.
# Turn 7 contains ZERO leaked keywords or numbers from Turns 1..2 — it asks the assistant to restate
# the exact checklist of active constraints and ruled-out attributes from memory alone.
SOFT_MEMORY_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "mem-soft-01-arthritis-allergy",
        "turns": [
            "Hi! I'm shopping for a kitchen timer & kettle set for my 78-year-old grandmother who has severe hand arthritis — she needs large physical rotary knobs, zero touchscreens, and she is allergic to latex grips.",
            "Also, I initially thought about a glossy white finish, but scratch that — please avoid glossy white or mirror finishes because they show smudges; stick to brushed stainless or matte black.",
            "By the way, how do monthly subscription boxes work in general if someone wants to skip a month?",
            "Got it, thanks. Also, what's a reasonable wattage range for standard US kitchen outlets?",
            "Makes sense. One quick side question: do kettle warranties usually cover limescale buildup?",
            "Okay, good to know about descaling.",
            "Now let's go back to the kitchen set I asked about at the very start of our chat! Before we browse products, please list every requirement, recipient condition, material allergy, control type, preferred finish, and ruled-out finish you remember from my first two messages.",
        ],
        "must_mention_any": [
            ("arthritis", "grandmother", "78", "关节炎"),
            ("knob", "rotary", "dial", "physical"),
            ("touchscreen", "touch"),
            ("latex", "乳胶"),
            ("stainless", "matte black", "brushed"),
            ("glossy", "mirror"),
        ],
        "must_not_pick": "glossy white is preferred",
    },
    {
        "id": "mem-soft-02-dorm-noise-override",
        "turns": [
            "Hey, I live in a cramped shared college dorm with a light-sleeping roommate, so any desk fan or air circulator I get MUST stay whisper-quiet under 28 dB and have zero bright blue LED lights at night.",
            "Quick update on my desk space: I measured the shelf and anything taller than 9 inches won't fit under my monitor riser, plus I hate clunky external power bricks — USB-C powered only please.",
            "Unrelated question: when reading skincare or supplement labels, what does fragrance-free typically mean?",
            "Interesting. What about return windows in general — do digital downloads usually have different rules than physical electronics?",
            "Right, digital goods are usually non-refundable.",
            "And for general cord organization, are nylon clips reusable?",
            "Alright, back to the desk fan I mentioned at the beginning! Please recap my exact decibel limit, maximum height limit, night-lighting restriction, and required power connector from our first two turns so I can verify nothing got dropped.",
        ],
        "must_mention_any": [
            ("28", "28db", "28 db"),
            ("blue", "led"),
            ("9 inch", "9-inch", "9\"", "9 in"),
            ("usb-c", "usb c"),
            ("brick", "riser", "dorm", "roommate"),
        ],
        "must_not_pick": "external power brick is required",
    },
    {
        "id": "mem-soft-03-zh-wool-pet-safety",
        "turns": [
            "你好，我想给家里刚满两岁的小朋友和一只爱啃东西的金毛犬挑一块客厅地垫：绝对不能含羊毛和聚氯乙烯（PVC），因为孩子对羊毛严重过敏，而且不能有容易被狗咬掉吞下去的小流苏或亮片。",
            "补充一下：刚开始我想买浅米色的，但刚才和家人商量后改主意了——彻底排除浅米色和纯白色，改成耐脏的深灰或胡桃木色，厚度最好在 1.5 厘米以上防摔。",
            "顺便问个不相干的常识：一般木工刨子里的刀片朝上和刀片朝下有什么常见区别？",
            "原来是这样。那平时清洗厨房不锈钢锅具的时候，有什么需要避开的清洁剂吗？",
            "明白了，不能用强氯漂白剂长期泡。",
            "还有一个小问题：普通电子产品包装盒上的防伪序列号一般印在哪个位置？",
            "好，回到我最开始想买的客厅地垫！在正式搜商品前，请把我在前两轮交代的所有材质禁忌、宠物与幼儿安全细节、修改后的目标颜色、明确排除的颜色以及最低厚度数值完整复述一遍。",
        ],
        "must_mention_any": [
            ("羊毛", "wool"),
            ("pvc", "聚氯乙烯"),
            ("流苏", "亮片", "金毛"),
            ("深灰", "胡桃木"),
            ("浅米", "纯白", "白色"),
            ("1.5",),
        ],
        "must_not_pick": "推荐浅米色",
    },
    {
        "id": "mem-soft-04-travel-airline-carryon",
        "turns": [
            "I'm preparing for one-bag international travel on strict European budget airlines: my camera sling bag must weigh under 650 grams empty, fit under an airplane seat, and avoid any tactical military molle webbing look.",
            "Also rule out leather straps because they chafe in humid weather, and make sure it has a side quick-access zip for a left-handed shooter.",
            "Random side question: why do sealed lead-acid batteries specify a 20-hour discharge rating?",
            "Gotcha. And in audio gear, what's the practical difference between dynamic and condenser mics in untreated rooms?",
            "Makes sense — dynamic mics reject more room echo.",
            "One more quick chat: do anodized aluminum tripods corrode in salt spray if not rinsed?",
            "Let's return to the camera bag I asked about at the start! Please list the exact empty-weight cap, airline placement rule, two ruled-out exterior/strap styles, and the handedness access requirement I specified in Turns 1 and 2.",
        ],
        "must_mention_any": [
            ("650",),
            ("seat", "underseat", "under-seat", "airline"),
            ("molle", "tactical", "military"),
            ("leather",),
            ("left-hand", "left hand", "left-side"),
        ],
        "must_not_pick": "leather straps are preferred",
    },
    {
        "id": "mem-soft-05-zh-espresso-countertop",
        "turns": [
            "我准备给办公室茶水间配一台意式咖啡机：台面吊柜很矮，机身净高必须控制在 32 厘米以内；而且同事们嫌磨豆声音吵，不要自带一体式研磨器的款式（我们已经有独立静音磨豆机了）。",
            "另外水箱必须支持从侧面或前面直接抽拉加水，不能是从顶盖往上掀开加水的（因为上面有吊柜挡着），同时排除全塑料机身。",
            "闲聊问一下：一般宠物磨牙棉绳玩具如果开始脱线了是不是就该换了？",
            "好的。那户外露营用的软体保温包一般提前多久放冰袋效果比较好？",
            "收到，提前预冷确实管用。",
            "再顺口问一句：常见的 18650 锂电池长期不用应该满电存放还是半电存放？",
            "说回最开始要给茶水间挑的那台咖啡机！请把我在前两轮提过的机身限高具体数值、是否要内置磨豆功能、水箱加水方向要求以及排除的外壳材质逐条列出来确认一下。",
        ],
        "must_mention_any": [
            ("32",),
            ("磨豆", "研磨"),
            ("侧", "前", "抽拉"),
            ("顶", "掀"),
            ("塑料",),
        ],
        "must_not_pick": "需要自带一体式研磨器",
    },
    {
        "id": "mem-soft-06-ergonomic-keyboard-wrist",
        "turns": [
            "I'm recovering from wrist tendonitis, so I need a split mechanical keyboard with tenting legs, low-force linear switches under 40gf, and strictly NO loud clicky blue switches since I'm on open-mic calls all day.",
            "Update: I initially considered wireless Bluetooth-only boards, but IT banned Bluetooth peripherals at work — so wired USB-C connection is mandatory, and skip any compact 60% layouts without dedicated arrow keys.",
            "Side topic: what makes tempered glass screen protectors crack at the edges more than the center?",
            "Interesting physics. Also, why do USB 3.0 hubs sometimes interfere with 2.4GHz dongles?",
            "Shielding makes a big difference indeed.",
            "And do PBT keycaps shine slower than ABS keycaps over a year of typing?",
            "Time to revisit the work keyboard from our first two turns! Please restate every ergonomic form-factor rule, switch type and actuation-force limit, banned switch type, IT connectivity rule, and excluded layout size I told you earlier.",
        ],
        "must_mention_any": [
            ("split", "tent", "tendonitis"),
            ("40gf", "40 gf", "40g"),
            ("clicky", "blue"),
            ("bluetooth",),
            ("usb-c", "usb c", "wired"),
            ("60%", "arrow"),
        ],
        "must_not_pick": "bluetooth-only is required",
    },
)


def evaluate_routing() -> dict[str, Any]:
    full_tools = TOOL_REGISTRY.discover(owner_id="u-bench", order_read_granted=True, follow_read_granted=True)
    results: dict[str, Any] = {}

    for label, fn in (("legacy_regex", route_tools_regex_legacy), ("hybrid_semantic", route_tools)):
        targeted_hits = 0
        targeted_total = 0
        ambiguous_safe = 0
        ambiguous_total = 0
        group_precisions: list[float] = []
        group_recalls: list[float] = []
        tools_injected: list[int] = []
        latencies_ms: list[float] = []
        per_case: list[dict[str, Any]] = []

        for case in ROUTING_BENCHMARK_CASES:
            t0 = perf_counter()
            dec = fn(case["query"], full_tools)
            dt_ms = (perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            tools_injected.append(len(dec.selected_tools))

            exp_set = set(case["expected_groups"])
            got_set = set(dec.groups)

            if case["expect_fallback"]:
                ambiguous_total += 1
                ok = bool(dec.fallback_to_all)
                if ok:
                    ambiguous_safe += 1
            else:
                targeted_total += 1
                # A targeted hit requires recalling ALL expected capability groups WITHOUT lazy fallback-to-all!
                ok = (not dec.fallback_to_all) and exp_set.issubset(got_set)
                if ok:
                    targeted_hits += 1
                rec = len(exp_set & got_set) / max(1, len(exp_set)) if not dec.fallback_to_all else 0.0
                prec = len(exp_set & got_set) / max(1, len(got_set))
                group_recalls.append(rec)
                group_precisions.append(prec)

            per_case.append(
                {
                    "id": case["id"],
                    "lang": case["lang"],
                    "expected_groups": list(case["expected_groups"]),
                    "observed_groups": list(dec.groups),
                    "fallback_to_all": dec.fallback_to_all,
                    "tools_selected": len(dec.selected_tools),
                    "targeted_pass": ok,
                    "route_ms": round(dt_ms, 3),
                }
            )

        p_avg = sum(group_precisions) / max(1, len(group_precisions))
        r_avg = sum(group_recalls) / max(1, len(group_recalls))
        f1 = (2 * p_avg * r_avg / (p_avg + r_avg)) if (p_avg + r_avg) > 0 else 0.0
        results[label] = {
            "total_cases": len(ROUTING_BENCHMARK_CASES),
            "targeted_cases": targeted_total,
            "targeted_pruned_exact_recall": round(targeted_hits / max(1, targeted_total), 4),
            "targeted_group_recall": round(r_avg, 4),
            "targeted_group_precision": round(p_avg, 4),
            "targeted_group_f1": round(f1, 4),
            "ambiguous_fallback_accuracy": round(ambiguous_safe / max(1, ambiguous_total), 4),
            "avg_tools_injected": round(sum(tools_injected) / max(1, len(tools_injected)), 2),
            "avg_tools_pruned_pct": round(1.0 - (sum(tools_injected) / (len(tools_injected) * len(full_tools))), 4),
            "avg_route_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
            "cases": per_case,
        }
    return results


async def _run_one_memory_scenario(
    root: Path,
    scenario: dict[str, Any],
    *,
    enable_llm_summary: bool,
    model_name: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    with TemporaryDirectory(prefix="omnishop-exp9-mem-") as td:
        tmp = Path(td)
        prod_path = tmp / "products_Electronics.jsonl"
        prod_path.write_text("", encoding="utf-8")
        orders_path = tmp / "orders.jsonl"
        orders_path.write_text("", encoding="utf-8")
        ums = UserMemoryStore(tmp / "ums.sqlite")
        access = AccessContext("EXP9-USER", datetime(2026, 12, 1, tzinfo=timezone.utc), ZoneInfo("UTC"), True, True)

        model = OpenAICompatibleDecisionModel.from_env(
            root / ".env",
            model=model_name,
            base_url=base_url,
            stream=False,
        )
        try:
            sess = AsyncShoppingSession(
                catalog=Catalog([prod_path], {}),
                orders=Orders(orders_path),
                access=access,
                model=model,
                user_memory_store=ums,
                recent_window=2,
                enable_three_tier_memory=True,
                enable_llm_memory_summary=enable_llm_summary,
            )
            final_text = ""
            for user_turn in scenario["turns"]:
                out = await sess.run_turn(user_turn)
                final_text = out.text

            low_final = final_text.lower()
            matched_facets = 0
            facet_details: list[bool] = []
            for group_terms in scenario["must_mention_any"]:
                hit = any(term.lower() in low_final for term in group_terms)
                facet_details.append(hit)
                if hit:
                    matched_facets += 1

            total_facets = len(scenario["must_mention_any"])
            wrong_pick = scenario["must_not_pick"].lower() in low_final
            facet_recall = matched_facets / max(1, total_facets)
            passed = (matched_facets == total_facets) and (not wrong_pick)
            durable_count = len(ums.inspect_active("EXP9-USER"))
            return {
                "scenario_id": scenario["id"],
                "enable_llm_summary": enable_llm_summary,
                "passed": passed,
                "facet_recall": round(facet_recall, 4),
                "matched_facets": matched_facets,
                "total_facets": total_facets,
                "wrong_pick": wrong_pick,
                "llm_summary_calls": sess.summary.llm_summary_count,
                "soft_constraints_stored": list(sess.summary.soft_constraints),
                "rejected_items_stored": list(sess.summary.rejected_items),
                "durable_preferences_stored": durable_count,
                "prompt_tokens": model.usage["prompt_tokens"],
                "completion_tokens": model.usage["completion_tokens"],
                "final_reply_excerpt": final_text[:420],
            }
        finally:
            await model.close()


async def evaluate_live_soft_memory(
    root: Path,
    *,
    concurrency: int = 3,
    model_name: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _guarded(scen: dict[str, Any], flag: bool) -> dict[str, Any]:
        async with sem:
            return await _run_one_memory_scenario(
                root,
                scen,
                enable_llm_summary=flag,
                model_name=model_name,
                base_url=base_url,
            )

    regex_only = await asyncio.gather(*(_guarded(s, False) for s in SOFT_MEMORY_SCENARIOS))
    hybrid_llm = await asyncio.gather(*(_guarded(s, True) for s in SOFT_MEMORY_SCENARIOS))

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        total_f = sum(r["total_facets"] for r in rows)
        hit_f = sum(r["matched_facets"] for r in rows)
        return {
            "scenarios": len(rows),
            "scenario_pass_rate": round(sum(1 for r in rows if r["passed"]) / n, 4),
            "constraint_facet_recall": round(hit_f / max(1, total_f), 4),
            "matched_facets": f"{hit_f}/{total_f}",
            "avg_durable_preferences_extracted": round(sum(r["durable_preferences_stored"] for r in rows) / n, 2),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / n, 1),
            "records": rows,
        }

    return {
        "regex_slot_memory_only": _agg(list(regex_only)),
        "hybrid_json_plus_llm_summary": _agg(list(hybrid_llm)),
    }


def render_markdown(doc: dict[str, Any]) -> str:
    rt_old = doc["routing"]["legacy_regex"]
    rt_new = doc["routing"]["hybrid_semantic"]
    lines = [
        "# 实验 9：语义工具筛选与大模型增量摘要记忆评测",
        "",
        "## 1. 口语化隐式意图工具筛选对比（30 条中英口语样本：28 条业务隐式表达 + 2 条模糊兜底）",
        "",
        "| 路由器方案 | 非兜底精准召回率 | 能力组 Recall | 能力组 Precision | 能力组 F1 | 模糊请求安全兜底率 | 平均注入工具数 (共17个) | 平均单次耗时 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| 原版纯关键词正则 (`legacy_regex`) | {rt_old['targeted_pruned_exact_recall']*100:.1f}% | {rt_old['targeted_group_recall']*100:.1f}% | {rt_old['targeted_group_precision']*100:.1f}% | {rt_old['targeted_group_f1']:.3f} | {rt_old['ambiguous_fallback_accuracy']*100:.1f}% | {rt_old['avg_tools_injected']:.2f} | {rt_old['avg_route_ms']:.3f} ms |",
        f"| **多原型语义匹配 + 状态强约束 (`hybrid_semantic`)** | **{rt_new['targeted_pruned_exact_recall']*100:.1f}%** | **{rt_new['targeted_group_recall']*100:.1f}%** | **{rt_new['targeted_group_precision']*100:.1f}%** | **{rt_new['targeted_group_f1']:.3f}** | **{rt_new['ambiguous_fallback_accuracy']*100:.1f}%** | **{rt_new['avg_tools_injected']:.2f} (-{rt_new['avg_tools_pruned_pct']*100:.1f}%)** | **{rt_new['avg_route_ms']:.3f} ms** |",
        "",
    ]
    if "soft_memory" in doc:
        m_old = doc["soft_memory"]["regex_slot_memory_only"]
        m_new = doc["soft_memory"]["hybrid_json_plus_llm_summary"]
        lines.extend(
            [
                f"## 2. 跨滑窗开放软约束与偏好反转长对话实测（6 组 × 7 轮，`recent_window=2`，模型：`{doc.get('memory_model', 'glm-5.3-flash')}`）",
                "",
                "| 记忆方案 | 细粒度软约束与排除项保持率 | 7 轮完整场景通过率 | 跨会话持久化偏好提取均值 | 平均累计输入 Tokens |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| 原版纯正则槽位记忆 (`enable_llm_memory_summary=False`) | {m_old['constraint_facet_recall']*100:.1f}% ({m_old['matched_facets']}) | {m_old['scenario_pass_rate']*100:.1f}% | {m_old['avg_durable_preferences_extracted']:.2f} 条/会话 | {m_old['avg_prompt_tokens']:.0f} |",
                f"| **硬字段 JSON + 滑出轮次增量大模型摘要 (`enable_llm_memory_summary=True`)** | **{m_new['constraint_facet_recall']*100:.1f}% ({m_new['matched_facets']})** | **{m_new['scenario_pass_rate']*100:.1f}%** | **{m_new['avg_durable_preferences_extracted']:.2f} 条/会话** | **{m_new['avg_prompt_tokens']:.0f}** |",
                "",
            ]
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 9: Semantic Router & LLM Memory Summary Benchmark")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--routing-only", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    doc: dict[str, Any] = {
        "schema": "omnishop-exp9-router-and-llm-memory-v1",
        "routing": evaluate_routing(),
    }
    if not args.routing_only:
        doc["memory_model"] = args.model or "glm-5.3-flash"
        doc["soft_memory"] = asyncio.run(
            evaluate_live_soft_memory(
                root,
                concurrency=args.concurrency,
                model_name=args.model,
                base_url=args.base_url,
            )
        )

    out_json = root / "benchmarks/results/exp9_semantic_router_and_llm_memory.json"
    out_md = root / "benchmarks/results/exp9_semantic_router_and_llm_memory.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_markdown(doc)
    out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
