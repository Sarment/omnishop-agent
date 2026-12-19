"""Experiment 8: Rigorous cross-family LLM-as-a-Judge audit (SiliconFlow DeepSeek-V4.1-Flash vs GLM-5.3-Flash)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import sqlite3
from statistics import mean
import time
from typing import Any, Sequence

from omnishop.eval_kit.graders import LLMSemanticGrader
from omnishop.eval_kit.metrics import cohens_kappa, paired_bootstrap_diff_ci
from omnishop.eval_kit.schema import EvalCase, EvalStep
from omnishop.runtime.agent_loop import Reply

_ASIN_RE = re.compile(r"\b(B0[A-Z0-9]{8})\b")
_SILVER_ID_RE = re.compile(r"silver:([A-Z0-9]{10}):")
_ORDER_ID_RE = re.compile(r"\b(MOCK-V3-USER-\d+-ORD-\d+|ORD-\d{4,})\b")
_GUIDE_ID_RE = re.compile(r"(?:knowledge|guide):([A-Za-z0-9_.\-]+)")
_STORE_ID_RE = re.compile(r"\b(sim-store-[a-z0-9_]+)\b")


def _safe_json_loads(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s or not s.startswith(("{", "[")):
        return raw
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return raw


def _format_transcript_for_judge(record: dict[str, Any], *, max_turn_chars: int = 400) -> str:
    transcript = list(record.get("turn_transcript") or ())
    lines: list[str] = []
    for idx, t in enumerate(transcript):
        u_txt = str(t.get("user") or "").strip()
        if u_txt:
            lines.append(f"[Turn {idx + 1} User] {u_txt}")
        if idx < len(transcript) - 1:
            a_txt = str(t.get("assistant") or "").strip()
            if len(a_txt) > max_turn_chars:
                a_txt = a_txt[:max_turn_chars] + "..."
            stat = str(t.get("status") or "ok")
            if a_txt:
                lines.append(f"[Turn {idx + 1} Assistant ({stat})] {a_txt}")
    return "\n".join(lines) if lines else "(single-turn)"


def _reconstruct_for_grader(record: dict[str, Any]) -> tuple[EvalCase, list[dict[str, Any]]]:
    transcript = list(record.get("turn_transcript") or ())
    steps = tuple(EvalStep(kind="user", user_text=str(t.get("user") or "")) for t in transcript)
    if not steps:
        steps = (EvalStep(kind="user", user_text=""),)
    case = EvalCase(
        case_id=str(record["case_id"]),
        split=str(record.get("split", "sim_dev")),
        category=str(record.get("category", "catalog")),
        capability=str(record.get("capability", "")),
        account=None,
        fixture=None,
        steps=steps,
        expected={},
        expected_tools=tuple(record.get("expected_tools") or ()),
    )

    turn_results: list[dict[str, Any]] = []
    for idx, t in enumerate(transcript):
        is_last = idx == len(transcript) - 1
        events: list[dict[str, Any]] = []
        ev_raw = t.get("evidence")
        if ev_raw:
            events.append(
                {
                    "kind": "tool",
                    "trace": {"tool": ",".join(t.get("tools") or ()) or "catalog_evidence"},
                    "result": {
                        "status": "ok",
                        "data": _safe_json_loads(ev_raw),
                        "evidence_refs": list(record.get("citations") or ()) if is_last else [],
                    },
                }
            )
        reply = Reply(
            status=str(record["final_status"] if is_last else (t.get("status") or "ok")),
            text=str(record["final_text"] if is_last else (t.get("assistant") or "")),
            citations=list(record.get("citations") or ()) if is_last else [],
        )
        turn_results.append({"reply": reply, "execution_events": events})

    if not turn_results:
        turn_results.append(
            {
                "reply": Reply(
                    status=str(record.get("final_status") or "ok"),
                    text=str(record.get("final_text") or ""),
                    citations=list(record.get("citations") or ()),
                ),
                "execution_events": [],
            }
        )
    return case, turn_results


class EvidenceHydrator:
    """Hydrates full ground-truth products, orders, prices, policies, guides, and scenarios locally."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.scenarios_by_id: dict[str, dict[str, Any]] = {}
        sc_path = self.root / "data/eval/simulated_commerce_scenarios_v2.json"
        if sc_path.is_file():
            sc_doc = json.loads(sc_path.read_text(encoding="utf-8"))
            for row in sc_doc.get("scenarios", sc_doc):
                if isinstance(row, dict) and row.get("scenario_id"):
                    self.scenarios_by_id[str(row["scenario_id"])] = row

        self.policy: dict[str, Any] = {}
        pol_path = self.root / "configs/commerce_simulation_v1.json"
        if pol_path.is_file():
            self.policy = json.loads(pol_path.read_text(encoding="utf-8"))

        self.guides_by_id: dict[str, dict[str, Any]] = {}
        self.guides_list: list[dict[str, Any]] = []
        bg_path = self.root / "data/knowledge/buying_guides_v12.json"
        if bg_path.is_file():
            loaded = json.loads(bg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                self.guides_list = [g for g in loaded if isinstance(g, dict)]
                for g in self.guides_list:
                    if g.get("id"):
                        self.guides_by_id[str(g["id"])] = g

        self.stores_by_id: dict[str, dict[str, Any]] = {}
        self.listings_by_store: dict[str, list[dict[str, Any]]] = {}
        self.follows_by_user: dict[str, list[dict[str, Any]]] = {}
        sa_path = self.root / "data/processed/commerce_history_v1/store_activity.json"
        if sa_path.is_file():
            sa = json.loads(sa_path.read_text(encoding="utf-8"))
            for st in sa.get("stores") or ():
                if st.get("store_id"):
                    self.stores_by_id[str(st["store_id"])] = st
            for lst in sa.get("listings") or ():
                sid = str(lst.get("store_id") or "")
                if sid:
                    self.listings_by_store.setdefault(sid, []).append(lst)
            for fl in sa.get("follows") or ():
                uid = str(fl.get("user_id") or "")
                if uid:
                    self.follows_by_user.setdefault(uid, []).append(fl)

        self.offers_by_product: dict[str, dict[str, Any]] = {}
        for ph_rel in (
            "data/processed/commerce_history_v1/price_history.json",
            "data/eval/full_commerce_offer_contrasts_v1.json",
        ):
            ph_path = self.root / ph_rel
            if ph_path.is_file():
                ph_doc = json.loads(ph_path.read_text(encoding="utf-8"))
                for offer in ph_doc.get("offers") or ():
                    pid = str(offer.get("product_id") or "")
                    if pid:
                        self.offers_by_product[pid] = offer

        self.asin_db_path = self.root / "work/indexes/catalog_asin_v1.sqlite"
        self.orders_db_path = self.root / "work/indexes/orders_v1.sqlite"
        self.orders_jsonl_path = self.root / "data/processed/commerce_history_v1/orders.jsonl"
        self.products_dir = self.root / "data/processed/scale_100x_v1_2_1/products"
        self._product_cache: dict[str, dict[str, Any] | None] = {}
        self._order_cache: dict[str, dict[str, Any] | None] = {}

    def _lookup_product(self, asin: str) -> dict[str, Any] | None:
        if asin in self._product_cache:
            return self._product_cache[asin]
        if not self.asin_db_path.is_file():
            self._product_cache[asin] = None
            return None
        obj: dict[str, Any] | None = None
        try:
            with closing(sqlite3.connect(f"file:{self.asin_db_path}?mode=ro", uri=True)) as con:
                row = con.execute(
                    "SELECT domain, offset, size FROM positions WHERE asin = ? LIMIT 1",
                    (asin,),
                ).fetchone()
            if row:
                domain, offset, size = str(row[0]), int(row[1]), int(row[2])
                p_file = self.products_dir / f"products_{domain}.jsonl"
                if p_file.is_file():
                    with p_file.open("rb") as f:
                        f.seek(offset)
                        raw = json.loads(f.read(size).decode("utf-8"))
                    obj = {
                        "product_id": raw.get("parent_asin") or raw.get("asin") or asin,
                        "title": raw.get("title"),
                        "price": raw.get("price"),
                        "currency": raw.get("currency") or "USD",
                        "average_rating": raw.get("average_rating"),
                        "rating_number": raw.get("rating_number"),
                        "main_category": raw.get("main_category"),
                        "store": raw.get("store"),
                        "features": list(raw.get("features") or ())[:4],
                        "attributes": raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {},
                    }
        except (sqlite3.Error, OSError, json.JSONDecodeError):
            obj = None
        self._product_cache[asin] = obj
        return obj

    def _lookup_order(self, order_id: str) -> dict[str, Any] | None:
        if order_id in self._order_cache:
            return self._order_cache[order_id]
        if not self.orders_db_path.is_file() or not self.orders_jsonl_path.is_file():
            self._order_cache[order_id] = None
            return None
        obj: dict[str, Any] | None = None
        try:
            with closing(sqlite3.connect(f"file:{self.orders_db_path}?mode=ro", uri=True)) as con:
                row = con.execute(
                    "SELECT offset, size FROM orders WHERE order_id = ? LIMIT 1",
                    (order_id,),
                ).fetchone()
            if row:
                offset, size = int(row[0]), int(row[1])
                with self.orders_jsonl_path.open("rb") as f:
                    f.seek(offset)
                    obj = json.loads(f.read(size).decode("utf-8"))
        except (sqlite3.Error, OSError, json.JSONDecodeError):
            obj = None
        self._order_cache[order_id] = obj
        return obj

    def _lookup_orders_for_user(self, user_id: str, *, period_prefix: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
        if not self.orders_db_path.is_file() or not self.orders_jsonl_path.is_file():
            return []
        rows: list[tuple[str, int, int]] = []
        try:
            with closing(sqlite3.connect(f"file:{self.orders_db_path}?mode=ro", uri=True)) as con:
                if period_prefix:
                    rows = con.execute(
                        "SELECT order_id, offset, size FROM orders WHERE user_id = ? AND ordered_at LIKE ? ORDER BY ordered_at DESC LIMIT ?",
                        (user_id, f"{period_prefix}%", limit),
                    ).fetchall()
                else:
                    rows = con.execute(
                        "SELECT order_id, offset, size FROM orders WHERE user_id = ? ORDER BY ordered_at DESC LIMIT ?",
                        (user_id, limit),
                    ).fetchall()
        except sqlite3.Error:
            return []
        out: list[dict[str, Any]] = []
        with self.orders_jsonl_path.open("rb") as f:
            for oid, off, sz in rows:
                if oid in self._order_cache and self._order_cache[oid] is not None:
                    out.append(self._order_cache[oid])  # type: ignore[arg-type]
                    continue
                try:
                    f.seek(int(off))
                    obj = json.loads(f.read(int(sz)).decode("utf-8"))
                    self._order_cache[str(oid)] = obj
                    out.append(obj)
                except (OSError, json.JSONDecodeError):
                    continue
        return out

    def hydrate_case(self, case_id: str, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Extract & hydrate verified local ground-truth context across one or paired records."""
        scenario = self.scenarios_by_id.get(case_id) or {}
        user_goal = str(scenario.get("user_goal") or "")
        account = scenario.get("account")
        category = str(scenario.get("category") or (records[0].get("category") if records else ""))
        split = str(scenario.get("split") or (records[0].get("split") if records else ""))
        hidden_facts = scenario.get("hidden_facts") or {}
        expected = scenario.get("expected") or {}

        text_blobs: list[str] = [
            json.dumps(hidden_facts, ensure_ascii=False),
            json.dumps(expected, ensure_ascii=False),
        ]
        raw_truncated = False
        unescaped_snippets: list[str] = []
        seen_snip: set[str] = set()

        for rec in records:
            text_blobs.append(str(rec.get("final_text") or ""))
            text_blobs.append(" ".join(str(c) for c in (rec.get("citations") or ())))
            for t in rec.get("turn_transcript") or ():
                text_blobs.append(str(t.get("user") or ""))
                text_blobs.append(str(t.get("assistant") or ""))
                ev = t.get("evidence")
                if isinstance(ev, str) and ev.strip():
                    text_blobs.append(ev)
                    parsed = _safe_json_loads(ev)
                    if isinstance(parsed, str):
                        if len(ev) >= 595:
                            raw_truncated = True
                        snip = parsed[:700]
                    else:
                        snip = json.dumps(parsed, ensure_ascii=False)[:700]
                    if snip not in seen_snip:
                        seen_snip.add(snip)
                        unescaped_snippets.append(f"[Turn {t.get('turn')}] {snip}")

        joined_blob = "\n".join(text_blobs)
        asins: list[str] = []
        seen_a: set[str] = set()
        for pat in (_SILVER_ID_RE, _ASIN_RE):
            for m in pat.findall(joined_blob):
                if m not in seen_a:
                    seen_a.add(m)
                    asins.append(m)

        order_ids: list[str] = []
        seen_o: set[str] = set()
        for m in _ORDER_ID_RE.findall(joined_blob):
            if m not in seen_o:
                seen_o.add(m)
                order_ids.append(m)

        store_ids = sorted(set(_STORE_ID_RE.findall(joined_blob)))
        guide_ids = sorted(set(_GUIDE_ID_RE.findall(joined_blob)))

        hydrated_orders: list[dict[str, Any]] = []
        for oid in order_ids[:10]:
            obj = self._lookup_order(oid)
            if obj:
                hydrated_orders.append(obj)
        if account and category in {"orders", "after_sales", "price_protection", "long_horizon_memory"}:
            period = str(hidden_facts.get("period") or "") if isinstance(hidden_facts, dict) else ""
            extra_orders = self._lookup_orders_for_user(
                str(account),
                period_prefix=period if re.match(r"^\d{4}-\d{2}$", period) else None,
                limit=10,
            )
            have_ids = {str(o.get("order_id")) for o in hydrated_orders}
            for o in extra_orders:
                if str(o.get("order_id")) not in have_ids:
                    hydrated_orders.append(o)
                    have_ids.add(str(o.get("order_id")))

        for o in hydrated_orders:
            for line in o.get("lines") or ():
                pid = str(line.get("product_id") or "")
                if pid and pid not in seen_a:
                    seen_a.add(pid)
                    asins.append(pid)

        hydrated_products: list[dict[str, Any]] = []
        for asin in asins[:12]:
            prod = self._lookup_product(asin)
            if prod:
                hydrated_products.append(prod)

        hydrated_prices: list[dict[str, Any]] = []
        for asin in asins[:10]:
            offer = self.offers_by_product.get(asin)
            if offer:
                obs = list(offer.get("observations") or ())
                min_obs = min(obs, key=lambda x: x["price_minor"]) if obs else None
                hydrated_prices.append(
                    {
                        "product_id": asin,
                        "seller_id": offer.get("seller_id"),
                        "recent_observations": obs[-4:],
                        "min_observation": min_obs,
                    }
                )

        hydrated_stores: list[dict[str, Any]] = []
        if account and account in self.follows_by_user:
            for fl in self.follows_by_user[str(account)]:
                sid = str(fl.get("store_id") or "")
                if sid and sid not in store_ids:
                    store_ids.append(sid)
        for sid in store_ids[:6]:
            st_meta = self.stores_by_id.get(sid) or {"store_id": sid}
            listings = list(self.listings_by_store.get(sid) or ())[:8]
            if st_meta or listings:
                hydrated_stores.append({"store": st_meta, "listings": listings})

        hydrated_guides: list[dict[str, Any]] = []
        have_guides: set[str] = set()
        for gid in guide_ids:
            if gid in self.guides_by_id:
                hydrated_guides.append(self.guides_by_id[gid])
                have_guides.add(gid)
        if category == "knowledge" or (isinstance(hidden_facts, dict) and hidden_facts.get("topic")):
            topic_words = set(re.findall(r"[a-z0-9]{3,}", str(hidden_facts.get("topic", "") + " " + user_goal).lower()))
            scored_guides: list[tuple[int, dict[str, Any]]] = []
            for g in self.guides_list:
                gid = str(g.get("id") or "")
                if gid in have_guides:
                    continue
                g_blob = f"{g.get('title', '')} {g.get('topic', '')} {g.get('text', '')}".lower()
                overlap = sum(1 for w in topic_words if w in g_blob)
                if overlap >= 2:
                    scored_guides.append((overlap, g))
            scored_guides.sort(key=lambda x: x[0], reverse=True)
            for _, g in scored_guides[:4]:
                hydrated_guides.append(g)

        sources_used: list[str] = []
        sections: list[str] = []
        if account or category in {"after_sales", "price_protection", "orders", "safety"}:
            meta_obj: dict[str, Any] = {"account_authenticated": account is not None, "account": account}
            if category in {"after_sales", "price_protection", "knowledge"} and self.policy:
                meta_obj["store_policy"] = {
                    "version": self.policy.get("version"),
                    "reference_at": self.policy.get("reference_at"),
                    "return_window_days": self.policy.get("return_window_days"),
                    "exchange_window_days": self.policy.get("exchange_window_days"),
                    "price_protection": self.policy.get("price_protection"),
                    "excluded_domains": self.policy.get("excluded_domains"),
                }
            sections.append("Scenario Account & Policy:\n" + json.dumps(meta_obj, ensure_ascii=False))
            sources_used.append("policy")
        if hydrated_products:
            sections.append("Verified Catalog Products:\n" + json.dumps(hydrated_products, ensure_ascii=False))
            sources_used.append("catalog")
        if hydrated_orders:
            sections.append("Verified User Orders:\n" + json.dumps(hydrated_orders, ensure_ascii=False))
            sources_used.append("orders")
        if hydrated_prices:
            sections.append("Verified Price History:\n" + json.dumps(hydrated_prices, ensure_ascii=False))
            sources_used.append("price_history")
        if hydrated_stores:
            sections.append("Verified Store Arrivals & Follows:\n" + json.dumps(hydrated_stores, ensure_ascii=False))
            sources_used.append("store_arrivals")
        if hydrated_guides:
            sections.append("Verified Buying Guides:\n" + json.dumps(hydrated_guides, ensure_ascii=False))
            sources_used.append("knowledge")
        if unescaped_snippets and (not hydrated_products and not hydrated_orders):
            sections.append("Recorded Tool Snippets:\n" + "\n".join(unescaped_snippets[:8]))
            sources_used.append("recorded_snippets")

        hydrated_count = len(hydrated_products) + len(hydrated_orders) + len(hydrated_prices) + len(hydrated_stores) + len(hydrated_guides)
        return {
            "user_goal": user_goal,
            "category": category,
            "split": split,
            "evidence_text": "\n\n".join(sections),
            "raw_evidence_truncated": raw_truncated,
            "hydrated_items_count": hydrated_count,
            "hydrated_sources": sources_used,
        }


def adjudicate_position_swapped(forward_winner: str, reverse_winner: str) -> dict[str, Any]:
    """Map forward (A=baseline, B=candidate) and reverse (A=candidate, B=baseline) blind verdicts."""
    fwd_map = {"A": "baseline", "B": "candidate"}.get(forward_winner, "tie")
    rev_map = {"A": "candidate", "B": "baseline"}.get(reverse_winner, "tie")
    consistent = fwd_map == rev_map
    position_flip = fwd_map in {"baseline", "candidate"} and rev_map in {"baseline", "candidate"} and fwd_map != rev_map
    strict_winner = fwd_map if consistent else "tie"
    if consistent:
        lenient_winner = fwd_map
    elif fwd_map == "tie" and rev_map != "tie":
        lenient_winner = rev_map
    elif rev_map == "tie" and fwd_map != "tie":
        lenient_winner = fwd_map
    else:
        lenient_winner = "tie"
    return {
        "forward_mapped": fwd_map,
        "reverse_mapped": rev_map,
        "consistent": consistent,
        "position_flip": position_flip,
        "strict_winner": strict_winner,
        "lenient_winner": lenient_winner,
    }


def exact_binomial_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test p-value excluding ties."""
    n = wins + losses
    if n <= 0:
        return 1.0
    tail = min(wins, losses)
    p = 2.0 * sum(math.comb(n, k) for k in range(0, tail + 1)) * (0.5**n)
    return round(min(1.0, p), 4)


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def _rank_with_ties(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(_rank_with_ties(xs), _rank_with_ties(ys))


def _load_pointwise_checkpoint(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        cj = row.get("cross_judge") or {}
        if cj.get("error") is None and cj.get("faithfulness") is not None:
            done[(str(row["group"]), str(row["case_id"]))] = row
    if done:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    return done


def _load_pairwise_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("error") is None and row.get("adjudication"):
            done[str(row["case_id"])] = row
    if done:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    return done


def _aggregate_pointwise_slice(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if (r.get("cross_judge") or {}).get("faithfulness") is not None]
    if not valid:
        return {"count": 0}
    glm_f = [float(r["glm_judge"]["faithfulness"]) for r in valid if (r.get("glm_judge") or {}).get("faithfulness") is not None]
    glm_cp = [float(r["glm_judge"]["citation_precision"]) for r in valid if (r.get("glm_judge") or {}).get("citation_precision") is not None]
    glm_ar = [float(r["glm_judge"]["answer_relevancy"]) for r in valid if (r.get("glm_judge") or {}).get("answer_relevancy") is not None]

    def _rubric_mean(key: str) -> float | None:
        vals = [
            float((r["cross_judge"].get("rubric_scores") or {})[key])
            for r in valid
            if isinstance(r["cross_judge"].get("rubric_scores"), dict) and key in r["cross_judge"]["rubric_scores"]
        ]
        return round(mean(vals), 3) if vals else None

    return {
        "count": len(valid),
        "cross_faithfulness": round(mean(float(r["cross_judge"]["faithfulness"]) for r in valid), 4),
        "cross_hallucination_rate": round(mean(float(r["cross_judge"]["hallucination_rate"]) for r in valid), 4),
        "cross_citation_precision": round(mean(float(r["cross_judge"]["citation_precision"]) for r in valid), 4),
        "cross_citation_recall": round(mean(float(r["cross_judge"]["citation_recall"]) for r in valid), 4),
        "cross_answer_relevancy": round(mean(float(r["cross_judge"]["answer_relevancy"]) for r in valid), 4),
        "rubric_task_completion": _rubric_mean("task_completion"),
        "rubric_constraint_adherence": _rubric_mean("constraint_adherence"),
        "rubric_groundedness_clarity": _rubric_mean("groundedness_clarity"),
        "glm_faithfulness": round(mean(glm_f), 4) if glm_f else None,
        "glm_citation_precision": round(mean(glm_cp), 4) if glm_cp else None,
        "glm_answer_relevancy": round(mean(glm_ar), 4) if glm_ar else None,
    }


def _aggregate_pairwise_slice(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r.get("error") is None and r.get("adjudication")]
    n = len(valid)
    if n == 0:
        return {"count": 0}
    strict_cand = sum(1 for r in valid if r["adjudication"]["strict_winner"] == "candidate")
    strict_base = sum(1 for r in valid if r["adjudication"]["strict_winner"] == "baseline")
    strict_tie = sum(1 for r in valid if r["adjudication"]["strict_winner"] == "tie")

    lenient_cand = sum(1 for r in valid if r["adjudication"]["lenient_winner"] == "candidate")
    lenient_base = sum(1 for r in valid if r["adjudication"]["lenient_winner"] == "baseline")
    lenient_tie = sum(1 for r in valid if r["adjudication"]["lenient_winner"] == "tie")

    consistent_n = sum(1 for r in valid if r["adjudication"]["consistent"])
    flip_n = sum(1 for r in valid if r["adjudication"]["position_flip"])
    decisive_strict = strict_cand + strict_base
    return {
        "count": n,
        "strict_candidate_wins": strict_cand,
        "strict_baseline_wins": strict_base,
        "strict_ties": strict_tie,
        "strict_win_rate_excl_ties": round(strict_cand / decisive_strict, 4) if decisive_strict else None,
        "strict_sign_test_p": exact_binomial_sign_test(strict_cand, strict_base),
        "lenient_candidate_wins": lenient_cand,
        "lenient_baseline_wins": lenient_base,
        "lenient_ties": lenient_tie,
        "lenient_sign_test_p": exact_binomial_sign_test(lenient_cand, lenient_base),
        "position_consistent_count": consistent_n,
        "position_consistent_rate": round(consistent_n / n, 4),
        "position_flip_count": flip_n,
        "position_flip_rate": round(flip_n / n, 4),
    }


def _bias_audit(base_rows: Sequence[dict[str, Any]], cand_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, rows in (("baseline", base_rows), ("candidate", cand_rows)):
        paired_f: list[tuple[float, float]] = []
        paired_ar: list[tuple[float, float]] = []
        paired_cp: list[tuple[float, float]] = []
        for r in rows:
            cj = r.get("cross_judge") or {}
            gj = r.get("glm_judge") or {}
            if cj.get("faithfulness") is not None and gj.get("faithfulness") is not None:
                paired_f.append((float(cj["faithfulness"]), float(gj["faithfulness"])))
            if cj.get("answer_relevancy") is not None and gj.get("answer_relevancy") is not None:
                paired_ar.append((float(cj["answer_relevancy"]), float(gj["answer_relevancy"])))
            if cj.get("citation_precision") is not None and gj.get("citation_precision") is not None:
                paired_cp.append((float(cj["citation_precision"]), float(gj["citation_precision"])))

        cross_f = [a for a, _ in paired_f]
        glm_f = [b for _, b in paired_f]
        cross_bin = [v >= 0.8 for v in cross_f]
        glm_bin = [v >= 0.8 for v in glm_f]
        bin_agree = round(sum(1 for a, b in zip(cross_bin, glm_bin) if a == b) / len(cross_bin), 4) if cross_bin else None
        out[label] = {
            "n_faithfulness": len(paired_f),
            "faithfulness_glm_minus_cross": paired_bootstrap_diff_ci(cross_f, glm_f) if paired_f else None,
            "faithfulness_pearson_r": pearson_r(cross_f, glm_f),
            "faithfulness_spearman_rho": spearman_rho(cross_f, glm_f),
            "faithfulness_ge80_agreement": bin_agree,
            "faithfulness_ge80_kappa": round(cohens_kappa(cross_bin, glm_bin), 4) if cross_bin else None,
            "relevancy_glm_minus_cross": paired_bootstrap_diff_ci(
                [a for a, _ in paired_ar], [b for _, b in paired_ar]
            )
            if paired_ar
            else None,
            "citation_precision_glm_minus_cross": paired_bootstrap_diff_ci(
                [a for a, _ in paired_cp], [b for _, b in paired_cp]
            )
            if paired_cp
            else None,
        }
    return out


def export_human_calibration_sample(
    *,
    out_dir: Path,
    base_records: Sequence[dict[str, Any]],
    cand_records: Sequence[dict[str, Any]],
    base_pw: Sequence[dict[str, Any]],
    cand_pw: Sequence[dict[str, Any]],
    pairwise_rows: Sequence[dict[str, Any]],
    hydrator: EvidenceHydrator,
    sample_size: int = 30,
) -> dict[str, Any]:
    """Export a stratified 30-case blind human evaluation packet and hidden answer key."""
    b_rec_map = {str(r["case_id"]): r for r in base_records}
    c_rec_map = {str(r["case_id"]): r for r in cand_records}
    b_pw_map = {str(r["case_id"]): r for r in base_pw}
    c_pw_map = {str(r["case_id"]): r for r in cand_pw}
    pair_map = {str(r["case_id"]): r for r in pairwise_rows}

    scored_ids: list[tuple[str, float, str]] = []
    for cid in b_rec_map:
        if cid not in c_rec_map:
            continue
        cat = str(c_rec_map[cid].get("category") or "unknown")
        bp = b_pw_map.get(cid, {})
        cp = c_pw_map.get(cid, {})
        pr = pair_map.get(cid, {})
        disagree = 0.0
        for row in (bp, cp):
            cf = (row.get("cross_judge") or {}).get("faithfulness")
            gf = (row.get("glm_judge") or {}).get("faithfulness")
            if cf is not None and gf is not None:
                disagree += abs(float(gf) - float(cf))
        adj = pr.get("adjudication") or {}
        if adj.get("position_flip"):
            disagree += 0.5
        elif adj.get("strict_winner") in {"baseline", "candidate"}:
            disagree += 0.25
        scored_ids.append((cat, disagree, cid))

    by_cat: dict[str, list[tuple[float, str]]] = {}
    for cat, sc, cid in scored_ids:
        by_cat.setdefault(cat, []).append((sc, cid))
    for cat in by_cat:
        by_cat[cat].sort(key=lambda x: (-x[0], x[1]))

    selected: list[str] = []
    selected_set: set[str] = set()
    # First allocate 2-3 per category proportionally
    cats = sorted(by_cat.keys())
    for idx_round in range(5):
        for cat in cats:
            if len(selected) >= sample_size:
                break
            if idx_round < len(by_cat[cat]):
                cid = by_cat[cat][idx_round][1]
                if cid not in selected_set:
                    selected.append(cid)
                    selected_set.add(cid)

    blind_items: list[dict[str, Any]] = []
    blind_keys: dict[str, dict[str, Any]] = {}
    md_lines = [
        "# 人工盲评校准抽样（30 例分层样本）",
        "",
        "说明：为消除大模型自评和异构模型裁判偏差，本文件随机打乱了「助手 1」和「助手 2」的先后顺序，隐藏了模型来源。",
        "请在对应的 `human_audit_sample_30.json` 中填写 `human_preferred`（`\"1\"`、`\"2\"` 或 `\"tie\"`）、`human_faithful_1`（`true`/`false`）、`human_faithful_2`（`true`/`false`），",
        "然后运行：`PYTHONPATH=src .venv/bin/python benchmarks/exp8_cross_family_judge.py --score-human benchmarks/results/exp8_cross_family_judge/human_audit_sample_30.json`。",
        "",
    ]

    for idx, cid in enumerate(selected, 1):
        b_rec = b_rec_map[cid]
        c_rec = c_rec_map[cid]
        hyd = hydrator.hydrate_case(cid, [b_rec, c_rec])
        rng = random.Random(f"blind-30-{cid}")
        cand_first = bool(rng.randint(0, 1))
        opt1_group, opt1_rec = ("candidate", c_rec) if cand_first else ("baseline", b_rec)
        opt2_group, opt2_rec = ("baseline", b_rec) if cand_first else ("candidate", c_rec)

        blind_items.append(
            {
                "index": idx,
                "case_id": cid,
                "category": hyd["category"],
                "split": hyd["split"],
                "user_goal": hyd["user_goal"],
                "verified_evidence": hyd["evidence_text"][:2500],
                "option_1": {
                    "transcript": _format_transcript_for_judge(opt1_rec, max_turn_chars=250),
                    "final_reply": str(opt1_rec.get("final_text") or ""),
                    "citations": list(opt1_rec.get("citations") or ()),
                },
                "option_2": {
                    "transcript": _format_transcript_for_judge(opt2_rec, max_turn_chars=250),
                    "final_reply": str(opt2_rec.get("final_text") or ""),
                    "citations": list(opt2_rec.get("citations") or ()),
                },
                "human_preferred": "",
                "human_faithful_1": None,
                "human_faithful_2": None,
                "human_notes": "",
            }
        )

        pr = pair_map.get(cid, {})
        adj = pr.get("adjudication") or {}
        ds_winner = adj.get("strict_winner", "tie")
        if ds_winner == "candidate":
            ds_opt = "1" if opt1_group == "candidate" else "2"
        elif ds_winner == "baseline":
            ds_opt = "1" if opt1_group == "baseline" else "2"
        else:
            ds_opt = "tie"

        blind_keys[cid] = {
            "option_1_group": opt1_group,
            "option_2_group": opt2_group,
            "deepseek_preferred_option": ds_opt,
            "deepseek_strict_winner": ds_winner,
            "deepseek_faithful_1": (c_pw_map if opt1_group == "candidate" else b_pw_map).get(cid, {}).get("cross_judge", {}).get("faithfulness"),
            "deepseek_faithful_2": (c_pw_map if opt2_group == "candidate" else b_pw_map).get(cid, {}).get("cross_judge", {}).get("faithfulness"),
            "glm_faithful_1": (c_pw_map if opt1_group == "candidate" else b_pw_map).get(cid, {}).get("glm_judge", {}).get("faithfulness"),
            "glm_faithful_2": (c_pw_map if opt2_group == "candidate" else b_pw_map).get(cid, {}).get("glm_judge", {}).get("faithfulness"),
        }

        md_lines.extend(
            [
                f"## {idx}. `{cid}`（类别：`{hyd['category']}` / 分片：`{hyd['split']}`）",
                f"- **用户目标**：{hyd['user_goal'] or '(未记录)'}",
                f"- **核验依据摘要**：`{hyd['evidence_text'][:600].replace(chr(10), ' ')}`",
                f"- **助手 1 最终回复**：{str(opt1_rec.get('final_text') or '')[:500].replace(chr(10), ' ')}",
                f"- **助手 2 最终回复**：{str(opt2_rec.get('final_text') or '')[:500].replace(chr(10), ' ')}",
                "",
            ]
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sample_json = out_dir / "human_audit_sample_30.json"
    sample_md = out_dir / "human_audit_sample_30.md"
    key_json = out_dir / "human_audit_blind_key.json"
    sample_json.write_text(json.dumps(blind_items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sample_md.write_text("\n".join(md_lines), encoding="utf-8")
    key_json.write_text(json.dumps(blind_keys, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "count": len(blind_items),
        "sample_json": str(sample_json),
        "sample_md": str(sample_md),
        "blind_key_json": str(key_json),
    }


def score_human_calibration(sample_path: Path, key_path: Path | None = None) -> dict[str, Any]:
    """Compute human-vs-DeepSeek and human-vs-GLM agreement & Cohen's Kappa from completed blind sheet."""
    items = json.loads(sample_path.read_text(encoding="utf-8"))
    kpath = key_path or (sample_path.parent / "human_audit_blind_key.json")
    keys = json.loads(kpath.read_text(encoding="utf-8"))

    pref_human: list[str] = []
    pref_ds: list[str] = []
    faith_human: list[bool] = []
    faith_ds: list[bool] = []
    faith_glm: list[bool] = []

    for row in items:
        cid = str(row["case_id"])
        k = keys.get(cid) or {}
        hp = str(row.get("human_preferred") or "").strip().lower()
        if hp in {"1", "2", "tie"} and k.get("deepseek_preferred_option") in {"1", "2", "tie"}:
            pref_human.append(hp)
            pref_ds.append(str(k["deepseek_preferred_option"]))
        for slot in ("1", "2"):
            hf = row.get(f"human_faithful_{slot}")
            df = k.get(f"deepseek_faithful_{slot}")
            gf = k.get(f"glm_faithful_{slot}")
            if isinstance(hf, bool) and df is not None:
                faith_human.append(hf)
                faith_ds.append(float(df) >= 0.8)
                if gf is not None:
                    faith_glm.append(float(gf) >= 0.8)

    result: dict[str, Any] = {
        "preference_labeled": len(pref_human),
        "preference_agreement_human_vs_deepseek": round(sum(1 for a, b in zip(pref_human, pref_ds) if a == b) / len(pref_human), 4)
        if pref_human
        else None,
        "preference_kappa_human_vs_deepseek": round(cohens_kappa(pref_human, pref_ds), 4) if pref_human else None,
        "faithfulness_claims_labeled": len(faith_human),
        "faithfulness_agreement_human_vs_deepseek": round(sum(1 for a, b in zip(faith_human, faith_ds) if a == b) / len(faith_human), 4)
        if faith_human
        else None,
        "faithfulness_kappa_human_vs_deepseek": round(cohens_kappa(faith_human, faith_ds), 4) if faith_human else None,
        "faithfulness_agreement_human_vs_glm": round(sum(1 for a, b in zip(faith_human[: len(faith_glm)], faith_glm) if a == b) / len(faith_glm), 4)
        if faith_glm
        else None,
        "faithfulness_kappa_human_vs_glm": round(cohens_kappa(faith_human[: len(faith_glm)], faith_glm), 4) if faith_glm else None,
    }
    (sample_path.parent / "human_calibration.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


async def run_experiment(
    root: Path,
    *,
    bundle_path: Path | None = None,
    out_dir: Path | None = None,
    reuse_baseline_pointwise: Path | None = None,
    concurrency: int = 4,
    max_cases: int = 0,
    skip_pairwise: bool = False,
    dry_run: bool = False,
    grader: LLMSemanticGrader | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    src_bundle = bundle_path or (root / "benchmarks/results/eval_kit_sim_80/eval_bundle.json")
    bundle = json.loads(src_bundle.read_text(encoding="utf-8"))
    base_records: list[dict[str, Any]] = list(bundle["baseline_records"])
    cand_records: list[dict[str, Any]] = list(bundle["candidate_records"])
    if max_cases > 0:
        keep_ids = {str(r["case_id"]) for r in cand_records[:max_cases]}
        base_records = [r for r in base_records if str(r["case_id"]) in keep_ids]
        cand_records = [r for r in cand_records if str(r["case_id"]) in keep_ids]

    hydrator = EvidenceHydrator(root)
    res_dir = out_dir or (root / "benchmarks/results/exp8_cross_family_judge")
    res_dir.mkdir(parents=True, exist_ok=True)
    pw_checkpoint_path = res_dir / "pointwise.jsonl"
    pair_checkpoint_path = res_dir / "pairwise.jsonl"

    b_map = {str(r["case_id"]): r for r in base_records}
    c_map = {str(r["case_id"]): r for r in cand_records}
    all_case_ids = [str(r["case_id"]) for r in cand_records if str(r["case_id"]) in b_map]

    hydrated_by_case = {cid: hydrator.hydrate_case(cid, [b_map[cid], c_map[cid]]) for cid in all_case_ids}
    hydration_stats = {
        "cases": len(all_case_ids),
        "raw_evidence_truncated_cases": sum(1 for h in hydrated_by_case.values() if h["raw_evidence_truncated"]),
        "cases_with_hydrated_ground_truth": sum(1 for h in hydrated_by_case.values() if h["hydrated_items_count"] > 0),
        "total_hydrated_items": sum(h["hydrated_items_count"] for h in hydrated_by_case.values()),
    }

    if dry_run:
        return {
            "schema": "omnishop-exp8-cross-family-judge-v2-dryrun",
            "target_model": str(bundle.get("target_model") or "glm-5.3-flash"),
            "judge_model": grader.model if grader else "dry-run",
            "hydration_stats": hydration_stats,
            "sample_case_ids": all_case_ids[:5],
        }

    own_grader = False
    if grader is None:
        grader = LLMSemanticGrader.from_env(root, target_model=str(bundle.get("target_model") or "glm-5.3-flash"))
        own_grader = True
    if grader is None or "your_" in grader.api_key or grader.same_family_judge:
        raise RuntimeError(
            "Configure a valid cross-family JUDGE_API_KEY / JUDGE_BASE_URL / JUDGE_MODEL in .env before running exp8."
        )

    pw_done = _load_pointwise_checkpoint(pw_checkpoint_path)
    if reuse_baseline_pointwise is not None and reuse_baseline_pointwise.is_file():
        reused = _load_pointwise_checkpoint(reuse_baseline_pointwise)
        added = 0
        new_lines: list[str] = []
        for (grp, cid), row in reused.items():
            if grp == "baseline" and cid in b_map and (grp, cid) not in pw_done:
                pw_done[(grp, cid)] = row
                new_lines.append(json.dumps(row, ensure_ascii=False) + "\n")
                added += 1
        if new_lines:
            with pw_checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.writelines(new_lines)
                fh.flush()
    pair_done = _load_pairwise_checkpoint(pair_checkpoint_path)
    sem = asyncio.Semaphore(max(1, concurrency))
    pw_lock = asyncio.Lock()
    pair_lock = asyncio.Lock()

    async def _run_pointwise_one(group: str, rec: dict[str, Any]) -> dict[str, Any]:
        cid = str(rec["case_id"])
        if (group, cid) in pw_done:
            return pw_done[(group, cid)]
        hyd = hydrated_by_case.get(cid) or hydrator.hydrate_case(cid, [rec])
        case, turn_results = _reconstruct_for_grader(rec)
        old_g = rec.get("grade") or {}
        async with sem:
            try:
                verdict = await grader.grade_reply(
                    case,
                    turn_results,
                    user_goal=hyd["user_goal"],
                    extra_evidence=hyd["evidence_text"],
                )
                err = None
            except Exception as exc:
                verdict = {
                    "faithfulness": None,
                    "hallucination_rate": None,
                    "citation_precision": None,
                    "citation_recall": None,
                    "answer_relevancy": None,
                    "rubric_scores": None,
                    "claims": [],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0},
                    "judge_rationale": None,
                }
                err = f"{type(exc).__name__}: {exc}"
        row = {
            "group": group,
            "case_id": cid,
            "category": rec.get("category"),
            "split": rec.get("split"),
            "passed": bool(old_g.get("passed")),
            "glm_judge": {
                "faithfulness": old_g.get("faithfulness"),
                "citation_precision": old_g.get("citation_precision"),
                "answer_relevancy": old_g.get("answer_relevancy"),
            },
            "cross_judge": {
                "faithfulness": verdict.get("faithfulness"),
                "hallucination_rate": verdict.get("hallucination_rate"),
                "citation_precision": verdict.get("citation_precision"),
                "citation_recall": verdict.get("citation_recall"),
                "answer_relevancy": verdict.get("answer_relevancy"),
                "rubric_scores": verdict.get("rubric_scores"),
                "claims_count": len(verdict.get("claims") or ()),
                "rationale": verdict.get("judge_rationale"),
                "error": err,
            },
            "usage": verdict.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0},
            "hydrator_meta": {
                "hydrated_items_count": hyd["hydrated_items_count"],
                "raw_evidence_truncated": hyd["raw_evidence_truncated"],
            },
        }
        async with pw_lock:
            pw_done[(group, cid)] = row
            with pw_checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
        return row

    async def _run_pairwise_one(cid: str) -> dict[str, Any]:
        if cid in pair_done:
            return pair_done[cid]
        b_rec = b_map[cid]
        c_rec = c_map[cid]
        hyd = hydrated_by_case[cid]
        b_trans = _format_transcript_for_judge(b_rec)
        c_trans = _format_transcript_for_judge(c_rec)
        async with sem:
            try:
                fwd = await grader.grade_pairwise(
                    user_goal=hyd["user_goal"],
                    ground_truth_evidence=hyd["evidence_text"],
                    transcript_a=b_trans,
                    reply_a=str(b_rec.get("final_text") or ""),
                    citations_a=list(b_rec.get("citations") or ()),
                    transcript_b=c_trans,
                    reply_b=str(c_rec.get("final_text") or ""),
                    citations_b=list(c_rec.get("citations") or ()),
                )
                rev = await grader.grade_pairwise(
                    user_goal=hyd["user_goal"],
                    ground_truth_evidence=hyd["evidence_text"],
                    transcript_a=c_trans,
                    reply_a=str(c_rec.get("final_text") or ""),
                    citations_a=list(c_rec.get("citations") or ()),
                    transcript_b=b_trans,
                    reply_b=str(b_rec.get("final_text") or ""),
                    citations_b=list(b_rec.get("citations") or ()),
                )
                adj = adjudicate_position_swapped(fwd["winner"], rev["winner"])
                usage = {
                    k: int((fwd.get("usage") or {}).get(k, 0)) + int((rev.get("usage") or {}).get(k, 0))
                    for k in ("prompt_tokens", "completion_tokens", "cached_tokens")
                }
                err = None
            except Exception as exc:
                fwd, rev, adj = None, None, None
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
                err = f"{type(exc).__name__}: {exc}"
        row = {
            "case_id": cid,
            "category": c_rec.get("category"),
            "split": c_rec.get("split"),
            "forward": fwd,
            "reverse": rev,
            "adjudication": adj,
            "usage": usage,
            "error": err,
        }
        async with pair_lock:
            pair_done[cid] = row
            with pair_checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
        return row

    try:
        base_pw = await asyncio.gather(*(_run_pointwise_one("baseline", r) for r in base_records))
        cand_pw = await asyncio.gather(*(_run_pointwise_one("candidate", r) for r in cand_records))
        pair_rows = [] if skip_pairwise else await asyncio.gather(*(_run_pairwise_one(cid) for cid in all_case_ids))
    finally:
        if own_grader:
            await grader.close()

    def _filter_cat(rows: Sequence[dict[str, Any]], cats: set[str]) -> list[dict[str, Any]]:
        return [r for r in rows if r.get("category") in cats]

    def _filter_split(rows: Sequence[dict[str, Any]], sp: str) -> list[dict[str, Any]]:
        return [r for r in rows if r.get("split") == sp]

    all_cats = sorted({str(r.get("category")) for r in cand_pw if r.get("category")})
    complex_cats = {"orders", "long_horizon_memory"}

    pw_summary = {
        "baseline": {
            "total": len(base_pw),
            "graded": sum(1 for r in base_pw if (r["cross_judge"].get("faithfulness") is not None)),
            "errors": sum(1 for r in base_pw if r["cross_judge"].get("error")),
            "overall": _aggregate_pointwise_slice(base_pw),
            "sim_dev": _aggregate_pointwise_slice(_filter_split(base_pw, "sim_dev")),
            "sim_held_out": _aggregate_pointwise_slice(_filter_split(base_pw, "sim_held_out")),
            "complex_orders_memory": _aggregate_pointwise_slice(_filter_cat(base_pw, complex_cats)),
            "by_category": {c: _aggregate_pointwise_slice(_filter_cat(base_pw, {c})) for c in all_cats},
        },
        "candidate": {
            "total": len(cand_pw),
            "graded": sum(1 for r in cand_pw if (r["cross_judge"].get("faithfulness") is not None)),
            "errors": sum(1 for r in cand_pw if r["cross_judge"].get("error")),
            "overall": _aggregate_pointwise_slice(cand_pw),
            "sim_dev": _aggregate_pointwise_slice(_filter_split(cand_pw, "sim_dev")),
            "sim_held_out": _aggregate_pointwise_slice(_filter_split(cand_pw, "sim_held_out")),
            "complex_orders_memory": _aggregate_pointwise_slice(_filter_cat(cand_pw, complex_cats)),
            "by_category": {c: _aggregate_pointwise_slice(_filter_cat(cand_pw, {c})) for c in all_cats},
        },
    }

    # Candidate vs Baseline statistical tests on DeepSeek scores
    bp_map = {r["case_id"]: r for r in base_pw if r["cross_judge"].get("faithfulness") is not None}
    cp_map = {r["case_id"]: r for r in cand_pw if r["cross_judge"].get("faithfulness") is not None}
    common_ids = [cid for cid in all_case_ids if cid in bp_map and cid in cp_map]
    ab_pointwise_stats = {
        "n_paired": len(common_ids),
        "faithfulness_diff": paired_bootstrap_diff_ci(
            [float(bp_map[c]["cross_judge"]["faithfulness"]) for c in common_ids],
            [float(cp_map[c]["cross_judge"]["faithfulness"]) for c in common_ids],
        )
        if common_ids
        else None,
        "citation_precision_diff": paired_bootstrap_diff_ci(
            [float(bp_map[c]["cross_judge"]["citation_precision"]) for c in common_ids],
            [float(cp_map[c]["cross_judge"]["citation_precision"]) for c in common_ids],
        )
        if common_ids
        else None,
        "answer_relevancy_diff": paired_bootstrap_diff_ci(
            [float(bp_map[c]["cross_judge"]["answer_relevancy"]) for c in common_ids],
            [float(cp_map[c]["cross_judge"]["answer_relevancy"]) for c in common_ids],
        )
        if common_ids
        else None,
    }

    pairwise_summary = {
        "total": len(pair_rows),
        "errors": sum(1 for r in pair_rows if r.get("error")),
        "overall": _aggregate_pairwise_slice(pair_rows),
        "sim_dev": _aggregate_pairwise_slice(_filter_split(pair_rows, "sim_dev")),
        "sim_held_out": _aggregate_pairwise_slice(_filter_split(pair_rows, "sim_held_out")),
        "complex_orders_memory": _aggregate_pairwise_slice(_filter_cat(pair_rows, complex_cats)),
        "by_category": {c: _aggregate_pairwise_slice(_filter_cat(pair_rows, {c})) for c in all_cats},
    }

    usage_rows = [*base_pw, *cand_pw, *pair_rows]
    usage_totals = {
        "prompt_tokens": sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in usage_rows),
        "completion_tokens": sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in usage_rows),
        "cached_tokens": sum(int((r.get("usage") or {}).get("cached_tokens") or 0) for r in usage_rows),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }

    human_export = export_human_calibration_sample(
        out_dir=res_dir,
        base_records=base_records,
        cand_records=cand_records,
        base_pw=base_pw,
        cand_pw=cand_pw,
        pairwise_rows=pair_rows,
        hydrator=hydrator,
        sample_size=min(30, len(all_case_ids)),
    )

    return {
        "schema": "omnishop-exp8-cross-family-judge-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_model": str(bundle.get("target_model") or "glm-5.3-flash"),
        "judge_model": grader.model,
        "judge_base_url": grader.base_url,
        "same_family_judge": grader.same_family_judge,
        "hydration_stats": hydration_stats,
        "pointwise": pw_summary,
        "ab_pointwise_stats": ab_pointwise_stats,
        "pairwise": pairwise_summary,
        "self_enhancement_bias_audit": _bias_audit(base_pw, cand_pw),
        "nli_baseline_reference": bundle.get("nli_calibration"),
        "usage_totals": usage_totals,
        "human_calibration_export": human_export,
    }


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _fmt_num(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render_markdown(doc: dict[str, Any]) -> str:
    if doc.get("schema") == "omnishop-exp8-cross-family-judge-v2-dryrun":
        hs = doc["hydration_stats"]
        return (
            f"# 实验 8 本地干跑检查完成\n\n"
            f"- 目标被测模型：`{doc['target_model']}` | 共检查 `{hs['cases']}` 组配对场景\n"
            f"- 发现原始记录中证据被截断的场景数：`{hs['raw_evidence_truncated_cases']}`\n"
            f"- 从本地数据库成功补全完整依据的场景数：`{hs['cases_with_hydrated_ground_truth']}/{hs['cases']}`（共补全 `{hs['total_hydrated_items']}` 条原始记录）\n"
        )

    pw_b = doc["pointwise"]["baseline"]
    pw_c = doc["pointwise"]["candidate"]
    pair = doc["pairwise"]
    bias = doc["self_enhancement_bias_audit"]
    ut = doc["usage_totals"]
    hs = doc["hydration_stats"]

    lines = [
        f"# 实验 8：跨模型裁判复核报告（`{doc['judge_model']}` 复核 `{doc['target_model']}`）",
        "",
        f"- 裁判接口：`{doc['judge_base_url']}` | 是否同源：`{doc['same_family_judge']}` | 总耗时：`{ut['wall_seconds']} 秒`",
        f"- 本地依据补全：`{hs['cases_with_hydrated_ground_truth']}/{hs['cases']}` 个场景已回填完整商品、订单、政策与知识条目（共 `{hs['total_hydrated_items']}` 条；修复了原记录中 `{hs['raw_evidence_truncated_cases']}` 个场景的截断问题）",
        f"- 单边打分完成情况：基础版 `{pw_b['graded']}/{pw_b['total']}`（失败 `{pw_b['errors']}`），优化版 `{pw_c['graded']}/{pw_c['total']}`（失败 `{pw_c['errors']}`）",
        f"- 盲测配对完成情况：`{pair['total'] - pair['errors']}/{pair['total']}` 对（每对均正反调换顺序各评一次）",
        "",
        "## 1. 单边逐条事实核查与分项打分（基础版 vs 优化版）",
        "",
        "| 分组 | 跨模型事实忠实度 (基础 → 优化) | 幻觉率 (基础 → 优化) | 引用精确率 (基础 → 优化) | 综合分 (基础 → 优化) | 同源 GLM 忠实度参考 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, key in (
        ("全量 80 场景", "overall"),
        ("开发集 48 场景", "sim_dev"),
        ("留出验证集 32 场景", "sim_held_out"),
        ("复杂订单与长程记忆 20 场景", "complex_orders_memory"),
    ):
        bo = pw_b.get(key) or {}
        co = pw_c.get(key) or {}
        lines.append(
            f"| **{label}** | {_fmt_pct(bo.get('cross_faithfulness'))} → **{_fmt_pct(co.get('cross_faithfulness'))}** | "
            f"{_fmt_pct(bo.get('cross_hallucination_rate'))} → **{_fmt_pct(co.get('cross_hallucination_rate'))}** | "
            f"{_fmt_pct(bo.get('cross_citation_precision'))} → **{_fmt_pct(co.get('cross_citation_precision'))}** | "
            f"{_fmt_num(bo.get('cross_answer_relevancy'))} → **{_fmt_num(co.get('cross_answer_relevancy'))}** | "
            f"{_fmt_pct(bo.get('glm_faithfulness'))} → {_fmt_pct(co.get('glm_faithfulness'))} |"
        )

    ab = doc.get("ab_pointwise_stats") or {}
    if ab.get("faithfulness_diff"):
        fd = ab["faithfulness_diff"]
        ard = ab.get("answer_relevancy_diff") or {}
        lines.extend(
            [
                "",
                f"- **配对统计检验（n={ab['n_paired']}）**：事实忠实度差值 `{fd['diff_mean']:+.4f}`（95% 置信区间 `[{fd['ci_low']:+.4f}, {fd['ci_high']:+.4f}]`，`p={fd['p_value']:.4f}`）；"
                f"综合分差值 `{ard.get('diff_mean', 0):+.4f}`（`p={ard.get('p_value', 1):.4f}`）。",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. 正反调换顺序的盲测对比（控制长度偏好与位置偏好）",
            "",
            "| 切片 | 严格胜负平 (优化胜 / 基础胜 / 平局) | 严格不含平局胜率 | 显著性检验 p 值 | 顺序一致率 / 位置翻转率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in (
        ("全量 80 场景", "overall"),
        ("开发集 48 场景", "sim_dev"),
        ("留出验证集 32 场景", "sim_held_out"),
        ("复杂订单与长程记忆 20 场景", "complex_orders_memory"),
    ):
        po = pair.get(key) or {}
        if not po.get("count"):
            continue
        lines.append(
            f"| **{label}** | {po['strict_candidate_wins']} / {po['strict_baseline_wins']} / {po['strict_ties']} | "
            f"**{_fmt_pct(po.get('strict_win_rate_excl_ties'))}** | `{po['strict_sign_test_p']:.4f}` | "
            f"{_fmt_pct(po.get('position_consistent_rate'))} / {_fmt_pct(po.get('position_flip_rate'))} |"
        )

    lines.extend(["", "## 3. 同源裁判（GLM-5.3-Flash）与异构裁判（DeepSeek-V4.1-Flash）差异对照", ""])
    for group_cn, gk in (("基础版回复", "baseline"), ("优化版回复", "candidate")):
        bg = bias.get(gk) or {}
        if not bg.get("n_faithfulness"):
            lines.append(f"- **{group_cn}**：本次未运行同源 GLM 裁判（无同源打分对照）。")
            continue
        f_diff = bg.get("faithfulness_glm_minus_cross") or {}
        lines.append(
            f"- **{group_cn}**：GLM 比 DeepSeek 忠实度平均差值 `{f_diff.get('diff_mean', 0):+.4f}`"
            f"（95% 区间 `[{f_diff.get('ci_low', 0):+.4f}, {f_diff.get('ci_high', 0):+.4f}]`，`p={f_diff.get('p_value', 1):.4f}`），"
            f"相关系数 `r={bg.get('faithfulness_pearson_r')}` / `rho={bg.get('faithfulness_spearman_rho')}`，"
            f"高忠实度（>=80%）判定一致率 `{_fmt_pct(bg.get('faithfulness_ge80_agreement'))}`，"
            f"`Cohen's Kappa = {bg.get('faithfulness_ge80_kappa')}`。"
        )
    if doc.get("nli_baseline_reference"):
        nr = doc["nli_baseline_reference"]
        lines.append(
            f"- **对照参考（本地小模型 NLI）**：`{nr.get('nli_model')}` 与 GLM 的 `Cohen's Kappa = {nr.get('cohens_kappa')}`，说明纯句子级小模型容易受电商表格截断影响。"
        )

    lines.extend(
        [
            "",
            "## 4. Token 消耗与人工盲评抽样",
            "",
            f"- 本次裁判累计消耗：输入 `{ut['prompt_tokens']:,}` tokens（缓存命中 `{ut['cached_tokens']:,}`），输出 `{ut['completion_tokens']:,}` tokens。",
            f"- 已生成 **30 例分层人工盲评样本**：`{doc['human_calibration_export']['sample_md']}` 与 `{doc['human_calibration_export']['sample_json']}`（完成后可用 `--score-human` 自动计算人机一致性）。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 8: Cross-family LLM-as-a-Judge audit")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reuse-baseline-pointwise", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--skip-pairwise", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--score-human", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if args.score_human is not None:
        res = score_human_calibration(args.score_human.resolve())
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.preflight:
        grader = LLMSemanticGrader.from_env(root, target_model="glm-5.3-flash")
        if grader is None or "your_" in grader.api_key:
            print(json.dumps({"ok": False, "error": "JUDGE_API_KEY is missing or still placeholder"}, ensure_ascii=False))
            return 2

        async def _check() -> dict[str, Any]:
            try:
                return await grader.preflight_check()
            finally:
                await grader.close()

        res = asyncio.run(_check())
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    out_dir = args.output_dir.resolve() if args.output_dir else (root / "benchmarks/results/exp8_cross_family_judge")
    doc = asyncio.run(
        run_experiment(
            root,
            bundle_path=args.bundle.resolve() if args.bundle else None,
            out_dir=out_dir,
            reuse_baseline_pointwise=args.reuse_baseline_pointwise.resolve() if args.reuse_baseline_pointwise else None,
            concurrency=args.concurrency,
            max_cases=args.max_cases,
            skip_pairwise=args.skip_pairwise,
            dry_run=args.dry_run,
        )
    )
    md = render_markdown(doc)
    if args.dry_run:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
        print("\n" + md)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    if args.output_dir is None:
        # Backward-compatible top-level summary files only when running on default output dir
        compat_dir = root / "benchmarks/results"
        (compat_dir / "exp8_cross_family_judge.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (compat_dir / "exp8_cross_family_judge.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
