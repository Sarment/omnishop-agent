"""CLI entrypoint launching the authenticated, persistent OmniShop HTTP/SSE gateway."""

from __future__ import annotations

import argparse
import asyncio
from datetime import date, datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from aiohttp import web

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.async_model import OpenAICompatibleDecisionModel
from omnishop.agent.async_session import AsyncShoppingSession, SQLiteSessionStore
from omnishop.agent.price_history import PriceHistory
from omnishop.agent.store_arrivals import StoreArrivals
from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.data.catalog_review_overrides import load_domain_exclusions
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex
from omnishop.retrieval.cross_encoder import load_default_reranker
from omnishop.retrieval.index_assets import hybrid_layout
from omnishop.retrieval.mmap_vector_index import MMapVectorIndex
from omnishop.retrieval.order_index import OrderIndex
from omnishop.retrieval.persistent_bm25 import PersistentBM25
from omnishop.retrieval.qwen_query import QwenQueryEncoder
from omnishop.runtime.artifacts import digest
from omnishop.runtime.env import read_env_value
from omnishop.server.sse_gateway import create_app


class _OfflineMockModel:
    """Deterministic local DecisionModel for offline smoke runs (--mock) with chunked SSE streaming."""

    async def decide_async(self, policy, messages, *, tools=None, timeout=None, max_output_tokens=None, on_delta=None):
        last = messages[-1] if messages else {}
        if last.get("role") == "tool" and last.get("name") == "search_catalog":
            payload = json.loads(last.get("content") or "{}")
            items = payload.get("data") or []
            refs = [str(r) for r in (payload.get("evidence_refs") or [])[:2]]
            if items and refs:
                top = items[0]
                price = top.get("price")
                price_str = f"${price:.2f}" if isinstance(price, (int, float)) else "price missing in snapshot"
                text = (
                    f"[Offline Demo Mode] Matched catalog record: {top.get('title', 'Product')} "
                    f"({price_str}). Add LLM_API_KEY / GLM_API_KEY in .env without --mock for full LLM reasoning."
                )
                status = "ok"
            else:
                text = (
                    "[Offline Demo Mode] No matching product in local catalog shard. "
                    "Add LLM_API_KEY / GLM_API_KEY in .env without --mock for live multi-turn LLM reasoning."
                )
                status = "conversation"
                refs = []
        else:
            user_msg = ""
            domains: list[str] = []
            for m in reversed(messages):
                if m.get("role") == "user" and not user_msg:
                    user_msg = str(m.get("content") or "").strip()
                if m.get("role") == "tool" and m.get("name") == "host_runtime_context":
                    try:
                        ctx = json.loads(m.get("content") or "{}").get("data") or {}
                        domains = list(ctx.get("catalog_domains") or [])
                    except ValueError:
                        domains = []
            low = user_msg.lower()
            looks_like_catalog_search = (
                "search_catalog" in (tools or {})
                and bool(domains)
                and any(k in low for k in ("48mm", "lens", "cap", "charger", "usb", "macbook", "find", "search", "camera", "compare"))
            )
            if looks_like_catalog_search:
                domain = "Electronics" if "Electronics" in domains else domains[0]
                return {
                    "action": "tool",
                    "id": "mock_call_1",
                    "name": "search_catalog",
                    "arguments": {"domain": domain, "query": user_msg[:80], "lexical_query": user_msg[:80]},
                }
            text = (
                f"[Offline Demo Mode] OmniShop SSE gateway is active and received: \"{user_msg[:80]}\". "
                "Configure LLM_API_KEY / GLM_API_KEY in .env without --mock to enable live multi-turn tool calling."
            )
            status = "conversation"
            refs = []

        if on_delta is not None:
            for idx in range(0, len(text), 18):
                maybe = on_delta(text[idx : idx + 18])
                if hasattr(maybe, "__await__"):
                    await maybe
                await asyncio.sleep(0.01)
        return {"action": "reply", "status": status, "text": text, "citations": refs}


def build_gateway_app(args: argparse.Namespace) -> web.Application:
    root = Path(args.root).resolve()
    session_store = SQLiteSessionStore(args.session_db.resolve()) if args.session_db else None
    after_sales_db = args.after_sales_db.resolve() if args.after_sales_db else None
    reranker = load_default_reranker("minilm") if not args.no_reranker else None

    if args.mock:
        model: object = _OfflineMockModel()
    else:
        model = OpenAICompatibleDecisionModel.from_env(
            root / ".env",
            model=None if getattr(args, "model", None) == "glm-5.3-flash" else getattr(args, "model", None),
            base_url=getattr(args, "base_url", None),
            mode="function_calling",
            stream=True,
        )

    auth_tokens: dict[str, str] | None = None
    if args.api_token:
        auth_tokens = {args.api_token: args.demo_user or "API-USER-0001"}

    if args.mode == "demo":
        def session_factory(session_id: str, owner_id: str | None = None) -> AsyncShoppingSession:
            return AsyncShoppingSession.from_demo_dir(
                root,
                model=model,
                session_id=session_id,
                owner_id=owner_id or args.demo_user,
                session_store=session_store,
                after_sales_db=after_sales_db,
                semantic_reranker=reranker,
            )
    else:
        layout = hybrid_layout(root)
        emb_root = layout["embedding_manifest"].parent
        bm25 = PersistentBM25(layout["bm25_manifest"], root=emb_root)
        mmap_manifest = layout["mmap_manifest"]
        query_encoder = None if args.mock else (QwenQueryEncoder.from_env(root) if mmap_manifest.is_file() else None)
        vector_index = (
            MMapVectorIndex(mmap_manifest, root=emb_root)
            if (query_encoder is not None and mmap_manifest.is_file())
            else None
        )
        catalog_paths = sorted((root / "data/processed/scale_100x_v1_2_1/products").glob("products_*.jsonl"))
        domain_hashes = {p.stem.removeprefix("products_"): digest(p) for p in catalog_paths}
        catalog = Catalog(
            catalog_paths,
            load_domain_exclusions(root / "configs/catalog_review_overrides_v2.json"),
            vector_index=vector_index,
            query_encoder=query_encoder,
            bm25_index=bm25,
            asin_index=CatalogAsinIndex(root / "work/indexes/catalog_asin_v1.sqlite", domain_hashes),
            metadata_index=CatalogMetadataIndex(root / "work/indexes/catalog_metadata_v1.sqlite", domain_hashes),
        )
        orders_path = root / "data/processed/commerce_history_v1/orders.jsonl"
        orders = Orders(orders_path, index=OrderIndex(root / "work/indexes/orders_v1.sqlite", digest(orders_path)))
        policy = json.loads((root / "configs/commerce_simulation_v1.json").read_text(encoding="utf-8"))
        prices = PriceHistory(root / "data/processed/commerce_history_v1/price_history.json")
        arrivals = StoreArrivals(root / "data/processed/commerce_history_v1/store_activity.json")
        ref_at = datetime.fromisoformat(policy["reference_at"])
        k_path = root / "data/knowledge/buying_guides_v12.json"

        def session_factory(session_id: str, owner_id: str | None = None) -> AsyncShoppingSession:
            effective_owner = owner_id or args.demo_user
            grant = bool(effective_owner)
            access = AccessContext(effective_owner if grant else None, ref_at, ZoneInfo("America/New_York"), grant, grant)
            after_sales = AfterSales(orders, policy, after_sales_db, price_history=prices) if after_sales_db else None
            return AsyncShoppingSession(
                catalog=catalog,
                orders=orders,
                access=access,
                model=model,
                after_sales=after_sales,
                price_history=prices,
                store_arrivals=arrivals,
                knowledge_path=k_path,
                review_date=date(2026, 11, 26),
                semantic_reranker=reranker,
                session_id=session_id,
                session_store=session_store,
            )

    return create_app(
        session_factory,
        default_model_name="mock-offline" if args.mock else args.model,
        auth_tokens=auth_tokens,
        rate_limit_rpm=args.rate_limit_rpm,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m omnishop.server")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--mode", choices=("demo", "full"), default="demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible chat-completions URL")
    parser.add_argument("--demo-user", default=None)
    parser.add_argument("--session-db", type=Path, default=Path("work/server_sessions.sqlite"))
    parser.add_argument("--after-sales-db", type=Path, default=None)
    parser.add_argument("--api-token", default=None, help="Optional Bearer token protecting chat endpoints")
    parser.add_argument("--rate-limit-rpm", type=int, default=60)
    parser.add_argument("--mock", action="store_true", help="Run with offline mock decision model")
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args(argv)

    app = build_gateway_app(args)
    web.run_app(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
