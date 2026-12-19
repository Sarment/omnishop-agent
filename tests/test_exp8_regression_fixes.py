from datetime import date, datetime, timezone
from hashlib import sha256
import json
from zoneinfo import ZoneInfo

from omnishop.agent.catalog_context import attach_money_displays, project_catalog_context
from omnishop.agent.knowledge import search_buying_knowledge
from omnishop.agent.shopping_tools import ShoppingTools, after_sales_tool_view
from omnishop.agent.tools import AccessContext, Catalog
from omnishop.eval_kit.graders import grade_hard_facts
from omnishop.eval_kit.schema import EvalCase, EvalStep
from omnishop.retrieval.bilingual import expand_bilingual_query, has_cjk
from omnishop.runtime.agent_loop import Reply


class _MockMiniLM:
    """Simulates English-only MiniLM scoring Chinese vs English queries."""

    def rerank(self, query: str, docs, top_k=None):
        has_en_sub = "subscription" in query.lower() and "cancel" in query.lower()
        scored = []
        for doc_id, text in docs:
            if has_en_sub and "cancel" in doc_id:
                scored.append((doc_id, 5.0))
            elif has_en_sub:
                scored.append((doc_id, 0.5))
            else:
                scored.append((doc_id, -4.0))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k] if top_k else scored


def test_bilingual_expansion_and_chinese_knowledge_query(tmp_path):
    url = "https://support.cratejoy.com/support/solutions/articles/43000495352-cancelling-vs-refunding-subscriptions"
    ev_dir = tmp_path / "evidence_batches/test/evidence"
    ev_dir.mkdir(parents=True)
    quote_text = "his remaining two shipments will still be in the queue."
    ev_payload = {
        "source_url": url,
        "publisher": "Cratejoy",
        "response_sha256": sha256(b"fixture-response").hexdigest(),
        "storage_scope": "local_test",
        "reuse_status": "verified",
        "locator": {"heading": "Cancelling vs Refunding Subscriptions Print"},
        "excerpts": [{"start": 0, "end": len(quote_text), "quote": quote_text}],
    }
    ev_file = ev_dir / "cratejoy.json"
    ev_bytes = json.dumps(ev_payload).encode("utf-8")
    ev_file.write_bytes(ev_bytes)
    report_rel = "evidence_batches/test/capture_report.json"
    ev_rel = "evidence_batches/test/evidence/cratejoy.json"
    (tmp_path / report_rel).write_text(
        json.dumps({"records": [{"evidence_file": "evidence/cratejoy.json", "status": "captured", "url": url}]}),
        encoding="utf-8",
    )
    guides = tmp_path / "buying_guides.json"
    guides.write_text(
        json.dumps(
            [
                {
                    "id": "subscription-box-cancel-renewal-versus-refund",
                    "title": "Read cancellation, already-paid subscription box shipments and refund terms separately",
                    "topic": "subscription_box_renewals",
                    "text": (
                        "Before subscribing to a box, check what cancellation does to future renewals, "
                        "remaining paid shipments, and possible refunds."
                    ),
                    "scope": "Interpretation of Cratejoy's prepaid example.",
                    "applicability": {"kind": "manufacturer_guidance", "entities": []},
                    "query_anchors": ["subscription box", "prepaid box", "cratejoy"],
                    "query_focus": ["cancel", "cancellation", "stop renewal"],
                    "version": 2,
                    "source_url": url,
                    "publisher": "Cratejoy",
                    "review_status": "source_checked",
                    "dataset_role": "source_checked_development",
                    "verified_at": "2026-11-26",
                    "review_due": "2027-05-25",
                    "source_evidence": {"file": ev_rel, "sha256": sha256(ev_bytes).hexdigest()},
                    "source_capture_report": report_rel,
                }
            ]
        ),
        encoding="utf-8",
    )

    assert has_cjk("取消自动续费会退款吗") is True
    assert has_cjk("light bulb lumens") is False
    assert expand_bilingual_query("light bulb lumens") == "light bulb lumens"

    zh_q = "我买了一个预付3个月的订阅礼盒，现在取消自动续费，剩下没发的几期会退款还是照常发货？"
    expanded = expand_bilingual_query(zh_q)
    assert "subscription" in expanded and "cancel" in expanded and "refund" in expanded

    hits = search_buying_knowledge(
        zh_q,
        path=guides,
        today=date(2026, 11, 26),
        semantic_reranker=_MockMiniLM(),
    )
    assert hits, "Chinese subscription cancellation query should return guide evidence"
    assert any(h["id"] == "subscription-box-cancel-renewal-versus-refund" for h in hits)


def test_chinese_product_evidence_hits_physical_specs():
    product = {
        "parent_asin": "B07F5XR3BR",
        "source_domain": "Electronics",
        "title": "uxcell 100Pcs Nylon R-Type Cable Clamp Organizer Cord Clips for Wire Management 19.4mm Black CC-5",
        "price": 9.99,
        "currency": "USD",
        "category_path": ["Electronics"],
        "features": [
            'Fit Cable Diameter (Max.): 19.4mm / 0.76"; Mounting Hole Dia.: 4.6mm / 0.18"; Each Size: 38 x 12 x 21mm',
            "EASY TO USE: Only need to put the wire into the round hole, and tighten the wires with one screw.",
        ],
        "description": [],
        "attributes": [],
    }
    catalog = Catalog.__new__(Catalog)
    catalog.vector_index = None
    catalog.query_encoder = None

    hits = catalog.get_product_evidence(product, "粘性强不强 能夹多粗的线 尺寸 规格", limit=3)
    assert hits
    joined = "\n".join(h["quote"] for h in hits)
    assert "19.4mm" in joined
    assert "4.6mm" in joined
    assert "screw" in joined.lower()

    # Pure CJK question with no lexicon hits should still fall back to primary features instead of []
    fallback_hits = catalog.get_product_evidence(product, "这个东西怎么回事呀", limit=2)
    assert fallback_hits
    assert fallback_hits[0]["field"].startswith("features.")


def test_after_sales_and_order_views_attach_display_amounts():
    raw_view = after_sales_tool_view(
        {
            "reason": "outside_window",
            "eligible": False,
            "item_snapshot": {
                "product_id": "B00PWJM214",
                "quantity": 1,
                "paid_amount_minor": 3271,
                "refund_amount_minor": 0,
                "currency": "USD",
            },
        }
    )
    snap = raw_view["item_snapshot"]
    assert snap["paid_amount_minor"] == 3271
    assert snap["display_amounts"] == {"paid_amount": "$32.71", "refund_amount": "$0.00"}

    turn = [
        {
            "role": "tool",
            "name": "get_order_details",
            "content": json.dumps(
                {
                    "status": "ok",
                    "data": {
                        "order_id": "ORD-1",
                        "lines": [{"line_no": 1, "paid_amount_minor": 3271, "refund_amount_minor": 0}],
                    },
                    "evidence_refs": ["order:ORD-1:1"],
                }
            ),
        }
    ]
    projected, refs = project_catalog_context(turn)
    assert "order:ORD-1:1" in refs
    proj_data = json.loads(projected[0]["content"])["data"]
    assert proj_data["lines"][0]["paid_amount_minor"] == 3271
    assert proj_data["lines"][0]["display_amounts"] == {"paid_amount": "$32.71", "refund_amount": "$0.00"}
    # Original minor int helper preserves non-mutating behavior
    assert attach_money_displays({"x": 1}) == {"x": 1}


def test_search_catalog_empty_emits_relaxation_hints(tmp_path):
    p_file = tmp_path / "products_Office_Products.jsonl"
    p_file.write_text(
        json.dumps(
            {
                "parent_asin": "B005EM2336",
                "source_domain": "Office_Products",
                "title": "Treasure Gurus Bath Sign",
                "price": 12.0,
                "currency": "USD",
                "category_path": ["Office Products", "Store Signs"],
                "features": [],
                "description": [],
                "attributes": [],
                "average_rating": 3.9,
                "rating_number": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cat = Catalog([p_file], {"Office_Products": ()})
    tools = ShoppingTools(
        cat,
        None,
        AccessContext("u1", datetime(2026, 11, 6, tzinfo=timezone.utc), ZoneInfo("UTC")),
    )
    res_req = tools.execute(
        "search_catalog",
        {
            "query": "bathroom sign",
            "lexical_query": "Treasure Gurus",
            "domain": "Office_Products",
            "required_phrases": ["impossible phrase not in catalog"],
        },
    )
    assert res_req["status"] == "no_match"
    assert "required_phrases" in res_req.get("hint", "")

    res_plain = tools.execute(
        "search_catalog",
        {"query": "missing item", "lexical_query": "nonexistentxyz", "domain": "Office_Products"},
    )
    assert res_plain["status"] == "no_match"
    assert "Broaden lexical_query" in res_plain.get("hint", "")


def test_grade_hard_facts_allows_honest_unavailable_after_ok():
    case = EvalCase(
        case_id="sim80-st-follow-03",
        split="sim_held_out",
        category="store_arrivals",
        capability="followed_arrivals",
        account="MOCK-V3-USER-0249",
        fixture=None,
        steps=(
            EvalStep("user", "Check followed stores"),
            EvalStep("user", "What is the price history of B08JTQ8949?"),
        ),
        expected={"facts": {"kind": "followed_arrivals", "store_ids": ["sim-store-automotive"]}},
        expected_tools=("list_followed_store_arrivals",),
    )
    multi_turn = [
        {
            "reply": Reply("ok", "Listed 15 arrivals.", ["store-listing:sim-store-automotive:B07MJV5Y8F"]),
            "execution_events": [
                {
                    "kind": "tool",
                    "trace": {"tool": "list_followed_store_arrivals", "status": "ok"},
                    "result": {"status": "ok", "data": {"stores": [{"store_id": "sim-store-automotive"}]}},
                }
            ],
        },
        {
            "reply": Reply("unavailable", "No recorded price history snapshot for B08JTQ8949.", ["silver:B08JTQ8949:price_status:missing"]),
            "execution_events": [
                {"kind": "tool", "trace": {"tool": "get_price_history", "status": "no_match"}, "result": {"status": "no_match", "data": {}}}
            ],
        },
    ]
    assert grade_hard_facts(case, multi_turn) is True

    # Single-turn unavailable without any prior ok must still fail
    single_turn = [
        {
            "reply": Reply("unavailable", "Cannot check.", []),
            "execution_events": [
                {
                    "kind": "tool",
                    "trace": {"tool": "list_followed_store_arrivals", "status": "ok"},
                    "result": {"status": "ok", "data": {"stores": [{"store_id": "sim-store-automotive"}]}},
                }
            ],
        }
    ]
    assert grade_hard_facts(case, single_turn) is False
