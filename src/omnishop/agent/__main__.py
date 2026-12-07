"""Run the local shopping agent with synthetic accounts and optional simulated after-sales."""

import argparse
from dataclasses import asdict
from datetime import date, datetime
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from omnishop.agent.harness import Agent
from omnishop.agent.execution import ExecutionLimits
from omnishop.agent.after_sales import AfterSales
from omnishop.agent.price_history import PriceHistory
from omnishop.agent.run_records import RunRecords
from omnishop.agent.model import GLMDecisionModel
from omnishop.agent.preferences import PreferenceStore
from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.data.catalog_review_overrides import load_domain_exclusions
from omnishop.runtime.env import DEFAULT_MODEL, read_env_value
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.catalog_vector_index import CatalogVectorIndex
from omnishop.retrieval.index_assets import hybrid_embedding_root, hybrid_layout
from omnishop.retrieval.mmap_vector_index import MMapVectorIndex
from omnishop.retrieval.persistent_bm25 import PersistentBM25
from omnishop.retrieval.qwen_query import QwenQueryEncoder
from omnishop.runtime.artifacts import VerifiedArtifact, digest
from omnishop.runtime.sqlite_files import finish_local_delete
from omnishop.runtime.step_store import StepStore
from omnishop.agent.tool_specs import TOOL_REGISTRY


FROZEN_PRODUCTS = Path("data/processed/scale_100x_v1_2_1/products")
BM25_MANIFEST = Path("work/indexes/catalog_bm25_v1/manifest.json")
MMAP_MANIFEST = Path("work/indexes/catalog_mmap_v1/manifest.json")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'selected':
        from omnishop.agent.release_runtime import main as selected

        return selected(argv[1:])
    if argv and argv[0] == 'full':
        from omnishop.agent.full_runtime import main as full

        return full(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog='See `python -m omnishop.agent selected --help` for a verified release channel.')
    parser.add_argument("--products-dir", type=Path, default=FROZEN_PRODUCTS)
    parser.add_argument("--orders", type=Path, default=Path("data/processed/order_fixture_v3/orders.jsonl"))
    parser.add_argument("--overrides", type=Path, default=Path("configs/catalog_review_overrides_v2.json"))
    parser.add_argument("--policy", type=Path, default=Path("configs/order_simulation_v3.json"))
    parser.add_argument("--knowledge", type=Path, help="Use an explicit external knowledge snapshot JSON")
    parser.add_argument('--knowledge-review-date', type=date.fromisoformat,
                        help='Pin knowledge review eligibility to this calendar date for replay')
    parser.add_argument("--demo-user", help="Trusted local identity for the synthetic order fixture")
    parser.add_argument("--allow-order-reads", action="store_true", help="Grant this local session access to its own synthetic orders")
    parser.add_argument("--after-sales-db", type=Path, help="Enable simulated after-sales requests in this local SQLite database")
    parser.add_argument('--price-history', type=Path, help='Opt in to a synthetic USD offer-observation snapshot')
    approval = parser.add_mutually_exclusive_group()
    approval.add_argument('--list-after-sales', action='store_true', help='List owned waiting simulated drafts without a model call')
    approval.add_argument('--review-draft', help='Show the complete owned simulated draft and its payload hash, without a model call')
    approval.add_argument("--confirm-draft", help="Confirm a reviewed simulated draft and exit; does not submit")
    parser.add_argument('--confirm-draft-hash', help='Exact payload_sha256 from --review-draft, required for --confirm-draft')
    parser.add_argument('--after-sales-offset', type=int, default=0)
    parser.add_argument('--after-sales-limit', type=int, default=3)
    parser.add_argument("--run-records", type=Path, help="Store local metadata/hashes; no transcript content by default")
    parser.add_argument('--record-content', action='store_true', help='Opt in to plaintext conversation/tool content with secret redaction; requires --run-records')
    parser.add_argument('--restore-session', help='Restore last accepted turns from a content-recorded session')
    parser.add_argument('--preferences-db', type=Path, help='Explicitly allow reading saved shopping preferences from this local database')
    parser.add_argument('--preference-domain', help='Catalog domain for this session’s saved reference budget')
    parser.add_argument('--checkpoint-db', type=Path, help='Opt-in checkpoint database; plaintext tool arguments/results and final replies')
    parser.add_argument('--checkpoint-artifact', type=Path, help='Verified runtime artifact required with --checkpoint-db')
    parser.add_argument('--checkpoint-content', action='store_true', help='Explicitly allow plaintext tool content and final replies in the checkpoint database')
    parser.add_argument('--resumable-turns', action='store_true', help='Also store full plaintext continuation context in the checkpoint database')
    parser.add_argument('--resume-run', help='Continue an existing run from its last complete checkpoint')
    maintenance_group = parser.add_mutually_exclusive_group()
    maintenance_group.add_argument('--delete-session', help='Delete this local account\'s records for a session and exit')
    maintenance_group.add_argument('--purge-before', help='Delete this local account\'s records older than an aware ISO timestamp and exit')
    parser.add_argument('--max-turn-seconds', type=float, default=90, help='Cooperative deadline, not hard process cancellation')
    parser.add_argument('--max-model-calls', type=int, default=8)
    parser.add_argument('--max-reported-tokens', type=int, help='Optionally stop further work at a reported per-turn token count')
    dense_options = parser.add_mutually_exclusive_group()
    dense_options.add_argument("--hybrid", action="store_true", help="Use persistent BM25 and local Qwen with exact mmap")
    dense_options.add_argument("--vector-manifest", type=Path, help="Use the original exact shard index")
    parser.add_argument("--bm25-manifest", type=Path)
    parser.add_argument('--asin-index', type=Path, help='Use a prebuilt catalog offset index')
    parser.add_argument("--bm25-weight", type=float, default=1.0,
                        help="Hybrid RRF BM25 weight relative to dense (default: 1.0 baseline)")
    parser.add_argument("--rrf-rank-constant", type=float, default=60,
                        help="Hybrid RRF rank constant (default: 60 baseline)")
    parser.add_argument("--vector-base-url", default="http://127.0.0.1:12346")
    parser.add_argument("--glm", action="store_true", help="Use the hosted GLM decision model")
    parser.add_argument("--glm-model", default=DEFAULT_MODEL)
    parser.add_argument("--glm-reasoning-effort", choices=("low", "high", "max"))
    parser.add_argument("--timezone", default="America/New_York")
    parser.add_argument("--message", action="append", help="Repeat for a multi-turn transcript")
    parser.add_argument("--json", action="store_true", help="Include the structured results and tool trace")
    args = parser.parse_args(argv)
    if args.resumable_turns and (not args.checkpoint_db or not args.checkpoint_content or args.preferences_db):
        parser.error('Resumable turns require --checkpoint-db and --checkpoint-content without saved preferences')
    if args.resume_run and (not (args.resumable_turns and args.glm) or args.message or args.restore_session):
        parser.error('Resume requires --resumable-turns and --glm, without a new message or session restore')
    if args.resume_run and (not args.checkpoint_db.is_file() or (args.after_sales_db and not args.after_sales_db.is_file())):
        parser.error('Resume requires the existing checkpoint and configured after-sales databases')
    if args.preferences_db is not None or args.preference_domain is not None:
        if not (args.preferences_db and args.preference_domain and args.demo_user):
            parser.error('Preferences require --preferences-db, --preference-domain and --demo-user')
        if args.list_after_sales or args.review_draft or args.confirm_draft or args.delete_session or args.purge_before:
            parser.error('Preference context is for chat sessions only')
        if not args.preferences_db.is_file():
            parser.error('Preference database does not exist. Use omnishop.agent.preferences to save a budget.')
    if not args.list_after_sales and (args.after_sales_offset != 0 or args.after_sales_limit != 3):
        parser.error('--after-sales-offset/limit require --list-after-sales')
    checkpoints = None
    if args.checkpoint_db or args.checkpoint_artifact or args.checkpoint_content:
        if not (args.checkpoint_db and args.checkpoint_artifact and args.checkpoint_content and args.demo_user):
            parser.error('Checkpoints require --checkpoint-db, --checkpoint-artifact, --checkpoint-content and --demo-user')
        if args.list_after_sales or args.review_draft or args.confirm_draft or args.delete_session or args.purge_before:
            parser.error('Checkpoint configuration cannot mix with standalone draft or log maintenance operations')
        try:
            checkpoints = VerifiedArtifact(args.checkpoint_artifact, root=Path.cwd())
            checkpoints.check(TOOL_REGISTRY)
        except (ValueError, OSError) as error:
            parser.error('Checkpoint artifact could not be verified: ' + str(error))
    if bool(args.confirm_draft) != bool(args.confirm_draft_hash):
        parser.error('--confirm-draft and --confirm-draft-hash must be supplied together')
    try:
        price_history = PriceHistory(args.price_history) if args.price_history else None
    except (OSError, ValueError) as error:
        parser.error(f'Could not read simulated price history: {error}')
    if args.list_after_sales or args.review_draft or args.confirm_draft:
        if not args.after_sales_db or not args.demo_user or not args.allow_order_reads:
            parser.error('Draft review/confirmation requires --after-sales-db, --demo-user and --allow-order-reads')
        if (args.message or args.glm or args.restore_session or args.delete_session or args.purge_before
                or args.run_records or args.record_content):
            parser.error('Draft review/confirmation is a standalone host operation; do not mix it with model, message or session operations')
        if not args.after_sales_db.is_file():
            parser.error('Draft database does not exist')
        policy = json.loads(args.policy.read_text())
        access = AccessContext(args.demo_user, datetime.fromisoformat(policy['reference_at']),
                               ZoneInfo(args.timezone), True)
        service = AfterSales(Orders(args.orders), policy, args.after_sales_db, price_history=price_history)
        if args.list_after_sales:
            try:
                result = service.list_requests(access, offset=args.after_sales_offset, limit=args.after_sales_limit)
            except ValueError as error:
                parser.error(str(error))
            print(json.dumps({'operation': 'list_after_sales', 'submission_performed': False, 'result': result}, ensure_ascii=False))
            return
        draft_id = args.review_draft or args.confirm_draft
        if args.confirm_draft:
            if not service.confirm(access, draft_id, expected_payload_sha256=args.confirm_draft_hash):
                parser.error('Draft unavailable, already submitted, or reviewed payload hash does not match')
        print(json.dumps({'operation': 'review_draft' if args.review_draft else 'confirm_draft',
                          'submission_performed': False, 'request': service.lookup(access, draft_id)}, ensure_ascii=False))
        return
    if args.record_content and not args.run_records:
        parser.error('--record-content requires --run-records')
    if args.restore_session and (not args.run_records or not args.record_content or not args.demo_user):
        parser.error('--restore-session requires --run-records, --record-content and --demo-user')
    maintenance = args.delete_session or args.purge_before
    if maintenance:
        if (not args.run_records or not args.demo_user or args.message or args.restore_session
                or args.glm or args.after_sales_db or args.record_content):
            parser.error('Log maintenance requires --run-records and --demo-user and cannot mix model, message, restore or write operations')
        if not args.run_records.is_file():
            parser.error('Run-record database does not exist')
        records = RunRecords(args.run_records, owner_id=args.demo_user)
        try:
            deleted = records.delete_session(args.delete_session) if args.delete_session else records.purge_before(args.purge_before)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps({'operation': 'delete_session' if args.delete_session else 'purge_before',
                          'deleted': deleted, 'scope': 'current_local_account',
                          'storage_cleanup': finish_local_delete(args.run_records)}, ensure_ascii=False))
        return
    try:
        limits = ExecutionLimits(max_seconds=args.max_turn_seconds, max_model_calls=args.max_model_calls,
                                 max_reported_tokens=args.max_reported_tokens)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.bm25_weight) or args.bm25_weight <= 0:
        parser.error("--bm25-weight must be positive and finite")
    if not math.isfinite(args.rrf_rank_constant) or args.rrf_rank_constant < 0:
        parser.error("--rrf-rank-constant must be nonnegative and finite")
    paths = sorted(args.products_dir.glob("products_*.jsonl"))
    if not paths:
        parser.error("No catalog shards found")
    if args.knowledge is not None and not args.knowledge.is_file():
        parser.error('The specified knowledge snapshot does not exist')
    if args.preference_domain and args.preference_domain not in {p.stem.removeprefix('products_') for p in paths}:
        parser.error('Preference scope must be a loaded catalog domain')
    reference = datetime.fromisoformat(json.loads(args.policy.read_text())["reference_at"])
    bm25_manifest = args.bm25_manifest
    if bm25_manifest is None and args.products_dir.resolve() == FROZEN_PRODUCTS.resolve():
        if BM25_MANIFEST.is_file():
            bm25_manifest = BM25_MANIFEST
    vector_index = CatalogVectorIndex(args.vector_manifest) if args.vector_manifest else None
    shard_root = None
    if args.hybrid:
        if args.products_dir.resolve() != FROZEN_PRODUCTS.resolve():
            parser.error("--hybrid uses the frozen product catalog")
        if bm25_manifest is None or not MMAP_MANIFEST.is_file():
            parser.error("--hybrid requires the persistent BM25 and mmap manifests")
        try:
            project = Path.cwd()
            paths_by_kind = hybrid_layout(project)
            if paths_by_kind['mmap_manifest'] != MMAP_MANIFEST.resolve():
                raise ValueError('Query runtime selects a different mmap manifest')
            manifests = [json.loads(path.read_bytes())
                         for path in (MMAP_MANIFEST, bm25_manifest, paths_by_kind['embedding_manifest'])]
            shard_root = hybrid_embedding_root(project, paths_by_kind['embedding_manifest'].parent, *manifests)
            vector_index = MMapVectorIndex(MMAP_MANIFEST, root=shard_root)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f'Hybrid index could not be loaded: {error}')
    bm25_index = PersistentBM25(bm25_manifest, root=shard_root) if bm25_manifest else None
    if vector_index is not None and bm25_index is not None:
        if (vector_index.manifest["model_sha256"] != bm25_index.manifest["model_sha256"]
                or vector_index.manifest["rows"] != bm25_index.manifest["documents"]
                or vector_index.root.resolve() != bm25_index.root.resolve()):
            parser.error("The BM25 and dense manifests point to different embedding snapshots")
    encoder = QwenQueryEncoder(base_url=args.vector_base_url) if vector_index else None
    model = None
    if args.glm:
        key = os.environ.get("GLM_API_KEY") or read_env_value(Path(".env"), "GLM_API_KEY")
        if not key:
            parser.error("Set GLM_API_KEY to use --glm")
        model = GLMDecisionModel(key, model=args.glm_model, reasoning_effort=args.glm_reasoning_effort)
    try:
        asin_index = (CatalogAsinIndex(args.asin_index, {path.stem.removeprefix('products_'): digest(path) for path in paths})
                      if args.asin_index else None)
    except (OSError, ValueError) as error:
        parser.error(f'Catalog ASIN index could not be loaded: {error}')
    agent = Agent(Catalog(paths, load_domain_exclusions(args.overrides),
                          vector_index=vector_index, query_encoder=encoder, bm25_index=bm25_index,
                          asin_index=asin_index,
                          bm25_weight=args.bm25_weight, rrf_rank_constant=args.rrf_rank_constant), Orders(args.orders),
                  AccessContext(args.demo_user, reference, ZoneInfo(args.timezone), args.allow_order_reads), model, limits=limits,
                  checkpoint_store=StepStore(args.checkpoint_db) if checkpoints else None,
                  checkpoint_artifact=checkpoints,
                  preference_store=PreferenceStore(args.preferences_db) if args.preferences_db else None,
                  preference_domain=args.preference_domain, resumable_turns=args.resumable_turns,
                  knowledge_path=args.knowledge, knowledge_review_date=args.knowledge_review_date,
                  price_history=price_history)
    if args.after_sales_db:
        agent.after_sales = AfterSales(agent.orders, json.loads(args.policy.read_text()), args.after_sales_db,
                                      price_history=price_history)
    if args.run_records:
        agent.run_records = RunRecords(args.run_records, include_content=args.record_content, owner_id=args.demo_user)
    if args.restore_session:
        agent.history = agent.run_records.restore_session(args.restore_session)
    def turn(message):
        result = agent.run_turn(message)
        print(json.dumps(asdict(result), ensure_ascii=False) if args.json or result.text is None else result.text)

    if args.resume_run:
        import sqlite3

        from omnishop.runtime.execution import LimitExceeded

        try:
            result = agent.resume_turn(args.resume_run)
        except (ValueError, LimitExceeded, OSError, sqlite3.Error) as error:
            parser.exit(1, 'Checkpoint continuation refused: ' + getattr(error, 'reason', str(error)) + '\n')
        print(json.dumps(asdict(result), ensure_ascii=False))
    elif args.message:
        for message in args.message:
            turn(message)
    else:
        while True:
            try:
                turn(input("You: "))
            except (EOFError, KeyboardInterrupt):
                break


if __name__ == "__main__":
    main()
