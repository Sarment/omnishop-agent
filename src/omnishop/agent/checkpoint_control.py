"""Inspect, cancel or clean up checkpoints, or reconcile a simulated after-sales write.

Reconciliation reads the backend and records a checkpoint observation.
"""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.price_history import PriceHistory
from omnishop.agent.runtime_binding import fingerprint
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext, OrderDataUnavailable, Orders
from omnishop.runtime.artifacts import VerifiedArtifact
from omnishop.runtime.recovery import RecoveryBlocked, stopped_worker
from omnishop.runtime.step_store import StepStore, canonical


def reconcile_submission(store, run_id, step_id, *, owner, allow_reads, artifact, orders_path, policy_path, backend_path):
    return reconcile_after_sales(store, run_id, step_id, tool='submit_after_sales', owner=owner,
        allow_reads=allow_reads, artifact=artifact, orders_path=orders_path,
        policy_path=policy_path, backend_path=backend_path)


def reconcile_after_sales(store, run_id, step_id, *, tool, owner, allow_reads, artifact, orders_path,
                          policy_path, backend_path):
    if tool not in {'submit_after_sales', 'draft_after_sales'}:
        raise ValueError('Only simulated after-sales writes can be reconciled here')
    if allow_reads is not True:
        raise PermissionError('Explicit order-read permission is required')
    record = store.inspect(run_id, owner)
    if record['artifact'] != artifact.artifact_id:
        raise RecoveryBlocked('Run and recovery artifact identities differ')
    step = next((row for row in record['steps'] if row['id'] == step_id), None)
    if step is None or step['state'] not in {'running', 'uncertain'}:
        raise RecoveryBlocked('Choose an unresolved step')
    plan = step['plan']
    spec = TOOL_REGISTRY.get(tool)
    if (plan.get('tool') != spec.name or canonical(plan.get('declaration')) != canonical(spec.declaration())
            or spec.validator(plan.get('arguments')) is not True):
        raise RecoveryBlocked(f'Choose a step with the exact {tool} declaration and valid arguments')
    worker = stopped_worker(record, step_id)
    artifact.check(TOOL_REGISTRY)
    document = json.loads(artifact.path.read_text())
    component = document['payload']['components']['policy']
    binding = component['config'].get('runtime_binding', {})
    orders_path, policy_path, backend_path = Path(orders_path).resolve(), Path(policy_path).resolve(), Path(backend_path).resolve()
    created = [event for event in record['events'] if event['kind'] == 'run_created']
    if (len(created) != 1 or created[0]['payload'].get('recovery_bindings', {}).get('after_sales_database_path_sha256')
            != fingerprint(str(backend_path))):
        raise RecoveryBlocked('Recovery backend differs from the recorded local submission target')
    listed = {(artifact.root / row['path']).resolve() for row in component['files']}
    policy = json.loads(policy_path.read_text())
    if (orders_path not in listed or policy_path not in listed
            or not binding.get('after_sales_enabled') or fingerprint(policy) != binding.get('after_sales_policy_sha256')
            or orders_path != (artifact.root / binding.get('orders_file', '')).resolve()):
        raise RecoveryBlocked('Recovery commerce inputs do not match the recorded artifact')
    if not backend_path.is_file():
        raise RecoveryBlocked('Existing simulated backend database is required')
    context = AccessContext(owner, datetime.fromisoformat(binding['reference_at']), ZoneInfo(binding['timezone']), True)
    prices = None
    if 'price_protection_quotes_sha256' in binding:
        price_path = (artifact.root / component['config']['full_simulation']['prices']).resolve()
        if price_path not in listed:
            raise RecoveryBlocked('Price history is not a verified policy input')
        prices = PriceHistory(price_path)
        if prices.source_sha256 != binding['price_protection_quotes_sha256']:
            raise RecoveryBlocked('Price history differs from the bound after-sales quote source')
    service = AfterSales(Orders(orders_path), policy, backend_path, read_only=True, price_history=prices)
    if tool == 'submit_after_sales':
        draft_id = plan['arguments']['draft_id']
        source = 'AfterSales.lookup'
        observed = service.lookup(context, draft_id)
        if observed.get('state') != 'submitted' or observed.get('request_id') != draft_id:
            raise RecoveryBlocked('Backend has no verified submitted receipt; step remains unresolved')
        waits = [event['payload'] for event in record['events'] if event['kind'] == 'turn_waiting_confirmation']
        if waits and (len(waits) != 1 or waits[0]['draft_id'] != draft_id
                      or waits[0]['payload_sha256'] != observed.get('payload_sha256')):
            raise RecoveryBlocked('Submitted receipt differs from the confirmation-bound draft')
    else:
        source = 'AfterSales.lookup_draft_for_plan'
        observed = service.lookup_draft_for_plan(context, **plan['arguments'])
        if observed.get('state') not in {'draft', 'confirmed', 'submitted'}:
            raise RecoveryBlocked('Backend has no verified matching draft; step remains unresolved')
        draft_id = observed['draft_id']
    result = {'status': 'ok', 'data': observed, 'evidence_refs': observed['evidence_refs'], 'recovered_from_backend': True}
    store.reconcile(run_id, step_id, owner, expected_plan_sha256=sha256(canonical(plan).encode()).hexdigest(),
                    result=result, observation=canonical({'source': source, 'worker': worker,
                                                         'draft_id': draft_id, 'state': observed['state']}))
    return {'run_id': run_id, 'step_id': step_id, 'step_state': 'finished',
            'result': result, 'new_draft_created': False, 'new_submission_performed': False, 'model_turn_resumed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    recovery_tools = {'reconcile-submission': 'submit_after_sales', 'reconcile-draft': 'draft_after_sales'}
    parser.add_argument('operation', choices=('list', 'inspect', 'trace', 'cancel', 'retention', *recovery_tools))
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--run-id')
    parser.add_argument('--limit', type=int, default=20, help='Maximum runs returned by list')
    parser.add_argument('--demo-user', required=True)
    parser.add_argument('--allow-order-reads', action='store_true')
    parser.add_argument('--before', help='Timezone-aware retention cutoff')
    parser.add_argument('--apply', action='store_true', help='Apply checkpoint retention instead of previewing it')
    parser.add_argument('--step-id')
    parser.add_argument('--artifact', type=Path)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--orders', type=Path)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--after-sales-db', type=Path)
    args = parser.parse_args()
    try:
        if not args.database.is_file():
            raise ValueError('Checkpoint database does not exist')
        if (args.operation in ('list', 'retention')) == bool(args.run_id):
            raise ValueError('Supply --run-id for inspect, trace, cancel or reconciliation only')
        if args.operation == 'retention' and args.before is None:
            raise ValueError('Retention requires --before')
        if args.operation != 'retention' and (args.before is not None or args.apply):
            raise ValueError('--before and --apply apply only to retention')
        if args.operation not in ('cancel', 'retention') and not args.allow_order_reads:
            raise PermissionError('Explicit read permission is required to show or reconcile checkpoint content')
        if args.operation in recovery_tools and not all((args.step_id, args.artifact, args.orders, args.policy, args.after_sales_db)):
            raise ValueError('Reconciliation requires step, artifact, orders, policy and existing simulated backend')
        store = StepStore(args.database)
        if args.operation == 'list':
            result = {'runs': store.recent_runs(args.demo_user, limit=args.limit)}
        elif args.operation == 'inspect':
            result = store.inspect(args.run_id, args.demo_user)
        elif args.operation == 'trace':
            result = store.trace(args.run_id, args.demo_user)
        elif args.operation == 'cancel':
            store.cancel(args.run_id, args.demo_user)
            result = {'run_id': args.run_id, 'state': 'cancelled', 'hard_interrupt_performed': False}
        elif args.operation == 'retention':
            result = store.retention(args.demo_user, args.before, apply=args.apply)
        else:
            result = reconcile_after_sales(store, args.run_id, args.step_id, tool=recovery_tools[args.operation],
                owner=args.demo_user,
                allow_reads=args.allow_order_reads, artifact=VerifiedArtifact(args.artifact, root=args.root),
                orders_path=args.orders, policy_path=args.policy, backend_path=args.after_sales_db)
    except (ValueError, OSError, sqlite3.Error, KeyError, OrderDataUnavailable) as error:
        parser.exit(1, f'Checkpoint host operation refused: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
