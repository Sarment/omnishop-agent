"""Versioned demo after-sales rules and durable confirmation-bound requests."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from omnishop.agent.tools import OrderDataUnavailable, observed_refund, order_timestamp


SAME_DRAFT_RESUBMISSION = 'returns_original_receipt_without_new_submission'


def business_deadline_view(context, deadline):
    """Compare the policy deadline with the simulated business snapshot."""
    if deadline is None:
        return {}
    return {'business_window': {'as_of': context.reference_at.isoformat(), 'deadline': deadline,
                                'deadline_passed': context.reference_at > order_timestamp(deadline)}}


def eligibility(order, line, action, policy, reference):
    """Evaluate one order line against the versioned demo policy."""
    if action not in ("return", "exchange"):
        raise ValueError(f"Unsupported action: {action}")
    if order["status"] != "delivered" or not order.get("delivered_at"):
        return "not_delivered"
    delivered = order_timestamp(order["delivered_at"])
    if reference < delivered:
        return "not_delivered"
    if line["after_sales_status"] != "none":
        return "existing_after_sales"
    if line["source_domain"] in policy["excluded_domains"]:
        return "excluded_category"
    if reference - delivered > timedelta(days=policy[f"{action}_window_days"]):
        return "outside_window"
    if action == "exchange" and not line["replacement_in_stock"]:
        return "replacement_unavailable"
    return "eligible"


class AfterSales:
    """SQLite is the simulated write backend. Confirmation is a host API."""

    def __init__(self, orders, policy, database, *, clock=None, read_only=False, price_history=None):
        self.orders, self.policy, self.database = orders, policy, str(database)
        self.price_history = price_history
        self._read_only = read_only
        # Business eligibility uses the order snapshot. Confirmation expiry uses
        # an independent real clock, injectable only by the trusted host/tests.
        self.clock = clock if clock is not None else lambda: datetime.now(timezone.utc)
        if read_only:
            return
        try:
            descriptor = os.open(self.database, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            descriptor = None
        if descriptor is not None:
            os.close(descriptor)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, order_id TEXT NOT NULL,
                line_no INTEGER NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
                confirmed_at TEXT, submitted_at TEXT)""")
            db.execute('CREATE INDEX IF NOT EXISTS requests_owner_state_line ON requests(owner,status,order_id,line_no)')

    def _connect(self, **options):
        if self._read_only:
            return sqlite3.connect(Path(self.database).resolve().as_uri() + '?mode=ro', uri=True, **options)
        return sqlite3.connect(self.database, **options)

    def verify_database(self):
        with self._connect() as db:
            db.execute('SELECT id, owner, order_id, line_no, payload, status, confirmed_at, submitted_at FROM requests LIMIT 0')

    def _now(self):
        now = self.clock()
        if now.utcoffset() is None:
            raise ValueError("Confirmation clock must be timezone aware")
        return now.astimezone(timezone.utc)

    def _snapshot_check(self, context, order_id, line_no, action):
        if action not in {"return", "exchange", "price_protection"}:
            raise ValueError("Unsupported after-sales action")
        if type(line_no) is not int or line_no < 1:
            raise ValueError('Order line number must be a positive integer')
        get_order = getattr(self.orders, 'get_order', None)
        order = (get_order(context, order_id) if callable(get_order)
                 else next((row for row in self.orders.search_orders(context) if row["order_id"] == order_id), None))
        if order is None:
            return {"reason": "not_found", "eligible": False}
        matches = [line for line in order['lines'] if type(line.get('line_no')) is int and line['line_no'] == line_no]
        if not matches:
            return {"reason": "not_found", "eligible": False}
        if len(matches) != 1:
            return {'reason': 'insufficient_data', 'eligible': False}
        line = matches[0]
        required = {'after_sales_status', 'source_domain', 'quantity', 'paid_amount_minor', 'refund_amount_minor', 'product_id'}
        if not required <= line.keys():
            return {"reason": "insufficient_data", "eligible": False}
        if (any(not isinstance(line[key], str) or not line[key].strip()
                for key in ('after_sales_status', 'source_domain', 'product_id'))
                or type(line['quantity']) is not int or line['quantity'] < 1
                or type(line['paid_amount_minor']) is not int
                or type(line['refund_amount_minor']) is not int
                or not 0 <= line['refund_amount_minor'] <= line['paid_amount_minor']
                or (action == 'exchange' and type(line.get('replacement_in_stock')) is not bool)):
            return {'reason': 'insufficient_data', 'eligible': False}
        try:
            refund, refunded_at = observed_refund(line, context)
        except (OrderDataUnavailable, ValueError):
            return {'reason': 'insufficient_data', 'eligible': False}
        if refund != line['refund_amount_minor']:
            line = line | {'refund_amount_minor': refund, 'refunded_at': refunded_at}
            if line['after_sales_status'] == 'refunded':
                line['after_sales_status'] = 'none'
        if action == 'price_protection':
            return self._price_check(context, order, line)
        reason = eligibility(order, line, action, self.policy, context.reference_at)
        if line.get("refund_amount_minor", 0):
            reason = "existing_after_sales"
        delivered = order.get("delivered_at")
        deadline = (order_timestamp(delivered) + timedelta(days=self.policy[f"{action}_window_days"])).isoformat() if delivered else None
        return {"reason": reason, "eligible": reason == "eligible", "order_id": order_id,
                'item_snapshot': {key: line.get(key) for key in
                                  ('product_id', 'quantity', 'paid_amount_minor', 'refund_amount_minor')}
                                 | {'currency': order.get('currency'),
                                    'amount_semantics': 'recorded whole-line amounts, not a promised refund'},
                "line_no": line_no, "action": action, "policy_version": self.policy["version"],
                "eligibility_fingerprint": sha256(json.dumps([order, line, self.policy], sort_keys=True).encode()).hexdigest(),
                "deadline": deadline, "evidence_refs": [f"order:{order_id}:{line_no}", f"policy:{self.policy['version']}"]}

    def _price_check(self, context, order, line):
        rule = self.policy.get('price_protection')
        if self.price_history is None or rule is None:
            return {'reason': 'price_protection_unavailable', 'eligible': False, 'simulation': True}
        order_id, line_no = order['order_id'], line['line_no']
        delivered_at = order.get('delivered_at')
        if order['status'] != 'delivered' or not delivered_at or order_timestamp(delivered_at) > context.reference_at:
            assessment = {'reason': 'not_delivered'}
        elif line['after_sales_status'] != 'none' or line['refund_amount_minor']:
            assessment = {'reason': 'existing_after_sales'}
        elif line['source_domain'] in self.policy['excluded_domains']:
            assessment = {'reason': 'excluded_category'}
        else:
            assessment = self.price_history.assess(context, order, line, rule, ordered_at=order_timestamp(order['ordered_at']))
        refs = [f'order:{order_id}:{line_no}', f"policy:{self.policy['version']}"]
        if comparison := assessment.get('comparison'):
            refs.append(comparison['latest_observed']['evidence_ref'])
        return assessment | {'eligible': assessment['reason'] == 'eligible', 'simulation': True, 'order_id': order_id,
                             'line_no': line_no, 'action': 'price_protection', 'policy_version': self.policy['version'],
                             'item_snapshot': {key: line[key] for key in ('product_id', 'quantity', 'paid_amount_minor',
                                                                         'refund_amount_minor')}
                                              | {'currency': order.get('currency'),
                                                 'amount_semantics': 'recorded whole-line amounts, not a promised refund'},
                             'eligibility_fingerprint': sha256(json.dumps([order, line, self.policy, assessment],
                                                                          sort_keys=True).encode()).hexdigest(),
                             'evidence_refs': refs}

    def check(self, context, order_id, line_no, action):
        checked = self._snapshot_check(context, order_id, line_no, action)
        if 'order_id' not in checked:
            return checked
        checked.update(business_deadline_view(context, checked.get('deadline')))
        with self._connect() as db:
            existing = db.execute("SELECT id FROM requests WHERE owner=? AND order_id=? AND line_no=? AND status='submitted'",
                                  (context.user_id, order_id, line_no)).fetchone()
        if existing:
            return checked | {'reason': 'existing_after_sales', 'eligible': False}
        return checked

    @staticmethod
    def _check_draft_reason(reason):
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("A user-provided reason is required")

    @staticmethod
    def _draft_identity(context, checked, reason):
        payload = {"order_id": checked['order_id'], "line_no": checked['line_no'], "action": checked['action'],
                   "reason": reason, "policy_version": checked['policy_version'], "scope": "whole_line",
                   "eligibility_fingerprint": checked["eligibility_fingerprint"],
                   'item_snapshot': checked['item_snapshot']}
        if checked['action'] == 'price_protection':
            payload.update(price_comparison=checked['comparison'], deadline=checked['deadline'])
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        draft_id = sha256((context.user_id + encoded).encode()).hexdigest()
        return draft_id, encoded, payload

    def draft(self, context, order_id, line_no, action, reason):
        self._check_draft_reason(reason)
        checked = self.check(context, order_id, line_no, action)
        if not checked["eligible"]:
            return checked
        draft_id, encoded, payload = self._draft_identity(context, checked, reason)
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO requests VALUES (?, ?, ?, ?, ?, 'draft', NULL, NULL)",
                       (draft_id, context.user_id, order_id, line_no, encoded))
            status = db.execute("SELECT status FROM requests WHERE id=?", (draft_id,)).fetchone()[0]
        return checked | {"draft_id": draft_id, "draft": payload, "state": status, "simulation": True,
                          "payload_sha256": sha256(encoded.encode()).hexdigest()}

    def lookup_draft_for_plan(self, context, order_id, line_no, action, reason):
        """Look up the exact payload derived from the immutable order and original plan."""
        self._check_draft_reason(reason)
        checked = self._snapshot_check(context, order_id, line_no, action)
        if not checked['eligible']:
            return {'state': 'not_found', 'simulation': True}
        draft_id, encoded, _ = self._draft_identity(context, checked, reason)
        observed = self.lookup(context, draft_id)
        if observed['state'] == 'not_found':
            return observed
        if observed['payload_sha256'] != sha256(encoded.encode()).hexdigest():
            raise ValueError('Stored draft payload does not match the original plan')
        return observed | {'draft_id': draft_id, 'evidence_refs': checked['evidence_refs'] + observed['evidence_refs']}

    def confirm(self, context, draft_id, *, expected_payload_sha256=None):
        """Call only from a trusted UI after the user approves this exact draft."""
        context.require_order_reads()
        now = self._now()
        with self._connect() as db:
            # The low-level trusted host API remains usable by existing hosts.
            # Interactive hosts supply the hash of the exact payload displayed.
            row = db.execute('SELECT payload FROM requests WHERE id=? AND owner=?',
                             (draft_id, context.user_id)).fetchone()
            if row is None:
                return False
            if expected_payload_sha256 is not None and sha256(row[0].encode()).hexdigest() != expected_payload_sha256:
                return False
            changed = db.execute("UPDATE requests SET status='confirmed', confirmed_at=? WHERE id=? AND owner=? AND payload=? AND status IN ('draft', 'confirmed')",
                                 (now.isoformat(), draft_id, context.user_id, row[0])).rowcount
        return bool(changed)

    def lookup(self, context, draft_id):
        """Observe an owned simulated request without creating or submitting it."""
        context.require_order_reads()
        with self._connect() as db:
            row = db.execute('SELECT id, payload, status, confirmed_at, submitted_at FROM requests WHERE id=? AND owner=?',
                             (draft_id, context.user_id)).fetchone()
        if row is None:
            return {'state': 'not_found', 'simulation': True}
        return self._request_view(context, row, self._now())

    @staticmethod
    def _request_view(context, row, now):
        draft_id, payload, state, confirmed_at, submitted_at = row
        confirmed = datetime.fromisoformat(confirmed_at) if confirmed_at else None
        elapsed = now - confirmed if confirmed is not None else None
        valid = state == 'confirmed' and elapsed is not None and timedelta(0) <= elapsed < timedelta(minutes=15)
        waiting = ('submitted' if state == 'submitted' else 'awaiting_confirmation' if state == 'draft'
                   else 'confirmation_available' if valid else 'confirmation_not_yet_valid'
                   if elapsed is not None and elapsed < timedelta(0) else 'confirmation_expired')
        draft = json.loads(payload)
        view = {'state': state, 'request_id': draft_id, 'draft': draft,
                'payload_sha256': sha256(payload.encode()).hexdigest(),
                'confirmed_at': confirmed_at, 'submitted_at': submitted_at, 'observed_at': now.isoformat(),
                'confirmation_expires_at': (confirmed + timedelta(minutes=15)).isoformat() if confirmed else None,
                'waiting_state': waiting, 'submission_requires_eligibility_recheck': state != 'submitted',
                'confirmation_valid': valid, 'simulation': True, 'evidence_refs': [f'after_sales:{draft_id}']}
        view.update(business_deadline_view(context, draft.get('deadline')))
        if state == 'submitted':
            view['same_draft_resubmission'] = SAME_DRAFT_RESUBMISSION
        return view

    @staticmethod
    def _waiting_filter():
        # Another draft for an already submitted order line is obsolete, not a
        # new user confirmation task. Different reasons remain distinct drafts.
        return """r.owner=? AND r.status IN ('draft','confirmed') AND NOT EXISTS (
            SELECT 1 FROM requests done WHERE done.owner=r.owner AND done.order_id=r.order_id
            AND done.line_no=r.line_no AND done.status='submitted')"""

    def waiting_summary(self, context):
        context.require_order_reads()
        with self._connect() as db:
            rows = db.execute('SELECT r.status,count(*) FROM requests r WHERE ' + self._waiting_filter()
                              + ' GROUP BY r.status', (context.user_id,)).fetchall()
        counts = dict(rows)
        return {'total_pending_drafts': sum(counts.values()), 'draft_count': counts.get('draft', 0),
                'recorded_confirmed_count': counts.get('confirmed', 0),
                'observed_at': self._now().isoformat(),
                'scope': 'owned_non_submitted_lines_in_this_simulated_backend',
                'confirmation_validity_requires_fresh_read': True, 'simulation': True}

    def list_requests(self, context, *, offset=0, limit=3):
        """Read persisted waiting drafts; never confirms, renews or submits."""
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError('A nonnegative offset and limit from one to five are required')
        context.require_order_reads()
        now = self._now()
        with self._connect() as db:
            db.execute('BEGIN')
            where = self._waiting_filter()
            total = db.execute('SELECT count(*) FROM requests r WHERE ' + where, (context.user_id,)).fetchone()[0]
            rows = db.execute('SELECT r.id,r.payload,r.status,r.confirmed_at,r.submitted_at FROM requests r WHERE '
                              + where + ' ORDER BY r.rowid LIMIT ? OFFSET ?', (context.user_id, limit, offset)).fetchall()
        data = [self._request_view(context, row, now) for row in rows]
        inventory_ref = 'after_sales:waiting:' + sha256(context.user_id.encode()).hexdigest()
        return {'requests': data, 'pagination': {'offset': offset, 'limit': limit, 'total_matches': total,
                'next_offset': offset + len(data) if offset + len(data) < total else None,
                'consistency': 'one_read_snapshot_per_page_offset_may_shift_between_pages'},
                'observed_at': now.isoformat(), 'simulation': True,
                'scope': 'owned_non_submitted_lines_in_this_simulated_backend',
                'evidence_refs': [inventory_ref, *(ref for item in data for ref in item['evidence_refs'])]}

    def submit(self, context, draft_id, *, expected_payload_sha256=None):
        context.require_order_reads()
        with self._connect(isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT payload, status, confirmed_at FROM requests WHERE id=? AND owner=?",
                                 (draft_id, context.user_id)).fetchone()
                if row is None:
                    result = {"state": "not_found"}
                elif expected_payload_sha256 is not None and sha256(row[0].encode()).hexdigest() != expected_payload_sha256:
                    result = {"state": "recheck_required", "reason": "draft_changed"}
                elif row[1] == "submitted":
                    result = {"state": "submitted", "request_id": draft_id, "idempotent_replay": True}
                elif row[1] != "confirmed":
                    result = {"state": "confirmation_required"}
                else:
                    payload = json.loads(row[0])
                    checked = self.check(context, payload["order_id"], payload["line_no"], payload["action"])
                    duplicate = db.execute("SELECT id FROM requests WHERE owner=? AND order_id=? AND line_no=? AND status='submitted'",
                                           (context.user_id, payload["order_id"], payload["line_no"])).fetchone()
                    now = self._now()
                    elapsed = now - datetime.fromisoformat(row[2])
                    expired = not timedelta(0) <= elapsed < timedelta(minutes=15)
                    changed = payload["eligibility_fingerprint"] != checked.get("eligibility_fingerprint")
                    if not checked["eligible"] or changed or payload["policy_version"] != self.policy["version"] or expired or duplicate:
                        reason = checked["reason"]
                        if checked["eligible"]:
                            if duplicate:
                                reason = "existing_after_sales"
                            elif changed or payload["policy_version"] != self.policy["version"]:
                                reason = "draft_changed"
                            elif expired:
                                reason = "confirmation_expired" if elapsed >= timedelta(0) else "confirmation_not_yet_valid"
                        result = {"state": "recheck_required", "reason": reason, "existing_request": duplicate[0] if duplicate else None}
                    else:
                        db.execute("UPDATE requests SET status='submitted', submitted_at=? WHERE id=?",
                                   (now.isoformat(), draft_id))
                        result = {"state": "submitted", "request_id": draft_id, "idempotent_replay": False}
                if result['state'] == 'submitted':
                    result['same_draft_resubmission'] = SAME_DRAFT_RESUBMISSION
                    payload = json.loads(row[0])
                    if 'price_comparison' in payload:
                        result['price_comparison'] = payload['price_comparison']
                db.execute("COMMIT")
                return result | {"simulation": True}
            except Exception:
                db.execute("ROLLBACK")
                raise

