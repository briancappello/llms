"""Track B scenarios: b1_ctx32k, b2_ctx64k, b3_ctx128k (4 interacting cross-file bugs each)."""
from __future__ import annotations

from ..common import make_unified_diff

# ---------------------------------------------------------------------------
# Scenario 1 (~32K tok): Multi-Tenant Rate Limiter
# ---------------------------------------------------------------------------

B1_STARTER = {
    "config/defaults.py": '''"""Global rate-limit defaults."""
DEFAULT_RATE_LIMIT = {
    "requests_per_sec": 100.0,
    "burst_capacity": 50.0,
    "enabled": True,
}
''',
    "config/resolver.py": '''"""Resolve per-tenant rate limit policies."""
from config.defaults import DEFAULT_RATE_LIMIT


def canonical_tenant(tenant_id: str) -> str:
    # BUG 1: preserves whitespace/case inconsistently vs middleware!
    return tenant_id


def resolve_policy(tenant_id: str, overrides: dict[str, dict]) -> dict:
    tid = canonical_tenant(tenant_id)
    custom = overrides.get(tid, {})
    # BUG 2: `custom.get(k) or default` treats explicit 0 / 0.0 / False as falsy!
    return {
        "requests_per_sec": custom.get("requests_per_sec") or DEFAULT_RATE_LIMIT["requests_per_sec"],
        "burst_capacity": custom.get("burst_capacity") or DEFAULT_RATE_LIMIT["burst_capacity"],
        "enabled": custom.get("enabled") if custom.get("enabled") is not None else DEFAULT_RATE_LIMIT["enabled"],
    }
''',
    "services/ratelimit/bucket.py": '''"""Token-bucket rate limiter."""


class TokenBucket:
    def __init__(self, rate_per_sec: float, capacity: float, now: float) -> None:
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self.tokens = float(capacity)
        self.last_ts = float(now)

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        # BUG 3a: backward/jittered clock (now < last_ts) subtracts tokens and corrupts last_ts
        elapsed = now - self.last_ts
        # BUG 3b: adds elapsed * rate AFTER clamping or clamps cost wrong -> actually if capacity==0,
        # refill still needs clamp <= capacity, and when now < last_ts we must clamp elapsed >= 0
        # AND not advance last_ts backwards. Also deduct BEFORE refill instead of AFTER!
        self.tokens = self.tokens - cost
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)
        self.last_ts = now
        if self.tokens < 0:
            return False
        return True
''',
    "services/gateway/middleware.py": '''"""Gateway rate-limit check entry point."""
from config.resolver import resolve_policy
from services.ratelimit.bucket import TokenBucket


class RateLimitGateway:
    def __init__(self, overrides: dict[str, dict] | None = None) -> None:
        # Store canonicalized lowercase/stripped override keys?
        self.overrides = overrides or {}
        self.buckets: dict[str, TokenBucket] = {}

    def check_request(self, raw_tenant_id: str, now: float, cost: float = 1.0) -> tuple[bool, str]:
        # BUG 4: upper/whitespace tenant IDs create duplicate buckets & bypass policy overrides!
        tid = raw_tenant_id
        policy = resolve_policy(tid, self.overrides)
        if not policy["enabled"]:
            return False, "tenant_disabled"
        b = self.buckets.get(tid)
        if b is None:
            b = TokenBucket(policy["requests_per_sec"], policy["burst_capacity"], now)
            self.buckets[tid] = b
        ok = b.allow(cost, now)
        return ok, "ok" if ok else "rate_limited"
''',
}

B1_FIXED = {
    "config/defaults.py": B1_STARTER["config/defaults.py"],
    "config/resolver.py": '''"""Resolve per-tenant rate limit policies."""
from config.defaults import DEFAULT_RATE_LIMIT


def canonical_tenant(tenant_id: str) -> str:
    return tenant_id.strip().lower()


def resolve_policy(tenant_id: str, overrides: dict[str, dict]) -> dict:
    tid = canonical_tenant(tenant_id)
    norm_overrides = {canonical_tenant(k): v for k, v in overrides.items()}
    custom = norm_overrides.get(tid, {})
    return {
        "requests_per_sec": (
            custom["requests_per_sec"] if custom.get("requests_per_sec") is not None else DEFAULT_RATE_LIMIT["requests_per_sec"]
        ),
        "burst_capacity": (
            custom["burst_capacity"] if custom.get("burst_capacity") is not None else DEFAULT_RATE_LIMIT["burst_capacity"]
        ),
        "enabled": custom["enabled"] if custom.get("enabled") is not None else DEFAULT_RATE_LIMIT["enabled"],
    }
''',
    "services/ratelimit/bucket.py": '''"""Token-bucket rate limiter."""


class TokenBucket:
    def __init__(self, rate_per_sec: float, capacity: float, now: float) -> None:
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self.tokens = float(capacity)
        self.last_ts = float(now)

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        if now > self.last_ts:
            elapsed = now - self.last_ts
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)
            self.last_ts = now
        if self.tokens < cost:
            return False
        self.tokens -= cost
        return True
''',
    "services/gateway/middleware.py": '''"""Gateway rate-limit check entry point."""
from config.resolver import canonical_tenant, resolve_policy
from services.ratelimit.bucket import TokenBucket


class RateLimitGateway:
    def __init__(self, overrides: dict[str, dict] | None = None) -> None:
        self.overrides = {canonical_tenant(k): v for k, v in (overrides or {}).items()}
        self.buckets: dict[str, TokenBucket] = {}

    def check_request(self, raw_tenant_id: str, now: float, cost: float = 1.0) -> tuple[bool, str]:
        tid = canonical_tenant(raw_tenant_id)
        policy = resolve_policy(tid, self.overrides)
        if not policy["enabled"]:
            return False, "tenant_disabled"
        b = self.buckets.get(tid)
        if b is None:
            b = TokenBucket(policy["requests_per_sec"], policy["burst_capacity"], now)
            self.buckets[tid] = b
        ok = b.allow(cost, now)
        return ok, "ok" if ok else "rate_limited"
''',
}

B1_SYMPTOM = """Customers on the API gateway are reporting four rate-limiting failures in production:
1. Setting a strict sandbox tenant override with `burst_capacity: 0.0` or `requests_per_sec: 0.0` silently falls back to the 100 RPS / 50 burst global defaults instead of enforcing zero!
2. Sending `Acme ` or `ACME` in headers lets a tenant bypass its configured `"acme"` quota and spawn fresh buckets per casing/whitespace variation.
3. Clock skew (`now < last_ts`) causes buckets to lose tokens and go permanently negative; also, denied requests drain the bucket's token balance even when rejected (`allow() == False`) and let negative-balance debts block future refilled bursts."""

B1_HIDDEN_TESTS = r"""
import unittest
from services.gateway.middleware import RateLimitGateway
from services.ratelimit.bucket import TokenBucket
from config.resolver import resolve_policy


class TestRateLimitIncident(unittest.TestCase):
    def test_zero_overrides_respected(self):
        p = resolve_policy("free-tier", {"free-tier": {"requests_per_sec": 0.0, "burst_capacity": 0.0}})
        self.assertEqual(p["requests_per_sec"], 0.0)
        self.assertEqual(p["burst_capacity"], 0.0)
        gw = RateLimitGateway({"free-tier": {"requests_per_sec": 0.0, "burst_capacity": 0.0}})
        ok, reason = gw.check_request("free-tier", now=10.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "rate_limited")

    def test_tenant_canonicalization_prevents_bypass(self):
        gw = RateLimitGateway({"acme": {"requests_per_sec": 1.0, "burst_capacity": 2.0}})
        self.assertTrue(gw.check_request("  ACME ", now=1.0)[0])
        self.assertTrue(gw.check_request("acme", now=1.0)[0])
        # Bucket must be shared (capacity 2.0 exhausted!)
        ok, reason = gw.check_request("AcMe\t", now=1.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "rate_limited")
        self.assertEqual(len(gw.buckets), 1)

    def test_clock_skew_and_rejected_requests_dont_drain_tokens(self):
        b = TokenBucket(rate_per_sec=10.0, capacity=5.0, now=100.0)
        # Rejected cost=6 must not subtract from remaining 5 tokens
        self.assertFalse(b.allow(6.0, now=100.0))
        self.assertTrue(b.allow(5.0, now=100.0))
        # Backward clock jump (95.0 < 100.0) must not make tokens negative or shift last_ts
        self.assertFalse(b.allow(1.0, now=95.0))
        # At t=100.5, elapsed=0.5s -> 5 tokens refilled cleanly!
        self.assertTrue(b.allow(5.0, now=100.5))
"""


# ---------------------------------------------------------------------------
# Scenario 2 (~64K tok): Double-Entry Billing Ledger & Settlement
# ---------------------------------------------------------------------------

B2_STARTER = {
    "common/money.py": '''"""Money parsing and exact integer cent conversion."""
from decimal import Decimal, ROUND_HALF_UP


def to_cents(amount: str | int | Decimal) -> int:
    # BUG 1: float(amount) introduces binary FP precision drift (e.g. "19.99" -> 1998 or wrong)
    return int(float(amount) * 100)
''',
    "services/ledger/idempotency.py": '''"""Idempotency registry for posted journal entries."""
import hashlib
import json


class IdempotencyConflict(ValueError):
    pass


class IdempotencyStore:
    def __init__(self) -> None:
        self._records: dict[str, tuple[str, dict]] = {}

    @staticmethod
    def fingerprint(payload: dict) -> str:
        # BUG 2: ignores amount_cents and currency when hashing payload -> silent collision!
        canonical = json.dumps({"account": payload.get("account"), "ref": payload.get("ref")}, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def check_or_store(self, key: str, payload: dict, result: dict | None = None) -> dict | None:
        fp = self.fingerprint(payload)
        existing = self._records.get(key)
        if existing is not None:
            old_fp, old_res = existing
            if old_fp != fp:
                raise IdempotencyConflict(f"idempotency key {key!r} reused with different payload")
            return old_res
        if result is not None:
            self._records[key] = (fp, result)
        return None
''',
    "services/ledger/journal.py": '''"""Double-entry ledger journal."""
from common.money import to_cents
from services.ledger.idempotency import IdempotencyStore


class UnbalancedEntryError(ValueError):
    pass


class LedgerJournal:
    def __init__(self) -> None:
        self.balances: dict[str, int] = {}
        self.entries: list[dict] = []
        self.idem = IdempotencyStore()

    def post(self, idem_key: str, legs: list[tuple[str, str, str]], currency: str = "USD") -> dict:
        payload = {"legs": legs, "currency": currency}
        cached = self.idem.check_or_store(idem_key, payload)
        if cached is not None:
            return cached

        # BUG 3: mutates self.balances BEFORE checking that debits == credits (non-atomic on failure!)
        total = 0
        parsed_legs = []
        for account, side, amt_str in legs:
            cents = to_cents(amt_str)
            signed = cents if side == "debit" else -cents
            self.balances[account] = self.balances.get(account, 0) + signed
            total += signed
            parsed_legs.append((account, side, cents))

        if total != 0:
            raise UnbalancedEntryError(f"entry unbalanced by {total} cents")

        rec = {"key": idem_key, "currency": currency, "legs": parsed_legs}
        self.entries.append(rec)
        self.idem.check_or_store(idem_key, payload, result=rec)
        return rec
''',
    "services/billing/settlement.py": '''"""Batch settlement & chargeback reversal coordinator."""
from services.ledger.journal import LedgerJournal


class SettlementService:
    def __init__(self, journal: LedgerJournal) -> None:
        self.journal = journal
        self.reversed_txs: set[str] = set()

    def settle_payment(self, tx_id: str, customer_acct: str, merchant_acct: str, amount: str) -> dict:
        return self.journal.post(
            f"settle:{tx_id}",
            [(customer_acct, "credit", amount), (merchant_acct, "debit", amount)],
        )

    def reverse_payment(self, tx_id: str, customer_acct: str, merchant_acct: str, amount: str) -> dict:
        # BUG 4: Uses wall/attempt-varying key instead of stable idempotent key for reversal,
        # OR never records tx_id / checks reversed_txs before posting!
        seq = len(self.journal.entries) + 1
        return self.journal.post(
            f"rev:{tx_id}:{seq}",
            [(merchant_acct, "credit", amount), (customer_acct, "debit", amount)],
        )
''',
}

B2_FIXED = {
    "common/money.py": '''"""Money parsing and exact integer cent conversion."""
from decimal import Decimal, ROUND_HALF_UP


def to_cents(amount: str | int | Decimal) -> int:
    if isinstance(amount, bool) or isinstance(amount, float):
        raise TypeError("exact decimal string, int, or Decimal required")
    d = Decimal(str(amount))
    return int((d * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
''',
    "services/ledger/idempotency.py": '''"""Idempotency registry for posted journal entries."""
import hashlib
import json


class IdempotencyConflict(ValueError):
    pass


class IdempotencyStore:
    def __init__(self) -> None:
        self._records: dict[str, tuple[str, dict]] = {}

    @staticmethod
    def fingerprint(payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def check_or_store(self, key: str, payload: dict, result: dict | None = None) -> dict | None:
        fp = self.fingerprint(payload)
        existing = self._records.get(key)
        if existing is not None:
            old_fp, old_res = existing
            if old_fp != fp:
                raise IdempotencyConflict(f"idempotency key {key!r} reused with different payload")
            return old_res
        if result is not None:
            self._records[key] = (fp, result)
        return None
''',
    "services/ledger/journal.py": '''"""Double-entry ledger journal."""
from common.money import to_cents
from services.ledger.idempotency import IdempotencyStore


class UnbalancedEntryError(ValueError):
    pass


class LedgerJournal:
    def __init__(self) -> None:
        self.balances: dict[str, int] = {}
        self.entries: list[dict] = []
        self.idem = IdempotencyStore()

    def post(self, idem_key: str, legs: list[tuple[str, str, str]], currency: str = "USD") -> dict:
        payload = {"legs": legs, "currency": currency}
        cached = self.idem.check_or_store(idem_key, payload)
        if cached is not None:
            return cached

        total = 0
        parsed_legs: list[tuple[str, str, int]] = []
        deltas: dict[str, int] = {}
        for account, side, amt_str in legs:
            if side not in ("debit", "credit"):
                raise ValueError(f"invalid side {side!r}")
            cents = to_cents(amt_str)
            signed = cents if side == "debit" else -cents
            deltas[account] = deltas.get(account, 0) + signed
            total += signed
            parsed_legs.append((account, side, cents))

        if total != 0:
            raise UnbalancedEntryError(f"entry unbalanced by {total} cents")

        for account, delta in deltas.items():
            self.balances[account] = self.balances.get(account, 0) + delta

        rec = {"key": idem_key, "currency": currency, "legs": parsed_legs}
        self.entries.append(rec)
        self.idem.check_or_store(idem_key, payload, result=rec)
        return rec
''',
    "services/billing/settlement.py": '''"""Batch settlement & chargeback reversal coordinator."""
from services.ledger.journal import LedgerJournal


class SettlementService:
    def __init__(self, journal: LedgerJournal) -> None:
        self.journal = journal

    def settle_payment(self, tx_id: str, customer_acct: str, merchant_acct: str, amount: str) -> dict:
        return self.journal.post(
            f"settle:{tx_id}",
            [(customer_acct, "credit", amount), (merchant_acct, "debit", amount)],
        )

    def reverse_payment(self, tx_id: str, customer_acct: str, merchant_acct: str, amount: str) -> dict:
        return self.journal.post(
            f"rev:{tx_id}",
            [(merchant_acct, "credit", amount), (customer_acct, "debit", amount)],
        )
''',
}

B2_SYMPTOM = """Finance reconciliation flagged four accounting integrity failures in the billing/ledger pipeline:
1. Several `"19.99"` / `"20.10"` amounts lost 1 cent during ingestion, creating off-by-1-cent discrepancies.
2. Reusing an idempotency key with a *different* currency or leg amount silently returns the old transaction instead of raising `IdempotencyConflict`.
3. A failed unbalanced journal entry partially corrupts `journal.balances` instead of leaving balances untouched.
4. Retrying `reverse_payment()` for the same `tx_id` posts duplicate chargeback entries and drains merchant balances twice."""

B2_HIDDEN_TESTS = r"""
import unittest
from common.money import to_cents
from services.ledger.journal import LedgerJournal, UnbalancedEntryError
from services.ledger.idempotency import IdempotencyConflict
from services.billing.settlement import SettlementService


class TestBillingLedgerIncident(unittest.TestCase):
    def test_exact_decimal_cents(self):
        self.assertEqual(to_cents("19.99"), 1999)
        self.assertEqual(to_cents("20.10"), 2010)
        self.assertEqual(to_cents("100.005"), 10001)

    def test_idempotency_conflict_and_atomic_unbalanced(self):
        j = LedgerJournal()
        j.post("k1", [("cust", "credit", "19.99"), ("merch", "debit", "19.99")], currency="USD")
        with self.assertRaises(IdempotencyConflict):
            j.post("k1", [("cust", "credit", "25.00"), ("merch", "debit", "25.00")], currency="USD")
        with self.assertRaises(IdempotencyConflict):
            j.post("k1", [("cust", "credit", "19.99"), ("merch", "debit", "19.99")], currency="EUR")

        snap = dict(j.balances)
        with self.assertRaises(UnbalancedEntryError):
            j.post("bad", [("cust", "credit", "10.00"), ("merch", "debit", "9.00")])
        self.assertEqual(j.balances, snap)

    def test_settlement_and_idempotent_reversal(self):
        j = LedgerJournal()
        svc = SettlementService(j)
        svc.settle_payment("tx1", "custA", "merch1", "49.95")
        svc.reverse_payment("tx1", "custA", "merch1", "49.95")
        svc.reverse_payment("tx1", "custA", "merch1", "49.95")  # retry must be idempotent
        self.assertEqual(len(j.entries), 2)
        self.assertEqual(j.balances["custA"], 0)
        self.assertEqual(j.balances["merch1"], 0)
"""


# ---------------------------------------------------------------------------
# Scenario 3 (~128K tok): Distributed Job Lease & Checkpoint Worker
# ---------------------------------------------------------------------------

B3_STARTER = {
    "services/coord/lease.py": '''"""Distributed worker job lease coordinator."""


class LeaseError(RuntimeError):
    pass


class LeaseManager:
    def __init__(self) -> None:
        self._leases: dict[str, dict] = {}
        self._fence_seq = 0

    def acquire(self, job_id: str, worker_id: str, now: float, ttl: float) -> dict:
        existing = self._leases.get(job_id)
        if existing is not None and existing["expires_at"] > now:
            raise LeaseError(f"job {job_id} already leased to {existing['worker_id']}")
        self._fence_seq += 1
        rec = {
            "job_id": job_id,
            "worker_id": worker_id,
            "fencing_token": self._fence_seq,
            "expires_at": now + ttl,
        }
        self._leases[job_id] = rec
        return dict(rec)

    def renew(self, job_id: str, worker_id: str, token: int, now: float, ttl: float) -> dict:
        rec = self._leases.get(job_id)
        if rec is None or rec["worker_id"] != worker_id or rec["fencing_token"] != token:
            raise LeaseError("invalid lease")
        # BUG 1: allows renewal even when now >= rec["expires_at"] (expired lease zombie!)
        rec["expires_at"] = now + ttl
        return dict(rec)
''',
    "services/coord/fencing.py": '''"""Fencing-token guarded state storage."""


class StaleTokenError(RuntimeError):
    pass


class FencedStateStore:
    def __init__(self) -> None:
        self._highest_token: dict[str, int] = {}
        self._state: dict[str, dict] = {}

    def write(self, job_id: str, fencing_token: int, state: dict) -> None:
        prev = self._highest_token.get(job_id, 0)
        # BUG 2: uses `<` instead of `<=`? Wait: if fencing_token < prev, stale; what if prev >= fencing_token?
        # Wait: even worse — here it overwrites when fencing_token == 0 or checks `>` inverted, or lets stale token pass!
        # Let's make it: rejects only if fencing_token <= prev - 1? No, check: `if prev and fencing_token > prev:` vs `<`!
        # Actually BUG 2: does NOT reject older token properly when prev is updated ONLY on state change or uses `<` on equal?
        # No: wait! Same worker can write multiple times with the SAME valid fencing_token!
        # So `fencing_token < prev` is VALID for same owner writing twice, whereas `fencing_token < prev` REJECTS stale owner ONLY if prev was bumped!
        # Look! Here the bug is: `if fencing_token < 0` or `self._highest_token` isn't checked at all (`if False` / missing check)!
        self._highest_token[job_id] = max(prev, fencing_token)
        self._state[job_id] = dict(state)

    def read(self, job_id: str) -> dict | None:
        s = self._state.get(job_id)
        return dict(s) if s is not None else None
''',
    "services/worker/checkpoint.py": '''"""Checkpoint log & compaction."""


class CheckpointStore:
    def __init__(self) -> None:
        self._logs: dict[str, list[tuple[int, dict]]] = {}

    def append(self, job_id: str, step: int, payload: dict) -> None:
        self._logs.setdefault(job_id, []).append((step, dict(payload)))

    def latest(self, job_id: str) -> tuple[int, dict] | None:
        items = self._logs.get(job_id)
        return items[-1] if items else None

    def compact(self, job_id: str, keep_last: int = 1) -> int:
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1")
        items = self._logs.get(job_id, [])
        if len(items) <= keep_last:
            return 0
        # BUG 3: slices `items[:keep_last]` (keeps OLDEST checkpoints and drops NEWEST!)
        removed = len(items) - keep_last
        self._logs[job_id] = items[:keep_last]
        return removed
''',
    "services/worker/dlq.py": '''"""Dead-letter queue and retry scheduling."""


class DeadLetterQueue:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}
        self.ready_queue: list[dict] = []

    def push_dlq(self, job_id: str, payload: dict, attempt_count: int, reason: str) -> None:
        self.items[job_id] = {
            "job_id": job_id,
            "payload": dict(payload),
            "attempt_count": attempt_count,
            "reason": reason,
            "next_visible_at": float("inf"),
        }

    def requeue(self, job_id: str, now: float) -> dict:
        entry = self.items.pop(job_id)
        # BUG 4: leaves exhausted attempt_count & next_visible_at=inf untouched so workers skip/drop it!
        self.ready_queue.append(entry)
        return dict(entry)
''',
}

B3_FIXED = {
    "services/coord/lease.py": '''"""Distributed worker job lease coordinator."""


class LeaseError(RuntimeError):
    pass


class LeaseManager:
    def __init__(self) -> None:
        self._leases: dict[str, dict] = {}
        self._fence_seq = 0

    def acquire(self, job_id: str, worker_id: str, now: float, ttl: float) -> dict:
        existing = self._leases.get(job_id)
        if existing is not None and existing["expires_at"] > now:
            raise LeaseError(f"job {job_id} already leased to {existing['worker_id']}")
        self._fence_seq += 1
        rec = {
            "job_id": job_id,
            "worker_id": worker_id,
            "fencing_token": self._fence_seq,
            "expires_at": now + ttl,
        }
        self._leases[job_id] = rec
        return dict(rec)

    def renew(self, job_id: str, worker_id: str, token: int, now: float, ttl: float) -> dict:
        rec = self._leases.get(job_id)
        if rec is None or rec["worker_id"] != worker_id or rec["fencing_token"] != token:
            raise LeaseError("invalid lease")
        if now >= rec["expires_at"]:
            raise LeaseError(f"lease for {job_id} already expired")
        rec["expires_at"] = now + ttl
        return dict(rec)
''',
    "services/coord/fencing.py": '''"""Fencing-token guarded state storage."""


class StaleTokenError(RuntimeError):
    pass


class FencedStateStore:
    def __init__(self) -> None:
        self._highest_token: dict[str, int] = {}
        self._state: dict[str, dict] = {}

    def write(self, job_id: str, fencing_token: int, state: dict) -> None:
        prev = self._highest_token.get(job_id, 0)
        if fencing_token < prev:
            raise StaleTokenError(f"stale fencing token {fencing_token} < {prev} for {job_id}")
        self._highest_token[job_id] = fencing_token
        self._state[job_id] = dict(state)

    def read(self, job_id: str) -> dict | None:
        s = self._state.get(job_id)
        return dict(s) if s is not None else None
''',
    "services/worker/checkpoint.py": '''"""Checkpoint log & compaction."""


class CheckpointStore:
    def __init__(self) -> None:
        self._logs: dict[str, list[tuple[int, dict]]] = {}

    def append(self, job_id: str, step: int, payload: dict) -> None:
        self._logs.setdefault(job_id, []).append((step, dict(payload)))

    def latest(self, job_id: str) -> tuple[int, dict] | None:
        items = self._logs.get(job_id)
        return items[-1] if items else None

    def compact(self, job_id: str, keep_last: int = 1) -> int:
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1")
        items = self._logs.get(job_id, [])
        if len(items) <= keep_last:
            return 0
        removed = len(items) - keep_last
        self._logs[job_id] = items[-keep_last:]
        return removed
''',
    "services/worker/dlq.py": '''"""Dead-letter queue and retry scheduling."""


class DeadLetterQueue:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}
        self.ready_queue: list[dict] = []

    def push_dlq(self, job_id: str, payload: dict, attempt_count: int, reason: str) -> None:
        self.items[job_id] = {
            "job_id": job_id,
            "payload": dict(payload),
            "attempt_count": attempt_count,
            "reason": reason,
            "next_visible_at": float("inf"),
        }

    def requeue(self, job_id: str, now: float) -> dict:
        entry = self.items.pop(job_id)
        entry["attempt_count"] = 0
        entry["next_visible_at"] = now
        self.ready_queue.append(entry)
        return dict(entry)
''',
}

B3_SYMPTOM = """Operators on the distributed job cluster saw four cascading recovery bugs during a worker failover:
1. A GC-paused worker was allowed to `renew()` its lease even after `now >= expires_at`, keeping a zombie worker alive past lease expiry.
2. When a new worker acquired the lease with a higher `fencing_token` and wrote state, a delayed write from the old worker with its stale lower token overwrote the new state instead of raising `StaleTokenError` (note: multiple writes using the *same* current highest token must still succeed!).
3. Running checkpoint `compact(job_id, keep_last=1)` wiped out the newest checkpoints and kept step 1 instead!
4. Requeueing failed jobs from the dead-letter queue (`requeue()`) left `attempt_count` maxed out and `next_visible_at = inf`, so workers never picked them up."""

B3_HIDDEN_TESTS = r"""
import unittest
from services.coord.lease import LeaseError, LeaseManager
from services.coord.fencing import FencedStateStore, StaleTokenError
from services.worker.checkpoint import CheckpointStore
from services.worker.dlq import DeadLetterQueue


class TestDistributedWorkerIncident(unittest.TestCase):
    def test_expired_lease_cannot_renew_and_fencing_blocks_stale_writer(self):
        lm = LeaseManager()
        fs = FencedStateStore()

        l1 = lm.acquire("job1", "w1", now=0.0, ttl=10.0)
        fs.write("job1", l1["fencing_token"], {"owner": "w1", "step": 1})
        # Same token can write again
        fs.write("job1", l1["fencing_token"], {"owner": "w1", "step": 2})

        # At t=10.0, l1 has expired; renew must fail
        with self.assertRaises(LeaseError):
            lm.renew("job1", "w1", l1["fencing_token"], now=10.0, ttl=10.0)

        l2 = lm.acquire("job1", "w2", now=10.5, ttl=10.0)
        fs.write("job1", l2["fencing_token"], {"owner": "w2", "step": 3})

        # Stale w1 write must raise StaleTokenError and not overwrite
        with self.assertRaises(StaleTokenError):
            fs.write("job1", l1["fencing_token"], {"owner": "w1", "step": 999})
        self.assertEqual(fs.read("job1"), {"owner": "w2", "step": 3})

    def test_checkpoint_compact_keeps_newest(self):
        cp = CheckpointStore()
        for step in (1, 2, 3, 4):
            cp.append("job1", step, {"progress": step * 25})
        removed = cp.compact("job1", keep_last=2)
        self.assertEqual(removed, 2)
        self.assertEqual(cp.latest("job1"), (4, {"progress": 100}))
        self.assertEqual([s for s, _ in cp._logs["job1"]], [3, 4])

    def test_dlq_requeue_resets_attempts_and_visibility(self):
        dlq = DeadLetterQueue()
        dlq.push_dlq("job9", {"task": "reindex"}, attempt_count=5, reason="timeout")
        item = dlq.requeue("job9", now=1234.5)
        self.assertEqual(item["attempt_count"], 0)
        self.assertEqual(item["next_visible_at"], 1234.5)
        self.assertEqual(len(dlq.ready_queue), 1)
"""


SCENARIOS = [
    {
        "id": "b1_ctx32k",
        "title": "Deep Context ~32K: Multi-Tenant Rate Limiter",
        "target_tokens": 32000,
        "target_chars": 122000,
        "seed": 3201,
        "starter": B1_STARTER,
        "fixed": B1_FIXED,
        "symptom": B1_SYMPTOM,
        "hidden_tests": B1_HIDDEN_TESTS,
        "reference_diff": make_unified_diff(B1_STARTER, B1_FIXED),
    },
    {
        "id": "b2_ctx64k",
        "title": "Deep Context ~64K: Double-Entry Billing Ledger",
        "target_tokens": 64000,
        "target_chars": 243000,
        "seed": 6402,
        "starter": B2_STARTER,
        "fixed": B2_FIXED,
        "symptom": B2_SYMPTOM,
        "hidden_tests": B2_HIDDEN_TESTS,
        "reference_diff": make_unified_diff(B2_STARTER, B2_FIXED),
    },
    {
        "id": "b3_ctx128k",
        "title": "Deep Context ~128K: Distributed Lease & Checkpoint Worker",
        "target_tokens": 128000,
        "target_chars": 486000,
        "seed": 12803,
        "starter": B3_STARTER,
        "fixed": B3_FIXED,
        "symptom": B3_SYMPTOM,
        "hidden_tests": B3_HIDDEN_TESTS,
        "reference_diff": make_unified_diff(B3_STARTER, B3_FIXED),
    },
]
