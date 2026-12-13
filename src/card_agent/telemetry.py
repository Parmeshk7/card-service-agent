
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

PRICING = {
    "version": "gemini-developer-standard-2026-12-12",
    "currency": "USD",
    "source": "https://aistudio.google.com/docs/pricing",
    "per_million": {
        "gemini-3.1-flash-lite": {"input": "0.25", "output": "1.50"},
        "gemini-embedding-2": {"input": "0.20"},
    },
}


class Trace:
    def __init__(self):
        self.id = f"tr-{uuid4().hex}"
        self.events = []
        self.audit = {}
        self.started = perf_counter()

    def record(self, node, **details):
        self.events.append({
            "trace_id": self.id, "parent": self.id, "conversation_id": self.id,
            "utc": datetime.now(timezone.utc).isoformat(), "node": node, **details,
        })

    @contextmanager
    def span(self, node, *, errors=None, **details):
        started = perf_counter()
        fields = {"status": "ok", **details}
        try:
            yield fields
        except BaseException as exc:
            fields.update(status="error", error=(errors(exc) if errors else type(exc).__name__))
            raise
        finally:
            self.record(node, duration_ms=round((perf_counter() - started) * 1000, 3), **fields)

    def emit(self, directory: Path | None):
        if directory is None:
            return
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        (directory / f"{self.id}.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in self.events), encoding="utf-8"
        )
        if self.audit:
            audit = directory / "protected"
            audit.mkdir(exist_ok=True, mode=0o700)
            (audit / f"{self.id}.json").write_text(json.dumps(self.audit), encoding="utf-8")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def provider_error(exc):
    error = exc
    for _ in range(3):
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        if code in (400, 401, 403):
            return "provider_rejected"
        if code == 429:
            return "rate_limited"
        if error.__cause__ is None:
            break
        error = error.__cause__
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ValueError):
        return "invalid_provider_output"
    return "provider_unavailable"


def turn_cost(events, offline):
    def estimate(*nodes):
        total = Decimal(0)
        for event in events:
            if event["node"] not in nodes or event.get("cache") == "hit":
                continue
            rates = PRICING["per_million"].get(event.get("model"))
            if not rates or any(event.get(f"{kind}_tokens") is None for kind in rates):
                return None
            for kind, rate in rates.items():
                total += Decimal(rate) * event[f"{kind}_tokens"] / 1_000_000
        return float(total)

    return {
        "actual_api_spend_usd": 0 if offline else None,
        "model_list_price_estimate_usd": 0 if offline else estimate("model_attempt", "followup_attempt", "answer_draft"),
        "query_embedding_list_price_estimate_usd": 0 if offline else estimate("query_embedding"),
        "allocated_index_list_price_estimate_usd": 0 if offline else None,
        "compute_storage_estimate_usd": None,
        "total_usd": None,
    }
