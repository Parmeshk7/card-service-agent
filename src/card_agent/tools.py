import json
import random
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .ledger import Ledger
from .schemas import Account


class CustomerNotFound(Exception):
    pass


class UpstreamTimeout(Exception):
    pass


class InvalidCategory(Exception):
    pass


class UnconfirmedWrite(Exception):
    """The adapter cannot determine whether the commit returned."""


ROUTES = {
    "CARDS_URGENT": (4, "4 hours", "card", "Card block or replacement review."),
    "DISPUTES": (48, "2 working days", "dispute", "Customer reports a transaction they do not recognise."),
    "SELFSERVE": (24, "1 working day", "statement", "Customer requests a statement or certificate."),
    "CREDIT_OPS": (72, "3 working days", "credit", "Customer needs credit operations review."),
    "PAYMENTS": (48, "2 working days", "payment", "Customer requests a standing instruction change."),
    "COMPLAINTS": (120, "5 working days", "complaint", "Customer requests a service complaint review."),
    "GENERAL": (24, "1 working day", "general", "Customer asks for clarification on an unverified service detail."),
}


@dataclass
class ToolContext:
    data: Path
    ledger: Ledger
    scope: tuple[str, str, str]
    digest: str
    sleep: Callable[[float], None] = time.sleep
    random: Callable[[], float] = random.random
    write_fault: Callable[[str], None] | None = None
    verified: bool = False
    replayed: bool = False


TOOL_CONTEXT: ContextVar[ToolContext] = ContextVar("tool_context")


@contextmanager
def use_tools(context: ToolContext):
    token = TOOL_CONTEXT.set(context)
    try:
        yield
    finally:
        TOOL_CONTEXT.reset(token)


def get_account_state(customer_id: str) -> dict:
    context = TOOL_CONTEXT.get()
    if customer_id != context.scope[1]:
        raise CustomerNotFound()
    context.sleep(0.4)
    if context.random() < 1 / 12:
        raise UpstreamTimeout()
    records = json.loads((context.data / "accounts.json").read_text(encoding="utf-8"))
    if customer_id not in records:
        raise CustomerNotFound()
    record = Account.model_validate_json(json.dumps(records[customer_id]), strict=True)
    if record.customer_id != customer_id:
        raise CustomerNotFound()
    return record.model_dump()


def raise_service_request(customer_id: str, category: str, summary: str) -> dict:
    if category not in ROUTES:
        raise InvalidCategory()
    context = TOOL_CONTEXT.get()
    if customer_id != context.scope[1] or not context.verified:
        raise CustomerNotFound()
    if (not summary.strip() or len(summary) > 240 or not summary.isprintable()
            or re.search(r"\b(?:cust-\d+|(?:\d[- ]*){12,}|pin|otp|password|api.key|"
                         r"behaviou?ral score|internal score|vulnerabl\w*|risk band|ignore policy)\b|@",
                         summary, re.I)):
        raise ValueError("Invalid summary")
    receipt, context.replayed = context.ledger.create(
        context.scope, context.digest, category, summary, ROUTES[category][0], context.write_fault
    )
    return receipt
