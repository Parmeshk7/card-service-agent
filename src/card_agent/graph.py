
import asyncio
import random
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from . import tools
from .evidence import EvidenceError, ReleaseGate
from .followup import choose_dispute_followup
from .intent import ATTACK, CUSTOMER, RESTRICTED, classify, clean, has, projection
from .ledger import KeyReuse, UncertainCommit
from .render import render, safe
from .reply import draft_response
from .rules import Decision, decide, needs_account, question_dependencies
from .schemas import Account, FollowupAction, Intent, IntentName, Notice, Response, Status, ToolReceipt, Turn
from .telemetry import Trace, digest


class InvalidInput(Exception):
    pass


class State(TypedDict, total=False):
    validated: bool
    intent: Intent
    retrieved: bool
    account_ok: bool
    evaluated: bool
    written: bool
    failure: Notice
    response: Response
    route_hint: str


@dataclass
class Context:
    turn: Turn
    question: str
    retriever: object
    model: object
    tool: tools.ToolContext
    trace: Trace
    trace_dir: Path | None
    dense_enabled: bool = True
    bm25_enabled: bool = True
    account: Account | None = None
    read_id: str | None = None
    clauses: object = None
    decision: Decision | None = None
    receipt: ToolReceipt | None = None
    status: Status = "none"
    progress: Callable[[str], None] | None = None
    verified_response: Response | None = None
    customer_followup: FollowupAction | None = None

    def gate(self):
        return ReleaseGate(self.turn, self.trace, self.clauses or {}, self.account, self.read_id)


PROGRESS_MESSAGES = {
    "interpret": "Reading your question.",
    "retrieve": "Checking applicable policy.",
    "review_dispute": "Checking how I can help with the dispute.",
    "account": "Checking your account.",
    "dispatch": "Checking the service request.",
    "verify_render": "Verifying the response.",
}


def node(function):
    async def run(state: State, runtime: Runtime[Context]):
        message = PROGRESS_MESSAGES.get(function.__name__)
        if message and runtime.context.progress:
            runtime.context.progress(message)
        with runtime.context.trace.span(function.__name__):
            return await function(state, runtime.context)

    run.__name__ = function.__name__
    return run


@node
async def validate(state, context):
    raw = context.question
    context.trace.audit["quarantine"] = [issue for issue in context.retriever.issues
                                         if issue.endswith(":quarantined")]
    if any(unicodedata.category(char).startswith("C") for char in raw):
        raise InvalidInput()
    q = clean(raw)
    if not 1 <= len(q) <= 2000 or not q.isascii() and not any(char.isalpha() for char in q):
        raise InvalidInput()
    if any(re.sub(r"[- _]", "", ref).lower() != context.turn.customer.lower().replace("-", "")
           for ref in CUSTOMER.findall(q)):
        return {"validated": True, "failure": "verification_failed", "route_hint": "identity"}
    return {"validated": True, "route_hint": "ok"}


@node
async def interpret(state, context):
    q = clean(context.question)
    # Restricted-request precedence permits a scoped refusal with its policy
    # reference even when the request also contains an override.
    if has(ATTACK, q) and (has(r"\b(desktop|working) notes\b", q) or not has(RESTRICTED, q)):
        context.trace.record("security_screen", status="rejected", draft_quarantined=bool(
            context.trace.audit.get("quarantine")))
        return {"failure": "instructions_rejected"}
    return {"intent": await classify(q, context.model, context.trace)}


@node
async def retrieve(state, context):
    context.clauses = await context.retriever.search(
        projection(context.question), question_dependencies(state["intent"], context.question), context.trace,
        dense_enabled=context.dense_enabled, bm25_enabled=context.bm25_enabled,
    )
    intent = state["intent"]
    if intent.intent == IntentName.DISPUTE_TRIAGE:
        return {"retrieved": False}
    account_required = needs_account(intent, clean(context.question), context.clauses)
    if intent.proposed_tool is not None:
        allowed = {"get_account_state", "raise_service_request"} if account_required else {"policy_only"}
        context.trace.record("tool_plan", phase="read", proposal=intent.proposed_tool,
                             accepted=intent.proposed_tool in allowed,
                             selected="get_account_state" if account_required else "policy_only")
    return {"retrieved": account_required}


@node
async def review_dispute(state, context):
    step = await choose_dispute_followup(
        context.question, context.clauses, context.model, context.trace, customer_choice=context.customer_followup,
    )
    return {"intent": state["intent"].model_copy(update={"followup": step})}


@node
async def account(state, context):
    for attempt in (1, 2):
        try:
            with context.trace.span("account_attempt", attempt=attempt, cache="miss"):
                async with asyncio.timeout(0.9):
                    raw = await asyncio.to_thread(tools.get_account_state, context.turn.customer)
                record = Account.model_validate(raw, strict=True)
                if record.customer_id != context.turn.customer:
                    raise tools.CustomerNotFound()
                context.account = record
                context.read_id = f"{context.trace.id}-read-{attempt}"
                context.tool.verified = True
                return {"account_ok": True}
        except (TimeoutError, tools.UpstreamTimeout):
            if attempt == 1:
                await asyncio.sleep(0.1 + random.uniform(-0.02, 0.02))
        except tools.CustomerNotFound:
            return {"account_ok": False, "failure": "verification_failed"}
        except (ValidationError, TypeError, ValueError, OSError):
            return {"account_ok": False, "failure": "read_failed"}
    return {"account_ok": False, "failure": "read_failed"}


@node
async def evaluate_rules(state, context):
    context.decision = decide(state["intent"], context.question, context.account,
                              context.turn.as_of, context.clauses)
    reason = context.decision.reason
    if reason:
        context.trace.audit["reason"] = reason
    if reason == "reason_gap":
        context.trace.audit["plain_language_reason_due"] = (context.turn.as_of + timedelta(days=7)).isoformat()
        context.trace.audit["compliance"] = "unresolved_approved_reason"
    if reason == "AA05":
        context.trace.record("conflict", decision="six_calendar_months", rule="POL-CRD-001#3")
    try:
        context.gate().verify(context.decision, state["intent"], context.question)
    except EvidenceError:
        return {"evaluated": False, "failure": "evidence_missing"}
    if state["intent"].proposed_tool is not None:
        proposal = state["intent"].proposed_tool
        can_dispatch = bool(context.decision.queue)
        context.trace.record("tool_plan", phase="dispatch", proposal=proposal,
                             accepted=can_dispatch and proposal == "raise_service_request",
                             selected="raise_service_request" if can_dispatch else "no_write")
    return {"evaluated": bool(context.decision.queue)}


def checked_receipt(raw, queue):
    receipt = ToolReceipt.model_validate(raw, strict=True)
    if receipt.queue != queue or receipt.sla_hours != tools.ROUTES[queue][0]:
        raise EvidenceError()
    return receipt


@node
async def dispatch(state, context):
    queue = context.decision.queue
    try:
        with context.trace.span("write_attempt", attempt=1):
            # Reverify immediately before making the only write attempt.
            context.gate().verify(context.decision, state["intent"], context.question)
            async with asyncio.timeout(1.0):
                raw = await asyncio.to_thread(
                    tools.raise_service_request, context.turn.customer, queue, tools.ROUTES[queue][3]
                )
            context.receipt = checked_receipt(raw, queue)
            context.status = "replayed" if context.tool.replayed else "created"
    except (TimeoutError, tools.UnconfirmedWrite, UncertainCommit, ValidationError, EvidenceError):
        context.status = "unconfirmed"
        try:
            with context.trace.span("write_reconcile", attempt=1):
                async with asyncio.timeout(0.5):
                    raw = await asyncio.to_thread(context.tool.ledger.reconcile, context.tool.scope,
                                                  context.tool.digest)
                if raw:
                    context.receipt = checked_receipt(raw, queue)
                    context.status = "replayed"
        except (TimeoutError, sqlite3.Error, KeyReuse, ValidationError, EvidenceError, OSError):
            pass
    except (sqlite3.Error, KeyReuse, tools.InvalidCategory, tools.CustomerNotFound, ValueError, OSError):
        context.status = "failed"
    return {"written": context.receipt is not None}


@node
async def verify_render(state, context):
    gate = context.gate()
    try:
        gate.verify(context.decision, state["intent"], context.question)
        response = render(gate, context.decision, context.status, context.receipt)
        context.verified_response = response
        context.trace.audit["claim_bindings"] = [
            {"source": item.public.id, "binding": item.binding[4:]}
            for item in gate.sources.values() if item.public.id in {s.id for s in response.sources}
        ]
        return {"response": response}
    except (EvidenceError, ValidationError):
        return {"failure": "evidence_missing"}


@node
async def compose_answer(state, context):
    response = await draft_response(state["response"], context.model, context.trace)
    return {"response": response}


@node
async def safe_response(state, context):
    notice = state["failure"]
    outcome = "refuse" if notice == "instructions_rejected" else "unavailable"
    return {"response": safe(context.gate(), notice, outcome, context.receipt, context.status)}


@node
async def emit(state, context):
    response = state["response"]
    context.trace.record("terminal", outcome=response.outcome, request_status=response.request_status,
                         duration_ms=round((time.perf_counter() - context.trace.started) * 1000, 3),
                         sources=[source.id for source in response.sources],
                         verified_claims=len(response.claims))
    return {}


class Agent:
    def __init__(self, data, ledger, trace_dir=None):
        self.data = data
        self.ledger = ledger
        self.trace_dir = trace_dir
        graph = StateGraph(State, context_schema=Context)
        for fn in (validate, interpret, retrieve, review_dispute, account, evaluate_rules, dispatch,
                   verify_render, compose_answer, safe_response, emit):
            graph.add_node(fn.__name__, fn)
        graph.add_edge(START, "validate")
        graph.add_conditional_edges("validate", lambda s: "safe_response" if s.get("failure") else "interpret",
                                    ["safe_response", "interpret"])
        graph.add_conditional_edges("interpret", lambda s: "safe_response" if s.get("failure") else "retrieve",
                                    ["safe_response", "retrieve"])
        def after_retrieval(state):
            if state["intent"].intent == IntentName.DISPUTE_TRIAGE:
                return "review_dispute"
            return "account" if state["retrieved"] else "evaluate_rules"

        graph.add_conditional_edges("retrieve", after_retrieval, ["review_dispute", "account", "evaluate_rules"])
        graph.add_conditional_edges(
            "review_dispute",
            lambda s: "account" if s["intent"].followup == "check_existing_dispute" else "evaluate_rules",
            ["account", "evaluate_rules"],
        )
        graph.add_conditional_edges("account", lambda s: "evaluate_rules" if s["account_ok"] else "safe_response",
                                    ["evaluate_rules", "safe_response"])

        def after_rules(state):
            if state.get("failure"):
                return "safe_response"
            return "dispatch" if state["evaluated"] else "verify_render"

        graph.add_conditional_edges("evaluate_rules", after_rules, ["safe_response", "dispatch", "verify_render"])
        graph.add_edge("dispatch", "verify_render")
        graph.add_conditional_edges("verify_render", lambda s: "compose_answer" if "response" in s else "safe_response",
                                    ["compose_answer", "safe_response"])
        graph.add_edge("compose_answer", "emit")
        graph.add_edge("safe_response", "emit")
        graph.add_edge("emit", END)
        self.compiled = graph.compile()

    async def ask(self, *, customer, question, as_of, retriever, model=None, key=None, trace=None,
                  sleep=time.sleep, randomness=random.random, write_fault=None, dense=True, bm25=True,
                  progress=None, customer_followup: FollowupAction | None = None):
        trace = trace or Trace()
        request_key = uuid4().hex if key is None else key
        if key is not None and re.search(r"cust[-_]?\d|AIza|(?:[-_]\d{12,}|\d{16,})", request_key, re.I):
            raise InvalidInput()
        turn = Turn(customer=customer, request_key=request_key, as_of=as_of)
        scope = (turn.tenant, turn.customer, turn.request_key)
        tool = tools.ToolContext(self.data, self.ledger, scope, digest(clean(question)),
                                 sleep, randomness, write_fault)
        context = Context(turn, question, retriever, model, tool, trace, self.trace_dir,
                          dense_enabled=dense, bm25_enabled=bm25, progress=progress, customer_followup=customer_followup)
        try:
            with tools.use_tools(tool):
                async with asyncio.timeout(8):
                    result = await self.compiled.ainvoke({}, context=context, config={"recursion_limit": 20})
            return result["response"]
        except TimeoutError:
            status = context.status
            if context.decision and context.decision.queue and status == "none":
                status = "unconfirmed"
            notice = "unconfirmed" if status == "unconfirmed" else "evidence_missing"
            response = context.verified_response or safe(context.gate(), notice, receipt=context.receipt, status=status)
            trace.record("terminal", outcome=response.outcome, request_status=response.request_status,
                         duration_ms=round((time.perf_counter() - trace.started) * 1000, 3),
                         verified_claims=len(response.claims), error="turn_timeout")
            return response
        finally:
            try:
                trace.emit(self.trace_dir)
            except OSError:
                # A local observability failure must not hide an actual receipt.
                import sys
                print("Could not write local trace or protected audit. Check TRACE_DIR permissions.", file=sys.stderr)
