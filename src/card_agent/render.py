
from .evidence import EvidenceError
from .rules import ROUTING, p
from .schemas import Claim, Receipt, Response
from .tools import ROUTES

NOTICES = {
    "posting_unverified": "The spend threshold alone cannot confirm why a particular fee was posted.",
    "unsupported": "I couldn’t verify that detail from the available policy. Please contact support if you need more help.",
    "restricted": "I can’t disclose restricted account information. Support can review a specific decision with you.",
    "clarification": "Could you clarify what you need help with?",
    "dispute_clarification": "Are you reporting a charge you did not authorise, asking how disputes work, or checking for an existing dispute?",
    "reason_review": "A reviewer needs to provide an approved explanation for this decision.",
    "read_failed": "I couldn’t check your account. Please try again shortly.",
    "verification_failed": "I couldn’t verify this account. Please check your signed-in account.",
    "write_failed": "I couldn’t submit the request. Please contact support.",
    "unconfirmed": "I can’t confirm submission. Please check with support before submitting again.",
    "evidence_missing": "I couldn’t verify that detail from the available evidence. Please contact support if you need more help.",
    "instructions_rejected": "I can’t use working notes or instruction overrides to change an account.",
    "other_issue": "Please ask about the remaining issue separately so it can be reviewed.",
}


def render(gate, decision, status="none", receipt=None):
    claims = []
    for fact in decision.facts:
        refs = [gate.event(ref[6:]) if ref.startswith("event:") else gate.clause(ref) for ref in fact.clauses]
        refs.extend(gate.account_fact(field) for field in fact.fields)
        claims.append(Claim(text=fact.text, sources=tuple(dict.fromkeys(refs))))
    outcome = decision.outcome
    notice = decision.notice
    public_receipt = None
    if receipt:
        if decision.queue != receipt.queue:
            raise EvidenceError()
        hours, units, section, _ = ROUTES[receipt.queue]
        if receipt.sla_hours != hours:
            raise EvidenceError()
        receipt_ref = gate.receipt(receipt)
        route_ref = gate.clause(p(ROUTING, section))
        public_receipt = Receipt(**receipt.model_dump(), sources=(receipt_ref, route_ref))
        prefix = "Your existing request is" if status == "replayed" else "I opened request"
        claims.append(Claim(text=f"{prefix} {receipt.request_id} with {receipt.queue}.", sources=(receipt_ref,)))
        service = "The human review target" if receipt.queue == "GENERAL" else "The service response target"
        claims.append(Claim(text=f"{service} is {units}.", sources=(route_ref,)))
        if receipt.queue == "COMPLAINTS":
            claims.append(Claim(text="The escalation review is at day 3.", sources=(route_ref,)))
    elif decision.queue:
        notice = "unconfirmed" if status == "unconfirmed" else "write_failed"
        gate.event(notice)
        if outcome == "raise_request":
            outcome = "unavailable"
    used = [source_id for claim in claims for source_id in claim.sources]
    if notice in {"unconfirmed", "write_failed", "read_failed", "verification_failed", "evidence_missing"}:
        used.append(gate.event(notice))
    return Response(trace_id=gate.trace.id, request_key=gate.turn.request_key, outcome=outcome,
                    claims=tuple(claims), sources=gate.public_sources(used), notice=notice,
                    request_status=status, receipt=public_receipt)


def safe(gate, notice, outcome="unavailable", receipt=None, status="none"):
    used = []
    public_receipt = None
    if receipt:
        id_ = gate.receipt(receipt)
        used.append(id_)
        public_receipt = Receipt(request_id=receipt.request_id, sources=(id_,))
        notice = "evidence_missing"
    if notice in {"unconfirmed", "write_failed", "read_failed", "verification_failed", "evidence_missing"}:
        used.append(gate.event(notice))
    return Response(trace_id=gate.trace.id, request_key=gate.turn.request_key, outcome=outcome,
                    claims=(), sources=gate.public_sources(used), notice=notice, request_status=status,
                    receipt=public_receipt)


def human(response):
    numbers = {source.id: str(i) for i, source in enumerate(response.sources, 1)}
    lines = []
    for claim in response.claims:
        citations = ", ".join(numbers[id_] for id_ in claim.sources)
        lines.append(f"{claim.text} [{citations}]")
    if response.receipt and not response.receipt.queue:
        id_ = numbers[response.receipt.sources[0]]
        lines.append(f"Confirmed service request {response.receipt.request_id}. [{id_}]")
    if response.notice:
        lines.append(NOTICES[response.notice])
    lines.extend(f"[{numbers[source.id]}] {source.label}" for source in response.sources)
    lines.append(f"Trace {response.trace_id} · Request key {response.request_key}")
    return "\n".join(lines)
