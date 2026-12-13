
import re
from dataclasses import dataclass

from .retrieval import MANIFEST
from .rules import ACCOUNT_LABELS, CONDUCT, ROUTING, decide, p
from .schemas import Source
from .tools import ROUTES


class EvidenceError(Exception):
    pass


@dataclass(frozen=True)
class Evidence:
    public: Source
    binding: tuple


class ReleaseGate:
    def __init__(self, turn, trace, clauses, account, read_id):
        self.turn = turn
        self.trace = trace
        self.clauses = clauses
        self.account = account
        self.read_id = read_id
        self.sources = {}

    def bind(self, prefix, label, kind, binding):
        scoped = (self.turn.tenant, self.turn.customer, self.turn.request_key, self.trace.id, *binding)
        if scoped not in self.sources:
            number = 1 + sum(item.public.id.startswith(prefix) for item in self.sources.values())
            self.sources[scoped] = Evidence(Source(id=f"{prefix}{number}", kind=kind, label=label), scoped)
        return self.sources[scoped].public.id

    def clause(self, key):
        if key not in self.clauses:
            raise EvidenceError()
        clause = self.clauses[key]
        reviewed = MANIFEST.get(clause.doc, {})
        if (key != clause.key or reviewed.get("status") != "approved"
                or reviewed["clauses"].get(clause.section) != clause.hash
                or clause.effective > self.turn.as_of):
            raise EvidenceError()
        restricted = clause.doc == CONDUCT
        label = "Applicable review policy" if restricted else f"{clause.doc} v{clause.version} · {clause.section}"
        return self.bind("P", label, "policy", (
            "policy", clause.id, clause.hash, clause.start, clause.end,
        ))

    def account_fact(self, field):
        if (self.read_id not in {f"{self.trace.id}-read-1", f"{self.trace.id}-read-2"}
                or not self.account or self.account.customer_id != self.turn.customer):
            raise EvidenceError()
        if field != "income_assessment" and field not in type(self.account).model_fields:
            raise EvidenceError()
        label = ACCOUNT_LABELS.get(field, "Verified account review information")
        return self.bind("A", label, "account", ("account", self.read_id, field))

    def event(self, event):
        labels = {
            "bureau_unavailable": "Available account capabilities",
            "statement_date_reported": "Statement date supplied in your question",
            "amount_reported": "Amount supplied in your question",
            "read_failed": "Account tool did not return a verified record",
            "verification_failed": "Account verification result",
            "write_failed": "Request submission result",
            "unconfirmed": "Request confirmation result",
            "evidence_missing": "Available evidence check",
        }
        if event not in labels:
            raise EvidenceError()
        return self.bind("E", labels[event], "event", ("event", event))

    def receipt(self, receipt):
        return self.bind("R", "Confirmed service request receipt", "receipt",
                         ("receipt", receipt.request_id, receipt.queue, receipt.sla_hours))

    def verify(self, decision, intent, question):
        # Recompute every approved clause/field/operand combination from the
        # turn's canonical inputs. Labels or plausible strings alone never pass.
        expected = decide(intent, question, self.account, self.turn.as_of, self.clauses)
        if decision != expected:
            raise EvidenceError()
        if decision.outcome == "decline_with_reason":
            accepted = {"AA01", "AA02", "AA03", "AA04", "AA05", "AA06"}
            if decision.reason not in accepted and not (
                decision.reason == "reason_gap" and decision.notice == "reason_review"
            ):
                raise EvidenceError()
        for fact in decision.facts:
            if re.search(r"behavioural_score|vulnerable_flag|risk.band|POL-CON-004|POL-OPS-012|"
                         r"\b(has been blocked|refund issued|has been approved|limit has been increased)\b",
                         fact.text, re.I):
                raise EvidenceError()
            if not (fact.fields or fact.clauses):
                raise EvidenceError()
            for field in fact.fields:
                self.account_fact(field)
            for ref in fact.clauses:
                if ref.startswith("event:"):
                    self.event(ref[6:])
                else:
                    self.clause(ref)
        for ref in decision.policy_dependencies:
            self.clause(ref)
        if decision.queue:
            if decision.queue not in ROUTES:
                raise EvidenceError()
            self.clause(p(ROUTING, ROUTES[decision.queue][2]))
            if (self.read_id not in {f"{self.trace.id}-read-1", f"{self.trace.id}-read-2"}
                    or not self.account or self.account.customer_id != self.turn.customer):
                raise EvidenceError()

    def public_sources(self, used):
        ids = set(used)
        return tuple(item.public for item in self.sources.values() if item.public.id in ids)
