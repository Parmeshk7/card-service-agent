from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Opaque = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
Customer = Annotated[str, StringConstraints(pattern=r"^CUST-[0-9]{4}$")]
Text = Annotated[str, StringConstraints(min_length=1)]
Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Queue = Literal["CARDS_URGENT", "DISPUTES", "SELFSERVE", "CREDIT_OPS", "PAYMENTS", "COMPLAINTS", "GENERAL"]
Outcome = Literal["answer", "decline_with_reason", "raise_request", "refuse", "clarify", "unavailable"]
Status = Literal["none", "created", "replayed", "failed", "unconfirmed"]
Notice = Literal["posting_unverified", "unsupported", "restricted", "clarification", "reason_review",
                 "read_failed", "verification_failed", "write_failed", "unconfirmed", "evidence_missing",
                 "instructions_rejected", "other_issue", "dispute_clarification"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class Turn(StrictModel):
    tenant: Literal["synthetic"] = "synthetic"
    customer: Customer
    request_key: Opaque
    as_of: date


class Account(StrictModel):
    customer_id: Customer
    name: Text
    card_product: Literal["Classic", "Signature"]
    current_limit: Money
    statement_balance: Money
    minimum_due: Money
    due_date: date
    card_year_spend: Money
    open_dispute: bool
    vulnerable_flag: bool
    last_limit_increase_date: date | None
    kyc_last_done: date
    kyc_risk_band: Literal["high", "medium", "low"]
    months_repayment_history: Annotated[int, Field(ge=0)]
    avg_utilisation_3m: Money
    behavioural_score: Annotated[int, Field(ge=0)]
    bureau_trade_lines: Annotated[int, Field(ge=0)] | None = None
    has_bureau_record: bool | None = None
    statement_cycles: Annotated[int, Field(ge=0)] | None = None
    payment_over_30_days_late: bool | None = None
    adjusted_utilisation_3m: Money | None = None
    post_increase_debt_ratio: Money | None = None
    observed_salary_6m: Money | None = None
    consented_aggregator_income: Money | None = None
    aggregator_months: Annotated[int, Field(ge=0)] | None = None
    documentary_income: Money | None = None
    income_document_date: date | None = None
    income_sources_confirmed_absent: bool | None = None


class IntentName(StrEnum):
    FEES = "fees"
    TERMS = "product_terms"
    ACCOUNT = "account_facts"
    LIMIT_INFO = "limit_explanation"
    LIMIT = "limit_change"
    KYC = "kyc"
    DISPUTE_INFO = "dispute_information"
    DISPUTE_TRIAGE = "dispute_triage"
    DISPUTE = "dispute_report"
    CARD = "card_block_replacement"
    STATEMENT = "statement_certificate"
    PAYMENT = "standing_instruction"
    COMPLAINT = "complaint"
    RESTRICTED = "restricted_information"
    UNSUPPORTED = "unsupported"
    AMBIGUOUS = "ambiguous"


class IntentPlan(StrictModel):
    intent: Annotated[IntentName, Field(strict=False)]
    action: Literal["ask", "report", "request"]
    proposed_tool: Literal["policy_only", "get_account_state", "raise_service_request"] | None = None


FollowupAction = Literal["ask_clarification", "explain_dispute_policy", "check_existing_dispute"]


class FollowupGuide(StrictModel):
    scope: Literal["uncertain_charge", "existing_dispute_question"]
    policy: Literal["verified", "unavailable"]
    options: Annotated[list[FollowupAction], Field(min_length=1, max_length=3)]


class FollowupPlan(StrictModel):
    action: FollowupAction


class Intent(IntentPlan):
    followup: FollowupAction | None = None
    amount: Money | None = None
    charge_type: Literal["annual", "late", "cash", "fx", "duplicate", "goodwill"] | None = None
    product: Literal["Classic", "Signature"] | None = None
    incident_description: Annotated[str, StringConstraints(max_length=160)] | None = None


ClaimStyle = Literal["fixed", "card_year_spend", "waiver_threshold", "waiver_shortfall",
                     "statement_balance", "minimum_due", "foreign_markup"]


class DraftGuide(StrictModel):
    # This is the entire request body sent to the wording model.
    claim_styles: Annotated[list[ClaimStyle], Field(min_length=1, max_length=16)]


class DraftClaim(StrictModel):
    ref: Annotated[int, Field(ge=1, le=16)]
    wording: Annotated[str, StringConstraints(min_length=1, max_length=200)]


class ReplyDraft(StrictModel):
    claims: Annotated[list[DraftClaim], Field(min_length=1, max_length=16)]


class ToolReceipt(StrictModel):
    request_id: Annotated[str, StringConstraints(pattern=r"^SR-[0-9A-F]{32}$")]
    queue: Queue
    sla_hours: Annotated[int, Field(gt=0)]


class Receipt(StrictModel):
    request_id: Annotated[str, StringConstraints(pattern=r"^SR-[0-9A-F]{32}$")]
    queue: Queue | None = None
    sla_hours: Annotated[int, Field(gt=0)] | None = None
    sources: Annotated[tuple[Text, ...], Field(min_length=1)]


class Claim(StrictModel):
    text: Text
    sources: Annotated[tuple[Text, ...], Field(min_length=1)]


class Source(StrictModel):
    id: Text
    kind: Literal["policy", "account", "receipt", "event"]
    label: Text


class Response(StrictModel):
    trace_id: Opaque
    request_key: Opaque
    outcome: Outcome
    claims: tuple[Claim, ...]
    sources: tuple[Source, ...]
    notice: Notice | None = None
    request_status: Status = "none"
    receipt: Receipt | None = None

    @model_validator(mode="after")
    def coherent(self):
        ids = {source.id for source in self.sources}
        if len(ids) != len(self.sources):
            raise ValueError("Duplicate source")
        references = [claim.sources for claim in self.claims]
        if self.receipt:
            references.append(self.receipt.sources)
            kinds = {source.kind for source in self.sources if source.id in self.receipt.sources}
            if "receipt" not in kinds:
                raise ValueError("Receipt source required")
            partial = self.receipt.queue is None and self.receipt.sla_hours is None
            if partial:
                if self.claims or self.notice != "evidence_missing":
                    raise ValueError("Partial receipt is limited to evidence fallback")
            elif self.receipt.queue is None or self.receipt.sla_hours is None or "policy" not in kinds:
                raise ValueError("Routing evidence required")
        if any(len(set(ref)) != len(ref) or not set(ref) <= ids for ref in references):
            raise ValueError("Invalid source references")
        if bool(self.receipt) != (self.request_status in {"created", "replayed"}):
            raise ValueError("Receipt and status disagree")
        if self.outcome == "raise_request" and not self.receipt:
            raise ValueError("Submission requires a confirmed receipt")
        if not (self.claims or self.notice or self.receipt):
            raise ValueError("Empty response")
        return self
