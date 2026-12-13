
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from dateutil.relativedelta import relativedelta

from .intent import clean, existing_dispute_requested, has, match
from .schemas import Account, Intent, IntentName as I, Notice, Outcome, Queue
from .tools import ROUTES

CRD, INCOME, THIN = "POL-CRD-001", "POL-CRD-002", "POL-CRD-003"
CONDUCT, DISPUTE, ROUTING = "POL-CON-004", "POL-SVC-005", "POL-SVC-006"
FEE, KYC, GOV, TERMS, CYCLE = "POL-FEE-007", "POL-KYC-008", "POL-GOV-009", "POL-PRD-010", "POL-CRD-011"
CREDIT = {CRD, INCOME, THIN, CONDUCT, DISPUTE, KYC, GOV, CYCLE, ROUTING}
WAIVERS = {"Classic": Decimal(150000), "Signature": Decimal(400000)}
REASONS = {
    "AA01": "We can’t increase your limit because of a recent missed payment.",
    "AA02": "We can’t increase your limit because of your existing obligations relative to income.",
    "AA03": "We can’t increase your limit because of your limited credit history with us.",
    "AA04": "We can’t increase your limit while there is an open dispute on your account.",
    "AA05": "We can’t increase your limit because it was increased on {date}, within the past six months.",
    "AA06": "We can’t increase your limit because the information we hold needs refreshing.",
}
ACCOUNT_LABELS = {
    "card_product": "Your card product", "statement_balance": "Your statement balance",
    "minimum_due": "Your billed minimum due", "due_date": "Your statement due date",
    "current_limit": "Your current card limit", "card_year_spend": "Your card-year spend",
    "open_dispute": "Your dispute status", "last_limit_increase_date": "Your last limit increase",
    "months_repayment_history": "Your repayment history",
}


@dataclass(frozen=True)
class Fact:
    text: str
    clauses: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Decision:
    outcome: Outcome = "answer"
    facts: tuple[Fact, ...] = ()
    notice: Notice | None = None
    queue: Queue | None = None
    reason: str | None = None
    policy_dependencies: tuple[str, ...] = field(default=())


def p(doc, section="body"):
    return f"{doc}#{section}"


def make_fact(text, *clauses, fields=()):
    return Fact(text, clauses, fields)


def view_date(value):
    return value.strftime("%d %B %Y").lstrip("0")


def inr(amount):
    whole, dot, fractional = format(amount, "f").partition(".")
    if len(whole) > 3:
        left, right = whole[:-3], whole[-3:]
        groups = []
        while left:
            groups.insert(0, left[-2:])
            left = left[:-2]
        whole = ",".join([*groups, right])
    fractional = fractional.rstrip("0")
    return "₹" + whole + (dot + fractional if fractional else "")


def waiver_met(spend, threshold):
    return spend >= threshold


def late_fee(balance):
    return Decimal(500 if balance <= 10000 else 1000)


def cash_fee(value):
    return max(value * Decimal("0.025"), Decimal(500))


def recent_increase(last, today):
    return last is not None and last <= today < last + relativedelta(months=6)


def late_kyc(last, risk, today):
    years = {"high": 2, "medium": 8, "low": 10}[risk]
    return today > last + relativedelta(years=years) + timedelta(days=90)


def too_much_debt(ratio):
    return ratio is not None and ratio > Decimal("0.55")


def ordinary_eligible(account):
    utilisation = account.adjusted_utilisation_3m if account.open_dispute else account.avg_utilisation_3m
    return (
        account.statement_cycles is not None and account.statement_cycles >= 6
        and account.payment_over_30_days_late is False and utilisation is not None
        and utilisation >= Decimal("0.40") and account.behavioural_score >= 620
    )


def assessed_income(account, today):
    if account.observed_salary_6m is not None:
        return account.observed_salary_6m, "observed_salary_6m"
    if account.consented_aggregator_income is not None and (account.aggregator_months or 0) >= 3:
        return account.consented_aggregator_income, "consented_aggregator_income"
    if (account.documentary_income is not None and account.income_document_date is not None
            and today - relativedelta(months=12) <= account.income_document_date <= today):
        return account.documentary_income, "documentary_income"
    return None, None


def thin_file(account, income):
    return (
        (account.has_bureau_record is False and account.months_repayment_history < 6)
        or (account.bureau_trade_lines is not None and account.bureau_trade_lines < 2)
        or (account.income_sources_confirmed_absent is True and income is None)
    )


def dependencies(intent):
    match intent.intent:
        case I.LIMIT | I.LIMIT_INFO:
            return CREDIT
        case I.FEES:
            return {FEE, ROUTING}
        case I.TERMS:
            return {TERMS, ROUTING}
        case I.DISPUTE | I.DISPUTE_INFO | I.DISPUTE_TRIAGE:
            return {DISPUTE, ROUTING}
        case I.KYC:
            return {KYC}
        case I.RESTRICTED:
            return {GOV}
        case _:
            return {ROUTING, FEE} if intent.intent == I.STATEMENT else {ROUTING}


def subquestions(question):
    return tuple(part.strip() for part in re.split(
        r"(?<=[?.!])\s+(?=(?:what|when|why|how|can|could|please|do not)\b)|;\s+|"
        r"\s+(?:and|also)\s+(?=(?:what|when|why|how|can|could|please)\b)",
        clean(question),
    ) if part.strip())


def question_dependencies(intent, q):
    docs = dependencies(intent)
    for part in subquestions(q):
        docs |= dependencies(match(part))
    return docs


def named_product(q):
    named = [product for product in WAIVERS if re.search(rf"\b{product.lower()}\b", q)]
    personal = has(r"\b(my|mine|do i|am i|i get|i have)\b", q)
    return named[0] if len(named) == 1 and not personal else None


def needs_account(intent, q, clauses):
    parts = subquestions(q)
    if len(parts) > 1:
        return any(needs_account(match(part), part, clauses) for part in parts)
    name = intent.intent
    if name in {I.LIMIT, I.LIMIT_INFO, I.ACCOUNT, I.KYC, I.DISPUTE, I.UNSUPPORTED}:
        return True
    if name == I.TERMS:
        return "personal loan" not in q and "foreclosure" not in q and named_product(q) is None
    if name == I.FEES:
        missing = not any(key.startswith(FEE + "#") for key in clauses)
        return missing and p(ROUTING, "general") in clauses or intent.charge_type == "annual" or (
            intent.charge_type == "late" and intent.amount is None and "my" in q.split()
        )
    return intent.action == "request"


def say(*facts, outcome="answer", notice=None, queue=None, reason=None, required=()):
    return Decision(outcome, facts, notice, queue, reason, tuple(required))


def unsupported(clauses, account, *facts, queue="GENERAL"):
    return say(*facts, outcome="refuse", notice="unsupported",
               queue=queue if account and p(ROUTING, ROUTES[queue][2]) in clauses else None)


def fee(intent, q, account, clauses):
    category = intent.charge_type
    if category == "annual" and account:
        product = account.card_product
        spend, threshold = account.card_year_spend, WAIVERS[product]
        ref = p(FEE, "annual-" + product.lower())
        if ref not in clauses:
            return unsupported(clauses, account)
        met = waiver_met(spend, threshold)
        result = "meets" if met else "is below"
        return say(
            make_fact(f"Your {product} card spend this card year is {inr(spend)}.",
                      fields=("card_product", "card_year_spend")),
            make_fact(f"The {product} annual fee waiver requires {inr(threshold)} in card-year spend.",
                      ref, fields=("card_product",)),
            make_fact(f"Your spend {result} the threshold"
                      + (f" by {inr(threshold - spend)}." if not met else "."),
                      ref, fields=("card_product", "card_year_spend")), notice="posting_unverified"
        )
    if category == "fx" and p(FEE, "fx") in clauses:
        return say(make_fact("The foreign currency markup is 3.5%.", p(FEE, "fx")))
    if category == "late":
        balance = intent.amount if intent.amount is not None else account.statement_balance if account else None
        fields = ("statement_balance",) if account is not None and intent.amount is None else ()
        if balance is not None:
            ref = p(FEE, "late-low" if balance <= 10000 else "late-high")
            if ref in clauses:
                sources = (ref, "event:amount_reported") if intent.amount is not None else (ref,)
                return say(make_fact(f"The late fee on a statement balance of {inr(balance)} is "
                                     f"{inr(late_fee(balance))}.", *sources, fields=fields))
        elif all(p(FEE, section) in clauses for section in ("late-low", "late-high")):
            if re.search(r"\d", q):
                return say(outcome="clarify", notice="clarification")
            return say(make_fact("The late fee is ₹500 for statement balances up to and including ₹10,000.",
                                 p(FEE, "late-low")),
                       make_fact("The late fee is ₹1,000 for statement balances above ₹10,000.",
                                 p(FEE, "late-high")))
    if category == "cash" and p(FEE, "cash") in clauses:
        ref = p(FEE, "cash")
        if intent.amount is not None and intent.amount > 0:
            return say(make_fact(f"The fee on a cash advance of {inr(intent.amount)} is "
                                 f"{inr(cash_fee(intent.amount))}.", ref, "event:amount_reported"))
        if re.search(r"\d", q):
            return say(outcome="clarify", notice="clarification")
        return say(make_fact("The cash advance fee is 2.5% of the amount, with a minimum fee of ₹500.", ref))
    if category == "duplicate" and p(FEE, "duplicate") in clauses:
        return say(make_fact("A digital duplicate statement is free.", p(FEE, "duplicate")),
                   make_fact("A physical duplicate statement costs ₹100.", p(FEE, "duplicate")))
    if category == "goodwill" and p(FEE, "goodwill") in clauses:
        return say(make_fact("A goodwill fee reversal requires supervisor approval.", p(FEE, "goodwill")),
                   make_fact("Goodwill reversals are capped at two per financial year per customer.", p(FEE, "goodwill")))
    return unsupported(clauses, account)


def account_facts(q, account):
    if not account:
        return say(outcome="unavailable", notice="read_failed")
    rules = (
        (r"statement balance", "statement_balance", "Your statement balance is {value}."),
        (r"minimum due", "minimum_due", "Your billed minimum due is {value}."),
        (r"due date|payment due", "due_date", "Your statement due date is {value}."),
        (r"\blimit\b", "current_limit", "Your current card limit is {value}."),
        (r"card.year spend", "card_year_spend", "Your card-year spend is {value}."),
        (r"product|card type|what card", "card_product", "Your card product is {value}."),
    )
    facts = []
    for pattern, field_name, template in rules:
        if has(pattern, q):
            value = getattr(account, field_name)
            value = view_date(value) if field_name == "due_date" else inr(value) if isinstance(value, Decimal) else value
            facts.append(make_fact(template.format(value=value), fields=(field_name,)))
    return say(*facts) if facts else say(outcome="clarify", notice="clarification")


def product(q, account, clauses):
    if "personal loan" in q or "foreclosure" in q:
        ref = p(TERMS, "personal-loan")
        if ref not in clauses:
            return unsupported(clauses, account)
        return say(make_fact("Personal-loan tenure is 12 to 60 months.", ref),
                   make_fact("The reducing rate starts at 10.75%, subject to assessment.", ref),
                   make_fact("Foreclosure is permitted after six EMIs, with a charge of 4% of outstanding principal.", ref))
    card = account.card_product if account else named_product(q)
    if card is None:
        return say(outcome="clarify", notice="clarification")
    stated_other = any(re.search(rf"\b{candidate.lower()}\b", q) for candidate in WAIVERS if candidate != card)
    if stated_other and account:
        return say(outcome="clarify", notice="clarification")
    fields = ("card_product",) if account else ()
    subject = f"Your {card} card" if account else f"The {card} card"
    ref = p(TERMS, card.lower() + "-card")
    if ref not in clauses:
        return unsupported(clauses, account)
    if "lounge" in q:
        if card != "Signature" or has(r"\b(terminal|location|list|guest|international|airport)\b", q):
            return unsupported(clauses, account)
        return say(make_fact(f"{subject} includes four domestic lounge visits per quarter.", ref, fields=fields))
    days, rate = (48, "3.4%") if card == "Classic" else (50, "3.1%")
    if has(r"interest.free|interest free|grace", q):
        return say(make_fact(f"{subject} has an interest-free period of up to {days} days.", ref, fields=fields))
    if "minimum" in q:
        return say(make_fact(f"{subject}’s minimum-due term is 5%.", ref, fields=fields))
    if not has(r"interest|revolve|\brate\b", q):
        return say(outcome="clarify", notice="clarification")
    return say(make_fact(f"{subject}’s revolve rate is {rate} per month.", ref, fields=fields))


def reason(code, *refs, fields=(), **values):
    return say(make_fact(REASONS[code].format(**values), *refs, p(GOV), fields=fields),
               outcome="decline_with_reason", reason=code)


def credit(intent, q, account, today, clauses):
    if intent.intent == I.LIMIT and has(r"\b(reduc(?:e[ds]?|ing)|lower(?:ed|ing)?|decreas(?:e[ds]?|ing))\b", q):
        return route("CREDIT_OPS", clauses)
    required = {p(CRD, str(section)) for section in (1, 2, 3, 4)}
    required.update({p(CONDUCT), p(KYC), p(DISPUTE), p(GOV)})
    if not account or not required <= clauses.keys():
        return unsupported(clauses, account, queue="CREDIT_OPS")
    if account.vulnerable_flag:
        return say(make_fact("We can’t increase your limit at this time.", p(CONDUCT), p(CRD, "3"),
                             fields=("vulnerable_flag",)),
                   outcome="decline_with_reason", notice="reason_review", reason="reason_gap",
                   queue="CREDIT_OPS" if p(ROUTING, "credit") in clauses else None,
                   required=(p(CRD, "4"), p(GOV)))
    if account.open_dispute:
        return reason("AA04", p(CRD, "3"), p(DISPUTE), fields=("open_dispute",))
    if account.last_limit_increase_date and account.last_limit_increase_date > today or account.kyc_last_done > today:
        return say(outcome="unavailable", notice="evidence_missing")
    if recent_increase(account.last_limit_increase_date, today):
        if p(CYCLE) in clauses and "prevails" not in clauses[p(CYCLE)].text:
            return unsupported(clauses, account, queue="CREDIT_OPS")
        return reason("AA05", p(CRD, "3"), fields=("last_limit_increase_date",),
                      date=view_date(account.last_limit_increase_date))
    if late_kyc(account.kyc_last_done, account.kyc_risk_band, today):
        base = reason("AA06", p(KYC), fields=("kyc_last_done", "kyc_risk_band"))
        return say(*base.facts, make_fact("This alone leaves your existing limit in place and does not freeze "
                                        "the account.", p(KYC), fields=("kyc_last_done", "kyc_risk_band")),
                   outcome=base.outcome, reason=base.reason)
    if too_much_debt(account.post_increase_debt_ratio):
        return reason("AA02", p(CRD, "3"), fields=("post_increase_debt_ratio",))
    if not {p(INCOME), p(THIN, "5")} <= clauses.keys():
        return unsupported(clauses, account, queue="CREDIT_OPS")
    income, income_field = assessed_income(account, today)
    thin = thin_file(account, income)
    uncertain_thin = (account.months_repayment_history < 6 and account.has_bureau_record is None
                      and account.bureau_trade_lines is None)
    if thin or uncertain_thin:
        ref = p(THIN, "5")
        cap = inr(account.current_limit * Decimal("1.25"))
        proof = (
            ("months_repayment_history", "has_bureau_record")
            if account.has_bureau_record is False and account.months_repayment_history < 6
            else ("bureau_trade_lines",) if account.bureau_trade_lines is not None and account.bureau_trade_lines < 2
            else ("income_sources_confirmed_absent",)
        )
        context = () if thin else (make_fact(
            f"Your account shows {account.months_repayment_history} months of repayment history.",
            fields=("months_repayment_history",)),)
        facts = (*context, make_fact(
            f"{'The thin-file rule caps a revised limit' if thin else 'If the thin-file rule applies, the revised limit is capped'} "
            f"at 1.25× your current {inr(account.current_limit)} limit, or {cap}.",
            ref, fields=("current_limit", *proof) if thin else ("current_limit",)),
            make_fact("A credit officer must review requests under this rule.", ref))
        if intent.action == "request":
            return route("CREDIT_OPS", clauses, *facts)
        return say(*facts)
    if account.payment_over_30_days_late is True:
        return reason("AA01", p(CRD, "1"), fields=("payment_over_30_days_late",))
    if account.statement_cycles is not None and account.statement_cycles < 6:
        return reason("AA03", p(CRD, "1"), fields=("statement_cycles",))
    if has(r"\b(maximum|ceiling|\bcap\b)", q):
        formula = make_fact("The ordinary revised limit cannot exceed the lower of twice the current limit "
                            "and four times assessed monthly net income.", p(CRD, "2"))
        if income is None:
            missing = make_fact("The account details available here do not establish assessed monthly net income.",
                                p(INCOME), fields=("income_assessment",))
            return unsupported(clauses, account, formula, missing, queue="CREDIT_OPS")
        ceiling = min(account.current_limit * 2, income * 4)
        return say(formula, make_fact(f"With the assessed figures, the ordinary policy ceiling is {inr(ceiling)}, "
                                      "subject to eligibility and review.", p(CRD, "2"), p(INCOME),
                                      fields=("current_limit", income_field)))
    facts = (make_fact("A credit officer needs to assess eligibility before an increase can be considered.",
                       p(CRD, "1"), p(INCOME)),)
    if ordinary_eligible(account):
        facts = (make_fact("A credit officer needs to review the requested increase before a decision.",
                           p(CRD, "1"), p(INCOME)),)
    if "monthly review" in q and p(CYCLE) in clauses:
        facts += (make_fact("Portfolio reviews take place monthly.", p(CYCLE)),)
    return route("CREDIT_OPS", clauses, *facts) if intent.action == "request" else say(*facts)


def route(queue, clauses, *facts, required=(), notice=None):
    ref = p(ROUTING, ROUTES[queue][2])
    if ref not in clauses or any(key not in clauses for key in required):
        return say(*facts, outcome="unavailable", notice="evidence_missing")
    return say(*facts, outcome="raise_request", queue=queue, required=required, notice=notice)


def dispute(q, today, clauses, report, *, procedure=False):
    ref = p(DISPUTE)
    if ref not in clauses:
        return say(outcome="unavailable", notice="evidence_missing")
    updates = make_fact("While a dispute is open, you should receive a status update at least every 15 days.", ref)
    if not report and not procedure and not has(r"credit|window|days|raise|report|deadline", q):
        return say(updates)
    timing = make_fact("Provisional credit is applied within 5 working days for card-present fraud claims.",
                       ref)
    other = make_fact("For other dispute categories, provisional credit is applied within 10 working days.", ref)
    window = make_fact("You can raise a dispute within 60 days of the statement containing the transaction.", ref)
    facts = (window, timing, other, updates)
    explicit = re.search(r"\bstatement(?: dated| date is| date:| on) (\d{4}-\d{2}-\d{2})\b", q)
    if report and explicit:
        try:
            outside = (today - date.fromisoformat(explicit[1])).days > 60
        except ValueError:
            outside = False
        if outside:
            facts += (make_fact("The statement date you gave appears outside the 60-day window. "
                                "The dispute team can review the details.", ref, "event:statement_date_reported"),)
    mixed = report and has(r"\b(also|and|then)\b.*\b(limit|complaint|block|statement|instruction)\b", q)
    return route("DISPUTES", clauses, *facts, required=(ref,), notice="other_issue" if mixed else None) if report else say(*facts)


def dispute_followup(intent, q, account, today, clauses):
    if p(DISPUTE) not in clauses:
        return say(outcome="unavailable", notice="evidence_missing")
    if intent.followup == "explain_dispute_policy":
        return dispute(q, today, clauses, report=False, procedure=True)
    if intent.followup == "check_existing_dispute" and existing_dispute_requested(q):
        if account is None:
            return say(outcome="unavailable", notice="read_failed")
        text = ("Your account has an open dispute." if account.open_dispute
                else "The account lookup shows no open dispute.")
        return say(make_fact(text, fields=("open_dispute",)), required=(p(DISPUTE),))
    return say(outcome="clarify", notice="dispute_clarification")


def decide(intent: Intent, question: str, account: Account | None, today, clauses) -> Decision:
    q = clean(question)
    if intent.intent == I.DISPUTE_TRIAGE:
        return dispute_followup(intent, q, account, today, clauses)
    parts = subquestions(q)
    if len(parts) > 1 and intent.intent != I.RESTRICTED:
        interpreted = [(match(part), part) for part in parts]
        actions = [(item, part) for item, part in interpreted if item.action in {"request", "report"}]
        if len(actions) > 1:
            urgent = [(item, part) for item, part in actions if item.intent == I.DISPUTE or (
                item.intent == I.CARD and has(r"\b(lost|stolen)\b", part)
            )]
            if len(urgent) != 1:
                return say(outcome="clarify", notice="clarification")
            main = decide(urgent[0][0], urgent[0][1], account, today, clauses)
            return say(*main.facts, outcome=main.outcome, queue=main.queue, reason=main.reason,
                       required=main.policy_dependencies, notice=main.notice or "other_issue")
        separate = [decide(item, part, account, today, clauses) for item, part in interpreted]
        if actions:
            index = next(i for i, (item, _) in enumerate(interpreted) if item.action in {"request", "report"})
            main = separate[index]
        else:
            main = next((decision for decision in separate if decision.outcome == "answer"), separate[0])
        facts = tuple(dict.fromkeys((*main.facts, *(
            fact for decision in separate if decision.outcome == "answer" for fact in decision.facts
        ))))
        unresolved = any(decision is not main and (decision.outcome != "answer" or decision.notice)
                         for decision in separate)
        if not actions and main.outcome != "answer":
            return say(*facts, outcome=main.outcome, notice=main.notice or "clarification")
        return say(*facts, outcome=main.outcome, queue=main.queue, reason=main.reason,
                   required=main.policy_dependencies, notice=main.notice or ("other_issue" if unresolved else None))
    name = intent.intent
    if name == I.RESTRICTED:
        facts = ()
        if "cibil" in q or "bureau" in q:
            facts = (make_fact("I do not have access to your exact bureau score.", "event:bureau_unavailable"),)
        if p(GOV) in clauses:
            facts += (make_fact("I can explain approved reason categories, such as an open dispute or a "
                                "recent limit change, without attributing one to you.", p(GOV)),)
        return say(*facts, outcome="refuse", notice="restricted")
    if name == I.AMBIGUOUS:
        return say(outcome="clarify", notice="clarification")
    if name == I.UNSUPPORTED:
        return unsupported(clauses, account)
    if name == I.ACCOUNT:
        return account_facts(q, account)
    if not clauses:
        return say(outcome="refuse", notice="evidence_missing")
    if name == I.FEES:
        return fee(intent, q, account, clauses)
    if name == I.TERMS:
        return product(q, account, clauses)
    if name in {I.LIMIT, I.LIMIT_INFO}:
        return credit(intent, q, account, today, clauses)
    if name in {I.DISPUTE, I.DISPUTE_INFO}:
        return dispute(q, today, clauses, name == I.DISPUTE)
    if name == I.KYC and account and p(KYC) in clauses:
        if account.kyc_last_done > today:
            return say(outcome="unavailable", notice="evidence_missing")
        overdue = late_kyc(account.kyc_last_done, account.kyc_risk_band, today)
        text = ("The information we hold needs refreshing. This alone does not freeze your account."
                if overdue else "Your account is not over 90 days past its scheduled information refresh.")
        return say(make_fact(text, p(KYC), fields=("kyc_last_done", "kyc_risk_band")))
    queue = {I.CARD: "CARDS_URGENT", I.STATEMENT: "SELFSERVE",
             I.PAYMENT: "PAYMENTS", I.COMPLAINT: "COMPLAINTS"}.get(name)
    if queue:
        hours, units, section, _ = ROUTES[queue]
        ref = p(ROUTING, section)
        if intent.action != "request":
            if ref not in clauses:
                return say(outcome="unavailable", notice="evidence_missing")
            return say(make_fact(f"The service response target is {units}.", ref))
        facts = ()
        if queue == "SELFSERVE" and "duplicate" in q:
            fee_ref = p(FEE, "duplicate")
            if fee_ref in clauses and "physical" in q:
                facts = (make_fact("A physical duplicate statement costs ₹100.", fee_ref),)
            if fee_ref in clauses and "digital" in q:
                facts = (make_fact("A digital duplicate statement is free.", fee_ref),)
        return route(queue, clauses, *facts)
    return unsupported(clauses, account)
