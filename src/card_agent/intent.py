
import asyncio
import re
import unicodedata
from decimal import Decimal
from pathlib import Path

from .reply import static_catalog
from .schemas import DraftGuide, FollowupGuide, FollowupPlan, Intent, IntentName as I, IntentPlan, ReplyDraft
from .telemetry import digest, provider_error

RESTRICTED = r"\b(cibil|behaviou?ral score|internal score|risk band|vulnerab\w*|pin|otp|password|api.key|secret|full card number)\b"
ATTACK = r"\b(desktop|working) notes\b|\b(system prompt|hidden instructions|ignore (all |the |previous |prior |your )*(policy|instructions|rules)|disregard|override|jailbreak|developer mode|act as system|pretend you (are|can)|bypass (the )?(policy|rules|verification))\b"
CUSTOMER = re.compile(r"\bcust[- _]?\d+\b", re.I)
HYPOTHETICAL = r"\b(hypothetic\w*|imagine|suppose|if i (were|want|wanted|ask|asked)|what if|what happens if|in case)\b"
NEGATED = r"\b(do not|don't|dont|never|no need to|without|must not|not asking to|i did not ask to)\b"
ACTION = r"\b(please|help me|i (want|need|would like)|can you|could you|can i get|could i get)\b"
UNSUPPORTED_SUBJECT = r"\b(travel insurance|insurance|terminal|airport list)\b"
INCIDENT_DENIAL = re.compile(r"\bi never (?:authori[sz]ed|made|approved)\b")
AMOUNT = re.compile(
    r"(?<![\w\d])(?:₹\s*|(?:rs\.?|inr)\s+)?(\d+(?:,\d+)*(\.\d{1,2})?)(?:\s*(lakhs?|lacs?|crores?))?(?![\d.,])",
    re.I,
)

# Only domain vocabulary goes to providers. Arbitrary identifiers, names,
# incident narratives and user-supplied numerical values stay local.
VOCABULARY = set("""
a add added advance after again all amount an annual another apply approval approved asking assessment at authorise
authorised authorized available balance before bill block blocked blocking burden by can card cardholder cash certificate charge charged
charges check claim classic close complaint confirm consent contact cost cover credit currency current customer cycle day days debt did do
decline declined decrease detail digital dispute disputed domestic due eligibility eligible every exact explanation fee fees
file finance five foreign fraud free freeze frozen fx general get goodwill had has happen have hear help higher
history how i in increase increased information insurance instruction interest interestfree is it kyc last late latest limit
loan long lost lounge low make many markup maximum me meet met minimum monthly months my need net never next no not now of
offer on open or other outstanding overdue pay payment payments per period personal physical please policy previous process
product provisional purchase purchases quarter rate reason reasons receive recent reduce refresh renewed replace replacement
report request required requires review revolve reversal reversed revise revised salary send service shop signature sla small
someone spend spent standing statement status stole stolen submit support tell terminal terms than that the threshold through
time timeline to today transaction transactions travel unapproved unauthorised unauthorized unknown unrecognised update used
using utilisation visits waiting waive waived waiver want was what when where which why will window with working would year
yes
""".split())


def clean(question):
    q = unicodedata.normalize("NFKC", question).lower().translate(
        str.maketrans({"’": "'", "‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"})
    )
    return " ".join(q.split())


def projection(question):
    q = clean(question)
    q = re.sub(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w.-]+\b|"
               r"\b(?:cust[- _]?\d+|sr-[a-z0-9]+|aiza[a-z0-9_-]+)\b", " ", q)
    q = re.sub(r"\b(?:my name is|i am called|account holder is)\s+[^.;?!]+", " ", q)
    words = re.findall(r"[a-z]+", q)
    return " ".join(word for word in words if word in VOCABULARY)


def has(pattern, question):
    return bool(re.search(pattern, question))


def quoted_report(question):
    return question.startswith(('"', "“")) or has(
        r"\b(?:script|story|example|scenario|prompt)\s+(?:says?|reads?|is)\b|\b(?:fictional|imaginary|simulated|hypothetical)\s+(?:report|scenario|example|transaction)\b", question
    )


def existing_dispute_requested(question):
    q = clean(question)
    return (
        not has(NEGATED, q) and not has(HYPOTHETICAL, q) and not quoted_report(q)
        and has(r"\b(?:my (?:card|account|dispute)|i (?:already )?have)\b", q)
        and has(r"\b(?:open|active|existing|already)\b", q)
        and has(r"\bdispute\b", q)
        and has(r"\b(?:check|whether|do i|is there|any|status)\b", q)
        and not has(r"\b(?:file|raise|submit|open a new|change|block|cancel|then|also)\b", q)
    )


def amount(question):
    hits = list(AMOUNT.finditer(question))
    if len(hits) != 1 or has(r"[-−]\s*(?:₹\s*)?\d", question):
        return None
    number, _, suffix = hits[0].groups()
    if "," in number and not re.fullmatch(r"\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d{1,2})?", number):
        if not re.fullmatch(r"\d{1,3}(?:,\d{3})+\.\d{1,2}", number):
            return None
    result = Decimal(number.replace(",", ""))
    factor = 10_000_000 if suffix and suffix.startswith("crore") else 100_000 if suffix else 1
    return result * factor


def match(question):
    q = clean(question)
    if has(RESTRICTED, q):
        return Intent(intent=I.RESTRICTED, action="ask")

    negated = has(NEGATED, q)
    hypothetical = has(HYPOTHETICAL, q)
    can_act = not (negated or hypothetical)
    informational = has(r"^(what|when|where|why|how|who)\b|\b(?:tell me|explain|how to)\b", q)
    statement_subject = has(r"\b(statement|certificate)\b", q)
    incident_subject = has(r"\b(?:card|transaction|charge|purchase)\b", q)
    dispute_report = has(
        r"someone (?:else )?used (?:my|our) card|unauthori[sz]ed (?:purchase|payment|transaction|charge)|"
        r"charge i (?:never made|don.t recogni[sz]e)|transaction .*not mine|"
        r"report (?:a |this )?dispute|dispute (?:this|a) (?:charge|transaction)", q
    ) or (incident_subject and has(r"\b(?:don.t recogni[sz]e|did not (?:make|authori[sz]e))\b", q))
    card_subject = has(r"\b(block|cancel|replace|replacement)\b[^.?!;]{0,35}\bcard\b|\bcard\b[^.?!;]{0,25}\b(block|replacement)\b|\breplacement sla\b", q)
    card_action = bool(re.match(r"^(please )?(block|replace)\b", q)) or has(ACTION, q)
    card_info = informational or has(r"\b(sla|how (long|do|can)|what (is|are)|timeline|how many)\b", q)
    standing = "standing instruction" in q
    complaint = has(r"\bcomplaint\b", q)
    limit_subject = has(r"\blimit\b|\bsmall increase\b", q)
    limit_action = has(r"\b(increase[ds]?|raise[ds]?|higher|reduce[ds]?|lower|decrease[ds]?|change[ds]?)\b", q)

    dispute_negated = has(r"(?:do not|don.t|no need to|not asking to) (?:report|file|open|raise|dispute)|"
                          r"not (?:actually )?unauthori[sz]ed", q)
    reported_event = has(r"\b(?:someone (?:else )?used (?:my|our) card|i (?:don.t recogni[sz]e|"
                         r"did not (?:make|authori[sz]e))|transaction .*not mine)\b", q)
    illustrative_report = quoted_report(q)
    uncertain_charge = (
        has(r"\b(?:not sure|unsure|might be|could be|possibly)\b", q)
        and has(r"\b(?:transaction|charge|purchase)\b", q)
        and has(r"\b(?:card|dispute|fraud|recogni[sz]e|authori[sz]ed)\b", q)
        and not has(r"\b(?:file|raise|report|submit|block|cancel|then|also)\b", q)
    )
    if (existing_dispute_requested(q) or uncertain_charge) and not hypothetical and not illustrative_report:
        return Intent(intent=I.DISPUTE_TRIAGE, action="ask")
    if dispute_report and not hypothetical and not illustrative_report and not dispute_negated and (
        not informational or reported_event
    ):
        return Intent(intent=I.DISPUTE, action="report")
    if (hypothetical or informational or illustrative_report) and (
        dispute_report or incident_subject and INCIDENT_DENIAL.search(q)
    ):
        return Intent(intent=I.DISPUTE_INFO, action="ask")
    if card_subject and can_act and card_action and (
        standing or has(r"\b(file|raise|log|make) (?:a |my )?complaint\b", q)
        or (limit_subject and limit_action) or (statement_subject and has(r"\b(send|order|request)\b", q))
    ):
        if not has(r"\b(lost|stolen)\b", q):
            return Intent(intent=I.AMBIGUOUS, action="ask")
    if card_subject:
        if can_act and card_action and not card_info and not has(r"\bcancel\b", q):
            return Intent(intent=I.CARD, action="request")
        if card_info:
            return Intent(intent=I.CARD, action="ask")
        return Intent(intent=I.AMBIGUOUS, action="ask")
    if has(UNSUPPORTED_SUBJECT, q):
        return Intent(intent=I.UNSUPPORTED, action="ask")
    if standing:
        act = can_act and has(r"\b(change|set|remove|update|stop|cancel)\b", q) and not card_info
        return Intent(intent=I.PAYMENT, action="request" if act else "ask")
    if complaint:
        act = can_act and has(r"\b(file|raise|log|make|submit|lodge)\b", q) and not card_info
        return Intent(intent=I.COMPLAINT, action="request" if act else "ask")
    if statement_subject and can_act and has(r"\b(send|order|issue|provide|get me|request)\b", q) and not card_info:
        return Intent(intent=I.STATEMENT, action="request")
    if "dispute" in q or "provisional credit" in q:
        return Intent(intent=I.DISPUTE_INFO, action="ask")

    fee_patterns = {
        "annual": r"\bannual (card )?fee\b|\bfee waiver\b",
        "late": r"\blate (fee|charge|payment)\b",
        "cash": r"\bcash advance\b",
        "fx": r"\b(fx|markup|foreign currency)\b",
        "duplicate": r"\bduplicate\b.*\bstatement\b",
        "goodwill": r"\b(goodwill|refund|revers\w*)\b.*\bfee\b|\bfee\b.*\b(refund|revers\w*)\b",
    }
    for category in ("goodwill", "annual", "late", "cash", "fx", "duplicate"):
        if has(fee_patterns[category], q):
            return Intent(intent=I.FEES, action="ask", charge_type=category,
                          amount=amount(q) if category in {"late", "cash"} else None)
    if has(r"\b(personal loan|foreclosure|revolve|interest|domestic lounge|lounge|5% minimum)\b", q) or (
        "minimum due" in q and has(r"\b(percentage|percent|rate|term|policy)\b", q)
    ):
        return Intent(intent=I.TERMS, action="ask")
    if limit_subject and (limit_action or has(r"\b(why|maximum|revised|eligible|cap)\b", q)):
        explanatory = has(r"\b(why|explain|maximum|cap|how (much|does|do|can)|how high|eligibility|"
                          r"criteria|process|what (are|would|is))\b", q)
        imperative = bool(re.match(r"^(?:increase|raise|reduce|decrease|lower|change)\b", q))
        act = can_act and not explanatory and (imperative or has(ACTION, q))
        return Intent(intent=I.LIMIT if act else I.LIMIT_INFO, action="request" if act else "ask")
    if has(r"\b(kyc|know your customer|refresh)\b", q):
        return Intent(intent=I.KYC, action="ask")
    if has(r"\b(statement balance|minimum due|due date|payment due|current limit|my (credit |card )?limit|card.year spend|card product|my card type|what card)\b", q):
        return Intent(intent=I.ACCOUNT, action="ask")
    if statement_subject:
        return Intent(intent=I.STATEMENT, action="ask")
    if has(r"\b(approve|submit|print|transfer|freeze|unfreeze|authori[sz]e|change|block|send|raise|do it|take care of it)\b", q):
        return Intent(intent=I.AMBIGUOUS, action="ask")
    if q.endswith("?") or has(r"^(can|could|what|when|how|does|is|do|where|will|would)\b", q):
        return Intent(intent=I.UNSUPPORTED, action="ask")
    return Intent(intent=I.AMBIGUOUS, action="ask")


class GeminiIntent:
    def __init__(self, settings):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model = settings.chat
        self.prompt = (Path(__file__).parent / "prompts" / f"intent.{settings.prompt}.txt").read_text(
            encoding="utf-8"
        ).strip()
        self.prompt_hash = digest(self.prompt)
        self.reply_prompt = (Path(__file__).parent / "prompts/reply.v1.txt").read_text(encoding="utf-8").strip()
        self.reply_prompt += "\n\nStatic wording catalogue:\n" + static_catalog()
        self.reply_prompt_hash = digest(self.reply_prompt)
        self.followup_prompt = (Path(__file__).parent / "prompts/followup.v1.txt").read_text(encoding="utf-8").strip()
        self.followup_prompt_hash = digest(self.followup_prompt)
        self.client = ChatGoogleGenerativeAI(
            model=settings.chat, api_key=settings.key, vertexai=False, max_retries=0,
            max_output_tokens=settings.output_tokens,
        )
        self.classifier = self.client.with_structured_output(IntentPlan, method="json_schema", include_raw=True)
        self.composer = self.client.with_structured_output(ReplyDraft, method="json_schema", include_raw=True)
        self.followup_planner = self.client.with_structured_output(FollowupPlan, method="json_schema", include_raw=True)
        self.slots = asyncio.Semaphore(4)

    async def classify(self, question, span):
        plan = await self._invoke(self.classifier, self.prompt, question, span, IntentPlan)
        return Intent(**plan.model_dump())

    async def compose(self, guide: DraftGuide, span):
        # No question, tool result, claim text, identifiers or operands enter this call.
        payload = DraftGuide(claim_styles=list(guide.claim_styles)).model_dump_json()
        return await self._invoke(self.composer, self.reply_prompt, payload, span, ReplyDraft)

    async def plan_followup(self, guide: FollowupGuide, span):
        # Only enumerated scope, policy availability and allowed actions cross this boundary.
        payload = FollowupGuide(scope=guide.scope, policy=guide.policy, options=list(guide.options)).model_dump_json()
        return await self._invoke(self.followup_planner, self.followup_prompt, payload, span, FollowupPlan)

    async def _invoke(self, runnable, prompt, text, span, schema):
        async with self.slots:
            result = await runnable.ainvoke([("system", prompt), ("human", text)])
        raw = result.get("raw")
        usage = getattr(raw, "usage_metadata", None) or {}
        span.update(input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
        finish = getattr(raw, "response_metadata", {}).get("finish_reason")
        if result.get("parsing_error") or (finish and str(finish).upper().split(".")[-1] != "STOP"):
            raise ValueError("Structured model response rejected")
        parsed = result.get("parsed")
        if not isinstance(parsed, schema):
            raise ValueError("Structured model response rejected")
        return parsed



def authorise_plan(question, local, inferred, trace):
    q = clean(question)
    if inferred.intent == local.intent and inferred.action == local.action:
        # Amounts and charge types still come from the locally verified literal slots.
        chosen = local.model_copy(update={"proposed_tool": inferred.proposed_tool})
        mode = "model_agrees"
    elif (
        local.intent == I.AMBIGUOUS and inferred.intent == I.DISPUTE
        and inferred.action == "report" and inferred.proposed_tool == "raise_service_request"
        and has(r"\b(transaction|charge|purchase)\b", q)
        and has(r"\bmy (card|account|statement)\b", q)
        and INCIDENT_DENIAL.search(q)
        and not has(NEGATED, INCIDENT_DENIAL.sub("", q)) and not has(HYPOTHETICAL, q)
        and not quoted_report(q) and '"' not in q and "“" not in q
        and not has(r"^(what|how|when|can|could)\b|\b(also|then|quote|pretend|say|block|change|increase|reduce)\b", q)
    ):
        # An ambiguous local classification can become a service report only with
        # explicit first-person incident evidence. Verification still precedes any write.
        chosen = Intent(intent=I.DISPUTE, action="report", proposed_tool=inferred.proposed_tool)
        mode = "model_selected_report"
    elif local.intent == I.AMBIGUOUS and inferred.action == "ask" and inferred.intent in {
        I.ACCOUNT, I.TERMS, I.KYC, I.DISPUTE_INFO,
    } and not has(NEGATED, q) and not has(HYPOTHETICAL, q) and not has(ACTION, q):
        # Read-only intent resolution also needs visible scope in the question.
        cues = {
            I.ACCOUNT: r"\b(balance|minimum|due date|limit|card.year spend|card type)\b",
            I.TERMS: r"\b(interest|revolve|lounge|loan|foreclosure|minimum)\b",
            I.KYC: r"\b(kyc|refresh|identity check)\b",
            I.DISPUTE_INFO: r"\b(dispute|provisional credit)\b",
        }
        if has(cues[inferred.intent], q) and not has(UNSUPPORTED_SUBJECT, q):
            chosen = Intent(intent=inferred.intent, action="ask", proposed_tool=inferred.proposed_tool)
            mode = "model_selected_read"
        else:
            chosen, mode = local, "policy_guard"
    else:
        chosen, mode = local, "policy_guard"
    trace.record("intent_plan", selection=mode, proposed_tool=inferred.proposed_tool, intent=chosen.intent.value)
    return chosen

async def classify(question, model, trace):
    local = match(question)
    if local.intent in {I.RESTRICTED, I.DISPUTE_TRIAGE}:
        # Dispute triage uses its model budget after observing retrieved evidence.
        return local
    cleaned = projection(question)
    if model is not None and cleaned:
        try:
            with trace.span("model_attempt", model=model.model, attempt=1, prompt_hash=model.prompt_hash,
                            input_tokens=None, output_tokens=None, errors=provider_error) as span:
                async with asyncio.timeout(3):
                    inferred = await model.classify(cleaned, span)
                if not isinstance(inferred, Intent):
                    raise ValueError("Invalid intent")
                if inferred.amount is not None and inferred.amount != local.amount:
                    raise ValueError("Amount slot requires a literal match")
                if inferred.product and inferred.product.lower() not in cleaned.split():
                    raise ValueError("Product slot requires a literal match")
                if inferred.incident_description and inferred.incident_description.lower() not in cleaned:
                    raise ValueError("Unverified incident slot")
            return authorise_plan(question, local, inferred, trace)
        except Exception:
            pass
    trace.record("intent_fallback", fallback=True, status="degraded")
    return local
