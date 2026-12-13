import asyncio
import re
from dataclasses import dataclass
from time import perf_counter

from .schemas import Claim, ClaimStyle, DraftGuide, ReplyDraft, Response
from .telemetry import provider_error

MONEY = r"(?P<amount>₹[\d,]+(?:\.\d+)?)"
PRODUCT = r"(?P<product>Classic|Signature)"

# Only these static labels and placeholder forms can enter a model prompt.
FORMS: dict[ClaimStyle, tuple[str, ...]] = {
    "fixed": ("{claim}",),
    "card_year_spend": (
        "Your {product} card spend this card year is {amount}.",
        "This card year, you spent {amount} on your {product} card.",
    ),
    "waiver_threshold": (
        "The {product} annual fee waiver requires {amount} in card-year spend.",
        "To waive the {product} annual fee, the card-year spend threshold is {amount}.",
    ),
    "waiver_shortfall": (
        "Your spend is below the threshold by {amount}.",
        "You're {amount} below the waiver threshold.",
    ),
    "statement_balance": ("Your statement balance is {amount}.", "Your statement shows a balance of {amount}."),
    "minimum_due": ("Your billed minimum due is {amount}.", "On your statement, your billed minimum due is {amount}."),
    "foreign_markup": (
        "The foreign currency markup is {rate}.",
        "The foreign currency markup is {rate} on card transactions.",
    ),
}

PATTERNS: tuple[tuple[ClaimStyle, str], ...] = (
    ("card_year_spend", rf"Your {PRODUCT} card spend this card year is {MONEY}\."),
    ("waiver_threshold", rf"The {PRODUCT} annual fee waiver requires {MONEY} in card-year spend\."),
    ("waiver_shortfall", rf"Your spend is below the threshold by {MONEY}\."),
    ("statement_balance", rf"Your statement balance is {MONEY}\."),
    ("minimum_due", rf"Your billed minimum due is {MONEY}\."),
    ("foreign_markup", r"The foreign currency markup is (?P<rate>[\d.]+%)\."),
)


@dataclass(frozen=True)
class BoundClaim:
    style: ClaimStyle
    operands: dict[str, str]


def static_catalog():
    return "\n".join(f"{style}: {' | '.join(forms)}" for style, forms in FORMS.items())


def bind_claim(claim):
    for style, pattern in PATTERNS:
        matched = re.fullmatch(pattern, claim.text)
        if matched:
            return BoundClaim(style, matched.groupdict())
    return BoundClaim("fixed", {"claim": claim.text})


def apply_draft(response, draft, bound):
    refs = [line.ref for line in draft.claims]
    if sorted(refs) != list(range(1, len(response.claims) + 1)):
        raise ValueError("Draft must account for all verified claims exactly once")

    claims = []
    for line in draft.claims:
        index = line.ref - 1
        item = bound[index]
        if line.wording not in FORMS[item.style]:
            raise ValueError("Draft wording failed verification")
        claims.append(Claim(text=line.wording.format(**item.operands), sources=response.claims[index].sources))
    return Response.model_validate(response.model_dump() | {"claims": tuple(claims)})


async def draft_response(response, model, trace):
    if not callable(getattr(model, "compose", None)) or not 1 <= len(response.claims) <= 16:
        return response
    if response.outcome in {"decline_with_reason", "unavailable", "clarify"} or response.notice == "restricted":
        return response

    budget = min(3.0, 7.5 - (perf_counter() - trace.started))
    if budget < 0.25:
        trace.record("answer_composition", status="fallback", reason="deadline_budget")
        return response

    bound = [bind_claim(claim) for claim in response.claims]
    if len(bound) == 1 and bound[0].style == "fixed":
        return response
    guide = DraftGuide(claim_styles=[claim.style for claim in bound])
    try:
        with trace.span("answer_draft", errors=provider_error, model=model.model, attempt=1,
                        prompt_hash=model.reply_prompt_hash, input_tokens=None, output_tokens=None) as span:
            async with asyncio.timeout(budget):
                draft = await model.compose(guide, span)
            if not isinstance(draft, ReplyDraft):
                raise ValueError("Invalid reply draft")
            checked = apply_draft(response, draft, bound)
    except Exception:
        trace.record("answer_composition", status="fallback")
        return response

    wording_changes = sum(
        claim.text != response.claims[line.ref - 1].text
        for claim, line in zip(checked.claims, draft.claims, strict=True)
    )
    trace.record("answer_composition", status="applied", wording_changes=wording_changes)
    return checked
