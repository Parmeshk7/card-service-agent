import asyncio
from time import perf_counter

from .intent import existing_dispute_requested
from .rules import DISPUTE, p
from .schemas import FollowupGuide, FollowupPlan
from .telemetry import provider_error


async def choose_dispute_followup(question, clauses, model, trace, *, customer_choice=None):
    if p(DISPUTE) not in clauses:
        status = "choice_blocked" if customer_choice is not None else "evidence_missing"
        trace.record("followup_decision", status=status, selected=None, options=[], policy="unavailable")
        return None

    status_requested = existing_dispute_requested(question)
    options = ["ask_clarification", "explain_dispute_policy"]
    if status_requested:
        options.append("check_existing_dispute")
    fallback = "check_existing_dispute" if "check_existing_dispute" in options else "ask_clarification"
    selected, status = fallback, "fallback"
    planner = getattr(model, "plan_followup", None)
    # Reserve room for the authorised account read and final verification.
    budget = min(3.5, 5.75 - (perf_counter() - trace.started))
    if customer_choice is not None:
        if customer_choice in options:
            selected, status = customer_choice, "customer_selected"
        else:
            selected, status = "ask_clarification", "choice_blocked"
    elif callable(planner) and budget >= 0.25:
        guide = FollowupGuide(
            scope="existing_dispute_question" if status_requested else "uncertain_charge",
            policy="verified",
            options=options,
        )
        try:
            with trace.span("followup_attempt", errors=provider_error, model=model.model, attempt=1,
                            prompt_hash=model.followup_prompt_hash, input_tokens=None, output_tokens=None) as usage:
                async with asyncio.timeout(budget):
                    proposal = await planner(guide, usage)
                if not isinstance(proposal, FollowupPlan) or proposal.action not in options:
                    raise ValueError("Follow-up action is outside the approved options")
            selected, status = proposal.action, "model_selected"
        except Exception:
            pass
    trace.record("followup_decision", status=status, selected=selected, options=options,
                 policy="verified")
    return selected
