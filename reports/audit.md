# Specification and assessment audit

| Requirement | Verification |
|---|---|
| Brief Make and SPEC §§3–5 | One executable CLI and shared compiled LangGraph. Deterministic hybrid ran with 29 reviewed clause vectors in a temporary index. Normal no-key CLI used BM25 only. Account and service tools ran in one dispute turn and replay retained the receipt. Public JSON was revalidated by Pydantic. |
| Policy and evidence, §§5–8 | Reviewed corpus hashes and exact clause hashes gate both retrieval and claim release. The suite checks product-specific fees and rates, six-month precedence, conditional thin-file treatment, KYC and the conduct gap. The negative product-citation control, cross-turn source check and receipt-only fallback passed. |
| Brief Break and SPEC §§7–9 | Saved customer output for the quarantined draft, policy miss, read timeout and conflict. Tests cover stale index metadata, missing retrieval, malformed classifier responses, non-leaking provider error categories, failed insert, lost acknowledgment, wrong principal and concurrent replay. |
| Brief Deploy and SPEC §§9–10 | Seeds preserved and all 20 additions executed. The CI definition enforces the deterministic gate and provides a credential-gated manual live job. Versioned prompts, redacted traces, token availability and measured latency are included. The hosted CI workflow has not run in this workspace. |
| Brief Scale and SPEC §10 | Runbook covers caching, cost, streaming, concurrency, tenant filtering, release and benchmarking at 100×. No 100× performance results were measured. |
| Source integrity and SPEC §11 | Checked input SHA-256 hashes, seed order and original values, locked dependency sync and generated public schema. No Git checkout metadata was supplied, so the evaluation commit field is null. |

## Reconciliation of the supplied documents

The assessment asks for at least 15 additions. SPEC §9 defines 20, so the evaluation contains 32 cases. The briefing source supplied here is a PDF. SPEC also mentions a bundled DOCX, which was absent. The local reservation on limits follows the explicit six-month precedence in the reviewed credit policy. Three months’ repayment history alone does not establish a thin bureau file. Working-day targets use nominal 24-hour units only in adapter receipts.

## LLM planning and reply wording

The app now adds a Gemini tool proposal and a second, bounded reply-drafting stage. This extends the classifier-only model scope in SPEC §§3–4 while retaining its evidence and authorization controls. Model proposals can resolve a clear first-person dispute outside the local phrase matcher. Policy, customer verification, route selection, and SQLite execution stay in Python. Reply drafting receives only fixed claim-style labels. It can choose the order and reviewed placeholder wording, and Python verifies the result and fills in the factual values. No model text is released outside the reviewed forms.

[Live evaluation after the LLM changes](live/llm-driven/summary.md)

## Post-retrieval dispute planning

One bounded model decision runs after policy retrieval for uncertain charges and existing-dispute questions. The allowlist varies with the verified policy and the customer's request. The stage can choose clarification, a policy answer, or an authorised account read. Tests cover alternate next steps, timeouts, a missing clause, and rejected account and write proposals.

## Open verification and production limits

- The initial handoff lacked a Gemini key. Both provider smoke checks passed once the key was configured and the strict LangChain enum parser was corrected. The first live run exposed a policy-scope override. The regression and live rerun are recorded separately. [First live run](live/initial/summary.md) · [Latest live run](live/summary.md)
- EV-003 reaches the right decline and creates a human review. The catalogue lacks an approved reason for this conduct case. The seven-day deadline is captured for review. The synthetic ledger has no customer notification worker or regulatory SLA enforcement.
- The corpus is single-tenant and the question screen and privacy projection are vocabulary-based. Add independently reviewed adversarial text and multilingual/PII fixtures before connecting production accounts. Authentication, distributed isolation, retention, and real operations tooling remain integration work.
- Gemini Embedding 2 responses may omit token counts. The estimator leaves incomplete amounts unknown. Working-day SLAs need integration with a reviewed regional calendar.

## Panel walkthrough

Use 15 minutes for scope and a fee plus replay demo, 25 minutes for the four break cases and forged-citation control, 25 minutes for a regulated deployment design, 15 minutes for a live policy change and compatibility walkthrough, and 10 minutes for questions. To demonstrate a policy change, edit a temporary copy and run the integrity test, then show how a reviewed release updates the clause hashes and corresponding deterministic template together.

[Evaluation summary](summary.md) · [Break demonstrations](breaks.md) · [Operations](operations.md) · [CLI replay demonstration](cli-demo.md)
