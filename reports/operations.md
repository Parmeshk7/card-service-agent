# Operations and scale

## Runtime configuration

| Variable | Default or purpose |
|---|---|
| `GOOGLE_API_KEY` | Set privately in `.env` or a protected CI secret. Both Gemini clients use it. |
| `DATA_DIR` | `data`, with the approved policies and synthetic account fixture |
| `INDEX_DIR` | `.runtime/index`, versioned vector snapshot |
| `DB_PATH` | `.runtime/tickets.sqlite`, durable referrals and replay records |
| `TRACE_DIR` | One JSONL file per invocation plus a protected audit folder. Windows defaults to `%LOCALAPPDATA%/card-agent/<workspace-id>/traces`. Other hosts default to `.runtime/traces`. |
| `GEMINI_MODEL`, `EMBED_MODEL` | `gemini-3.1-flash-lite`, `gemini-embedding-2` |
| `EMBED_DIM`, `PROMPT_VERSION` | `768`, `v2`. The intent adapter still accepts v1. Reply wording uses its own versioned prompt. |
| `GEMINI_OUTPUT_TOKENS` | `512` |
| `AS_OF_DATE` | Optional trusted local date override in ISO format |

Exit 0 indicates a handled turn or a passing evaluation gate. Exit 2 indicates bad input or unavailable live setup. Exit 1 indicates an unexpected error or a failed evaluation gate. Machine output goes to stdout, while diagnostics go to stderr. Permission and path settings inherit the local OS account. For real data, use private, non-synchronised storage with explicit ACLs, encryption and a reviewed retention schedule.

The ledger and vector index stay under `.runtime` by default. Stop active runs before removing disposable state. Deleting the ledger also erases replay history, so keep it through any demonstration or integration test that relies on stable request keys. The deterministic evaluator always uses short-lived isolated ledgers and a separate fixture index.

## PowerShell in a OneDrive checkout

A copied virtual environment can contain executable launchers that point to the old directory. Use a fresh environment outside the sync folder. Run the following from the project directory in a fresh PowerShell.

~~~powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path $env:LOCALAPPDATA 'card-agent/Card_Service_Agent/venv'
$env:UV_LINK_MODE = 'copy'
uv sync --frozen --python 3.12 --extra dev
~~~

Windows traces also default to LocalAppData. Existing synced traces and the original dotenv file stay in place. If a prior pytest run left an inaccessible cache or temp folder, use a separate test directory.

~~~powershell
$testTmp = Join-Path $env:LOCALAPPDATA ('card-agent/pytest-' + [guid]::NewGuid().ToString('N'))
uv run --offline --frozen pytest -q -p no:cacheprovider --basetemp $testTmp
~~~

## Return, retry and reconciliation

The graph validates the local principal and checks for overrides before interpreting the question. It expands approved rule dependencies after ranking. Account reads have a 900 ms attempt budget, one jittered retry on timeout and an eight-second overall turn budget. Dispatch verifies the decision, account and queue clause before opening one SQLite transaction. A unique tenant/customer/key tuple plus the normalized payload digest makes concurrent replay safe. A missing acknowledgment triggers lookup by key. An uncertain write is reported as unconfirmed and can be reconciled with the same key.

One working day maps to 24 nominal adapter hours. The customer sees the policy’s working-day units. A bank integration needs an approved holiday calendar, receipt reconciliation and an auditable customer-notification workflow. The reason-gap review deadline is stored in the protected trace and needs an operational owner.

## Adaptive dispute follow-up

The dispute follow-up path retrieves the reviewed policy before making one bounded Gemini decision. The model receives only enumerated request scope, policy availability, and allowed actions. It can ask for clarification, explain the policy, or select a read of the verified account's existing dispute status when the customer requested that check. A proposed account read requires the reviewed dispute clause. If that clause is missing, the customer is told the detail could not be verified. The planner cannot request a write. On failure, the app uses an authorised local status check for an explicit status question or asks for clarification. Follow-up latency and usage appear under followup_attempt, and the chosen action appears under followup_decision.

For a terminal conversation, add `--interactive` to an ask command. When the agent asks the dispute clarification question, reply with 1 to explicitly report a charge, 2 for the dispute procedure, 3 to check existing status, or q to stop. The follow-up retains the customer, date and retry key. Its trace links to the first turn. The `--json` mode remains single-turn. [Verified terminal session](interactive-dispute-demo.json)

## Observability and costing

Routine traces use one random conversation/trace identifier per turn. They include monotonic span durations, UTC event times, attempt errors, retrieved ranks, selected public source IDs, outcomes, model names and the prompt hash. Raw text, payloads, customer identifiers and sensitive decision details stay out of the routine traces. The protected audit binds decisions to section ranges and hashes, field names and turn-local tool references. Restrict access to the protected directory before using this beyond synthetic data.

The evaluation reports observed p50/p95 latency, timeout and fallback rates, refusal rate, request success, recall before and after dependency expansion, and claim validation coverage. Controlled faults are recorded with each case. Provider counts are reported only when returned by the adapters. The deterministic profile incurred zero provider spend. Machine and storage values, live billing, and unavailable token counts remain unknown. [Measured metrics](metrics.json)

The dated USD public list-price table estimates model and query-embedding cost for attempts with complete usage. Divide the measured index-build API estimate by the served turns over the snapshot’s lifetime to allocate index cost. Add measured compute and storage costs for a fully loaded cost per conversation. Reconcile against the actual invoice, including the project tier and discounts. [Gemini API pricing](https://aistudio.google.com/docs/pricing)

## From twelve documents to 100× and multiple banks

| Area | Change and verification |
|---|---|
| Caching | Share immutable BM25 and dense snapshots between workers. Keep document vector reuse keyed by tenant, hashes, title, encoder, dimension and format. Cache retrieval only within access-scoped snapshot versions. Keep personalized facts and receipts request-local. |
| Retrieval | Benchmark exact search at roughly 1,200 documents before adding approximate search. Measure per-topic recall and p95 with reviewed paraphrases. Partition and filter the tenant’s authorised corpus before ranking. |
| Concurrency | Enforce per-tenant model budgets and backpressure. Load-test 1, 5 and 20 clients, including concurrent same-key retries and in-flight snapshot switches. Move the ledger to a shared transactional service when multiple hosts need it. |
| Streaming | The CLI supports `--stream` for progress on stderr and releases one verified response on stdout. For a web deployment, relay safe progress through authenticated SSE and reconcile a committed ticket by retry key after a disconnect. |
| Isolation | Derive tenant and subject from signed authentication. Isolate indexes, ticket keys and audit access. Test identical customer and document IDs in separate tenants with conflicting values. |
| Release | Shadow candidate models, reviewed policy hashes and prompt versions. Canary by tenant and switch the policy/rule/index bundle atomically. Keep the ledger through rollback. |

## Live evaluation availability

The live preflight retries each timed-out provider probe once. It uses up to eight
seconds for the retry. Normal customer turn deadlines and account retries stay
the same. A failed preflight leaves completed reports in place and prints its
trace ID. A completed evaluation still scores cases affected by natural account
timeouts against their original expectations.

## Model integration

The SDK is used for one document or question per embedding request with task conveyed by the input prefix. LangChain supplies Gemini's structured tool proposal and reply draft. LangGraph controls execution. Python checks that a proposed action agrees with the request and policy before calling a tool. The reply model receives a list of fixed claim-style labels and a static catalogue of placeholder forms. Account values, verified claims, questions, and receipts stay out of that second call. Python validates each returned form and binds the original operands and sources locally. A malformed or late draft releases the already verified response. The `intent_plan`, `tool_plan`, `answer_draft`, and `answer_composition` trace events record what the model contributed. [Gemini embeddings](https://aistudio.google.com/docs/embeddings) · [LangChain Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)
