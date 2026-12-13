# Grounded card service agent

[Watch the live demo (5:36)](demo/Card-Service-Agent-Live-Demo-Final.mp4) · [User manual (PDF)](demo/Card-Service-Agent-User-Manual.pdf)

## What I built

A Python CLI that answers card questions using reviewed policy and synthetic account records. It cites each factual claim, asks for clarification when needed, and can open a verified service referral. Gemini 3.1 Flash-Lite proposes the intent and tool and drafts approved wording. Python checks policy, identity, consent, and citations. LangGraph coordinates the workflow.

## Architecture and execution flow

```mermaid
flowchart LR
    CLI["PowerShell CLI"] --> Plan["LangGraph: validate and interpret"]
    Gemini["Gemini 3.1 Flash-Lite"] -.-> Plan
    Plan --> Search["Hybrid search: BM25 and Gemini Embedding 2"]
    Search --> Decide["Python: check policy and consent"]
    Decide -->|Read when needed| Read["Account tool"]
    Read -->|Verified record| Decide
    Decide -->|"Authorised referral"| Write["Request tool and SQLite"]
    Decide --> Gate["Validate claims and citations"]
    Write --> Gate
    Gate --> Draft["Optional Gemini wording"]
    Draft --> Output["Verified text or JSON"]
```

1. Validate the synthetic customer and interpret the request. Retrieve approved clauses with BM25 and dense search fused by reciprocal rank fusion.
2. Read the account when needed. For an ambiguous dispute, use the reviewed policy to limit the available follow-up choices. Apply deterministic rules before any write.
3. Verify the evidence and any confirmed receipt. Gemini can choose approved wording, and Python binds the original facts and citations before emitting text or JSON.

| Tool | Contract and usage |
| --- | --- |
| `get_account_state(customer_id)` | Reads the selected synthetic account. Validates the returned identity and retries a read once on timeout. |
| `raise_service_request(customer_id, category, summary)` | Opens a verified referral in SQLite after consent and routing checks. Replaying the same request key and question returns the original receipt. |

[Graph](src/card_agent/graph.py) · [Policy rules](src/card_agent/rules.py) · [Tool implementation](src/card_agent/tools.py) · [Evidence checks](src/card_agent/evidence.py)

## Design decisions, trade-offs, and limits

- **Bounded Gemini planning.** The model handles wording and intent variation. Application checks control policy decisions and writes. Unfamiliar phrasing can still lead to clarification or fallback.
- **Hybrid retrieval.** Keyword search helps with exact terms and dense search helps with paraphrases. Dense retrieval adds a provider call, so the agent can fall back to BM25 when the required clause still passes verification.
- **Local referrals and safe output.** SQLite provides transactional replay for a single synthetic tenant. The CLI streams progress and releases verified claims together. Real authentication, bank actions, distributed storage, and production-scale validation were outside the assessment scope.

With another day, I would have Model Risk approve the missing conduct-decline reason, verify the seven-day follow-up, and evaluate unfamiliar paraphrases. Run the live evaluation and inspect the retrieval ranks, fallbacks and errors in the local `reports/live/traces.jsonl`. [Break cases](reports/breaks.md) · [Operations and scale](reports/operations.md)

## Setup and run

From the project root, use Python 3.11–3.14. Run `uv sync --frozen --extra dev`, or create a local environment with the following PowerShell commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirement.txt
.\.venv\Scripts\Activate.ps1
```

With the environment active, ask a fixture question, list the automated tests, or run the deterministic gate.

```powershell
python -m card_agent.cli ask --customer CUST-2000 --question "Was my annual fee waived?" --as-of 2026-08-25 --stream
python -m pytest -v
python -m card_agent.cli evaluate --cases eval/extended.csv --as-of 2026-08-25 --profile deterministic
```

For live Gemini, set `GOOGLE_API_KEY` in your local `.env`, run `python -m card_agent.cli index` and `python -m card_agent.cli smoke`, then use `--profile live` to run the evaluation. Without a key, `ask` uses local intent rules and BM25.

**Verified baseline.** 82 tests passed. Both the deterministic and recorded live evaluations matched 32/32 behaviours and satisfied 31/32 full-compliance checks. EV-003 still needs an approved conduct-decline reason. [Evaluation results](reports/summary.md)
