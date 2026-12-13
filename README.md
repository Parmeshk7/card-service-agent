# Grounded card service agent

[Watch the live demo (2:55)](demo/Card-Service-Agent-Live-Demo-Final.mp4) · [User manual (PDF)](demo/Card-Service-Agent-User-Manual.pdf)

## 1. What I built

I built a Python CLI that answers card questions from reviewed policy and synthetic account records. Gemini 3.1 Flash-Lite proposes an intent and tool and drafts wording from reviewed claim forms. LangGraph combines BM25 and Gemini Embedding 2 for retrieval. Python verifies consent, applies policy and fee rules, binds account values locally, and validates citations before release. The agent can refuse unsupported requests and open an SQLite service request. Replaying a request with the same key returns the original receipt. For ambiguous disputes, Gemini chooses a permitted follow-up after policy retrieval.

## 2. What I deliberately left out and why

I kept the interface local and used synthetic identity, account reads, and referrals. Real authentication, bank actions, and a web UI would need integration contracts and operational controls beyond the assessment. The CLI lets the panel reproduce the same graph through individual requests and batch evaluation.

## 3. What I would do with another day

I would have Model Risk review the missing conduct-decline reason and verify the seven-day follow-up workflow. I would also test live routing and retrieval against independently written paraphrases, particularly for ambiguous action requests and unsupported benefits.

## 4. What I would verify before trusting it

I would be cautious about live intent and retrieval on unfamiliar phrasing. Run the live evaluation and inspect `reports/live/traces.jsonl` for model fallbacks, retrieval ranks, and error events. The break demonstrations make failures reproducible. EV-003 exposes a known compliance gap in the approved reason catalogue. [Live results](reports/live/summary.md) · [Break demonstrations](reports/breaks.md)

## Run and verify

From the project directory, use Python 3.11–3.14. For a fresh setup, run `uv sync --frozen --extra dev`. For a pip setup in PowerShell, run `python -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirement.txt`. Activate `.venv` before running the commands below.

~~~powershell
python -m pytest -q
python -m card_agent.cli ask --customer CUST-2002 --question "Someone used my card at a shop I have never been to." --key demo-dispute-01
python -m card_agent.cli evaluate --cases eval/extended.csv --as-of 2026-08-25 --profile deterministic
~~~

Repeat the dispute command with the same key to verify replay. Add `--stream` to an `ask` command for live progress on stderr. Add `--interactive` to answer a dispute clarification in the same terminal. For live evaluation, set `GOOGLE_API_KEY` in `.env`, run `python -m card_agent.cli index` if a current index is needed, then repeat the evaluation command with `--profile live`.

**Verified baseline.** 82 tests passed. Both profiles matched 32/32 behaviours and reached 31/32 full compliance. [Deterministic results](reports/summary.md) · [Operations and scale](reports/operations.md) · [Specification audit](reports/audit.md)
