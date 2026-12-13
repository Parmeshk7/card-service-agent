
import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from .config import Settings
from .graph import Agent, InvalidInput
from .intent import GeminiIntent, I
from .ledger import Ledger
from .render import human
from .retrieval import GeminiEmbeddings, Retriever, build_index, ingest, read_vectors
from .schemas import Response
from .telemetry import Trace, provider_error


class SetupError(Exception):
    pass


def parser():
    cli = argparse.ArgumentParser(description="Grounded synthetic card service agent")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Build the approved Gemini embedding index")
    commands.add_parser("smoke", help="Verify both live Gemini adapters")
    commands.add_parser("schema", help="Print the public response JSON Schema")
    ask = commands.add_parser("ask")
    ask.add_argument("--customer", required=True)
    ask.add_argument("--question", required=True)
    ask.add_argument("--key")
    output_mode = ask.add_mutually_exclusive_group()
    output_mode.add_argument("--json", action="store_true")
    output_mode.add_argument("--interactive", action="store_true", help="Continue an ambiguous dispute in this terminal")
    ask.add_argument("--stream", action="store_true", help="Stream progress to stderr before the final response")
    ask.add_argument("--as-of", type=date.fromisoformat)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--cases", default="eval/extended.csv", type=Path)
    evaluate.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 8, 25))
    evaluate.add_argument("--profile", choices=("deterministic", "live"), required=True)
    evaluate.add_argument("--reports", type=Path)
    return cli


async def smoke_probe(call, text, trace, node, timeouts, **details):
    for attempt, timeout in enumerate(timeouts, 1):
        try:
            with trace.span(node, errors=provider_error, attempt=attempt, timeout_s=timeout, **details) as span:
                async with asyncio.timeout(timeout):
                    return await call(text, span)
        except TimeoutError:
            if attempt == len(timeouts):
                raise
            await asyncio.sleep(0.2)


async def smoke(settings, model, embedder, trace):
    import numpy as np

    try:
        found = await smoke_probe(model.classify, "what is my statement balance", trace, "model_attempt",
                                  (3, 8), model=model.model, prompt_hash=model.prompt_hash,
                                  input_tokens=None, output_tokens=None)
        if found.intent != I.ACCOUNT or found.action != "ask":
            raise ValueError("Unexpected intent")
    except Exception as exc:
        raise SetupError(f"Gemini intent smoke failed ({provider_error(exc)}).") from None
    corpus = ingest(settings.data / "policy_corpus")
    clauses = {c.key: c for c in corpus.clauses}
    try:
        texts = [clauses["POL-FEE-007#fx"].embedding_text,
                 clauses["POL-SVC-006#statement"].embedding_text,
                 "task: question answering | query: What is the foreign currency markup?"]
        vectors = []
        for text in texts:
            vector = await smoke_probe(embedder.embed, text, trace, "smoke_embedding", (6, 8),
                                       model=settings.embed, input_tokens=None)
            vectors.append(vector)
        fx, other, query = vectors
        if any(v.shape != (settings.dim,) or not np.isclose(np.linalg.norm(v), 1) for v in vectors):
            raise ValueError("Invalid vectors")
        if not query @ fx > query @ other:
            raise ValueError("Unexpected nearest clause")
    except Exception as exc:
        raise SetupError(f"Gemini embedding smoke failed ({provider_error(exc)}).") from None


def print_progress(message):
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass


DISPUTE_REPLIES = {
    "1": ("Report an unauthorised charge and open a dispute ticket",
          "Please report a dispute for a transaction I did not authorise on my card.", None),
    "2": ("Explain how to report a dispute", "What is the deadline to report a card dispute?", None),
    "3": ("Check for an existing dispute",
          "Can you check whether I already have an open dispute on my account?", "check_existing_dispute"),
}


def read_dispute_reply():
    for choice, (label, _, _) in DISPUTE_REPLIES.items():
        print(f"{choice}. {label}")
    print("q. End this request", flush=True)
    for _ in range(3):
        try:
            choice = input("Reply with 1, 2, 3 or q: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice in {"", "q"}:
            return None
        if choice in DISPUTE_REPLIES:
            return choice
        print("Please choose one of the options above.", flush=True)
    return None


async def run(args):
    settings = Settings.load()
    if args.command == "schema":
        print(json.dumps(Response.model_json_schema(), indent=2))
        return 0
    needs_key = args.command in {"index", "smoke"} or (
        args.command == "evaluate" and args.profile == "live")
    if needs_key and not settings.key:
        raise SetupError("Set GOOGLE_API_KEY in .env for live mode.")
    offline = args.command == "evaluate" and args.profile == "deterministic"
    embedder = GeminiEmbeddings(settings) if settings.key and not offline else None
    try:
        model = GeminiIntent(settings) if embedder and args.command != "index" else None
        corpus = ingest(settings.data / "policy_corpus")
        if args.command == "index":
            trace = Trace()
            try:
                await build_index(settings, corpus, embedder, trace)
            except Exception as exc:
                raise SetupError(f"Could not build the reviewed index ({provider_error(exc)}).") from None
            finally:
                trace.emit(settings.traces)
            print(f"Published {len(corpus.clauses)} approved vectors ({settings.dim} dimensions).")
            return 0
        vectors = read_vectors(settings, corpus) if embedder else None
        if args.command == "smoke" or needs_key:
            trace = Trace()
            try:
                await smoke(settings, model, embedder, trace)
            except SetupError as exc:
                suffix = " Live evaluation did not start." if args.command == "evaluate" else ""
                raise SetupError(f"{exc}{suffix} Trace {trace.id}.") from None
            finally:
                trace.emit(settings.traces)
            if args.command == "smoke":
                print("Both Gemini adapters passed the live smoke checks.")
                return 0
            if vectors is None:
                raise SetupError("A current live vector index is required. Run the index command first.")
        if args.command == "evaluate":
            from .evaluate import evaluate

            output = args.reports or Path("reports" if offline else "reports/live")
            return await evaluate(args.cases, args.as_of, args.profile, output, settings, corpus, model,
                                  embedder, vectors)
        if not settings.key:
            print("GOOGLE_API_KEY unavailable. Using deterministic intent fallback and BM25-only retrieval.",
                  file=sys.stderr)
        elif vectors is None:
            print("Current vector index unavailable. Using BM25-only retrieval.", file=sys.stderr)
        as_of = args.as_of or settings.today()
        agent = Agent(settings.data, Ledger(settings.db), settings.traces)
        turn_settings = {
            "customer": args.customer, "as_of": as_of, "retriever": Retriever(corpus, as_of, vectors, embedder),
            "model": model, "progress": print_progress if args.stream else None,
        }
        response = await agent.ask(question=args.question, key=args.key, **turn_settings)
        print(response.model_dump_json() if args.json else human(response), flush=True)
        if args.interactive and response.notice == "dispute_clarification":
            choice = read_dispute_reply()
            if choice is None:
                return 0
            _, question, customer_followup = DISPUTE_REPLIES[choice]
            trace = Trace()
            trace.record("interactive_followup", previous_trace_id=response.trace_id, choice=choice)
            resumed = await agent.ask(
                question=question, key=response.request_key, trace=trace,
                customer_followup=customer_followup, **turn_settings,
            )
            print(human(resumed), flush=True)
        return 0
    finally:
        if embedder:
            await embedder.close()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parser().parse_args()
    try:
        return asyncio.run(run(args))
    except SetupError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (ValidationError, InvalidInput, ValueError):
        print("Invalid invocation or configuration.", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Unexpected application error ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
