
import asyncio
import json
import os
import re
import tempfile
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

import numpy as np
from rank_bm25 import BM25Okapi

from .telemetry import digest, provider_error

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "policy_manifest.json").read_text(encoding="utf-8"))
FORMATTING = "qa-v1"
CHUNKER = "section-row-v1"
HEADER = re.compile(r"Document ID: (POL-[A-Z]+-\d+) \| Version ([\d.]+) \| Effective (\d{2})-([A-Za-z]{3})-(\d{4}) \| Owner: (.+)")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
TOKENS = re.compile(r"pol-[a-z]+-\d+|[0-9]+(?:[.,][0-9]+)*%?|[a-z]+")
FEE_ROWS = ("annual-classic", "annual-signature", "late-low", "late-high", "cash", "fx", "duplicate")
ROUTE_ROWS = ("card", "dispute", "statement", "credit", "payment", "complaint")


@dataclass(frozen=True)
class Clause:
    doc: str
    version: str
    title: str
    section: str
    owner: str
    effective: date
    start: int
    end: int
    text: str

    @property
    def id(self):
        return f"{self.doc}@{self.version}#{self.section}"

    @property
    def key(self):
        return f"{self.doc}#{self.section}"

    @property
    def hash(self):
        return digest(self.text)

    @property
    def embedding_text(self):
        return f"title: {self.title} {self.section} | text: {self.text}"


def split_clauses(doc, version, title, owner, effective, lines):
    def clause(section, start, stop, prefix=""):
        return Clause(doc, version, title, section, owner, effective, start + 1, stop,
                      prefix + "\n".join(lines[start:stop]).strip())

    if doc == "POL-FEE-007":
        table = [i for i, line in enumerate(lines) if line.startswith("|")]
        header = "\n".join(lines[i] for i in table[:2]) + "\n"
        for name, line in zip(FEE_ROWS, table[2:], strict=True):
            yield clause(name, line, line + 1, header)
        yield clause("goodwill", table[-1] + 2, len(lines))
    elif doc == "POL-SVC-006":
        rows = [i for i, line in enumerate(lines) if line.startswith("- ")]
        for name, line in zip(ROUTE_ROWS, rows, strict=True):
            yield clause(name, line, line + 1)
        yield clause("general", rows[-1] + 2, len(lines))
    elif headings := [i for i, line in enumerate(lines) if line.startswith("## ")]:
        for start, stop in zip(headings, [*headings[1:], len(lines)], strict=True):
            heading = lines[start][3:]
            section = heading.split(".", 1)[0] if heading[0].isdigit() else heading.lower().replace(" ", "-")
            yield clause(section, start, stop)
    else:
        yield clause("body", 3, len(lines))


@dataclass(frozen=True)
class Corpus:
    clauses: tuple[Clause, ...]
    issues: tuple[str, ...]

    @property
    def hash(self):
        return digest("\n".join(f"{c.id}:{c.hash}" for c in self.clauses))


def ingest(directory: Path) -> Corpus:
    present = defaultdict(list)
    issues = []
    for file in sorted(directory.glob("*.md")):
        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            issues.append("unreadable_policy:quarantined")
            continue
        lines = text.splitlines()
        id_match = re.search(r"Document ID: (POL-[A-Z]+-\d+)", text)
        doc = id_match[1] if id_match else file.name.split("_", 1)[0]
        present[doc].append((file, text, lines))

    clauses = []
    for doc, expected in sorted(MANIFEST.items()):
        files = present.pop(doc, [])
        if expected["status"] == "draft":
            issues.append(f"{doc}:quarantined")
            continue
        if len(files) != 1:
            issues.append(f"{doc}:missing_or_duplicate")
            continue
        file, text, lines = files[0]
        header = HEADER.fullmatch(lines[1]) if len(lines) >= 2 else None
        if (not header or not lines[0].startswith("# ") or file.name != expected["file"]
                or digest(text) != expected["hash"] or header[1] != doc):
            issues.append(f"{doc}:unreviewed")
            continue
        _, version, day, month, year, owner = header.groups()
        effective = date(int(year), MONTHS.index(month) + 1, int(day))
        reviewed = tuple(split_clauses(doc, version, lines[0][2:], owner, effective, lines))
        if {clause.section: clause.hash for clause in reviewed} != expected["clauses"]:
            issues.append(f"{doc}:clause_mismatch")
            continue
        clauses.extend(reviewed)
    if present:
        issues.append("unknown_policy:quarantined")
    return Corpus(tuple(sorted(clauses, key=lambda c: c.id)), tuple(issues))


def tokens(text):
    return TOKENS.findall(text.lower())


def unit(values, dim):
    vector = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if vector.shape != (dim,) or not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid embedding")
    return vector / norm


class GeminiEmbeddings:
    def __init__(self, settings):
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=settings.key, vertexai=False, http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1),
        ))
        self.async_client = self.client.aio
        self.model = settings.embed
        self.dim = settings.dim
        self.slots = asyncio.Semaphore(4)

    async def embed(self, text, telemetry):
        from google.genai import types

        async with self.slots:
            result = await self.async_client.models.embed_content(
                model=self.model, contents=text,
                config=types.EmbedContentConfig(output_dimensionality=self.dim),
            )
        usage = getattr(result, "usage_metadata", None)
        statistics = getattr(result.embeddings[0], "statistics", None) if result.embeddings else None
        telemetry["input_tokens"] = getattr(usage, "prompt_token_count", None)
        if telemetry["input_tokens"] is None:
            telemetry["input_tokens"] = getattr(statistics, "token_count", None)
        if not result.embeddings or len(result.embeddings) != 1:
            raise ValueError("Expected one embedding")
        return unit(result.embeddings[0].values, self.dim)

    async def close(self):
        await self.async_client.aclose()
        self.client.close()


def vector_key(clause):
    return digest(f"{clause.id}\n{clause.embedding_text}")


def vector_metadata(settings):
    return {"tenant": "synthetic", "model": settings.embed, "dim": settings.dim,
            "format": FORMATTING, "chunker": CHUNKER}


def read_snapshot(settings):
    try:
        with np.load(settings.index / "vectors.npz", allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            ids = archive["ids"].tolist()
            keys = archive["keys"].tolist()
            vectors = archive["vectors"]
            if any(metadata.get(k) != v for k, v in vector_metadata(settings).items()):
                return None
            if len(set(ids)) != len(ids) or len(ids) != len(keys) or vectors.shape != (len(ids), settings.dim):
                return None
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
                return None
            return metadata, list(zip(ids, keys, vectors, strict=True))
    except (OSError, ValueError, TypeError, KeyError, EOFError, AttributeError):
        return None


def read_vectors(settings, corpus):
    snapshot = read_snapshot(settings)
    if not snapshot or snapshot[0].get("corpus") != corpus.hash:
        return None
    rows = snapshot[1]
    if [(id_, key) for id_, key, _ in rows] != [(c.id, vector_key(c)) for c in corpus.clauses]:
        return None
    return MappingProxyType({id_: vector for id_, _, vector in rows})


async def build_index(settings, corpus, embedder, trace):
    if not corpus.clauses or any(issue != "POL-OPS-012:quarantined" for issue in corpus.issues):
        raise ValueError("Index build requires the complete reviewed corpus")
    snapshot = read_snapshot(settings)
    cached = {key: v for _, key, v in snapshot[1]} if snapshot else {}
    vectors = []
    for clause in corpus.clauses:
        key = vector_key(clause)
        attempt = {} if key in cached else {"attempt": 1}
        with trace.span("index_embedding", errors=provider_error, model=settings.embed,
                        input_tokens=None, cache="hit" if key in cached else "miss", **attempt) as span:
            if key in cached:
                vector = cached[key]
            else:
                async with asyncio.timeout(10):
                    vector = await embedder.embed(clause.embedding_text, span)
            vectors.append(unit(vector, settings.dim))

    settings.index.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=settings.index, suffix=".npz", delete=False) as handle:
        pending = Path(handle.name)
    try:
        np.savez_compressed(pending, metadata=json.dumps({**vector_metadata(settings), "corpus": corpus.hash}),
                            ids=[c.id for c in corpus.clauses], keys=[vector_key(c) for c in corpus.clauses],
                            vectors=np.stack(vectors))
        os.replace(pending, settings.index / "vectors.npz")
    finally:
        with suppress(FileNotFoundError):
            pending.unlink()


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk] += 1 / (60 + rank)
    return sorted(scores, key=lambda chunk: (-scores[chunk], chunk))[:6]


def rank(ids, scores, *, positive_only=False):
    pairs = [(id_, float(score)) for id_, score in zip(ids, scores, strict=True)
             if not positive_only or score > 0]
    return [id_ for id_, _ in sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:8]]


class Retriever:
    def __init__(self, corpus, as_of, vectors=None, embedder=None, bm25=True):
        self.clauses = MappingProxyType({c.key: c for c in corpus.clauses if c.effective <= as_of})
        self.issues = corpus.issues
        self.ids = [c.id for c in self.clauses.values()]
        self.bm25 = (BM25Okapi([tokens(f"{c.title} {c.text}") for c in self.clauses.values()])
                     if bm25 and self.ids else None)
        self.dense = np.stack([vectors[id_] for id_ in self.ids]) if vectors and self.ids else None
        self.embedder = embedder

    def lexical(self, query):
        return rank(self.ids, self.bm25.get_scores(tokens(query)), positive_only=True)

    async def search(self, query, documents, trace, *, dense_enabled=True, bm25_enabled=True):
        async def lexical():
            if self.bm25 is None or not bm25_enabled:
                return None
            try:
                with trace.span("bm25"):
                    return await asyncio.to_thread(self.lexical, query)
            except Exception:
                return None

        async def dense():
            if self.dense is None or self.embedder is None or not dense_enabled:
                return None
            try:
                with trace.span("query_embedding", errors=provider_error, model=self.embedder.model,
                                input_tokens=None, cache="miss", attempt=1) as span:
                    async with asyncio.timeout(2):
                        v = await self.embedder.embed(f"task: question answering | query: {query}", span)
                        return rank(self.ids, self.dense @ unit(v, self.dense.shape[1]))
            except Exception:
                return None

        bm, vec = await asyncio.gather(lexical(), dense())
        initial = fuse(bm or [], vec or [])
        by_id = {c.id: c for c in self.clauses.values()}
        expanded = {}
        if bm is not None or vec is not None:
            expanded = {c.key: c for c in self.clauses.values() if c.doc in documents}
            expanded.update({by_id[id_].key: by_id[id_] for id_ in initial})
        # Restricted conduct clause identifiers live in the protected audit only.
        public = lambda ids: [id_ for id_ in ids if not id_.startswith("POL-CON-004@")]
        trace.record("retrieval_result", bm25=public(bm or []), dense=public(vec or []),
                     initial=public(initial), expanded=public([c.id for c in expanded.values()]),
                     hybrid=bm is not None and vec is not None, issues=[
                         "draft_quarantined" if issue.endswith(":quarantined") else "policy_integrity_issue"
                         for issue in self.issues
                     ])
        trace.audit["initial_docs"] = sorted({by_id[id_].doc for id_ in initial})
        trace.audit["expanded_docs"] = sorted({c.doc for c in expanded.values()})
        trace.audit["quarantine"] = [issue for issue in self.issues if issue.endswith(":quarantined")]
        return MappingProxyType(expanded)
