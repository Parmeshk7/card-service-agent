import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


def default_trace_dir() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA") if os.name == "nt" else None
    if not local_app_data:
        return Path(".runtime/traces")
    workspace = os.path.normcase(str(Path.cwd().resolve()))
    workspace_id = sha256(workspace.encode("utf-8")).hexdigest()[:16]
    return Path(local_app_data) / "card-agent" / workspace_id / "traces"


@dataclass(frozen=True)
class Settings:
    data: Path = Path("data")
    index: Path = Path(".runtime/index")
    db: Path = Path(".runtime/tickets.sqlite")
    traces: Path = field(default_factory=default_trace_dir)
    key: str = field(default="", repr=False)
    chat: str = "gemini-3.1-flash-lite"
    embed: str = "gemini-embedding-2"
    dim: int = 768
    prompt: str = "v2"
    output_tokens: int = 512
    as_of: date | None = None

    @classmethod
    def load(cls):
        load_dotenv(".env", override=False)
        for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
            os.environ[name] = "false"
        for name in ("google_genai", "langchain_google_genai", "httpx", "httpcore", "httpx2", "httpcore2"):
            logging.getLogger(name).setLevel(logging.CRITICAL + 1)
        env = os.environ
        config = cls(
            data=Path(env.get("DATA_DIR") or "data"),
            index=Path(env.get("INDEX_DIR") or ".runtime/index"),
            db=Path(env.get("DB_PATH") or ".runtime/tickets.sqlite"),
            traces=Path(env["TRACE_DIR"]) if env.get("TRACE_DIR") else default_trace_dir(),
            key=env.get("GOOGLE_API_KEY", "").strip(),
            chat=env.get("GEMINI_MODEL") or "gemini-3.1-flash-lite",
            embed=env.get("EMBED_MODEL") or "gemini-embedding-2",
            dim=int(env.get("EMBED_DIM") or "768"),
            prompt=env.get("PROMPT_VERSION") or "v2",
            output_tokens=int(env.get("GEMINI_OUTPUT_TOKENS") or "512"),
            as_of=date.fromisoformat(env["AS_OF_DATE"]) if env.get("AS_OF_DATE") else None,
        )
        if config.dim != 768 or config.prompt not in {"v1", "v2"} or not 64 <= config.output_tokens <= 4096:
            raise ValueError("Unsupported dimension, prompt version or output token limit")
        return config

    def today(self):
        return self.as_of or datetime.now(ZoneInfo("Asia/Kolkata")).date()
