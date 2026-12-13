import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class KeyReuse(Exception):
    pass


class UncertainCommit(Exception):
    pass


class Ledger:
    def __init__(self, path: Path):
        self.path = path

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        db = sqlite3.connect(self.path, timeout=0.8)
        try:
            db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    tenant TEXT NOT NULL, customer TEXT NOT NULL, request_key TEXT NOT NULL,
                    digest TEXT NOT NULL, request_id TEXT NOT NULL UNIQUE,
                    queue TEXT NOT NULL, summary TEXT NOT NULL, sla_hours INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (tenant, customer, request_key)
                )
            """)
        except BaseException:
            db.close()
            raise
        return db

    @staticmethod
    def lookup(db, scope, digest):
        row = db.execute(
            "SELECT digest, request_id, queue, sla_hours FROM tickets "
            "WHERE tenant=? AND customer=? AND request_key=?", scope
        ).fetchone()
        if row is None:
            return None
        if row[0] != digest:
            raise KeyReuse()
        return dict(zip(("request_id", "queue", "sla_hours"), row[1:], strict=True))

    def reconcile(self, scope, digest):
        with closing(self.connect()) as db:
            return self.lookup(db, scope, digest)

    def create(self, scope, digest, queue, summary, sla_hours, fault=None):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = self.lookup(db, scope, digest)
            if existing:
                return existing, True
            request_id = f"SR-{uuid4().hex.upper()}"
            db.execute(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*scope, digest, request_id, queue, summary, sla_hours, datetime.now(timezone.utc).isoformat()),
            )
            if fault:
                fault("before_commit")
            try:
                db.commit()
            except sqlite3.Error:
                raise UncertainCommit() from None
        if fault:
            fault("after_commit")
        return {"request_id": request_id, "queue": queue, "sla_hours": sla_hours}, False

    def count(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT count(*) FROM tickets").fetchone()[0]
