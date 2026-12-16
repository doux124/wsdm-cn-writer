"""Local state (SQLite): spend ledger, posts already handled, notes submitted.

Only IDs, decisions, costs and our own note text are stored. No post text is persisted, so the
state file can be cached between GitHub Actions runs without keeping X content around. The one
exception (2026-12-15) is the triage cache: the model's one-line summary of a post's main claim and its
search queries, kept for at most `limits.triage_cache_hours` so a post deferred to a later run is not
triaged again, then purged.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS spend (
    ts REAL NOT NULL,
    day TEXT NOT NULL,
    month TEXT NOT NULL,
    run_id TEXT NOT NULL,
    category TEXT NOT NULL,
    usd REAL NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS spend_day ON spend(day, category);
CREATE TABLE IF NOT EXISTS posts (
    post_id TEXT PRIMARY KEY,
    first_seen REAL NOT NULL,
    last_ts REAL NOT NULL,
    stage TEXT,
    decision TEXT,
    reason TEXT,
    attempts INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS notes (
    note_id TEXT,
    post_id TEXT NOT NULL,
    ts REAL NOT NULL,
    day TEXT NOT NULL,
    test_mode INTEGER NOT NULL,
    dry_run INTEGER NOT NULL,
    text TEXT,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS notes_day ON notes(day, test_mode, dry_run);
CREATE TABLE IF NOT EXISTS triage_cache (
    post_id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    day TEXT NOT NULL,
    month TEXT NOT NULL,
    key TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, key)
);
"""


def utc_day(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime("%Y-%m-%d")


def utc_month(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime("%Y-%m")


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---- spend -------------------------------------------------------------------------------
    def add_spend(self, run_id: str, category: str, usd: float, detail: str = "") -> None:
        now = time.time()
        with self._lock:
            self.conn.execute(
                "INSERT INTO spend VALUES (?,?,?,?,?,?,?)",
                (now, utc_day(now), utc_month(now), run_id, category, float(usd), detail[:500]),
            )
            self.conn.commit()

    def spend_today(self, category: Optional[str] = None) -> float:
        q = "SELECT COALESCE(SUM(usd),0) FROM spend WHERE day=?"
        args: list = [utc_day()]
        if category:
            q += " AND category=?"
            args.append(category)
        with self._lock:
            return float(self.conn.execute(q, args).fetchone()[0])

    def spend_month(self) -> float:
        with self._lock:
            return float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(usd),0) FROM spend WHERE month=?", (utc_month(),)
                ).fetchone()[0]
            )

    def spend_run(self, run_id: str) -> float:
        with self._lock:
            return float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(usd),0) FROM spend WHERE run_id=?", (run_id,)
                ).fetchone()[0]
            )

    def spend_summary(self, day: Optional[str] = None) -> Dict[str, float]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT category, SUM(usd) FROM spend WHERE day=? GROUP BY category", (day or utc_day(),)
            ).fetchall()
        return {k: round(v, 4) for k, v in rows}

    def spend_total(self, category: str) -> float:
        with self._lock:
            return float(self.conn.execute(
                "SELECT COALESCE(SUM(usd),0) FROM spend WHERE category=?", (category,)).fetchone()[0])

    # ---- free-tier usage counters (requests, tokens, queries) -----------------------------------
    def bump_usage(self, key: str, n: int = 1) -> None:
        now = time.time()
        with self._lock:
            self.conn.execute(
                """INSERT INTO usage (day, month, key, n) VALUES (?,?,?,?)
                   ON CONFLICT(day, key) DO UPDATE SET n = usage.n + excluded.n""",
                (utc_day(now), utc_month(now), key, int(n)))
            self.conn.commit()

    def usage_today(self, key: str) -> int:
        with self._lock:
            row = self.conn.execute("SELECT n FROM usage WHERE day=? AND key=?", (utc_day(), key)).fetchone()
        return int(row[0]) if row else 0

    def usage_month(self, key: str) -> int:
        with self._lock:
            row = self.conn.execute("SELECT COALESCE(SUM(n),0) FROM usage WHERE month=? AND key=?",
                                    (utc_month(), key)).fetchone()
        return int(row[0])

    def usage_total(self, key: str) -> int:
        with self._lock:
            row = self.conn.execute("SELECT COALESCE(SUM(n),0) FROM usage WHERE key=?", (key,)).fetchone()
        return int(row[0])

    def usage_summary(self) -> Dict[str, int]:
        with self._lock:
            rows = self.conn.execute("SELECT key, n FROM usage WHERE day=?", (utc_day(),)).fetchall()
        return dict(rows)

    # ---- posts -------------------------------------------------------------------------------
    def post_status(self, post_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT post_id, first_seen, last_ts, stage, decision, reason, attempts FROM posts WHERE post_id=?",
                (post_id,),
            ).fetchone()
        if not row:
            return None
        keys = ["post_id", "first_seen", "last_ts", "stage", "decision", "reason", "attempts"]
        return dict(zip(keys, row))

    def mark_post(self, post_id: str, stage: str, decision: str, reason: str = "") -> None:
        now = time.time()
        with self._lock:
            self.conn.execute(
                """INSERT INTO posts (post_id, first_seen, last_ts, stage, decision, reason, attempts)
                   VALUES (?,?,?,?,?,?,1)
                   ON CONFLICT(post_id) DO UPDATE SET last_ts=excluded.last_ts, stage=excluded.stage,
                   decision=excluded.decision, reason=excluded.reason, attempts=posts.attempts+1""",
                (post_id, now, now, stage, decision, reason[:500]),
            )
            self.conn.commit()

    # ---- triage cache (2026-12-15) ---------------------------------------------------------------
    def put_triage(self, post_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO triage_cache VALUES (?,?,?)",
                              (post_id, time.time(), json.dumps(data)))
            self.conn.commit()

    def get_triage(self, post_id: str, max_age_s: float) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute("SELECT ts, data FROM triage_cache WHERE post_id=?", (post_id,)).fetchone()
        if not row or time.time() - row[0] > max_age_s:
            return None
        return json.loads(row[1])

    def purge_triage(self, max_age_s: float) -> int:
        with self._lock:
            n = self.conn.execute("DELETE FROM triage_cache WHERE ts < ?", (time.time() - max_age_s,)).rowcount
            self.conn.commit()
        return n

    # ---- notes -------------------------------------------------------------------------------
    def add_note(self, post_id: str, note_id: Optional[str], text: str, test_mode: bool, dry_run: bool,
                 meta: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        with self._lock:
            self.conn.execute(
                "INSERT INTO notes VALUES (?,?,?,?,?,?,?,?)",
                (note_id, post_id, now, utc_day(now), int(test_mode), int(dry_run), text,
                 json.dumps(meta or {}, default=str)),
            )
            self.conn.commit()

    def notes_today(self, test_mode: bool, include_dry_run: bool = False) -> int:
        q = "SELECT COUNT(*) FROM notes WHERE day=? AND test_mode=?"
        args: list = [utc_day(), int(test_mode)]
        if not include_dry_run:
            q += " AND dry_run=0"
        with self._lock:
            return int(self.conn.execute(q, args).fetchone()[0])

    def note_times_since(self, since_ts: float, test_mode: bool) -> List[float]:
        """Times of real (not dry-run) notes since since_ts, oldest first."""
        with self._lock:
            rows = self.conn.execute("SELECT ts FROM notes WHERE ts >= ? AND test_mode=? AND dry_run=0 ORDER BY ts",
                                     (since_ts, int(test_mode))).fetchall()
        return [float(r[0]) for r in rows]

    def close(self) -> None:
        with self._lock:
            self.conn.close()
