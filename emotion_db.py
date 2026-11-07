"""emotion_db.py — SQLite persistence layer for the Emotion Journal.

All pages import from here. The DB file lives at:
    <project-root>/data/emotion_journal.db

Public API
----------
init_db()          -> None          Create table if not exists. Call once at startup.
log_entry(...)     -> int           Insert a row; returns the new row id.
get_entries(days)  -> pd.DataFrame  Fetch rows, optionally filtered to last N days.
delete_entry(id)   -> None          Delete a single row by id.
clear_all()        -> None          Wipe every row (keeps the table).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

_APP_ROOT = Path(__file__).resolve().parent
_DATA_DIR = _APP_ROOT / "data"
_DB_PATH  = _DATA_DIR / "emotion_journal.db"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS journal (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    emotion     TEXT    NOT NULL,
    confidence  REAL    NOT NULL,
    model_kind  TEXT    NOT NULL DEFAULT 'sklearn',
    source      TEXT    NOT NULL DEFAULT 'classifier'
);
"""


# ── internal helpers ──────────────────────────────────────────────────────────

@contextmanager
def _get_conn():
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ── public API ────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create the journal table if it does not already exist."""
    with _get_conn() as conn:
        conn.execute(_CREATE_SQL)


def log_entry(
    text: str,
    emotion: str,
    confidence: float,
    model_kind: str = "sklearn",
    source: str = "classifier",
) -> int:
    """Insert one classification record.  Returns the new row id."""
    ts = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO journal (ts, text, emotion, confidence, model_kind, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (ts, text, emotion, float(confidence), model_kind, source),
        )
        return cur.lastrowid


def get_entries(days: int | None = None) -> pd.DataFrame:
    """Fetch journal entries as a DataFrame.

    Parameters
    ----------
    days : int | None
        If given, return only rows from the last *days* calendar days.
        If None, return everything.
    """
    init_db()  # ensure table exists even if init_db() wasn't called yet
    with _get_conn() as conn:
        if days is not None:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
            rows = conn.execute(
                "SELECT * FROM journal WHERE ts >= ? ORDER BY ts DESC",
                (cutoff,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM journal ORDER BY ts DESC"
            ).fetchall()

    if not rows:
        return pd.DataFrame(
            columns=["id", "ts", "text", "emotion", "confidence", "model_kind", "source"]
        )

    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    df["date"] = df["ts"].dt.date
    return df


def delete_entry(row_id: int) -> None:
    """Delete a single journal entry by its primary key."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM journal WHERE id = ?", (row_id,))


def clear_all() -> None:
    """Remove all journal entries (table structure is preserved)."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM journal")


# ── convenience stats ─────────────────────────────────────────────────────────

def streak_days() -> int:
    """Return the current consecutive-day journaling streak (entries today count)."""
    df = get_entries()
    if df.empty:
        return 0
    dates = sorted(df["date"].unique(), reverse=True)
    today = datetime.now().date()
    streak = 0
    expected = today
    for d in dates:
        if d == expected:
            streak += 1
            expected -= timedelta(days=1)
        elif d < expected:
            break
    return streak
