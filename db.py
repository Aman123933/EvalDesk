"""SQLite database schema and query helpers for EvalDesk Lite."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any


def get_db_path() -> str:
    """Return the SQLite database file path from the environment or default."""
    return os.getenv("EVALDESK_DB_PATH", "evaldesk.db")


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with row-dict access and foreign keys enabled."""
    resolved_path = db_path or get_db_path()
    conn = sqlite3.connect(resolved_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create the tasks and votes tables if they do not already exist."""
    with closing(get_connection(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                answer_a TEXT NOT NULL,
                answer_b TEXT NOT NULL,
                is_gold INTEGER NOT NULL DEFAULT 0 CHECK (is_gold IN (0, 1)),
                gold_answer TEXT CHECK (gold_answer IN ('A', 'B') OR gold_answer IS NULL),
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS votes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                annotator TEXT NOT NULL,
                preference TEXT NOT NULL CHECK (preference IN ('A', 'B', 'tie')),
                rubric_score INTEGER NOT NULL CHECK (rubric_score BETWEEN 1 AND 5),
                seconds_spent REAL NOT NULL CHECK (seconds_spent >= 0),
                created_at TEXT NOT NULL,
                FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE,
                UNIQUE (task_id, annotator)
            );
            """
        )
        conn.commit()


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _validate_task_fields(is_gold: int, gold_answer: str | None) -> None:
    """Validate gold task flags before inserting into SQLite."""
    if is_gold not in (0, 1):
        raise ValueError("is_gold must be 0 or 1")
    if gold_answer is not None and gold_answer not in ("A", "B"):
        raise ValueError("gold_answer must be 'A', 'B', or None")
    if is_gold == 1 and gold_answer not in ("A", "B"):
        raise ValueError("Gold tasks must specify gold_answer as 'A' or 'B'")


def insert_task(
    prompt: str,
    answer_a: str,
    answer_b: str,
    is_gold: int = 0,
    gold_answer: str | None = None,
    db_path: str | None = None,
) -> int:
    """Insert a new evaluation task and return its generated row ID."""
    _validate_task_fields(is_gold, gold_answer)
    return insert_tasks(
        [(prompt, answer_a, answer_b, is_gold, gold_answer)],
        db_path=db_path,
    )[0]


def insert_tasks(
    rows: list[tuple[str, str, str, int, str | None]],
    db_path: str | None = None,
) -> list[int]:
    """Insert multiple evaluation tasks in a single transaction and return their IDs."""
    for _prompt, _answer_a, _answer_b, is_gold, gold_answer in rows:
        _validate_task_fields(is_gold, gold_answer)

    now = _utc_now_iso()
    created_ids: list[int] = []
    with closing(get_connection(db_path)) as conn, conn:
        for prompt, answer_a, answer_b, is_gold, gold_answer in rows:
            cursor = conn.execute(
                """
                INSERT INTO tasks (prompt, answer_a, answer_b, is_gold, gold_answer, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (prompt, answer_a, answer_b, is_gold, gold_answer, now),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("Failed to retrieve inserted task ID")
            created_ids.append(int(cursor.lastrowid))
    return created_ids


def get_next_task_for_annotator(
    annotator: str,
    db_path: str | None = None,
) -> dict[str, Any] | None:
    """Return one task the annotator has not voted on yet, without gold fields."""
    clean_name = annotator.strip()
    if not clean_name:
        raise ValueError("annotator name must not be empty")

    with closing(get_connection(db_path)) as conn, conn:
        row = conn.execute(
            """
            SELECT t.id, t.prompt, t.answer_a, t.answer_b, t.created_at
            FROM tasks t
            WHERE NOT EXISTS (
                SELECT 1
                FROM votes v
                WHERE v.task_id = t.id AND v.annotator = ?
            )
            ORDER BY t.id ASC
            LIMIT 1;
            """,
            (clean_name,),
        ).fetchone()

    if row is None:
        return None

    return {
        "task_id": row["id"],
        "prompt": row["prompt"],
        "answer_a": row["answer_a"],
        "answer_b": row["answer_b"],
        "created_at": row["created_at"],
    }


def task_exists(task_id: int, db_path: str | None = None) -> bool:
    """Return True if a task with the given ID exists in the database."""
    with closing(get_connection(db_path)) as conn, conn:
        row = conn.execute(
            "SELECT 1 FROM tasks WHERE id = ? LIMIT 1;",
            (task_id,),
        ).fetchone()
    return row is not None


def insert_vote(
    annotator: str,
    task_id: int,
    preference: str,
    rubric_score: int,
    seconds_spent: float,
    db_path: str | None = None,
) -> int:
    """Store a vote for a task; raise LookupError if missing or ValueError on duplicate."""
    clean_name = annotator.strip()
    if not clean_name:
        raise ValueError("annotator must not be empty")
    if preference not in ("A", "B", "tie"):
        raise ValueError("preference must be 'A', 'B', or 'tie'")
    if not (1 <= rubric_score <= 5):
        raise ValueError("rubric_score must be between 1 and 5")
    if seconds_spent < 0:
        raise ValueError("seconds_spent must be non-negative")

    if not task_exists(task_id, db_path=db_path):
        raise LookupError(f"Task {task_id} does not exist")

    with closing(get_connection(db_path)) as conn, conn:
        try:
            cursor = conn.execute(
                """
                INSERT INTO votes (task_id, annotator, preference, rubric_score, seconds_spent, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    task_id,
                    clean_name,
                    preference,
                    rubric_score,
                    float(seconds_spent),
                    _utc_now_iso(),
                ),
            )
            conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                f"Annotator '{clean_name}' has already voted on task {task_id}"
            ) from exc

        if cursor.lastrowid is None:
            raise RuntimeError("Failed to retrieve inserted vote ID")
        return int(cursor.lastrowid)


def get_all_tasks(db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all task rows ordered by ID."""
    with closing(get_connection(db_path)) as conn, conn:
        rows = conn.execute(
            """
            SELECT id, prompt, answer_a, answer_b, is_gold, gold_answer, created_at
            FROM tasks
            ORDER BY id ASC;
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_all_votes(db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all vote rows ordered by ID."""
    with closing(get_connection(db_path)) as conn, conn:
        rows = conn.execute(
            """
            SELECT id, task_id, annotator, preference, rubric_score, seconds_spent, created_at
            FROM votes
            ORDER BY id ASC;
            """
        ).fetchall()
    return [dict(row) for row in rows]
