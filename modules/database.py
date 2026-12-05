"""SQLite persistence and per-user access control for LungVision AI (Module 8)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

DEFAULT_DB_PATH = Path("database/database.db")


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with Row mapping and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                image_rel_path TEXT NOT NULL,
                heatmap_rel_path TEXT,
                predicted_class TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                class_probabilities_json TEXT NOT NULL,
                model_architecture TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_analyses_user_created
            ON analyses (user_id, created_at DESC);
            """
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def create_user(
    db_path: str | Path,
    full_name: str,
    username: str,
    email: str,
    password_hash: str,
) -> dict[str, Any]:
    """Insert a new user record and return the created row as a dict."""
    created_at = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO users (full_name, username, email, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (full_name, username, email, password_hash, created_at),
        )
        user_id = cursor.lastrowid
        row = conn.execute(
            "SELECT id, full_name, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row)


def get_user_by_identifier(
    db_path: str | Path,
    identifier: str,
) -> dict[str, Any] | None:
    """Fetch a user (including password_hash) by username or email."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, full_name, username, email, password_hash, created_at
            FROM users
            WHERE username = ? OR email = ?
            """,
            (identifier, identifier),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(db_path: str | Path, user_id: int) -> dict[str, Any] | None:
    """Fetch public user profile fields by primary key."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def create_analysis(
    db_path: str | Path,
    user_id: int,
    original_filename: str,
    image_rel_path: str,
    heatmap_rel_path: str | None,
    predicted_class: str,
    confidence_score: float,
    class_probabilities: dict[str, float],
    model_architecture: str,
) -> int:
    """Persist a chest X-ray analysis record and return its ID."""
    created_at = _utc_now_iso()
    probs_json = json.dumps(class_probabilities)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                user_id,
                original_filename,
                image_rel_path,
                heatmap_rel_path,
                predicted_class,
                confidence_score,
                class_probabilities_json,
                model_architecture,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                original_filename,
                image_rel_path,
                heatmap_rel_path,
                predicted_class,
                round(float(confidence_score), 2),
                probs_json,
                model_architecture,
                created_at,
            ),
        )
        return int(cursor.lastrowid)


def _deserialize_analysis(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    record["class_probabilities"] = json.loads(record.pop("class_probabilities_json"))
    return record


def list_user_analyses(
    db_path: str | Path,
    user_id: int,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return analysis records owned by `user_id`, newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, original_filename, image_rel_path, heatmap_rel_path,
                   predicted_class, confidence_score, class_probabilities_json,
                   model_architecture, created_at
            FROM analyses
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [_deserialize_analysis(r) for r in rows]


def get_user_analysis(
    db_path: str | Path,
    analysis_id: int,
    user_id: int,
) -> dict[str, Any] | None:
    """Fetch a single analysis record strictly scoped to its owning `user_id`."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, user_id, original_filename, image_rel_path, heatmap_rel_path,
                   predicted_class, confidence_score, class_probabilities_json,
                   model_architecture, created_at
            FROM analyses
            WHERE id = ? AND user_id = ?
            """,
            (analysis_id, user_id),
        ).fetchone()
    return _deserialize_analysis(row) if row else None
