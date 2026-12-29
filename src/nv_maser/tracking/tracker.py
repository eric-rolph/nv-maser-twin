"""
Lightweight SQLite-based experiment tracker for NV Maser Digital Twin.

Uses only Python stdlib (sqlite3, hashlib, json, datetime) — no extra deps.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

_PHYSICS_COLUMNS = ("gain_budget", "cooperativity", "physics_penalty", "field_variance")

if TYPE_CHECKING:
    from nv_maser.config import SimConfig

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    arch            TEXT NOT NULL,
    config_hash     TEXT,
    num_samples     INTEGER,
    epochs          INTEGER,
    notes           TEXT,
    best_val_loss   REAL,
    end_timestamp   TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER NOT NULL REFERENCES runs(id),
    epoch             INTEGER NOT NULL,
    train_loss        REAL,
    val_loss          REAL,
    gain_budget       REAL,
    cooperativity     REAL,
    physics_penalty   REAL,
    field_variance    REAL
);
"""


class ExperimentTracker:
    """Persist training runs and per-epoch metrics to a local SQLite database."""

    def __init__(self, db_path: "str | Path" = "experiments/runs.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if "runs" not in tables or "metrics" not in tables:
                conn.executescript(_DDL)
            # Migrate older databases that lack physics columns.
            existing = {row[1] for row in conn.execute("PRAGMA table_info(metrics)")}
            for col in _PHYSICS_COLUMNS:
                if col not in existing:
                    conn.execute(f"ALTER TABLE metrics ADD COLUMN {col} REAL")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open the database for one operation: commit on success, always close.

        ``with sqlite3.connect(...)`` on its own only ends the transaction. The
        connection stays open until it is garbage-collected, which keeps the
        file locked on Windows and raises a ResourceWarning.
        """
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_run(
        self,
        arch: str,
        config: "SimConfig | None" = None,
        notes: str = "",
    ) -> int:
        """Insert a new run row and return its run_id."""
        timestamp = datetime.now(timezone.utc).isoformat()
        config_hash = self._config_snapshot(config)
        num_samples: int | None = None
        epochs: int | None = None
        if config is not None:
            num_samples = config.training.num_samples
            epochs = config.training.epochs

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (timestamp, arch, config_hash, num_samples, epochs, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (timestamp, arch, config_hash, num_samples, epochs, notes),
            )
            return cur.lastrowid  # type: ignore[return-value]

    def log_epoch(
        self,
        run_id: int,
        epoch: int,
        train_loss: float,
        val_loss: float,
        **extra: float,
    ) -> None:
        """Append one epoch's metrics for the given run.

        Extra keyword arguments ``gain_budget``, ``cooperativity``,
        ``physics_penalty``, and ``field_variance`` are persisted when
        provided. Unknown keys are silently ignored.
        """
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics
                    (run_id, epoch, train_loss, val_loss,
                     gain_budget, cooperativity, physics_penalty, field_variance)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, epoch, train_loss, val_loss,
                    extra.get("gain_budget"),
                    extra.get("cooperativity"),
                    extra.get("physics_penalty"),
                    extra.get("field_variance"),
                ),
            )

    def finish_run(self, run_id: int, best_val_loss: float) -> None:
        """Mark a run as complete, storing best_val_loss and end_timestamp."""
        end_timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET best_val_loss = ?, end_timestamp = ?
                WHERE id = ?
                """,
                (best_val_loss, end_timestamp, run_id),
            )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return up to *limit* runs ordered by timestamp DESC."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_run_metrics(self, run_id: int) -> list[dict[str, Any]]:
        """Return all metric rows for *run_id* ordered by epoch."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM metrics WHERE run_id = ? ORDER BY epoch",
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_run(self, run_id: int) -> None:
        """Delete a run and all its associated metrics."""
        with self._connect() as conn:
            conn.execute("DELETE FROM metrics WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _config_snapshot(self, config: "SimConfig | None") -> str | None:
        """Return SHA-256 hex digest of config's JSON representation, or None."""
        if config is None:
            return None
        payload = json.dumps(config.model_dump(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()
