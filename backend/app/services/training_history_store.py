"""Persistent SQLite storage for training sessions, episode metrics, and model checkpoints."""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrainingHistoryStore:
    """Thread-safe SQLite repository preserving historical training & episode records across restarts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS training_sessions (
                    session_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL,
                    target_episodes INTEGER,
                    notes TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episode_metrics (
                    episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    session_episode_index INTEGER NOT NULL,
                    episode INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    total_reward REAL NOT NULL,
                    average_reward REAL,
                    duration_sec REAL,
                    steps INTEGER NOT NULL,
                    collisions INTEGER NOT NULL DEFAULT 0,
                    outcome TEXT NOT NULL,
                    average_speed_mps REAL,
                    average_speed_kmh REAL,
                    distance_travelled_m REAL,
                    loss REAL,
                    epsilon REAL,
                    training_time_sec REAL,
                    inference_time_ms REAL,
                    checkpoint_name TEXT,
                    started_at TEXT,
                    completed_at TEXT NOT NULL,
                    UNIQUE(session_id, session_episode_index)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_records (
                    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    checkpoint_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    checkpoint_role TEXT NOT NULL,
                    session_id TEXT,
                    episode_id INTEGER,
                    episode INTEGER,
                    episode_reward REAL,
                    is_best INTEGER NOT NULL DEFAULT 0,
                    backed_up_from TEXT,
                    saved_at TEXT NOT NULL
                )
                """
            )

    def create_session(
        self,
        source: str,
        mode: str = "local_fallback",
        target_episodes: Optional[int] = None,
        notes: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        """Register a new training or simulation session without altering prior sessions."""
        sid = session_id or f"{source}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO training_sessions (
                    session_id, source, mode, started_at, status, target_episodes, notes
                ) VALUES (?, ?, ?, ?, 'running', ?, ?)
                """,
                (sid, source, mode, utc_now_iso(), target_episodes, notes),
            )
        return sid

    def finish_session(self, session_id: str, status: str = "completed") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE training_sessions
                SET ended_at = ?, status = ?
                WHERE session_id = ?
                """,
                (utc_now_iso(), status, session_id),
            )

    def next_episode_number(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(episode), 0) AS max_ep FROM episode_metrics"
            ).fetchone()
            return int(row["max_ep"]) + 1 if row else 1

    def get_best_recorded_reward(self, source_filter: Optional[str] = "dqn_training") -> Optional[float]:
        with self._lock, self._connect() as conn:
            if source_filter:
                row = conn.execute(
                    "SELECT MAX(total_reward) AS best_r FROM episode_metrics WHERE source = ?",
                    (source_filter,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT MAX(total_reward) AS best_r FROM episode_metrics"
                ).fetchone()
            if row and row["best_r"] is not None:
                return float(row["best_r"])
            return None

    def record_episode(
        self,
        *,
        session_id: str,
        session_episode_index: int,
        source: str,
        total_reward: float,
        steps: int,
        collisions: int,
        outcome: str,
        episode: Optional[int] = None,
        average_reward: Optional[float] = None,
        duration_sec: Optional[float] = None,
        average_speed_mps: Optional[float] = None,
        average_speed_kmh: Optional[float] = None,
        distance_travelled_m: Optional[float] = None,
        loss: Optional[float] = None,
        epsilon: Optional[float] = None,
        training_time_sec: Optional[float] = None,
        inference_time_ms: Optional[float] = None,
        checkpoint_name: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist a single completed episode idempotently (never duplicates or overwrites history)."""
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM episode_metrics
                WHERE session_id = ? AND session_episode_index = ?
                """,
                (session_id, session_episode_index),
            ).fetchone()
            if existing is not None:
                return self._row_to_episode_dict(existing)

            conn.execute(
                """
                INSERT OR IGNORE INTO training_sessions (
                    session_id, source, mode, started_at, status
                ) VALUES (?, ?, 'local_fallback', ?, 'running')
                """,
                (session_id, source, started_at or utc_now_iso()),
            )

            ep_num = episode
            if ep_num is None:
                row = conn.execute(
                    "SELECT COALESCE(MAX(episode), 0) AS max_ep FROM episode_metrics"
                ).fetchone()
                ep_num = (int(row["max_ep"]) + 1) if row else 1

            avg_rew = (
                round(float(average_reward), 6)
                if average_reward is not None
                else (round(float(total_reward) / max(1, int(steps)), 6) if steps > 0 else None)
            )
            completed_ts = completed_at or utc_now_iso()

            cursor = conn.execute(
                """
                INSERT INTO episode_metrics (
                    session_id, session_episode_index, episode, source,
                    total_reward, average_reward, duration_sec, steps,
                    collisions, outcome, average_speed_mps, average_speed_kmh,
                    distance_travelled_m, loss, epsilon, training_time_sec,
                    inference_time_ms, checkpoint_name, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    int(session_episode_index),
                    int(ep_num),
                    source,
                    round(float(total_reward), 4),
                    avg_rew,
                    round(float(duration_sec), 4) if duration_sec is not None else None,
                    int(steps),
                    int(collisions),
                    outcome,
                    round(float(average_speed_mps), 4) if average_speed_mps is not None else None,
                    round(float(average_speed_kmh), 4) if average_speed_kmh is not None else None,
                    round(float(distance_travelled_m), 4) if distance_travelled_m is not None else None,
                    round(float(loss), 6) if loss is not None else None,
                    round(float(epsilon), 6) if epsilon is not None else None,
                    round(float(training_time_sec), 4) if training_time_sec is not None else None,
                    round(float(inference_time_ms), 4) if inference_time_ms is not None else None,
                    checkpoint_name,
                    started_at,
                    completed_ts,
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM episode_metrics WHERE episode_id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            return self._row_to_episode_dict(inserted)

    def update_episode_checkpoint(self, episode_id: int, checkpoint_name: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE episode_metrics
                SET checkpoint_name = ?
                WHERE episode_id = ? AND (checkpoint_name IS NULL OR checkpoint_name = '')
                """,
                (checkpoint_name, episode_id),
            )

    def record_checkpoint(
        self,
        *,
        checkpoint_name: str,
        file_path: str,
        checkpoint_role: str,
        session_id: Optional[str] = None,
        episode_id: Optional[int] = None,
        episode: Optional[int] = None,
        episode_reward: Optional[float] = None,
        is_best: bool = False,
        backed_up_from: Optional[str] = None,
        saved_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            ts = saved_at or utc_now_iso()
            cursor = conn.execute(
                """
                INSERT INTO checkpoint_records (
                    checkpoint_name, file_path, checkpoint_role, session_id,
                    episode_id, episode, episode_reward, is_best, backed_up_from, saved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_name,
                    file_path,
                    checkpoint_role,
                    session_id,
                    episode_id,
                    episode,
                    round(float(episode_reward), 4) if episode_reward is not None else None,
                    1 if is_best else 0,
                    backed_up_from,
                    ts,
                ),
            )
            row = conn.execute(
                "SELECT * FROM checkpoint_records WHERE checkpoint_id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            return self._row_to_checkpoint_dict(row)

    @staticmethod
    def _row_to_episode_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "episode_id": int(row["episode_id"]),
            "episode": int(row["episode"]),
            "session_id": row["session_id"],
            "session_episode_index": int(row["session_episode_index"]),
            "source": row["source"],
            "reward": float(row["total_reward"]),
            "total_reward": float(row["total_reward"]),
            "average_reward": (
                float(row["average_reward"]) if row["average_reward"] is not None else None
            ),
            "duration_sec": (
                float(row["duration_sec"]) if row["duration_sec"] is not None else None
            ),
            "steps": int(row["steps"]),
            "collisions": int(row["collisions"]),
            "outcome": row["outcome"],
            "average_speed_mps": (
                float(row["average_speed_mps"])
                if row["average_speed_mps"] is not None
                else None
            ),
            "average_speed_kmh": (
                float(row["average_speed_kmh"])
                if row["average_speed_kmh"] is not None
                else None
            ),
            "distance_travelled_m": (
                float(row["distance_travelled_m"])
                if row["distance_travelled_m"] is not None
                else None
            ),
            "loss": float(row["loss"]) if row["loss"] is not None else None,
            "epsilon": float(row["epsilon"]) if row["epsilon"] is not None else None,
            "training_time_sec": (
                float(row["training_time_sec"])
                if row["training_time_sec"] is not None
                else None
            ),
            "inference_time_ms": (
                float(row["inference_time_ms"])
                if row["inference_time_ms"] is not None
                else None
            ),
            "checkpoint_name": row["checkpoint_name"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
        }

    @staticmethod
    def _row_to_checkpoint_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "checkpoint_id": int(row["checkpoint_id"]),
            "checkpoint_name": row["checkpoint_name"],
            "file_path": row["file_path"],
            "checkpoint_role": row["checkpoint_role"],
            "session_id": row["session_id"],
            "episode_id": int(row["episode_id"]) if row["episode_id"] is not None else None,
            "episode": int(row["episode"]) if row["episode"] is not None else None,
            "episode_reward": (
                float(row["episode_reward"]) if row["episode_reward"] is not None else None
            ),
            "is_best": bool(row["is_best"]),
            "backed_up_from": row["backed_up_from"],
            "saved_at": row["saved_at"],
            "exists_on_disk": Path(row["file_path"]).is_file(),
        }

    def list_episodes(
        self,
        session_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """List stored episodes in chronological order with running average reward."""
        with self._lock, self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT * FROM episode_metrics
                    WHERE session_id = ?
                    ORDER BY episode_id ASC
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episode_metrics ORDER BY episode_id ASC"
                ).fetchall()

        items = [self._row_to_episode_dict(row) for row in rows]
        running_sum = 0.0
        for idx, item in enumerate(items, start=1):
            running_sum += float(item["total_reward"])
            item["running_average_reward"] = round(running_sum / idx, 4)

        if limit is not None and limit > 0:
            return items[-limit:]
        return items

    def get_episode(self, episode_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single episode by episode_id, with its running average reward."""
        all_episodes = self.list_episodes()
        for item in all_episodes:
            if item["episode_id"] == episode_id:
                return item
        return None

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.session_id,
                    s.source,
                    s.mode,
                    s.started_at,
                    s.ended_at,
                    s.status,
                    s.target_episodes,
                    COUNT(e.episode_id) AS episode_count,
                    COALESCE(SUM(e.collisions), 0) AS total_collisions,
                    AVG(e.total_reward) AS avg_reward
                FROM training_sessions s
                LEFT JOIN episode_metrics e ON e.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.started_at DESC
                """
            ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "source": row["source"],
                "mode": row["mode"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
                "status": row["status"],
                "target_episodes": (
                    int(row["target_episodes"])
                    if row["target_episodes"] is not None
                    else None
                ),
                "episode_count": int(row["episode_count"]),
                "total_collisions": int(row["total_collisions"]),
                "avg_reward": (
                    round(float(row["avg_reward"]), 4)
                    if row["avg_reward"] is not None
                    else None
                ),
            }
            for row in rows
        ]

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM checkpoint_records ORDER BY checkpoint_id DESC"
            ).fetchall()
        return [self._row_to_checkpoint_dict(row) for row in rows]
