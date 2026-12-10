"""Training metrics & analytics service backed by persistent SQLite history and real logs."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import Settings
from backend.app.schemas.api import (
    CheckpointInfo,
    EpisodeDetailResponse,
    TrainingEpisodeMetric,
    TrainingHistoryResponse,
    TrainingMetricsResponse,
    TrainingSessionSummary,
    TrainingStatusResponse,
)
from backend.app.services.training_history_store import TrainingHistoryStore

logger = logging.getLogger(__name__)


def _mean_or_none(values: List[Optional[float]], digits: int = 4) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), digits)


class MetricsService:
    """Aggregates persisted SQLite episode history, checkpoints, and legacy log files."""

    def __init__(
        self,
        settings: Settings,
        history_store: Optional[TrainingHistoryStore] = None,
    ) -> None:
        self.settings = settings
        self.history_store = history_store or TrainingHistoryStore(settings.training_db_path)

    def _has_weights(self) -> bool:
        if self.settings.model_weights_path and Path(self.settings.model_weights_path).is_file():
            return True
        if self.settings.checkpoints_dir.exists():
            for ext in ("*.h5", "*.keras", "*.pt"):
                if any(self.settings.checkpoints_dir.glob(ext)):
                    return True
        if any(self.settings.repo_root.glob("*.h5")):
            return True
        return False

    def _build_checkpoint_infos(
        self, loaded_checkpoint_path: Optional[str] = None
    ) -> List[CheckpointInfo]:
        raw_records = self.history_store.list_checkpoints()
        loaded_resolved = str(Path(loaded_checkpoint_path).resolve()) if loaded_checkpoint_path else None
        results: List[CheckpointInfo] = []
        seen_paths: set[str] = set()

        for rec in raw_records:
            resolved = str(Path(rec["file_path"]).resolve())
            seen_paths.add(resolved)
            results.append(
                CheckpointInfo(
                    checkpoint_id=rec["checkpoint_id"],
                    checkpoint_name=rec["checkpoint_name"],
                    file_path=rec["file_path"],
                    checkpoint_role=rec["checkpoint_role"],
                    session_id=rec["session_id"],
                    episode_id=rec["episode_id"],
                    episode=rec["episode"],
                    episode_reward=rec["episode_reward"],
                    is_best=bool(rec["is_best"] and rec["episode_reward"] is not None),
                    backed_up_from=rec["backed_up_from"],
                    saved_at=rec["saved_at"],
                    exists_on_disk=bool(rec["exists_on_disk"]),
                    loaded_in_agent=bool(loaded_resolved and resolved == loaded_resolved),
                )
            )

        # Surface any unindexed weight files on disk honestly as unverified/external
        if self.settings.checkpoints_dir.exists():
            for pattern in ("*.weights.h5", "*.h5", "*.keras", "*.pt"):
                for file_path in sorted(self.settings.checkpoints_dir.glob(pattern)):
                    resolved = str(file_path.resolve())
                    if resolved in seen_paths:
                        continue
                    seen_paths.add(resolved)
                    results.append(
                        CheckpointInfo(
                            checkpoint_name=file_path.name,
                            file_path=str(file_path),
                            checkpoint_role="external",
                            is_best=False,
                            exists_on_disk=True,
                            loaded_in_agent=bool(
                                loaded_resolved and resolved == loaded_resolved
                            ),
                        )
                    )
        return results

    def _load_legacy_log_episodes(self) -> tuple[str, List[TrainingEpisodeMetric]]:
        logs_dir = self.settings.logs_dir
        json_path = logs_dir / "training_metrics.json"
        csv_path = logs_dir / "training_metrics.csv"

        if json_path.is_file():
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
                items = raw.get("episodes", raw) if isinstance(raw, dict) else raw
                episodes = [TrainingEpisodeMetric(**entry) for entry in items]
                running = 0.0
                for idx, ep in enumerate(episodes, start=1):
                    val = float(ep.total_reward if ep.total_reward is not None else ep.reward)
                    running += val
                    ep.total_reward = val
                    ep.running_average_reward = round(running / idx, 4)
                    if ep.average_reward is None and ep.steps:
                        ep.average_reward = round(val / max(1, ep.steps), 6)
                return str(json_path), episodes
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", json_path, exc)

        if csv_path.is_file():
            try:
                episodes: List[TrainingEpisodeMetric] = []
                running = 0.0
                with csv_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for idx, row in enumerate(reader, start=1):
                        val = float(row["reward"])
                        steps = int(row["steps"]) if row.get("steps") else None
                        running += val
                        episodes.append(
                            TrainingEpisodeMetric(
                                episode=int(row["episode"]),
                                reward=val,
                                total_reward=val,
                                average_reward=(
                                    round(val / max(1, steps), 6) if steps else None
                                ),
                                running_average_reward=round(running / idx, 4),
                                steps=steps,
                                epsilon=float(row["epsilon"]) if row.get("epsilon") else None,
                                loss=float(row["loss"]) if row.get("loss") else None,
                            )
                        )
                return str(csv_path), episodes
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", csv_path, exc)

        return "none", []

    def _compute_aggregates(
        self, episodes: List[TrainingEpisodeMetric]
    ) -> Dict[str, Any]:
        total = len(episodes)
        if total == 0:
            return {
                "current_episode": None,
                "average_reward": None,
                "best_reward": None,
                "successful_episodes": 0,
                "failed_episodes": 0,
                "collision_episodes": 0,
                "total_collisions": 0,
                "average_speed_mps": None,
                "average_speed_kmh": None,
                "average_distance_m": None,
                "average_duration_sec": None,
                "average_training_time_sec": None,
                "average_inference_time_ms": None,
            }

        rewards = [
            float(ep.total_reward if ep.total_reward is not None else ep.reward)
            for ep in episodes
        ]
        successful = sum(1 for ep in episodes if ep.outcome == "success")
        failed = sum(
            1 for ep in episodes if ep.outcome in ("collision", "timeout", "stopped")
        )
        collision_eps = sum(1 for ep in episodes if ep.collisions > 0 or ep.outcome == "collision")
        total_collisions = sum(int(ep.collisions) for ep in episodes)

        return {
            "current_episode": episodes[-1].episode,
            "average_reward": round(sum(rewards) / total, 4),
            "best_reward": round(max(rewards), 4),
            "successful_episodes": successful,
            "failed_episodes": failed,
            "collision_episodes": collision_eps,
            "total_collisions": total_collisions,
            "average_speed_mps": _mean_or_none([ep.average_speed_mps for ep in episodes], 3),
            "average_speed_kmh": _mean_or_none([ep.average_speed_kmh for ep in episodes], 2),
            "average_distance_m": _mean_or_none([ep.distance_travelled_m for ep in episodes], 2),
            "average_duration_sec": _mean_or_none([ep.duration_sec for ep in episodes], 3),
            "average_training_time_sec": _mean_or_none(
                [ep.training_time_sec for ep in episodes], 3
            ),
            "average_inference_time_ms": _mean_or_none(
                [ep.inference_time_ms for ep in episodes], 3
            ),
        }

    def get_training_metrics(
        self, loaded_checkpoint_path: Optional[str] = None
    ) -> TrainingMetricsResponse:
        """Return persistent SQLite metrics (or legacy logs) without inventing values."""
        weights_available = self._has_weights()
        checkpoints = self._build_checkpoint_infos(loaded_checkpoint_path)
        db_rows = self.history_store.list_episodes()

        if db_rows:
            episodes = [TrainingEpisodeMetric(**row) for row in db_rows]
            source = str(self.history_store.db_path)
            message = (
                f"Loaded {len(episodes)} persisted episode record(s) from "
                f"{self.history_store.db_path.name}."
            )
        else:
            source, episodes = self._load_legacy_log_episodes()
            message = (
                f"Loaded {len(episodes)} recorded episode metrics from {Path(source).name}."
                if episodes
                else "No training history or episode metrics recorded yet; no fake analytics generated."
            )

        agg = self._compute_aggregates(episodes)
        return TrainingMetricsResponse(
            metrics_available=len(episodes) > 0,
            source=source,
            weights_available=weights_available,
            message=message,
            total_episodes=len(episodes),
            episodes=episodes,
            checkpoints=checkpoints,
            **agg,
        )

    def get_training_status(
        self,
        *,
        training_active: bool,
        agent_loaded: bool,
        weights_loaded: bool,
        model_trained: bool,
        active_session_id: Optional[str] = None,
        current_training_episode: Optional[int] = None,
        loaded_checkpoint_path: Optional[str] = None,
    ) -> TrainingStatusResponse:
        metrics = self.get_training_metrics(loaded_checkpoint_path=loaded_checkpoint_path)
        best_ckpt = next(
            (c for c in metrics.checkpoints if c.is_best and c.exists_on_disk),
            next((c for c in metrics.checkpoints if c.is_best), None),
        )
        latest_ckpt = next(
            (c for c in metrics.checkpoints if c.checkpoint_role == "latest"),
            metrics.checkpoints[0] if metrics.checkpoints else None,
        )
        current_ep = (
            current_training_episode
            if training_active and current_training_episode is not None
            else metrics.current_episode
        )
        return TrainingStatusResponse(
            training_active=training_active,
            agent_loaded=agent_loaded,
            weights_loaded=weights_loaded,
            model_trained=model_trained,
            active_session_id=active_session_id,
            current_episode=current_ep,
            total_episodes=metrics.total_episodes,
            successful_episodes=metrics.successful_episodes,
            failed_episodes=metrics.failed_episodes,
            total_collisions=metrics.total_collisions,
            average_reward=metrics.average_reward,
            best_reward=metrics.best_reward,
            best_checkpoint=best_ckpt,
            latest_checkpoint=latest_ckpt,
            database_path=str(self.history_store.db_path),
            message=metrics.message,
        )

    def get_training_history(
        self,
        session_id: Optional[str] = None,
        limit: Optional[int] = None,
        loaded_checkpoint_path: Optional[str] = None,
    ) -> TrainingHistoryResponse:
        sessions_raw = self.history_store.list_sessions()
        episodes_raw = self.history_store.list_episodes(session_id=session_id, limit=limit)
        episodes = [TrainingEpisodeMetric(**row) for row in episodes_raw]
        sessions = [TrainingSessionSummary(**s) for s in sessions_raw]
        checkpoints = self._build_checkpoint_infos(loaded_checkpoint_path)

        return TrainingHistoryResponse(
            history_available=len(episodes) > 0,
            total_sessions=len(sessions),
            total_episodes=len(episodes),
            sessions=sessions,
            episodes=episodes,
            checkpoints=checkpoints,
            message=(
                f"Retrieved {len(episodes)} historical episode(s) across {len(sessions)} session(s)."
                if episodes
                else "No historical episode records stored yet."
            ),
        )

    def get_episode_detail(
        self,
        episode_id: int,
        loaded_checkpoint_path: Optional[str] = None,
    ) -> Optional[EpisodeDetailResponse]:
        row = self.history_store.get_episode(episode_id)
        if row is None:
            return None
        ep = TrainingEpisodeMetric(**row)
        checkpoints = self._build_checkpoint_infos(loaded_checkpoint_path)
        linked_ckpt = next(
            (c for c in checkpoints if c.episode_id == episode_id),
            next(
                (c for c in checkpoints if ep.checkpoint_name and c.checkpoint_name == ep.checkpoint_name),
                None,
            ),
        )
        return EpisodeDetailResponse(episode=ep, checkpoint=linked_ckpt)
