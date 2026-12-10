# Phase 6 Report: Training Analytics and Performance Monitoring

## 1. Phase 5 Verification Results

Before Phase 6 implementation:
- Read [docs/PHASE_5_REPORT.md](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/docs/PHASE_5_REPORT.md), [agent/dqn_agent.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/agent/dqn_agent.py), [backend/app/services/dqn_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/dqn_service.py), [backend/app/services/simulation_manager.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/simulation_manager.py), [backend/app/api/routes.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/api/routes.py), and [frontend/src/components/AutonomousAgentSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/AutonomousAgentSection.jsx).
- Verified Phase 5 backend unit and integration suite (`17/17` passing) and live FastAPI checks (`8/8` passing): honest `unavailable` reporting where TensorFlow DLLs are blocked (`_pywrap_tfe`), state preprocessing, action mapping (`0/1/2`), reward updates, manual/autonomous mutual exclusion (`SimulationConflictError`), emergency safety stop (`STOP_VEHICLE`), and `error_safe_stop`.
- Verified original ML/RL source files (`agent/`, `carla_env/`, `models/`, `training/`, `utils/`) remain untouched.

---

## 2. Metrics Collected

Metrics collection is implemented in [dqn_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/dqn_service.py), [simulation_manager.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/simulation_manager.py), and [metrics_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/metrics_service.py):

- **Per-Episode Metrics (`TrainingEpisodeMetric`):**
  - `episode_id` (persistent SQLite primary key) and `episode` (sequential episode number across sessions)
  - `session_id`, `session_episode_index`, and `source` (`dqn_training`, `autonomous_dqn`, `simulation_local_fallback`, etc.)
  - `total_reward` (`reward`), `average_reward` (mean step reward for the episode), and `running_average_reward` (cumulative mean across recorded episodes)
  - `duration_sec` (measured wall-clock episode duration in seconds)
  - `steps` (simulation steps executed in the episode)
  - `collisions` (collision count per episode) and `outcome` (`success`, `collision`, `timeout`, `stopped`)
  - `average_speed_mps` and `average_speed_kmh` (mean measured vehicle speed across episode steps)
  - `distance_travelled_m` (episode distance travelled in meters)
  - `loss` (mean DQN Bellman MSE loss when training updates ran; otherwise `None` -> `"Not Available"`)
  - `epsilon` (DQN exploration rate at end of episode when DQN ran; otherwise `None` -> `"Not Available"`)
  - `training_time_sec` (measured DQN gradient update duration when training ran; otherwise `None`)
  - `inference_time_ms` (measured mean DQN forward-pass latency in ms when DQN ran; otherwise `None`)
  - `checkpoint_name`, `started_at`, `completed_at`
- **Aggregate Metrics:** `total_episodes`, `current_episode`, `average_reward`, `best_reward`, `successful_episodes`, `failed_episodes`, `collision_episodes`, `total_collisions`, `average_speed_mps`, `average_speed_kmh`, `average_distance_m`, `average_duration_sec`, `average_training_time_sec`, and `average_inference_time_ms`.
- Unavailable metrics remain `None` in JSON responses and render explicitly as `Not Available` on the dashboard.

---

## 3. Database / Storage Changes

Added [training_history_store.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/training_history_store.py) (`TrainingHistoryStore`) backed by SQLite at `Settings.training_db_path` (default `logs/training_history.db`, configurable via `TRAINING_DB_PATH` in [config.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/core/config.py)):

- **`training_sessions` table:** tracks `session_id`, `source`, `mode`, `started_at`, `ended_at`, `status`, `target_episodes`, `notes`.
- **`episode_metrics` table:** stores all episode metrics after each completed episode with a `UNIQUE(session_id, session_episode_index)` constraint so repeated recording of the same episode cannot create duplicate rows, while subsequent training/simulation sessions append new sequential `episode` numbers without overwriting previous history.
- **`checkpoint_records` table:** stores `checkpoint_id`, `checkpoint_name`, `file_path`, `checkpoint_role`, `session_id`, `episode_id`, `episode`, `episode_reward`, `is_best`, `backed_up_from`, and `saved_at`.
- Existing `logs/training_metrics.json` / `.csv` files remain supported by `MetricsService._load_legacy_log_episodes()` when the SQLite database has no records.

---

## 4. API Endpoints

Added/updated in [routes.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/api/routes.py) with Pydantic schemas in [api.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/schemas/api.py):

| Method | Endpoint | Behavior |
|---|---|---|
| `GET` | `/api/training/status` | Returns `TrainingStatusResponse` (`training_active`, `agent_loaded`, `weights_loaded`, `model_trained`, `active_session_id`, `current_episode`, `total_episodes`, `successful_episodes`, `failed_episodes`, `total_collisions`, `average_reward`, `best_reward`, `best_checkpoint`, `latest_checkpoint`, `database_path`) |
| `GET` | `/api/training/metrics` | Returns `TrainingMetricsResponse` with aggregate analytics, checkpoint list, and chronological episode metrics (or empty state `metrics_available=false` with `None` averages) |
| `GET` | `/api/training/history` | Supports optional `session_id` and `limit` query parameters; returns `TrainingHistoryResponse` with `sessions`, `episodes`, and `checkpoints` |
| `GET` | `/api/training/episodes/{episode_id}` | Returns `EpisodeDetailResponse` (`episode` + linked `checkpoint`) for a persisted `episode_id`, or `HTTP 404` when not found |

---

## 5. Analytics Dashboard Features

Created [TrainingAnalyticsSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/TrainingAnalyticsSection.jsx) and wired it into [App.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/App.jsx) and [client.js](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/api/client.js) without altering the existing layout:

- **A. Training Overview:** Total Episodes, Current Episode, Average Reward, Successful Episodes, and Collision Count KPI cards.
- **B. Training Charts (Recharts):** Reward per Episode, Average Reward Trend, DQN Loss over Time, Epsilon Decay, and Collision Count per Episode, with explicit empty-state placeholders when no data or metric series exists.
- **C. Driving Performance:** Average Speed (`km/h`), Avg Distance Travelled (`m`), Avg Episode Duration (`s`), Avg Train / Inference Time, and a Success/Failure Outcome Distribution bar chart (`Success`, `Collision`, `Timeout`, `Stopped`).
- **D. Training History:** Session filter dropdown (`All Sessions` or specific `session_id`), reverse-chronological episode table displaying metrics and timestamps (`Not Available` when absent), and interactive row inspection querying `GET /api/training/episodes/{episode_id}`.

---

## 6. Chart Data Sources

Every Recharts component in [TrainingAnalyticsSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/TrainingAnalyticsSection.jsx) reads directly from backend API responses:
- **Reward per Episode:** `episodes[].reward` (`total_reward`) from `GET /api/training/history` / `GET /api/training/metrics`.
- **Average Reward Trend:** `episodes[].running_average_reward` computed chronologically from persisted episode rewards.
- **DQN Loss over Time:** `episodes[].loss` (rendered only when at least one non-null loss exists; otherwise displays empty state).
- **Epsilon Decay:** `episodes[].epsilon` (rendered only when at least one non-null epsilon exists; otherwise displays empty state).
- **Collision Count per Episode:** `episodes[].collisions` across persisted episodes.
- **Success / Failure Distribution:** Counts grouped by `episodes[].outcome` (`success`, `collision`, `timeout`, `stopped`).

---

## 7. Checkpoint Management Details

Implemented in [dqn_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/dqn_service.py) and surfaced in [TrainingAnalyticsSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/TrainingAnalyticsSection.jsx):

- Tracks checkpoint name, saved timestamp (`saved_at`), associated training `episode` / `episode_id`, recorded `episode_reward`, file presence on disk (`exists_on_disk`), and active load state (`loaded_in_agent`).
- **Best-Model Protection:** Before overwriting `checkpoints/dqn_best.weights.h5`, `train_on_local_env()` compares the new episode reward against `TrainingHistoryStore.get_best_recorded_reward("dqn_training")` across all prior sessions. If strictly improved and a prior `dqn_best.weights.h5` exists, `_backup_best_checkpoint()` copies the prior file to `checkpoints/backups/dqn_best_backup_<timestamp>.weights.h5` and stores `backed_up_from` in `checkpoint_records`.
- Unindexed weight files found in `checkpoints/` are marked `checkpoint_role="external"` (`is_best=False`) so unverified weights are never labeled as trained or best-performing without recorded training evidence.

---

## 8. Testing Results

| Check | Result | Details |
|---|---|---|
| Full Backend Unit & Integration Suite (`.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`) | **PASSED (21/21 tests in 3.309s)** | Verified Phase 2 (`test_simulation_engine.py`, 7 tests), Phase 4 (`test_cnn_perception.py`, 4 tests), Phase 5 (`test_dqn_autonomous.py`, 6 tests), and Phase 6 ([test_training_analytics.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/tests/test_training_analytics.py), 4 tests): empty state without fake metrics, duplicate `(session_id, session_episode_index)` rejection, SQLite persistence across store restarts, multi-session DQN episode appending + `checkpoints/backups/` best-checkpoint preservation (`_FakeQNetwork`/`_FakeDQNAgent` used for TF-free unit execution), simulation episode persistence (`loss=None`), and `HTTP 404` on unknown `episode_id`. |
| Live HTTP API & Restart Persistence Probe (`verify_phase6.py` on `uvicorn` ports `8012` -> `8013` with isolated temp `TRAINING_DB_PATH`) | **PASSED (`PHASE_6_E2E_CHECKS_OK`, exit code 0)** | Confirmed empty state (`total_episodes=0`, `/api/training/episodes/1` -> `404`), drove local simulation episodes to collision (`ep_id=1`, `total=2`, `outcome=collision`, `avg_speed=17.24 km/h`, `loss=None`), then terminated `uvicorn` and restarted a fresh server instance against the same SQLite DB confirming `total_episodes=2` and `ep_id=1` persisted cleanly across restart. |
| Frontend JS/JSX & Recharts Bundle Check (`.\node_modules\.bin\esbuild.cmd src\main.jsx --bundle --format=esm --jsx=automatic`) | **PASSED (271ms, 2.0mb bundle)** | Confirmed `src/App.jsx`, `src/api/client.js`, `src/components/TrainingAnalyticsSection.jsx`, and all Recharts/React imports parse and bundle cleanly with zero syntax or module resolution errors. |
| Original Files Integrity (`git diff -- agent/ carla_env/ models/ training/ utils/`) | **PASSED** | Empty diff; original CNN, DQN, CARLA stub, preprocessing, and training files untouched. |

---

## 9. Known Limitations

1. **TensorFlow Blocked on Windows Host:** Importing `tensorflow` fails on this host due to Windows Application Control (`ImportError: DLL load failed while importing _pywrap_tfe: An Application Control policy has blocked this file.`). Live DQN RL training (`POST /api/agent/train`) and real checkpoint weight generation therefore return `HTTP 503` here and must run on an environment allowing TensorFlow native extensions (e.g., Linux/WSL2).
2. **Vite / Rollup Native Addon Blocked on Host:** On this Windows host, `vite` / `npm run build` fails to load `rollup.win32-x64-msvc.node` under Application Control (`ERR_DLOPEN_FAILED`), preventing live Vite dev-server rendering here even though `esbuild` bundles the full React + Recharts frontend cleanly.
3. **No Pretrained Checkpoints Yet:** `checkpoints/` and `logs/` start empty until real training episodes or simulation episodes are recorded.
4. **CARLA Simulator Not Connected:** `carla` SDK and server are not installed on this machine; simulation runs use `local_fallback`.

---

## 10. Windows PowerShell Commands to Run the Project

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`, requires host exception for Rollup `.node` addon or Linux/WSL2 environment):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser once both servers are running.
