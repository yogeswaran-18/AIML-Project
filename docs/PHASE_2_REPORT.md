# Phase 2 Report: Autonomous Driving Simulation Engine

## 1. Implementation Summary

Phase 2 builds a modular 2D multi-lane autonomous driving simulation engine and integrates it with the Phase 1 FastAPI backend and React + Vite + Tailwind + Recharts frontend, while keeping all original ML/RL files (`agent/`, `carla_env/`, `models/`, `training/`, `utils/`) untouched.

Key capabilities implemented:
- **Multi-Lane Road Environment (`backend/app/simulation/engine.py`, `entities.py`, `config.py`):**
  - 3-lane road corridor (`road_length_m = 400.0`, `lane_width_m = 3.5`, `left_boundary_y = -5.25`, `right_boundary_y = +5.25`, lane dividers at `y = -1.75` and `+1.75`).
  - Configured vehicle starting pose `(x=15.0, y=0.0)` and destination zone `(x=380.0, y=0.0, radius=8.0m)`.
  - 4 static obstacles (`obs_barrier_1`, `obs_barrier_2`, `obs_parked_3`, `obs_barrier_4`) and 3 dynamic traffic vehicles (`traffic_sedan_1`, `traffic_suv_2`, `traffic_truck_3`).
- **Vehicle Controls & Physics (`backend/app/simulation/physics.py`):**
  - Discrete high-level actions: `accelerate`, `brake`, `turn_left`, `turn_right`, `maintain_lane`, `stop_vehicle`.
  - Fixed time-step (`dt_sec = 0.1`) longitudinal acceleration/braking/rolling-drag model and bicycle steering kinematics tracking `speed_mps`, `speed_kmh`, `acceleration_mps2`, `steering_angle_deg`, `(x, y)`, `heading_deg`, and `distance_travelled_m`.
- **Geometric Obstacle & Collision Detection (`backend/app/simulation/perception.py`):**
  - Ego-frame coordinate transformation (`detect_obstacles`) reporting forward objects within `65.0 m`, longitudinal/Euclidean distances, lateral offsets, and ego-corridor flags (`detection_source = "geometric_simulator_state"`, explicitly distinct from CNN perception).
  - Bounding-box collision checks (`check_collision`) against static obstacles, traffic vehicles, and road edge barriers, plus lane-invasion and road-boundary violation detection.
- **Modular Engine Lifecycle (`AutonomousSimulationEngine`):**
  - Exposes `initialize_simulation()`, `start_simulation()`, `stop_simulation()`, `reset_simulation()`, `execute_vehicle_action()`, `update_vehicle_state()`, `detect_obstacles()`, and `check_collision()`, plus perspective RGB frame rendering (`224x224x3`) for AI/UI preview.
- **FastAPI Integration & Real-Time Streaming (`backend/app/api/routes.py`, `simulation_manager.py`, `schemas/api.py`):**
  - Preserves all Phase 1 endpoints and adds `POST /api/simulation/reset`, `POST /api/vehicle/control`, `GET /api/environment/obstacles`, and Server-Sent Events `GET /api/simulation/stream`.
  - Preserves common `BaseSimulationAdapter` compatibility across `LocalFallbackSimulationAdapter` (`local_fallback`), `ExistingCarEnvAdapter` (`existing_car_env`), and `CarlaSimulationAdapter` (`carla`, failing cleanly with HTTP `503` when CARLA SDK/server is absent and rolling back manager state safely).
- **React Dashboard Updates (`frontend/src/App.jsx`, `frontend/src/components/RoadCanvas.jsx`, `frontend/src/api/client.js`):**
  - Live HTML5 2D multi-lane road canvas showing ego vehicle, sensor range cone, traffic, static obstacles, boundaries, start, and destination.
  - Real-time SSE subscription (`EventSource` on `/api/simulation/stream`) with automatic polling fallback.
  - Interactive buttons for all 6 vehicle control actions, Reset Vehicle, Manual Hold Mode, and live geometric obstacle list.

---

## 2. Files Created

- **Simulation Engine (`backend/app/simulation/`):**
  - `backend/app/simulation/__init__.py`
  - `backend/app/simulation/config.py`
  - `backend/app/simulation/entities.py`
  - `backend/app/simulation/physics.py`
  - `backend/app/simulation/perception.py`
  - `backend/app/simulation/engine.py`
- **Tests:**
  - `backend/tests/__init__.py`
  - `backend/tests/test_simulation_engine.py`
- **Frontend Component:**
  - `frontend/src/components/RoadCanvas.jsx`
- **Documentation:**
  - `docs/PHASE_2_REPORT.md`

---

## 3. Files Modified

- `backend/app/services/simulation_adapter.py` — added `get_environment_snapshot()` to `BaseSimulationAdapter` and accepted string/int actions in `step()`.
- `backend/app/services/local_fallback_adapter.py` — delegated simulation state, physics, obstacle detection, and rendering to `AutonomousSimulationEngine`.
- `backend/app/services/carla_adapter.py` — aligned `CarlaSimulationAdapter` and `ExistingCarEnvAdapter` signatures and telemetry fields with Phase 2 schemas without modifying `carla_env/env.py`.
- `backend/app/services/simulation_manager.py` — added `reset()`, `apply_vehicle_control()`, `get_obstacles()`, `get_realtime_packet()`, `manual_mode`, and adapter rollback on failed CARLA connection attempts.
- `backend/app/schemas/api.py` — added `VehicleControlRequest`, `VehicleControlResponse`, `DetectedObstacleSchema`, `EnvironmentObstaclesResponse`, and enriched `SimulationStatusResponse` and `VehicleTelemetryResponse`.
- `backend/app/api/routes.py` — added `POST /api/simulation/reset`, `POST /api/vehicle/control`, `GET /api/environment/obstacles`, and `GET /api/simulation/stream`.
- `frontend/src/api/client.js` — added `resetSimulation`, `sendVehicleControl`, `fetchEnvironmentObstacles`, and `subscribeSimulationStream` (SSE).
- `frontend/src/App.jsx` — integrated 2D road canvas, 6 vehicle control buttons, obstacle table, physics telemetry cards, and SSE stream updates.

*(Untouched original files verified via `git diff -- agent/ carla_env/ models/ training/ utils/`: zero changes.)*

---

## 4. Simulation Architecture

```mermaid
flowchart LR
    UI["React Dashboard<br/>RoadCanvas + Recharts + Controls"]
    API["FastAPI Routes<br/>(/api/simulation/*, /api/vehicle/*, /api/environment/obstacles)"]
    MGR["SimulationManager<br/>(Thread-safe Lifecycle & SSE Stream)"]
    ADAPTER["LocalFallbackSimulationAdapter<br/>(or CarlaSimulationAdapter / ExistingCarEnvAdapter)"]
    ENG["AutonomousSimulationEngine"]
    PHYS["VehiclePhysicsModel<br/>(Acceleration, Braking, Bicycle Steering)"]
    DET["GeometricObstacleDetector<br/>(Forward Distances, Collisions, Boundaries)"]

    UI <-->|"REST + SSE (/api/simulation/stream)"| API
    API --> MGR
    MGR --> ADAPTER
    ADAPTER --> ENG
    ENG --> PHYS
    ENG --> DET
```

---

## 5. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Backend status, Python version, CARLA SDK presence, original module import status, AI readiness |
| `GET` | `/api/simulation/status` | Running state, mode, episode/step counts, control source, collision/destination flags |
| `POST` | `/api/simulation/start` | Start simulation (`local_fallback`, `existing_car_env`, or `carla`) |
| `POST` | `/api/simulation/stop` | Stop background worker and disconnect active adapter |
| `POST` | `/api/simulation/reset` | Reset ego vehicle to start pose and restore traffic/obstacles |
| `POST` | `/api/vehicle/control` | Execute `accelerate`, `brake`, `turn_left`, `turn_right`, `maintain_lane`, or `stop_vehicle` |
| `GET` | `/api/vehicle/telemetry` | Latest speed, acceleration, steering angle, `(x, y)`, heading, distance travelled, obstacle distance, collision, preview PNG |
| `GET` | `/api/environment/obstacles` | Road geometry, static obstacles, traffic vehicles, geometric forward detections, boundary flags |
| `GET` | `/api/simulation/stream` | Server-Sent Events (`text/event-stream`) pushing real-time status, telemetry, and environment snapshots |
| `GET` | `/api/ai/decision` | Real CNN+DQN inference output when TensorFlow inference is active |
| `GET` | `/api/training/metrics` | Persisted episode metrics from `logs/` (returns empty state if no training logs exist) |

---

## 6. Test Results

| Test Suite / Check | Result | Observed Details |
|---|---|---|
| Python Unit Tests (`.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`) | **PASSED (7/7 in 0.041s)** | Verified start/stop/reset, acceleration, braking, `stop_vehicle`, left/right steering, `maintain_lane`, geometric obstacle detection, static obstacle collision, road boundary violation, CARLA 503 rollback, and manager control API |
| Frontend Production Build (`cd frontend && npm run build`) | **PASSED** | `vite build` transformed 445 modules cleanly (`dist/index.html`, CSS, JS) |
| Live Backend + SSE + Vite Proxy E2E (`verify_e2e.py`) | **PASSED (exit code 0)** | Verified `GET /api/health` (`HTTP 200`), `GET /api/simulation/status` (`HTTP 200`), `GET /api/training/metrics` (`HTTP 200`), `POST /api/simulation/start` (`carla` -> `HTTP 503`; `local_fallback` -> `HTTP 200`), all 6 `POST /api/vehicle/control` actions (`HTTP 200` with verified speed/accel/steer/position/obstacle distance updates), `GET /api/environment/obstacles` (`HTTP 200`), `POST /api/simulation/reset` (`HTTP 200`), `GET /api/simulation/stream` (`HTTP 200` SSE packet), `POST /api/simulation/stop` (`HTTP 200`), and Vite proxy requests (`http://127.0.0.1:5173/`, `/api/health`, `/api/environment/obstacles`, `/api/vehicle/control`, `/api/vehicle/telemetry`, `/api/simulation/stop` all `HTTP 200`) |
| Original ML/Training Files Check (`git diff -- agent/ carla_env/ models/ training/ utils/`) | **PASSED** | Empty diff; all original files remain untouched |

---

## 7. Remaining Limitations

1. **TensorFlow blocked by host Windows Application Control policy:** On this Windows machine, importing `tensorflow` fails at `_pywrap_*` DLL load (`ImportError: DLL load failed ... An Application Control policy has blocked this file`), so `models.cnn_model` and `agent.dqn_agent` report unavailable on `/api/health` here and the local simulation uses `fallback_rule_controller` / `manual_api_control`.
2. **CARLA SDK & Server not installed:** `carla` Python package and CARLA simulator server are not present on this host; selecting `carla` mode returns `503 SimulationConnectionError` as designed, and live CARLA actor/camera integration remains for a later phase.
3. **No pretrained model weights or training logs:** `model_trained` remains `false` and `GET /api/training/metrics` remains empty until training and checkpointing are implemented in a subsequent phase.
4. **2D Kinematic Scope:** The local simulation engine models planar 2D multi-lane vehicle kinematics and geometric obstacle bounding boxes rather than 3D Unreal physics or sensor raytracing.

---

## 8. Windows PowerShell Commands to Run the Simulation

Open **two** PowerShell terminals in `C:\Users\HP\OneDrive\Desktop\AI-Auto`:

**Terminal 1 — Start the FastAPI Backend (`127.0.0.1:8000`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Start the React + Vite Frontend (`127.0.0.1:5173`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm run dev
```

Then open `http://127.0.0.1:5173` in your browser.
