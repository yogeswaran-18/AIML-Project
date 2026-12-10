# Final Project Report: AI Autonomous Driving Using Reinforcement Learning (CARLA Simulation)

## 1. Abstract
This project presents a full-stack autonomous driving prototype built around Deep Q-Network (DQN) reinforcement learning and Convolutional Neural Network (CNN) visual perception. Starting from an existing Python codebase (`models/cnn_model.py`, `agent/dqn_agent.py`, `utils/preprocess.py`, `carla_env/env.py`, and `training/train.py`), the system preserves every original ML/RL module untouched while adding a modular FastAPI backend, a multi-lane local 2D physics simulation fallback engine, an official CARLA Python API sensor/actor adapter, persistent SQLite training analytics with checkpoint management, and a responsive React + Recharts monitoring, control, and guided presentation dashboard.

---

## 2. Introduction
Autonomous driving agents must translate high-dimensional camera images into safe, responsive control actions while respecting road boundaries and obstacles. Traditional RL scripts (`training/train.py`) operate strictly headless against simplified stubs without live telemetry visibility, persistence, safety interlocks, or interactive control. This project bridges that gap by wrapping the CNN and DQN models in an inspectable, safety-guarded web platform supporting both offline local simulation and live CARLA execution.

---

## 3. Problem Statement
The original repository contained foundational CNN and DQN classes alongside a random-noise `CarEnv` stub, but lacked:
1. A real-time simulation loop and physics/obstacle engine usable when CARLA is absent.
2. REST/SSE APIs connecting vehicle telemetry, perception, DQN decisions, and manual safety overrides.
3. Persistent storage for episode metrics, driving performance analytics, and protected best checkpoints.
4. Full official CARLA sensor/actor integration (`sensor.camera.rgb`, `sensor.other.collision`, `sensor.other.lane_invasion`).
5. A responsive dashboard with explicit separation between local simulation and real CARLA data.

---

## 4. Objectives
- Preserve original CNN (`models/cnn_model.py`), DQN (`agent/dqn_agent.py`), preprocessing (`utils/preprocess.py`), and training (`training/train.py`) source code without modification.
- Build a modular backend simulation engine (`LocalFallbackSimulationAdapter`) for multi-lane autonomous driving and geometric obstacle detection.
- Integrate CNN perception, DQN action selection, target network updates, replay memory, and safe checkpointing.
- Persist episode metrics across restarts in SQLite without duplicating or fabricating data.
- Implement official CARLA connection, map loading, vehicle spawning, sensor streaming, and safe actor teardown.
- Deliver a polished React + Recharts dashboard featuring Demo/Presentation Mode and complete project documentation.

---

## 5. Existing System
Inspection (`docs/PROJECT_AUDIT.md`) showed:
- `models/cnn_model.py`: TensorFlow/Keras Sequential CNN taking `(224, 224, 3)` RGB inputs and outputting 3 linear Q-values.
- `agent/dqn_agent.py`: `DQNAgent` with `deque(maxlen=2000)` replay memory, `gamma=0.95`, `epsilon=1.0 -> 0.01` (`decay=0.995`), unbatched per-sample replay, and **no** target network or checkpoint save/load.
- `carla_env/env.py`: `CarEnv` generating synthetic `np.random.rand(224, 224, 3)` images with `reward = 1 if action == 1 else -0.1` and random `done`.
- No pretrained model weights, no database, and no frontend or backend API existed.

---

## 6. Proposed System
The completed platform introduces a three-tier architecture around the original modules:
- **Simulation Tier:** `LocalFallbackSimulationAdapter` (Phase 2 multi-lane kinematics + geometric obstacle detection + perspective RGB frame renderer), `ExistingCarEnvAdapter` (`carla_env/env.py` wrapper), and `CarlaSimulationAdapter` (`carla.Client` + RGB/Collision/Lane sensors).
- **AI & Analytics Tier:** `CNNPerceptionService`, `DQNAutonomousService` (synced target network, vectorized Bellman updates, `checkpoints/backups/` preservation), `TrainingHistoryStore` (SQLite `logs/training_history.db`), and `MetricsService`.
- **Presentation & Control Tier:** FastAPI REST + SSE API (`/api/*`) and React + Tailwind + Recharts dashboard with Demo Mode, mutual-exclusion manual locking, and emergency stops.

---

## 7. System Architecture
```text
React + Tailwind + Recharts UI (frontend/src/)
   ├─ REST (fetch) & Live SSE (/api/simulation/stream)
   ▼
FastAPI API Layer (backend/app/api/routes.py, main.py, schemas/api.py)
   ├─ SimulationManager (lifecycle, mutual exclusion HTTP 409, error_safe_stop)
   ├─ CNNPerceptionService ──► utils/preprocess.py + models/cnn_model.py
   ├─ DQNAutonomousService ──► agent/dqn_agent.py + target network + checkpoints/
   ├─ MetricsService & TrainingHistoryStore ──► SQLite (logs/training_history.db)
   └─ Adapters:
        ├─ LocalFallbackSimulationAdapter ──► AutonomousSimulationEngine (2D physics)
        ├─ CarlaSimulationAdapter ──────────► Official CARLA Server (RGB/Collision/Lane)
        └─ ExistingCarEnvAdapter ───────────► carla_env/env.py
```

---

## 8. Technologies Used
Only technologies verified present in this project:
- **Machine Learning & RL:** Convolutional Neural Network (CNN), Deep Q-Network (DQN), TensorFlow / Keras, OpenCV (`opencv-python`), NumPy.
- **Backend & Persistence:** Python `3.11.9`, FastAPI, Uvicorn, Pydantic v2, SQLite (`sqlite3`).
- **Frontend:** React 18, Vite, Tailwind CSS, Recharts, `esbuild`.
- **Simulator Bridge:** Official CARLA Python API interface (optional external CARLA Server), plus built-in 2D Local Simulation Engine.

---

## 9. CNN Methodology
1. **Input Acquisition:** Simulation camera frames (`(224, 224, 3)`) or base64 PNG/JPEG images decoded via `cv2.imdecode` and converted BGR -> RGB.
2. **Preprocessing (`utils/preprocess.py`):** Resizes images to `(224, 224)` and normalizes pixel intensities by `/ 255.0` (safely rescaling `[0, 1]` floats to `[0, 255]` `uint8` first so double-division never occurs). Invalid shapes/`NaN`/`Inf` raise `InvalidImageError` (`HTTP 400`).
3. **Architecture (`models/cnn_model.py`):** Two `Conv2D` + `MaxPooling2D` layers (`32` and `64` filters), `Flatten`, `Dense(128, relu)`, and `Dense(3, linear)` compiled with `adam`/`mse`.
4. **Honesty & Readiness Gates:** Refuses to report untrained random weights as trained perception; returns explicit capability flags (`supports_object_detection=False`, `supports_bounding_boxes=False`).

---

## 10. DQN Methodology
1. **State & Action Space:** Consumes `(1, 224, 224, 3)` `float32` normalized camera frames and selects discrete action `0` (`turn_left`), `1` (`maintain_lane`), or `2` (`turn_right`).
2. **Target Network & Bellman Update (`DQNAutonomousService`):** Maintains a synchronized target Q-network (`_target_model`, refreshed every `50` training updates) alongside `DQNAgent.model` and `DQNAgent.memory` (`deque(maxlen=2000)`), updating targets via `r` (terminal) or `r + gamma * max_a' Q_target(s', a')` (`gamma = 0.95`).
3. **Exploration & Checkpointing:** Uses epsilon-greedy exploration during training (`1.0 -> 0.01`, decay `0.995`) and greedy `argmax` during autonomous evaluation. Saves `dqn_latest.weights.h5` and backs up prior `dqn_best.weights.h5` into `checkpoints/backups/` before replacing on strict reward improvement.

---

## 11. Simulation Implementation
- **Local Simulation Engine (`AutonomousSimulationEngine`):** 400 m multi-lane road (3 lanes), starting position `(15.0, 0.0)`, destination `(380.0, 0.0)`, 4 static obstacles, 3 moving traffic vehicles, deterministic bicycle-style step physics (`dt_sec = 0.2s`), geometric front-corridor obstacle detection (`geometric_simulator_state`), and synthetic perspective frame renderer (`224x224`).
- **Reward Preservation:** Retains `carla_env/env.py` untouched (`1` / `-0.1`). In local physics engine: `+25.0` destination reached, `-10.0` collision, or `0.6*min(speed_ratio, 1.2) - 0.25*lane_center_dist - 1.5*boundary_violation - 0.3*lane_invasion`.
- **CARLA Adapter (`CarlaSimulationAdapter`):** Connects via `carla.Client(host, port)`, validates maps (`load_world`), configures synchronous mode, spawns ego vehicle, attaches `sensor.camera.rgb`, `sensor.other.collision`, and `sensor.other.lane_invasion`, applies `carla.VehicleControl`, supports `emergency_stop()`, and destroys actors cleanly on disconnect.

---

## 12. Training and Analytics
- **SQLite History (`TrainingHistoryStore`):** Records `episode_id`, sequential `episode`, `session_id`, `source`, `total_reward`, `average_reward`, `running_average_reward`, `duration_sec`, `steps`, `collisions`, `outcome`, `average_speed_mps`, `average_speed_kmh`, `distance_travelled_m`, `loss`, `epsilon`, `training_time_sec`, `inference_time_ms`, `checkpoint_name`, and ISO timestamps. `UNIQUE(session_id, session_episode_index)` prevents duplicates and preserves historical sessions across restarts.
- **Dashboard Analytics (`TrainingAnalyticsSection.jsx`):** Recharts charts for Reward per Episode, Average Reward Trend, DQN Loss, Epsilon Decay, Collision Count, and Success/Failure distribution, plus filterable history table and checkpoint inventory.

---

## 13. Results and Testing
Observed directly after the final Phase 9 edit:
- **Backend Automated Test Suite:** **`28/28` PASS** in `5.423s` across `test_simulation_engine.py`, `test_cnn_perception.py`, `test_dqn_autonomous.py`, `test_training_analytics.py`, `test_carla_integration.py`, and `test_system_integration.py` (with Keras-compatible doubles where TensorFlow DLLs are host-blocked).
- **Live FastAPI API & Performance Check (`verify_phase8.py`, `uvicorn` on `127.0.0.1:8015`):** **`30/30` endpoints + SSE PASS** (`min=3.42ms`, `avg=15.28ms`, `max=59.54ms`), zero security exposures across `49` scanned files, local simulation step `2.7 ms`, backend RSS `~91.93 MB`.
- **Frontend Compilation:** **`esbuild` PASS** (`170ms`, `2.1mb` bundle; `DEMO_COUNT=9` verified). **Vite CLI (`npm run build`) FAIL on this Windows host** because Application Control blocks `rollup.win32-x64-msvc.node`.
- **Live TensorFlow & Live CARLA Execution:** **NOT TESTED** on this host (`_pywrap_tfe.pyd` blocked by Application Control; `carla` SDK & CARLA Server absent). Honest `unavailable` / `HTTP 503` responses verified.

---

## 14. Limitations
1. Windows Application Control on this machine blocks TensorFlow's `_pywrap_tfe.pyd` and Rollup's `rollup.win32-x64-msvc.node`, requiring Linux/WSL2 or an unblocked Windows host for live TensorFlow training/inference and Vite dev/build execution.
2. No pretrained `.weights.h5` checkpoint ships in `checkpoints/`; real weights must be trained in an unblocked TensorFlow environment.
3. Real CARLA execution requires installing an external CARLA Server (`0.9.15`) and matching `carla` Python package.

---

## 15. Future Enhancements
- Train and evaluate the CNN/DQN checkpoints over extended GPU/Linux runs in CARLA towns (`Town01`–`Town05`).
- Expand action space to continuous steering/throttle control (e.g., actor-critic architectures) while keeping DQN baseline compatibility.
- Add semantic segmentation / LiDAR sensor fusion modules in CARLA and multi-agent traffic density presets in the local engine.

---

## 16. Conclusion
The project successfully transforms the standalone `AIML-Project` CNN/DQN scripts into a modular, fault-tolerant, and presentable autonomous driving simulation and analytics system while preserving every original file untouched and upholding strict truthfulness whenever external simulators or native ML runtimes are unavailable.

---

## 17. References
1. Mnih et al., *Human-level control through deep reinforcement learning*, Nature (2015) — Deep Q-Network & Target Network formulation.
2. Dosovitskiy et al., *CARLA: An Open Urban Driving Simulator*, CoRL (2017) — Official CARLA Simulator & Python API architecture.
3. Original Repository Baseline: `https://github.com/yogeswaran-18/AIML-Project`.
4. Project Technical Audit & Phase Reports: `docs/PROJECT_AUDIT.md`, `docs/ARCHITECTURE.md`, and `docs/PHASE_2_REPORT.md` through `docs/PHASE_9_REPORT.md`.
