# Prototype Architecture (`Phase 1`)

## 1. Design Goals

This architecture integrates the existing reinforcement learning and perception codebase (`models/`, `agent/`, `carla_env/`, `utils/`) into a decoupled web-based prototype **without** altering, deleting, or retraining the original Python ML/RL modules.

Key principles:
- **Zero mutation of existing ML/RL source files:** `models/cnn_model.py`, `agent/dqn_agent.py`, `carla_env/env.py`, `utils/preprocess.py`, and `training/train.py` remain untouched.
- **Explicit separation of AI vs. fallback behavior:** Real forward passes from `DQNAgent` + `build_model` are tagged `existing_dqn_cnn`; deterministic rule-based steering in the 2D fallback simulator is tagged `fallback_rule_controller`.
- **No fabricated connections or outputs:** CARLA mode checks for the real `carla` Python SDK and server; model readiness explicitly reports `model_trained: false` when no checkpoint weights are loaded; training metrics return `metrics_available: false` when `logs/` contains no recorded runs.

---

## 2. System Topology

```mermaid
flowchart LR
    FE["Frontend Dashboard<br/>React + Vite + Tailwind + Recharts"]
    API["FastAPI Backend<br/>backend/app/main.py & api/routes.py"]
    MGR["SimulationManager<br/>Background Step Worker"]
    AI["AIService<br/>models/cnn_model.py + agent/dqn_agent.py + utils/preprocess.py"]
    CARLA["CarlaSimulationAdapter<br/>(Real CARLA SDK/Server)"]
    STUB["ExistingCarEnvAdapter<br/>(Untouched carla_env/env.py)"]
    FALLBACK["LocalFallbackSimulationAdapter<br/>(2D Kinematic Lane Fallback)"]
    LOGS["logs/ & checkpoints/"]

    FE <-->|"HTTP JSON (/api/*)"| API
    API --> MGR
    API --> LOGS
    MGR --> AI
    MGR --> CARLA
    MGR --> STUB
    MGR --> FALLBACK
```

---

## 3. Repository Layout

```text
AIML-Project/
├── agent/dqn_agent.py            # Untouched existing DQN agent
├── carla_env/env.py              # Untouched existing CarEnv stub
├── models/cnn_model.py           # Untouched existing Keras CNN model
├── training/train.py             # Untouched original training script
├── utils/preprocess.py           # Untouched image preprocessor
├── backend/
│   ├── requirements.txt          # Backend-specific Python dependencies
│   └── app/
│       ├── main.py               # FastAPI app, CORS, lifespan, error handlers
│       ├── api/routes.py         # REST endpoints (/api/*)
│       ├── core/
│       │   ├── config.py         # Env-driven Settings & sys.path management
│       │   ├── logging.py        # Structured stdout logging
│       │   └── exceptions.py     # Domain exceptions mapped to HTTP codes
│       ├── schemas/api.py        # Pydantic request/response contracts
│       └── services/
│           ├── simulation_adapter.py       # BaseSimulationAdapter ABC
│           ├── carla_adapter.py            # CarlaSimulationAdapter + ExistingCarEnvAdapter
│           ├── local_fallback_adapter.py   # 2D kinematic fallback simulator + PNG encoder
│           ├── ai_service.py               # Connects existing CNN, DQN, and preprocess
│           ├── metrics_service.py          # Reads real logs from logs/
│           └── simulation_manager.py       # Thread-safe simulation lifecycle & loop
├── frontend/
│   ├── package.json              # React, Vite, Tailwind CSS, Recharts
│   ├── vite.config.js            # Dev server & /api proxy to FastAPI
│   └── src/
│       ├── api/client.js         # API client wrapper
│       └── App.jsx               # Control console, telemetry HUD, Recharts panels
└── docs/
    ├── PROJECT_AUDIT.md          # Phase 0 technical audit
    └── ARCHITECTURE.md           # This document
```

---

## 4. Backend Modules & Responsibilities

### 4.1 Configuration & Error Handling (`backend/app/core/`)
- `config.py`: Resolves `REPO_ROOT`, ensures it is on `sys.path` for importing existing top-level packages (`models`, `agent`, `carla_env`, `utils`), and reads optional environment overrides (`BACKEND_HOST`, `BACKEND_PORT`, `CARLA_HOST`, `CARLA_PORT`, `MODEL_WEIGHTS_PATH`, `LOGS_DIR`, `SIM_STEP_INTERVAL_SEC`).
- `exceptions.py`: Defines `SimulationConnectionError` (`503`), `SimulationStateError` (`400`), and `AIModelUnavailableError` (`503`), handled globally in `main.py`.

### 4.2 Simulation Adapter Interface (`backend/app/services/`)
`BaseSimulationAdapter` defines `connect()`, `disconnect()`, `is_connected()`, `reset()`, `step(action, control_source)`, and `get_latest_telemetry()`. Three concrete adapters implement it:
1. **`LocalFallbackSimulationAdapter` (`mode="local_fallback"`):** Deterministic 2D kinematic lane-keeping simulator (`speed_kmh`, `lane_offset_m`, `heading_deg`, `x`, `y`) that renders synthetic `224x224x3` perspective road frames and PNG previews without requiring CARLA or OpenCV.
2. **`ExistingCarEnvAdapter` (`mode="existing_car_env"`):** Directly wraps `carla_env.env.CarEnv` from the original repository and labels its output explicitly as the random-noise stub.
3. **`CarlaSimulationAdapter` (`mode="carla"`):** Checks `importlib.util.find_spec("carla")` and attempts a live `carla.Client(host, port)` connection; fails cleanly with `503 SimulationConnectionError` if `carla` is not installed or no server is listening.

### 4.3 AI Integration Service (`backend/app/services/ai_service.py`)
- Imports `DQNAgent` from `agent.dqn_agent` (which builds the CNN from `models.cnn_model`) and `preprocess` from `utils.preprocess`.
- Checks `MODEL_WEIGHTS_PATH` for an actual checkpoint file; when absent, reports `weights_loaded=false` and `model_trained=false`.
- Runs `agent.model.predict(...)` on observations during simulation steps and exposes exact Q-values and argmax action (`0: steer_left`, `1: keep_straight`, `2: steer_right`).
- If TensorFlow/OpenCV is unavailable in the runtime environment, reports `inference_available=false` and its `ImportError` reason rather than synthesizing Q-values.

---

## 5. REST API Contract

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, Python version, CARLA SDK presence, import status of existing modules, AI readiness |
| `GET` | `/api/simulation/status` | Active mode, connection state, episode/step counters, active control source, errors |
| `POST` | `/api/simulation/start` | Start simulation in `local_fallback`, `existing_car_env`, or `carla` mode |
| `POST` | `/api/simulation/stop` | Stop background worker and disconnect active adapter |
| `GET` | `/api/vehicle/telemetry` | Latest telemetry snapshot (`speed_kmh`, `steer`, `throttle`, `brake`, `lane_offset_m`, `reward`, preview frame) |
| `GET` | `/api/ai/decision` | Latest CNN+DQN inference output (`selected_action`, `q_values`, `model_trained`, `inference_source`) |
| `GET` | `/api/training/metrics` | Persisted episode metrics from `logs/training_metrics.{json,csv}` if present |

---

## 6. Frontend Dashboard (`frontend/`)

Built with **React**, **Vite**, **Tailwind CSS**, and **Recharts**:
- **Header Readiness Badges:** Backend health, CARLA SDK availability, and explicit `Weights: Untrained (None Loaded)` vs. loaded status.
- **Simulation Control Panel:** Select between `local_fallback`, `existing_car_env`, and `carla`, toggle AI inference control, and start/stop runs.
- **Vehicle Telemetry & Preview:** Live camera frame preview (`data:image/png;base64,...`), kinematic metrics, and control source indicator.
- **AI Decision & Charts:** Recharts `BarChart` for live Q-values (rendered only when real inference outputs exist), `LineChart` for live session speed/reward, and `LineChart` for persisted `logs/` training metrics.
