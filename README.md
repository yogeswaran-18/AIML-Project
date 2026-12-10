# AI Autonomous Driving Using Reinforcement Learning (CARLA Simulation)

Full-stack autonomous driving simulation, CNN perception, Deep Q-Network (DQN) reinforcement learning, persistent analytics, and CARLA integration platform built around the original `AIML-Project` codebase.

---

## Overview

This repository preserves the original Python ML/RL research modules (`models/cnn_model.py`, `agent/dqn_agent.py`, `utils/preprocess.py`, `carla_env/env.py`, `training/train.py`) untouched while integrating them into:

- **FastAPI Backend (`backend/`)** exposing REST and Server-Sent Events (SSE) endpoints for simulation control, CNN perception, DQN autonomous driving, persistent SQLite training analytics, and official CARLA simulator connectivity.
- **React Dashboard (`frontend/`)** built with Vite, Tailwind CSS, and Recharts featuring live 2D simulation visualization, vehicle telemetry, obstacle & collision monitoring, CNN/DQN panels, training charts, CARLA status, Project Information, and a guided 9-step **Presentation / Demo Mode**.

---

## System Architecture

```text
React + Tailwind + Recharts Frontend (frontend/src/)
   ├─ REST (fetch) & Live SSE (/api/simulation/stream)
   ▼
FastAPI API Layer (backend/app/main.py, api/routes.py, schemas/api.py)
   ├─ SimulationManager ──────────► Lifecycle, HTTP 409 mutual exclusion, error_safe_stop
   ├─ CNNPerceptionService ───────► utils/preprocess.py + models/cnn_model.py
   ├─ DQNAutonomousService ───────► agent/dqn_agent.py + target network + checkpoints/
   ├─ MetricsService & Store ─────► SQLite (logs/training_history.db)
   └─ Simulation Adapters:
        ├─ LocalFallbackSimulationAdapter ──► Multi-lane 2D engine (not CARLA)
        ├─ CarlaSimulationAdapter ──────────► Official carla.Client (RGB/Collision/Lane sensors)
        └─ ExistingCarEnvAdapter ───────────► Original carla_env/env.py stub
```

---

## Implemented Features

- **Local 2D Multi-Lane Simulation Engine:** 400 m 3-lane road, static barriers, moving traffic vehicles, bicycle-style step physics, 6 vehicle control actions (`accelerate`, `brake`, `turn_left`, `turn_right`, `maintain_lane`, `stop_vehicle`), geometric obstacle detection, and `(224, 224, 3)` perspective camera rendering.
- **CNN Visual Perception Pipeline:** OpenCV preprocessing (`224x224` resize + `/255.0`), cached model initialization, input validation (`InvalidImageError` -> `HTTP 400`), missing-weights gating, and inference timing.
- **DQN Autonomous Driving & Reinforcement Learning:** Experience replay buffer, synchronized target Q-network updates, vectorized Bellman optimization, epsilon decay, `0/1/2` control action mapping, checkpoint save/load with `checkpoints/backups/` best-model protection, and emergency `STOP_VEHICLE` safety halts.
- **Persistent Training Analytics:** SQLite storage (`logs/training_history.db`) tracking episode rewards, running averages, loss, epsilon, speed, distance, duration, collisions, timestamps, and checkpoints without duplicating records across restarts.
- **Official CARLA Bridge (`/api/carla/*`):** Connects to CARLA servers (`carla.Client`), validates/loads maps, configures synchronous mode, spawns ego vehicle and `sensor.camera.rgb`, `sensor.other.collision`, and `sensor.other.lane_invasion` sensors, and cleans up actors on disconnect.
- **Guided Demo Mode & Visual Dashboard:** 9-section presentation walkthrough with Start, Pause, Resume, Reset, Previous/Next Section, Exit, and Emergency Stop controls.

---

## Project Folder Structure

```text
AI-Auto/
  .gitignore
  README.md
  requirements.txt
  agent/
    dqn_agent.py                  # Original untouched DQN agent
  carla_env/
    env.py                        # Original untouched CarEnv stub
  models/
    cnn_model.py                  # Original untouched Keras CNN
  training/
    train.py                      # Original untouched training loop
  utils/
    preprocess.py                 # Original untouched OpenCV preprocessor
  backend/
    requirements.txt
    app/
      main.py
      api/routes.py
      core/{config.py, exceptions.py, logging.py}
      schemas/api.py
      services/{ai_service.py, carla_adapter.py, dqn_service.py, local_fallback_adapter.py, metrics_service.py, perception_service.py, simulation_adapter.py, simulation_manager.py, training_history_store.py}
      simulation/{config.py, engine.py, entities.py, perception.py, physics.py}
    tests/{test_carla_integration.py, test_cnn_perception.py, test_dqn_autonomous.py, test_simulation_engine.py, test_system_integration.py, test_training_analytics.py}
  frontend/
    index.html | package.json | vite.config.js | tailwind.config.js | postcss.config.js
    src/
      App.jsx | main.jsx | index.css | api/client.js
      components/{AutonomousAgentSection.jsx, CarlaIntegrationSection.jsx, ControlPanelSection.jsx, DemoModeSection.jsx, ObstacleMonitoringSection.jsx, OverviewSection.jsx, PerceptionSection.jsx, ProjectInfoSection.jsx, RoadCanvas.jsx, SimulationViewSection.jsx, StatusBadge.jsx, TelemetrySection.jsx, TrainingAIStatusSection.jsx, TrainingAnalyticsSection.jsx}
  docs/
    PROJECT_AUDIT.md | ARCHITECTURE.md
    PHASE_2_REPORT.md ... PHASE_9_REPORT.md
    FINAL_PROJECT_REPORT.md | DEMO_GUIDE.md | FINAL_RELEASE_REPORT.md
```

---

## Installation & Execution (Windows PowerShell)

### 1. Backend Setup & Launch (`http://127.0.0.1:8000`)
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
# Optional for live CNN/DQN inference and training:
pip install -r requirements.txt

uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Setup & Launch (`http://127.0.0.1:5173`)
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

### 3. Optional CARLA Simulator (`127.0.0.1:2000`)
```powershell
cd C:\CARLA_0.9.15
.\CarlaUE4.exe -quality-level=Low -carla-rpc-port=2000
```
*(Ensure the matching `carla` Python wheel is installed in `.venv` before connecting in Real CARLA mode.)*

### 4. Run Automated Tests
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

### 5. Original Training Script (Untouched)
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
python -m training.train
```

---

## Known Limitations

- **No Pretrained Model Weights Included:** `checkpoints/` starts empty; real `.weights.h5` weights must be generated via training on a TensorFlow-capable host.
- **CARLA Simulator Requires External Setup:** Real 3D CARLA integration requires installing CARLA Server (e.g., `0.9.15`) and the matching `carla` Python package; local 2D simulation serves as an explicit standalone fallback.
- **Host Application Control Restrictions:** On locked-down Windows hosts where Application Control blocks unsigned native `.pyd` / `.node` extensions (`tensorflow` `_pywrap_tfe.pyd` or `@rollup/rollup-win32-x64-msvc`), affected AI endpoints honestly return `HTTP 503` / `unavailable`, and running the frontend dev/build requires permitting Rollup's addon or running inside WSL2/Linux.

---

## Documentation Index

- Technical Audit & Architecture: `docs/PROJECT_AUDIT.md`, `docs/ARCHITECTURE.md`
- Phase Reports: `docs/PHASE_2_REPORT.md` – `docs/PHASE_9_REPORT.md`
- Comprehensive Reports & Demo Guide: `docs/FINAL_PROJECT_REPORT.md`, `docs/DEMO_GUIDE.md`, `docs/FINAL_RELEASE_REPORT.md`
