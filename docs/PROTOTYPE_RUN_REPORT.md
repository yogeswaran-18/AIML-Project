# Prototype Run & Validation Report

**Project Name:** AI Autonomous Driving Using Reinforcement Learning (CARLA Simulation)

---

## 1. Project Audit Results

Audited the full project tree (`backend/`, `frontend/`, `agent/`, `models/`, `carla_env/`, `training/`, `utils/`, `docs/`, `.gitignore`, `requirements.txt`, `README.md`):
- **Frontend Rollup Native Addon Blocker Identified & Resolved:** On this Windows host, Application Control blocked `@rollup/rollup-win32-x64-msvc/rollup.win32-x64-msvc.node` (`ERR_DLOPEN_FAILED`), preventing `vite` dev/build execution. Resolved cleanly by switching Rollup in [frontend/package.json](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/package.json) to Rollup's official pure-WebAssembly build (`"rollup": "npm:@rollup/wasm-node@^4.69.3"`), restoring both `npm run build` (`vite build`) and `npm run dev`.
- **Cold-Start Import Lock Bottleneck Identified & Resolved:** During live testing, spawning 3 concurrent TensorFlow import threads (`ai_service`, `perception_service`, `dqn_service`) held Python's global import lock while Windows scanned TensorFlow `.pyd` DLLs, stalling `/api/health`. Fixed cleanly in [routes.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/api/routes.py) (`precheck_non_tf_modules()`) and [main.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/main.py) (`_init_ai_sequential()`), reducing `/api/health` latency to **`4.69 ms`**.
- **Original ML/RL Modules Preserved:** `agent/dqn_agent.py`, `models/cnn_model.py`, `carla_env/env.py`, `training/train.py`, and `utils/preprocess.py` remain untouched (`git diff -- agent/ carla_env/ models/ training/ utils/` is empty).

---

## 2. Changes Made During Prototype Validation

1. [frontend/package.json](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/package.json) & `frontend/package-lock.json`: Switched `rollup` devDependency to official `npm:@rollup/wasm-node@^4.69.3`.
2. [backend/app/api/routes.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/api/routes.py): Added cached `precheck_non_tf_modules()` so `carla_env.env` and `utils.preprocess` are verified before background TensorFlow initialization.
3. [backend/app/main.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/main.py): Serialized background TensorFlow initialization (`_init_ai_sequential`) so one failed TF DLL scan fails fast across all 3 AI services without redundant blocking.
4. [start_prototype.ps1](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/start_prototype.ps1): Created safe Windows PowerShell launcher verifying dependencies, preventing duplicate ports/processes (`8000`, `5173`), starting FastAPI & Vite, checking HTTP readiness, and supporting `-StopOnly` process-tree cleanup.

---

## 3. Component Statuses

| Component | Runtime Status | Observed Details |
|---|---|---|
| **Backend (`FastAPI` + `Uvicorn`)** | **OPERATIONAL** | Starts cleanly on `http://127.0.0.1:8000`; `30/30` endpoints + SSE verified (`avg=11.74 ms`, `/api/health=4.69 ms`). |
| **Frontend (`React` + `Vite` + `Recharts`)** | **OPERATIONAL** | `npm run build` (`vite build`) passed (`458` modules, `5.81s`); `npm run dev` (`http://127.0.0.1:5173`) serves HTML, compiled JSX components, and `/api` proxy cleanly (`LIVE_PROTOTYPE_PROXY_VERIFIED_OK`). |
| **CNN Perception (`models/cnn_model.py`)** | **UNAVAILABLE ON HOST** | Code/gating/OpenCV preprocessing active; live `tensorflow` import fails on host (`ImportError: DLL load failed while importing _pywrap_tensorflow_internal: An Application Control policy has blocked this file`). Reported honestly as `model_unavailable` without fake outputs. |
| **DQN Agent (`agent/dqn_agent.py`)** | **UNAVAILABLE ON HOST** | Same host Application Control policy blocks TensorFlow native DLLs, and no pretrained weights exist in `checkpoints/`. Reported honestly as `unavailable` (`HTTP 503` on `/api/agent/start` and `/api/agent/train`). |
| **Local Simulation (`LocalFallbackSimulationAdapter`)** | **OPERATIONAL** | Verified live over Vite proxy (`accelerate` -> `4.75 km/h`, `turn_left` -> `-18.0 deg`, obstacle detection, SSE stream) and unit tests (`2.799 ms/step` avg). |
| **CARLA Simulator Bridge** | **NOT CONNECTED** | Official `CarlaSimulationAdapter` ready; `carla` Python package not installed and no CARLA server on `127.0.0.1:2000`. Returns `HTTP 503` / `connected=False` without blocking Local Simulation. |
| **Database (`SQLite` `logs/training_history.db`)** | **OPERATIONAL** | Verified schema creation, duplicate protection, cross-restart persistence, and empty-state reporting. |

---

## 4. Automated & Live Verification Results (`PASS` / `FAIL` / `NOT TESTED`)

| Verification Check | Result | Details |
|---|---|---|
| Backend startup (`uvicorn`) & `/api/health` | **PASS** | Starts cleanly; `/api/health -> 200` (`4.69 ms`) |
| Frontend production build (`cd frontend; npm run build`) | **PASS** | `vite v7.3.8` transformed `458` modules cleanly in `5.81s` |
| Frontend dev server & Vite `/api` proxy (`verify_live_prototype.py`) | **PASS** | HTML `200`, JSX modules `200`, SSE `200`, live controls & telemetry verified |
| API connectivity (`verify_phase8.py`, `30/30` endpoints) | **PASS** | `min=3.53 ms`, `avg=11.74 ms`, `max=42.20 ms` |
| Automated unit & integration suite (`unittest discover -s backend/tests -v`) | **PASS (`28/28` in `33.208s`)** | Covers simulation physics, collisions, CNN preprocessing/gating, DQN updates/safety stops (`_FakeQNetwork`/`_FakeDQNAgent`), SQLite persistence, and CARLA guards |
| Launcher script (`.\start_prototype.ps1` + duplicate guard + `-StopOnly`) | **PASS** | Launched both servers, passed HTTP checks, blocked duplicate port launch, and stopped cleanly |
| Live TensorFlow CNN inference on host | **NOT TESTED** | Blocked by host Windows Application Control (`_pywrap_tensorflow_internal.pyd`) |
| Live TensorFlow DQN training/inference on host | **NOT TESTED** | Blocked by host Windows Application Control (`_pywrap_tensorflow_internal.pyd`) |
| Interactive Chrome DOM click walkthrough | **NOT TESTED** | `chrome_devtools` MCP remote debugging toolset unavailable in browser subagent; HTTP/JSX serving verified via `verify_live_prototype.py` |
| Live CARLA server connection & control | **NOT TESTED** | `carla` SDK absent and no CARLA server running on `127.0.0.1:2000` |

---

## 5. Known Limitations & Screenshots Note

- **TensorFlow DLL Policy Block:** Running real CNN/DQN TensorFlow weights requires permitting TensorFlow's native `.pyd`/`.dll` files in Windows Application Control or running the Python backend inside WSL2/Linux.
- **CARLA External Requirement:** Running Real CARLA mode requires CARLA Server (e.g., `0.9.15`) + matching `carla` Python package.
- **Screenshots:** No browser screenshots were captured in this run because `chrome_devtools` remote debugging was not attached in the browser QA subagent.

---

## 6. Exact Windows PowerShell Commands to Run

### Option A — Automated Launcher Script (Recommended)
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\start_prototype.ps1
```
To stop both servers cleanly later:
```powershell
.\start_prototype.ps1 -StopOnly
```

### Option B — Manual Two-Terminal Startup
**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 