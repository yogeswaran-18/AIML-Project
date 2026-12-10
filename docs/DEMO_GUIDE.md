# Demonstration & User Guide

## 1. Installation Requirements
- **OS:** Windows 10/11 (or Linux / WSL2)
- **Python:** Python `3.11.9` with virtual environment at `.venv` (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `opencv-python`, `tensorflow` where allowed by host policy)
- **Node.js:** Node `>= 18` (`npm install` completed in `frontend/`)
- **Optional CARLA:** CARLA Simulator Server (e.g., `0.9.15`) + matching `carla` Python wheel in `.venv`

---

## 2. Optional CARLA Setup
1. Install CARLA Simulator (for example under `C:\CARLA_0.9.15`).
2. Install the matching `carla` Python wheel into `.venv`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install carla==0.9.15
   ```
3. Start the CARLA server before connecting from the dashboard:
   ```powershell
   cd C:\CARLA_0.9.15
   .\CarlaUE4.exe -quality-level=Low -carla-rpc-port=2000
   ```
*(If CARLA is not installed, use **Local Simulation** mode, which runs independently with zero external setup.)*

---

## 3. Backend Startup (Windows PowerShell)
Open **Terminal 1**:
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify backend health at `http://127.0.0.1:8000/api/health`.

---

## 4. Frontend Startup (Windows PowerShell)
Open **Terminal 2**:
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm run dev
```
Open `http://127.0.0.1:5173` in your browser.  
*(Note: If Windows Application Control blocks Rollup native `.node` binaries on your host, run `npm run dev` from WSL2/Linux or allow the Rollup addon in Application Control.)*

---

## 5. How to Start Simulation & Guided Demo Mode
1. Click **Open Demo Mode** in the sticky top header (or scroll directly to **Section A · Overview**).
2. Confirm **Local Simulation** (or **CARLA Simulator** if CARLA is running) is selected.
3. In Demo Mode, click **Start Demo** to start the local simulation stream automatically, step through **1. Project Introduction** to **9. Final Performance Summary** via **Next Section** / **Previous Section**, and use **Pause Demo** / **Resume Demo** at any point.

---

## 6. How to Demonstrate CNN Perception
1. Ensure the simulation is running or stepped at least once so a camera frame exists.
2. Scroll to **CNN Perception Pipeline** (`#section-perception`).
3. Click **Run CNN Inference**:
   - When TensorFlow and weights are loaded, real predicted label, confidence scores, raw outputs, and `inference_time_ms` appear.
   - When weights or TensorFlow are unavailable, the card honestly reports `missing_weights` or `CNN Model Not Available` with exact error diagnostics.

---

## 7. How to Demonstrate DQN Autonomous Driving
1. Scroll to **Autonomous Driving Mode & Safety Stop** (`#section-autonomous-dqn`).
2. Click **Train DQN (3 Ep)** (on unblocked TensorFlow hosts) to generate recorded episodes and checkpoints (`checkpoints/dqn_latest.weights.h5`, `checkpoints/dqn_best.weights.h5`).
3. Click **Start Autonomous Driving** (check *Allow diagnostic autonomous run with untrained weights* if demonstrating without a trained checkpoint).
4. Note that manual buttons in **Section D · Control Panel** automatically show **Locked (Autonomous Active)** (`HTTP 409` conflict guard).
5. Click **Emergency Stop Autonomous** (or **Emergency Stop Vehicle** in Demo Mode) to halt immediately with `STOP_VEHICLE`.

---

## 8. How to Show Training Analytics
1. Scroll to **Training Analytics & Performance Monitoring** (`#section-analytics`).
2. Review **A. Training Overview**, **B. Training Charts** (Reward, Average Reward Trend, Loss, Epsilon Decay, Collisions), **C. Driving Performance**, and **D. Training History & Checkpoint Management**.
3. Filter by session dropdown or click any episode row to inspect `/api/training/episodes/{episode_id}`. When zero records exist, charts display explicit empty states rather than fake curves.

---

## 9. How to Stop and Reset the System
- **Emergency Vehicle Stop:** Click **Emergency Stop Vehicle** (Demo Mode) or **Emergency Stop Autonomous** (`POST /api/agent/stop`).
- **Reset Simulation / Demo:** Click **Reset Demo** or **Reset Vehicle** (`POST /api/simulation/reset`).
- **Stop Backend Simulation:** Click **Stop Simulation** (`POST /api/simulation/stop`) or press `Ctrl+C` in Terminal 1 (`lifespan` safely stops training threads and disconnects adapters).

---

## 10. Troubleshooting Common Errors
| Symptom | Cause | Resolution |
|---|---|---|
| `Backend Offline` banner | FastAPI server not running on `127.0.0.1:8000` | Start `uvicorn` in Terminal 1 and click **Reconnect Now** |
| `HTTP 503` on CARLA connect | `carla` Python package missing or `CarlaUE4.exe` not listening on port `2000` | Launch CARLA server & install `carla` wheel, or switch to **Local Simulation** |
| `DQN Not Available` / `CNN Not Available` with `_pywrap_tfe` DLL error | Windows Application Control policy blocking TensorFlow `.pyd` DLLs | Run backend on WSL2/Linux or permit signed Python/TensorFlow extensions in Windows policy |
| `ERR_DLOPEN_FAILED` on `rollup.win32-x64-msvc.node` | Windows Application Control blocking Rollup native `.node` binary | Permit Rollup `.node` or run `frontend` dev/build inside WSL2/Linux |
| `HTTP 409` on manual control | Autonomous DQN driving is currently active | Click **Emergency Stop Autonomous** before issuing manual controls |
