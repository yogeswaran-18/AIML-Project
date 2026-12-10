# Phase 7 Report: Real CARLA Simulator Integration

## 1. Phase 6 Verification Results

Before Phase 7 implementation:
- Read [docs/PHASE_6_REPORT.md](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/docs/PHASE_6_REPORT.md), [training_history_store.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/training_history_store.py), [metrics_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/metrics_service.py), [TrainingAnalyticsSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/TrainingAnalyticsSection.jsx), and [test_training_analytics.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/tests/test_training_analytics.py).
- Verified Phase 6 unit tests (`21/21` passing prior to Phase 7 additions), live analytics endpoints (`/api/training/status`, `/api/training/metrics`, `/api/training/history`, `/api/training/episodes/{episode_id}`), SQLite restart persistence (`PHASE_6_E2E_CHECKS_OK`), Recharts data binding, and preservation of original ML/RL source files (`agent/`, `carla_env/`, `models/`, `training/`, `utils/`).

---

## 2. CARLA Version and Installation Status

Direct environment audit on this Windows host (`Python 3.11.9` in `.venv`):
- **`carla` Python Package:** **Not Installed** (`importlib.util.find_spec("carla")` returned `None`).
- **Local CARLA Server Installation:** **None detected** (`CARLA_ROOT=None`, no installation directories matched `CARLA` under `C:\Program Files`, `C:\`, or user home).
- **Local CARLA RPC Port (`127.0.0.1:2000`):** **Not Listening** (socket connect timed out with `TimeoutError`).
- **Existing Repository Stub ([carla_env/env.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/carla_env/env.py)):** Synthetic random-noise stub (`np.random.rand(224, 224, 3)`), preserved untouched.
- **Required Installation for Real CARLA Execution:** Install the official CARLA Server (e.g., CARLA `0.9.15`) and matching Python wheel (`pip install carla==0.9.15` or wheel inside `PythonAPI/carla/dist/` on a supported Python/OS environment), start `CarlaUE4.exe`, and enable synchronous mode.

---

## 3. Connection Configuration

Implemented in [config.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/core/config.py) and [carla_adapter.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/carla_adapter.py):
- Environment variables supported:
  - `CARLA_HOST` (default `127.0.0.1`)
  - `CARLA_PORT` (default `2000`)
  - `CARLA_TIMEOUT_SEC` (default `2.0`)
  - `CARLA_MAP` (default `Town01`)
  - `CARLA_VEHICLE_FILTER` (default `vehicle.tesla.model3`)
  - `CARLA_SYNC_MODE` (default `true`)
  - `CARLA_FIXED_DELTA_SECONDS` (default `0.05`)
- `CarlaSimulationAdapter.connect()` validates `is_carla_sdk_installed()`, creates `carla.Client(host, port)`, configures synchronous ticking (`synchronous_mode`, `fixed_delta_seconds`), saves original `world.get_settings()` for restoration on `disconnect()`, and raises explicit `SimulationConnectionError` (`HTTP 503`) or `SimulationStateError` (`HTTP 400`) on failure without fabricating a connection.

---

## 4. Maps and Vehicle Blueprints Used

- **Maps:** Requested map (`Town01` default; UI exposes `Town01`–`Town05` plus dynamic `client.get_available_maps()` once connected) is validated against the CARLA server's available maps (`_resolve_target_map()`) and loaded via `client.load_world()`. Invalid map names raise `SimulationStateError` (`HTTP 400`).
- **Vehicle Blueprints:** Queries `world.get_blueprint_library().filter(self.vehicle_filter)` (default `vehicle.tesla.model3`, falling back to `vehicle.*` if filter yields none) and spawns via `world.try_spawn_actor()` across `world.get_map().get_spawn_points()`.
- **Cleanup:** `disconnect()` and `_spawn_ego_and_sensors()` call `sensor.stop()` + `sensor.destroy()` on all sensors and `actor.destroy()` on the ego vehicle, and restore original CARLA world settings.

---

## 5. Sensors Integrated

In `CarlaSimulationAdapter._spawn_ego_and_sensors()` ([carla_adapter.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/carla_adapter.py)):
1. **RGB Camera (`sensor.camera.rgb`):** Mounted at `(x=1.6, z=1.5)`, resolution `(224, 224)`, `fov=90`. Callback (`_on_rgb_image`) converts raw BGRA bytes into `(224, 224, 3)` RGB `uint8` arrays in a bounded queue synchronized by simulation frame and encodes PNG previews for the dashboard.
2. **Collision Sensor (`sensor.other.collision`):** Callback (`_on_collision`) records real CARLA collisions (`other_actor.type_id`, `normal_impulse`, `frame`, `timestamp`), sets `collision=True`, and triggers episode reward `-10.0` + episode termination.
3. **Lane Invasion Sensor (`sensor.other.lane_invasion`):** Callback (`_on_lane_invasion`) records crossed lane marking types (`event.crossed_lane_markings`), sets `lane_invasion=True`, and applies `-0.3` step penalty.
4. **Vehicle Telemetry:** Directly reads `ego.get_transform()`, `ego.get_velocity()`, `ego.get_acceleration()`, `ego.get_control()`, integrated position displacement (`distance_travelled_m`), and `world.get_snapshot().timestamp.elapsed_seconds`. Never substitutes `local_fallback` geometric detections or simulator state.

---

## 6. CNN Integration Results

- [simulation_manager.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/simulation_manager.py) accepts CARLA RGB `(224, 224, 3)` frames via `SimulationManager.get_latest_camera_frame()` (labeled `carla_rgb_camera`) and runs `CNNPerceptionService.run_inference()` inside `_select_action()` when CNN model & weights are loaded.
- **Current Host Status:** **NOT TESTED** live because neither a CARLA camera stream nor unblocked TensorFlow native DLLs (`_pywrap_tfe.pyd`) exist on this Windows host. BGRA->RGB frame decoding in `_on_rgb_image()` was unit-tested (`PASS`).

---

## 7. DQN Integration Results

- `SimulationManager.start_autonomous(mode="carla", ...)` feeds CARLA camera frames through `utils/preprocess.py` into `DQNAutonomousService.select_action()`, converts discrete actions (`0 -> turn_left`, `1 -> maintain_lane`, `2 -> turn_right`) into `carla.VehicleControl` via `control_action_to_carla_params()`, steps synchronous `world.tick()`, records episode metrics in SQLite when episodes terminate, and triggers `CarlaSimulationAdapter.emergency_stop()` + `STOP_VEHICLE` on emergency stop or CARLA tick failure (`error_safe_stop`).
- **Current Host Status:** Live autonomous CARLA driving is **NOT TESTED** (no CARLA server and TensorFlow DLLs blocked). Action-to-`carla.VehicleControl` parameter conversion passed unit verification.

---

## 8. API Endpoints

Added in [routes.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/api/routes.py) with schemas in [api.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/schemas/api.py) (backed by `SimulationManager` so lifecycle state is never duplicated):

| Method | Endpoint | Behavior |
|---|---|---|
| `GET` | `/api/carla/status` | Returns CARLA SDK availability, connection state, host/port, active/available maps, sync mode, spawned ego ID/blueprint, sensor active flags, collision/lane invasion events, and active simulation mode |
| `POST` | `/api/carla/connect` | Connects `CarlaSimulationAdapter`, loads selected map, spawns ego/sensors, and starts simulation (`503` if SDK/server absent, `400` if invalid map) |
| `POST` | `/api/carla/disconnect` | Stops simulation and destroys spawned CARLA sensors/ego actors |
| `GET` | `/api/carla/vehicles` | Returns live spawned CARLA vehicles and available vehicle blueprints (`503` when disconnected) |
| `GET` | `/api/carla/telemetry` | Returns live CARLA telemetry + camera preview only when CARLA is active/connected (returns `available=False` when disconnected; never substitutes local simulation telemetry) |
| `POST` | `/api/carla/reset` | Resets CARLA episode actors/sensors (`503` when disconnected) |

`POST /api/simulation/start` and `POST /api/agent/start` also accept optional `carla_map` and `carla_vehicle_filter` overrides cleanly.

---

## 9. Dashboard Changes

Added [CarlaIntegrationSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/CarlaIntegrationSection.jsx) and wired CARLA client functions and state in [client.js](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/api/client.js) and [App.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/App.jsx):
- Displays Active Simulation Mode (`Local Simulation` vs `Real CARLA Simulation`), CARLA SDK status (`Installed` / `Not Installed`), Server status (`Connected` / `Disconnected`), Host/Port/Map/Blueprint configuration, and **Connect Real CARLA** / **Reset CARLA World** / **Disconnect CARLA** buttons.
- Displays Active Map, Ego Vehicle ID/Blueprint, Sync Mode, DQN CARLA Control status, individual sensor chips (`RGB Camera`, `Collision Sensor`, `Lane Invasion`, `Vehicle Telemetry`), real CARLA camera feed (only when CARLA is connected — never displaying local 2D simulation frames as CARLA), live CARLA telemetry, and recent collision/lane-invasion events.

---

## 10. Test Results (Strict PASS / FAIL / NOT TESTED Matrix)

Full backend unit/integration suite (`.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`) passed **25/25 tests in 3.666s**, live FastAPI HTTP probe on port `8014` passed **7/7 endpoint checks**, and `esbuild` bundled the React/JSX dashboard cleanly in **160ms**. Live CARLA simulator execution remains unverified in this environment because neither `carla` SDK nor CARLA Server is installed:

| # | Test Item | Status | Evidence / Reason |
|---|---|---|---|
| 1 | CARLA server connection | **NOT TESTED** | `carla` SDK absent and port `2000` unreachable; missing-SDK rejection (`HTTP 503`) verified **PASS** |
| 2 | Map loading | **NOT TESTED** | Requires live CARLA server (`_resolve_target_map` unit validation **PASS**) |
| 3 | Vehicle spawning | **NOT TESTED** | Requires live CARLA server |
| 4 | Sensor creation | **NOT TESTED** | Requires live CARLA server |
| 5 | Camera frame capture | **NOT TESTED** | Requires live CARLA server (`_on_rgb_image` BGRA->RGB unit check **PASS**) |
| 6 | CNN inference using CARLA frames | **NOT TESTED** | Requires live CARLA camera frames + unblocked TensorFlow runtime |
| 7 | Collision detection (CARLA sensor) | **NOT TESTED** | Requires live CARLA server (`_on_collision` callback unit check **PASS**) |
| 8 | Lane invasion detection (CARLA sensor) | **NOT TESTED** | Requires live CARLA server (`_on_lane_invasion` callback unit check **PASS**) |
| 9 | Vehicle telemetry (CARLA) | **NOT TESTED** | Requires live CARLA server (`/api/carla/telemetry` disconnected guard `available=False` **PASS**) |
| 10 | DQN action selection | **NOT TESTED** | TensorFlow `_pywrap_tfe.pyd` blocked on host (`control_action_to_carla_params` mapping **PASS**) |
| 11 | Actual vehicle control in CARLA | **NOT TESTED** | Requires live CARLA server |
| 12 | Emergency stop | **NOT TESTED** | Live CARLA emergency stop requires running CARLA actor (`emergency_stop()` implemented; local simulation safety stop verified **PASS** in Phase 5 suite) |
| 13 | CARLA disconnection handling | **PASS** (API/Guard) / **NOT TESTED** (mid-run live server kill) | `/api/carla/status`, `/connect`, `/vehicles`, `/telemetry`, `/reset`, `/disconnect` cleanly report disconnected / `HTTP 503` without fallback fabrication; dropping an active CARLA RPC stream requires a running server |
| 14 | Local simulation still works | **PASS** | `local_fallback` start, manual acceleration (`3.73 km/h`), Phase 2–6 suites (`25/25` unit/integration tests), and `esbuild` JSX bundle (`160ms`) all **PASS** |

---

## 11. Known Limitations

1. **No CARLA Simulator or Python SDK Installed:** Neither `carla` Python package nor CARLA UE4 Server (`127.0.0.1:2000`) exists on this host, so tests 1–12 remain `NOT TESTED` against a real CARLA world.
2. **Windows Application Control Host Restrictions:** TensorFlow native extensions (`_pywrap_tfe.pyd`) and Rollup's native Windows addon (`rollup.win32-x64-msvc.node`) are blocked by Application Control on this machine (`esbuild.exe` succeeds cleanly for JSX bundling).
3. **No Pretrained Model Weights Yet:** Live CNN/DQN autonomous driving also awaits trained `.weights.h5` weights or explicit `allow_untrained=True`.

---

## 12. Windows PowerShell Commands to Run CARLA, Backend, and Frontend

**Terminal 1 — Start CARLA Simulator Server (on machine with CARLA installed, e.g., CARLA 0.9.15):**
```powershell
cd C:\CARLA_0.9.15
.\CarlaUE4.exe -quality-level=Low -carla-rpc-port=2000
```
*(Ensure `.venv` has the matching `carla` wheel installed before selecting Real CARLA mode.)*

**Terminal 2 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 3 — React + Vite Frontend (`http://127.0.0.1:5173`, requires host exception for Rollup native addon or Linux/WSL2 environment):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser once servers are running.
