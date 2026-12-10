# Phase 5 Report: DQN-Based Autonomous Decision-Making

## 1. Phase 4 Verification Results

Before Phase 5 implementation and upon final verification:
- Read [docs/PHASE_4_REPORT.md](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/docs/PHASE_4_REPORT.md), [models/cnn_model.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/models/cnn_model.py), [utils/preprocess.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/utils/preprocess.py), [agent/dqn_agent.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/agent/dqn_agent.py), and [training/train.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/training/train.py).
- Verified original ML/RL source files (`agent/`, `carla_env/`, `models/`, `training/`, `utils/`) remain untouched (`git diff -- agent/ carla_env/ models/ training/ utils/` returned empty output).
- Verified `backend/tests/test_cnn_perception.py` passes (4/4 perception tests within the full `17/17` suite run in `19.103s`), confirming `utils/preprocess.py` decoding/validation, missing-weights gating (`status="missing_weights"`), cached model reuse, timing, error recovery, and honest `unavailable` reporting when TensorFlow DLLs are blocked.

---

## 2. Existing DQN Architecture & Audit Findings

Inspected [agent/dqn_agent.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/agent/dqn_agent.py), [models/cnn_model.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/models/cnn_model.py), [training/train.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/training/train.py), and [carla_env/env.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/carla_env/env.py):

- **Existing Agent (`DQNAgent` in `agent/dqn_agent.py`):**
  - Input shape: `(224, 224, 3)`, discrete action size: `3`.
  - Network (`build_model` in `models/cnn_model.py`): `Conv2D(32, 3x3, relu)` -> `MaxPooling2D(2,2)` -> `Conv2D(64, 3x3, relu)` -> `MaxPooling2D(2,2)` -> `Flatten()` -> `Dense(128, relu)` -> `Dense(3, linear)`, compiled with `adam` optimizer and `mse` loss.
  - Replay buffer: `collections.deque(maxlen=2000)` populated via `remember()`.
  - Hyperparameters: `gamma = 0.95`, `epsilon = 1.0`, `epsilon_min = 0.01`, `epsilon_decay = 0.995`.
  - Exploration: `act(state)` uses epsilon-greedy action selection (`random.randrange(3)` vs `argmax(self.model.predict(state))`).
- **Missing Components Identified in Original Code:**
  - **No Target Network:** `DQNAgent.replay()` bootstrapped next-state values from `self.model` instead of a delayed target Q-network.
  - **No Checkpoint Save/Load:** No `save_weights()` / `load_weights()` or checkpoint directory handling existed anywhere in `agent/` or `training/`.
  - **No Trained Weights or Metrics:** Zero `.h5` / `.keras` weights or saved training logs existed in the repository.
  - **Training Script Bound to Mock CARLA Stub:** `training/train.py` trains only against `carla_env/env.py` (`CarEnv`, random observations), has unbatched per-sample `fit()` inside `replay()`, and was left unmodified per project rules.

---

## 3. State and Action Representations

Implemented in [dqn_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/dqn_service.py):

- **State Representation (`prepare_state`):**
  - Accepts RGB simulation camera frames (`(H, W, 3)`). Float inputs in `[0, 1]` are normalized to `uint8` `[0, 255]` so `utils.preprocess.preprocess()` (`cv2.resize(..., (224, 224))` + `/ 255.0`) never double-divides.
  - Reshapes output to `(1, 224, 224, 3)` `float32` matching `DQNAgent` and `models/cnn_model.py`.
- **Action Space Mapping (`DQN_ACTION_TO_CONTROL`):**
  - `0` -> `turn_left` (`ControlAction.TURN_LEFT`)
  - `1` -> `maintain_lane` (`ControlAction.MAINTAIN_LANE`)
  - `2` -> `turn_right` (`ControlAction.TURN_RIGHT`)

---

## 4. Reward Function Details

Original ML/RL source files were not modified:
- **Untouched Stub Reward ([carla_env/env.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/carla_env/env.py)):** `reward = 1 if action == 1 else -0.1` with random `done` (`p < 0.01`).
- **Local Simulation Engine Reward ([engine.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/simulation/engine.py#L302-L329)):** Used when running or training on the Phase 2 `AutonomousSimulationEngine` (`local_fallback`):
  - Collision: `-10.0` (halting vehicle and terminating episode)
  - Destination reached: `+25.0` (terminating episode)
  - Driving step: `0.6 * min(speed_ratio, 1.2) - 0.25 * lane_center_dist - (1.5 if road_boundary_violation else 0.0) - (0.3 if lane_invasion else 0.0)`
  - Episode terminates on collision, destination reached, or `step_count >= max_steps_per_episode`.

---

## 5. Training and Inference Integration

- **`DQNAutonomousService` ([dqn_service.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/dqn_service.py)):**
  - Asynchronously initializes the untouched `DQNAgent(state_shape=(224, 224, 3), action_size=3)` and creates a paired target Q-network via `models.cnn_model.build_model()` synchronized at init and every `_target_update_steps = 50` training updates (`target_model.set_weights(agent.model.get_weights())`).
  - `select_action()`: runs state preprocessing + `agent.model.predict()` to compute real Q-values and selects either greedy `argmax` (`dqn_q_policy`) or epsilon-greedy (`epsilon_greedy_explore` during training). Never fabricates Q-values when TensorFlow is blocked.
  - `train_step()`: stores transitions via `agent.remember(...)`, samples minibatches from `agent.memory`, computes vectorized Bellman targets against `_target_model`, runs `agent.model.fit(...)`, and periodically syncs `_target_model`.
  - `decay_epsilon()`: decays `epsilon` by `epsilon_decay` (`0.995`) down to `epsilon_min` (`0.01`).
  - `save_checkpoint()` / `load_checkpoint()`: saves/loads `.weights.h5` weights under `checkpoints/` (`dqn_latest.weights.h5`, `dqn_best.weights.h5`).
  - `train_on_local_env()`: runs RL training episodes against `LocalFallbackSimulationAdapter`, persisting episode metrics to `logs/training_metrics.json` and saving latest/best checkpoints.
- **`SimulationManager` ([simulation_manager.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/services/simulation_manager.py)):**
  - `start_autonomous()`: checks DQN availability (`HTTP 503` via `AIModelUnavailableError` if unavailable) and enforces trained weights unless `allow_untrained=True` (`HTTP 409` / `SimulationStateError` otherwise).
  - Mutual exclusion: `apply_vehicle_control()` raises `SimulationConflictError` (`HTTP 409`) whenever `_autonomous_active` is `True`, preventing simultaneous manual and DQN commands.
  - Safety stops: `stop_autonomous()` disables autonomous mode and immediately executes `ControlAction.STOP_VEHICLE` (`control_source="autonomous_safety_stop"`). Any inference/predict exception inside `_run_loop()` automatically issues `ControlAction.STOP_VEHICLE` (`control_source="error_safe_stop"`), sets `control_mode="error_safe_stop"`, and halts the loop.

---

## 6. API Endpoints

Added in [routes.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/api/routes.py) with schemas in [api.py](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/backend/app/schemas/api.py) (prefix `/api`):

| Method | Endpoint | Behavior |
|---|---|---|
| `GET` | `/api/agent/status` | Returns `agent_loaded`, `weights_loaded`, `model_trained`, `training_status`, `autonomous_active`, `control_mode`, `epsilon`, `gamma`, `memory_size`, `target_network_synced`, `checkpoint_path`, `episode`, `step`, `current_reward`, and exact `error` if unavailable |
| `POST` | `/api/agent/start` | Starts autonomous DQN driving loop (`503` if DQN unavailable, `400` if untrained without `allow_untrained=true`) |
| `POST` | `/api/agent/stop` | Immediately disables autonomous mode and executes `STOP_VEHICLE` safety halt |
| `GET` | `/api/agent/action` | Returns latest `DQNActionDecision` (`selected_action`, `mapped_control_action`, `q_values`, `epsilon`, `selection_mode`, `reward`, `inference_time_ms`) |
| `GET` | `/api/agent/metrics` | Returns recorded training episode metrics from memory/`logs/training_metrics.json` (or `metrics_available=false`, `total_episodes=0` with no fake data) |
| `POST` | `/api/agent/train` | Executes DQN training episodes on `LocalFallbackSimulationAdapter` (`503` if TensorFlow/DQN unavailable) |

---

## 7. Dashboard Integration

- Added [AutonomousAgentSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/AutonomousAgentSection.jsx) displaying Control Mode, Training/Checkpoint Status, Selected Action (`0/1/2` + mapped command), Episode/Step, Current Reward, Epsilon/Buffer size, Checkpoint path, runtime notice/error details, optional `allowUntrained` diagnostic checkbox, **Start Autonomous Driving**, **Emergency Stop Autonomous**, and **Train DQN (3 Ep)** controls.
- Updated [ControlPanelSection.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/components/ControlPanelSection.jsx) to lock manual control buttons with `"Locked (Autonomous Active)"` while autonomous DQN mode is active.
- Wired API clients and state polling in [client.js](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/api/client.js) and [App.jsx](file:///c:/Users/HP/OneDrive/Desktop/AI-Auto/frontend/src/App.jsx).

---

## 8. Test Results

| Verification Check | Result | Observed Details |
|---|---|---|
| Backend Unit & Integration Suite (`.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`) | **PASSED (17/17 tests in 19.103s)** | Phase 2 engine (7 tests), Phase 4 CNN perception (4 tests), and Phase 5 DQN (`test_dqn_autonomous.py`, 6 tests). Real `load_agent()` honestly reports `unavailable` on this host (`_pywrap_tfe` blocked). RL mechanics (state prep, action mapping `0/1/2`, Bellman `fit()` updates, target sync, epsilon decay, checkpoint save/load, conflict `SimulationConflictError`, autonomous movement + safety stop, and `error_safe_stop` on predict exception) verified with Keras-compatible `_FakeQNetwork`/`_FakeDQNAgent` stand-ins. |
| Live FastAPI Endpoint Probe (`uvicorn backend.app.main:app` on `127.0.0.1:8011`) | **PASSED (8/8 checks, exit code 0)** | `GET /api/agent/status` -> `200` (`training_status='unavailable'`, `agent_loaded=False`, `weights_loaded=False`); `POST /api/agent/start` -> `503`; `POST /api/agent/train` -> `503`; `POST /api/agent/stop` -> `200` (`control_mode='manual'`); `GET /api/agent/action` -> `200` (`available=False`, `q_values=None`); `GET /api/agent/metrics` -> `200` (`metrics_available=False`, `total_episodes=0`); `POST /api/vehicle/control` (`accelerate`, 4 steps) -> `200` (`speed_kmh=4.23`). |
| Frontend Vite Build / Dev Server (`cd frontend; npm run build`, `verify_phase5.py`) | **BLOCKED ON HOST BY APPLICATION CONTROL** | Launching Vite (`vite build` and `vite`) on this Windows host currently fails at startup with `Error: An Application Control policy has blocked this file ... frontend\node_modules\@rollup\rollup-win32-x64-msvc\rollup.win32-x64-msvc.node (code: 'ERR_DLOPEN_FAILED')`. Earlier Vite proxy runs succeeded prior to the latest host restart; the React components themselves could not be rebuilt or served on this machine after Application Control blocked Rollup's native `.node` addon. |
| Original Files Integrity (`git diff -- agent/ carla_env/ models/ training/ utils/`) | **PASSED** | Empty diff; original ML/RL code untouched. |

---

## 9. Model Checkpoint Status

- **Trained Checkpoints in Repository:** **None** (`checkpoints/` and `logs/` do not contain saved `.h5`/`.keras` weights or `training_metrics.json`).
- **Implementation Status:** Checkpoint saving (`save_checkpoint`), loading (`load_checkpoint`), discovery (`_discover_checkpoint_path`), and target-network synchronization are implemented in `DQNAutonomousService` and unit-tested cleanly, ready for execution in an environment where TensorFlow native extensions are allowed.

---

## 10. Known Limitations

1. **Windows Application Control Blocks TensorFlow Native Extensions:** Importing `tensorflow` fails on this host with `ImportError: DLL load failed while importing _pywrap_tfe: An Application Control policy has blocked this file.` Live DQN training, checkpoint creation, and autonomous Q-value inference therefore report `unavailable` (`HTTP 503`) rather than running on-host.
2. **Windows Application Control Currently Blocks Rollup Native Addon:** After the recent host restart, Node.js fails to load `@rollup/rollup-win32-x64-msvc/rollup.win32-x64-msvc.node` (`ERR_DLOPEN_FAILED`), preventing `vite` / `vite build` from running locally until Windows Application Control permits native binaries or the frontend is run on Linux/WSL2/an unblocked host.
3. **No Pretrained Checkpoints Available:** Even where TensorFlow loads, `weights_loaded` remains `False` until training completes or a valid `.weights.h5` checkpoint is placed in `checkpoints/` or configured via `MODEL_WEIGHTS_PATH`.
4. **CARLA Simulator Not Connected:** `carla` Python SDK and CARLA server are not present in this environment; autonomous mode targets `local_fallback`.

---

## 11. Windows PowerShell Commands to Run the Project

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`, requires host permission for Rollup native addon or unblocked environment):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser once both servers are running.
