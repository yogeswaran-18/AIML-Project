# Project Technical Audit: AI Autonomous Driving Using Reinforcement Learning (CARLA Simulation)

- **Repository:** `https://github.com/yogeswaran-18/AIML-Project` (branch `main`, commit `e8d9e7cc8c2e653f3f5dc837b671ad9f515d49d5`)
- **Audit Scope:** Full read-only inspection of repository structure, source files, dependencies, pretrained weights/datasets, runtime compatibility, and architectural gaps. No existing source files were modified or deleted.

---

## 1. Repository Inventory & Readiness Summary

| Path | Size (Bytes) | Lines | Status | Role in Codebase |
|---|---:|---:|---|---|
| `README.md` | 634 | 28 | Present (minimal) | Project overview, directory summary, run command, future work |
| `requirements.txt` | 44 | 4 | Incomplete / unpinned | Lists `tensorflow`, `numpy`, `opencv-python`, `matplotlib` |
| `.gitignore` | 46 | 6 | Present | Ignores `__pycache__/`, `*.pyc`, `*.h5`, `.env`, `carla/`, `logs/` |
| `models/cnn_model.py` | 563 | 19 | Implemented (naive) | Keras Sequential CNN Q-network (`build_model`) |
| `agent/dqn_agent.py` | 1,437 | 44 | Incomplete / buggy | `DQNAgent` with replay buffer, epsilon-greedy `act`, and `replay` |
| `carla_env/env.py` | 439 | 18 | Stub / mock only | `CarEnv` returning `np.random.rand(224, 224, 3)` and synthetic rewards |
| `utils/preprocess.py` | 124 | 6 | Incomplete | `preprocess(image)` resizing to `(224, 224)` and dividing by `255.0` |
| `training/train.py` | 1,190 | 51 | Prototype loop (broken path/perf) | Imperative 50-episode training loop and `plt.show()` graph |

### Pretrained Weights & Datasets Check
- **Pretrained model weights:** **None available.** There are no `.h5`, `.keras`, `.pb`, `.onnx`, or `.pt` weight files in the repository, and `.gitignore` explicitly excludes `*.h5`. `models/cnn_model.py` constructs an untrained Sequential CNN from scratch without ImageNet/backbone transfer weights or weight loading.
- **Datasets / recorded episodes:** **None available.** No driving datasets, camera frame archives, map assets, or telemetry logs exist in the repository (`carla/` and `logs/` are gitignored and absent).

---

## 2. Existing Architecture

The repository is organized into five single-file directories with flat module boundaries (none contain `__init__.py`):

```text
AIML-Project/
├── README.md
├── requirements.txt
├── .gitignore
├── agent/
│   └── dqn_agent.py        # DQNAgent (experience replay, epsilon-greedy, single Q-network)
├── carla_env/
│   └── env.py              # CarEnv (random-noise mock environment; no CARLA client)
├── models/
│   └── cnn_model.py        # build_model(input_shape, action_size) -> tf.keras.Model
├── training/
│   └── train.py            # Top-level training script orchestrating CarEnv + DQNAgent
└── utils/
    └── preprocess.py       # OpenCV resize + 1/255 normalization
```

### Component Responsibilities (Current State)
1. **Environment (`carla_env/env.py`):** Exposes `CarEnv` with `reset()` and `step(action)`. Currently simulates nothing from CARLA—no `carla.Client`, no world/vehicle actors, no camera/collision/lane sensors, and no physics.
2. **Preprocessing (`utils/preprocess.py`):** Exposes `preprocess(image)` using `cv2.resize(image, (224, 224))` and `image / 255.0`.
3. **Model (`models/cnn_model.py`):** Exposes `build_model(input_shape, action_size)` returning a compiled Keras `Sequential` CNN. Despite `README.md` framing it as "CNN-based perception" separate from "DQN-based decision making", the CNN directly outputs Q-values for each discrete action.
4. **Agent (`agent/dqn_agent.py`):** Exposes `DQNAgent` wrapping `build_model`, a `deque(maxlen=2000)` replay buffer, `remember()`, `act()`, and `replay()`.
5. **Training Driver (`training/train.py`):** Runs 50 episodes × up to 200 steps with `state_shape = (224, 224, 3)`, `action_size = 3`, `batch_size = 32`, logging total reward per episode and plotting `rewards_history` at the end.

---

## 3. Existing ML and RL Implementation Analysis

### 3.1 CNN Q-Network (`models/cnn_model.py`)
```text
Input (224, 224, 3)
  -> Conv2D(32, 3x3, relu)   -> (222, 222, 32)
  -> MaxPooling2D(2x2)       -> (111, 111, 32)
  -> Conv2D(64, 3x3, relu)   -> (109, 109, 64)
  -> MaxPooling2D(2x2)       -> (54, 54, 64)
  -> Flatten()               -> 186,624 units
  -> Dense(128, relu)        -> 23,888,000 parameters in this single layer!
  -> Dense(action_size=3, linear)
```
- **Optimizer & Loss:** `adam` with `mse` (Mean Squared Error).
- **Key Architectural Issues:**
  - **Parameter explosion:** Flattening `(54, 54, 64)` produces `186,624` features directly into `Dense(128)`, yielding ~23.89M parameters (~91 MB in `float32` weights alone, plus ~182 MB for Adam momentum/variance states). This makes every forward/backward pass unnecessarily slow and prone to severe overfitting on visual inputs.
  - **No perception abstraction or temporal context:** Only a single raw frame is fed at a time (no frame stacking for velocity/motion estimation, no auxiliary speed/telemetry fusion, and no pretrained backbone or semantic segmentation).
  - **Loss choice:** Plain `mse` without Huber loss (`Huber` / `SmoothL1`) or gradient clipping is sensitive to Q-value outliers in early RL training.

### 3.2 DQN Agent (`agent/dqn_agent.py`)
- **Hyperparameters:** `gamma = 0.95`, `epsilon = 1.0`, `epsilon_min = 0.01`, `epsilon_decay = 0.995`, `memory = deque(maxlen=2000)`.
- **Implemented:**
  - Experience storage (`remember`)
  - Epsilon-greedy exploration (`act`)
  - Naive Q-learning update (`replay`)
- **Critical Algorithmic & Performance Bugs:**
  1. **No Target Network:** Both current `Q(s, a)` and target `r + gamma * max_a' Q(s', a')` are evaluated using the same mutable `self.model`. Without a periodically synced `target_model` (or Polyak averaging), Bellman targets shift on every update, causing Q-value divergence/oscillation.
  2. **Unbatched `predict()` and `fit()` inside `replay()`:** `replay(batch_size)` loops over all 32 sampled transitions and runs `self.model.predict(next_state)`, `self.model.predict(state)`, and `self.model.fit(state, target_f, epochs=1)` **per sample**. Calling `fit()` 32 separate times per step instead of 1 vectorized batch update destroys throughput (up to ~320,000 individual `fit()` calls and ~640,000 `predict()` calls across 50 episodes × 200 steps).
  3. **Premature Epsilon Collapse:** `epsilon *= epsilon_decay` runs inside `replay()` (every step after step 32) instead of once per episode or on a larger step schedule. Starting at `1.0` with `0.995` decay per step, `epsilon` drops below `0.01` in ~919 steps (~5 episodes), leaving ~90% of training at minimal exploration.
  4. **Excessive Replay Buffer Memory Footprint:** `train.py` stores `(1, 224, 224, 3)` `float64` arrays for both `state` and `next_state`. At `maxlen=2000`, storing 4,000 arrays of shape `(1, 224, 224, 3)` in `float64` consumes ~4.8 GB of RAM (vs. ~0.3 GB if stored once as `uint8` `(224, 224, 3)` or downscaled to `(84, 84, 3)`).
  5. **No Checkpoint Persistence:** No `save_weights` / `load_weights` / full-model serialization exists.

### 3.3 Simulated Environment (`carla_env/env.py`) & Preprocessing (`utils/preprocess.py`)
- **Synthetic Reward Signal:** `CarEnv.step(action)` assigns `reward = 1 if action == 1 else -0.1` and terminates with `done = np.random.rand() < 0.01`. Because `state` and `next_state` are independent `np.random.rand(224, 224, 3)` noise matrices, there is zero state-action-reward causality—the CNN cannot learn meaningful visual features, only a constant bias favoring `action == 1`.
- **Double Normalization Bug:** `CarEnv.reset()` and `CarEnv.step()` already produce floats in `[0.0, 1.0)`. `training/train.py` passes them to `utils/preprocess.py`, which divides by `255.0` again, shrinking inputs to `[0.0, 0.00392)`. Also, `np.random.rand` returns `float64`, whereas TensorFlow expects `float32`.

---

## 4. Current Execution Workflow

The `README.md` specifies:
```bash
pip install -r requirements.txt
python training/train.py
```

### Actual Runtime Behavior
1. **Import Resolution Failure:** Because `training/train.py` is inside `training/` and imports `from agent.dqn_agent import DQNAgent`, `from carla_env.env import CarEnv`, and `from utils.preprocess import preprocess`, running `python training/train.py` from the repository root sets `sys.path[0]` to `training/` and fails immediately with `ModuleNotFoundError: No module named 'agent'` (none of the folders have `__init__.py`, and the repo root is not on `sys.path` unless invoked as `python -m training.train` or with `PYTHONPATH=.`).
2. **Episode Loop (if `PYTHONPATH=.` is supplied):**
   - `env.reset()` generates random `(224, 224, 3)` noise -> `preprocess()` divides by `255.0` -> reshaped to `(1, 224, 224, 3)`.
   - Up to 200 steps per episode for 50 episodes: `agent.act(state)` -> `env.step(action)` -> `preprocess()` -> `agent.remember(...)`.
   - From step 33 onward, every single step executes `agent.replay(32)` with 64 `predict()` calls and 32 `fit()` calls on a ~23.9M-parameter model.
3. **Output:** Prints `Episode X: Reward = Y` to stdout and calls `plt.show()` (blocking GUI call; fails in headless/Docker/SSH environments and discards the figure once closed). No weights or logs are saved.

---

## 5. Dependencies and Compatibility Issues

### 5.1 `requirements.txt` Gaps
- **Unpinned packages (`tensorflow`, `numpy`, `opencv-python`, `matplotlib`):**
  - Unpinned `numpy` resolves to NumPy 2.x on fresh installs, which can trigger C-API ABI incompatibilities with older TensorFlow or CARLA wheels built against NumPy 1.x.
  - Unpinned `tensorflow` installs TF 2.16+ (Keras 3), which changes some Keras serialization/API behavior and **does not support native Windows GPU execution** (TensorFlow dropped native Windows GPU support after `tensorflow==2.10.x`; GPU training on Windows requires WSL2/Linux or switching to PyTorch).
- **Missing Core Libraries:**
  - `carla` client package (version-coupled to the CARLA simulator server binary, e.g., `0.9.13`, `0.9.14`, or `0.9.15`).
  - `gymnasium` (for standard RL environment contracts).
  - `PyYAML` / `pydantic` / `tensorboard` (for config, validation, and metrics).
  - Web stack (`fastapi`, `uvicorn`, `websockets`) for the planned web deployment.

### 5.2 CARLA vs. Python / TensorFlow Version Matrix Risk
- Official CARLA Python wheels historically lag behind latest Python releases (e.g., CARLA `0.9.13`/`0.9.14` target Python `3.7`–`3.8`; CARLA `0.9.15` supports up to Python `3.10` depending on platform), whereas TensorFlow `2.16+` requires Python `3.9`–`3.12`. Attempting to install CARLA + latest unpinned TensorFlow into a single environment often hits incompatible Python/NumPy constraints unless versions are explicitly pinned (or the CARLA worker runs in an isolated container/venv or uses PyTorch).

### 5.3 Local Environment Check (Observed)
- Running `python --version` and `pip list` in the local Windows workspace showed that `python.exe` and `pip.exe` on `PATH` currently resolve only to Windows Store app execution aliases (`C:\Users\HP\AppData\Local\Microsoft\WindowsApps\python.exe` and `pip.exe`) and no active Python interpreter is installed in standard local paths (`%LOCALAPPDATA%\Programs\Python`, `anaconda3`, `miniconda3`, `C:\Python*`). A clean virtual environment with pinned Python/package versions must be configured before execution.

---

## 6. Missing Components Checklist

| Category | Missing / Incomplete Component | Impact |
|---|---|---|
| **Simulation** | Real `carla` client connection, synchronous `world.tick()`, map/weather config | Currently cannot connect to or drive in CARLA |
| **Sensors** | RGB camera callback, collision sensor, lane-invasion sensor, vehicle telemetry (speed/heading) | No real perception inputs or safety failure signals |
| **Action Mapping** | Mapping discrete actions (or continuous throttle/steer/brake) to `carla.VehicleControl` | Actions currently have no physical driving meaning |
| **Reward Shaping** | Multi-term reward (lane keeping, target speed, waypoint progress, collision/off-road penalty) | Agent cannot learn safe driving behavior |
| **RL Stability** | Target Q-network, vectorized batch replay, Huber loss, Double DQN / Dueling DQN, frame stacking | Training is unstable, extremely slow, and memory-heavy |
| **Model Persistence** | Saving/loading best & periodic checkpoints (`.keras`/`.h5`/`.pt`), inference-only evaluation script | Trained policy cannot be reused or demoed |
| **Fallback Simulator** | Lightweight deterministic 2D lane/obstacle simulator for CI & non-GPU/non-CARLA dev | Impossible to test RL learning end-to-end without CARLA |
| **Configuration & Logs** | CLI flags / YAML config, structured CSV/JSONL/TensorBoard logs, saved plots | Runs are hardcoded, non-reproducible, and headless-unsafe |
| **Testing & Packaging** | `__init__.py` / `pyproject.toml`, unit tests for env, preprocessing, and agent step/replay | Direct script invocation fails; regressions go undetected |
| **Web Stack** | Backend API/WebSocket server + frontend dashboard (listed in `README.md` Future Work) | No live telemetry, video stream, or user controls |

---

## 7. Required Modifications for a Working Prototype

### Phase A: Stabilize the Existing RL Core & Local Mock Prototype (Runnable Without CARLA)
1. **Package & Import Fix:** Add `__init__.py` files (or a `pyproject.toml` editable install) and a clean CLI entrypoint (`python -m training.train`) with `if __name__ == "__main__":` guards.
2. **Pin Dependencies:** Create a reproducible dependency specification (e.g., `requirements.txt` with explicit version bounds for `numpy`, `tensorflow` or `torch`, `opencv-python`, `matplotlib`, `gymnasium`, `pydantic`).
3. **Refactor `models/cnn_model.py`:**
   - Replace the `Flatten() -> Dense(128)` bottleneck with either strided convolutions (`Conv2D(..., strides=2)` / Nature-DQN style on `84x84` or `160x90` inputs) or `GlobalAveragePooling2D()` (or a frozen/fine-tuned lightweight backbone such as `MobileNetV2`), cutting parameters from ~23.9M down to ~0.3M–2M.
   - Use `Huber` loss and gradient clipping (`clipnorm=1.0`).
4. **Fix `agent/dqn_agent.py`:**
   - Add a `target_model` synced every $N$ steps (or soft-updated via $\tau$).
   - Vectorize `replay(batch_size)`: stack `states` and `next_states` into `(batch_size, H, W, C)` tensors, perform 2 batched forward passes + 1 `train_on_batch()` / `fit()` call per replay step.
   - Store `uint8` observations in the replay buffer and normalize to `float32` on batch sampling (reduces RAM usage ~8x).
   - Move `epsilon` decay to a controlled per-episode or per-step schedule and add `save()` / `load()` checkpoint methods.
5. **Fix `utils/preprocess.py`:**
   - Handle both `uint8` (`0..255`) and normalized `float32` (`0..1`) safely (avoid double division by `255.0`), convert BGRA -> RGB when ingesting CARLA frames, and return `float32` (or `uint8` for buffer storage).
6. **Upgrade `carla_env/env.py`:**
   - Standardize on the `gymnasium.Env` API (`reset() -> (obs, info)`, `step() -> (obs, reward, terminated, truncated, info)`).
   - Provide a **Mock 2D Lane-Following Mode** (deterministic road/lane-offset state rendered into RGB frames) alongside the real CARLA backend so the RL agent can actually demonstrate measurable reward improvement locally without requiring Unreal Engine / CARLA server.
7. **Upgrade `training/train.py` & Add `eval.py`:**
   - Externalize hyperparameters, save reward/loss metrics to `logs/`, save plots via `plt.savefig(...)` (headless-safe), checkpoint best models, and add an evaluation script to run a saved policy with `epsilon = 0.0`.

### Phase B: Real CARLA Simulator Prototype Integration
1. **CARLA Client & Synchronous Loop:** Connect via `carla.Client(host, port)`, enforce `synchronous_mode = True` with fixed `delta_seconds` (e.g., `0.05`s / 20 FPS), and ensure `try/finally` actor cleanup (`vehicle`, `camera`, `collision_sensor`, `lane_sensor`) on reset and exit.
2. **Sensor & Telemetry Pipeline:** Attach an RGB `sensor.camera.rgb` (front-mounted), `sensor.other.collision`, and `sensor.other.lane_invasion`; synchronize frame queues by `frame_id`.
3. **Action Space & Reward Function:**
   - Define discrete driving primitives for DQN (e.g., 5–7 actions combining steering `{-0.5, 0.0, +0.5}` and throttle/brake) — or adopt **PPO/SAC** (as noted in `README.md` Future Work) for smooth continuous `[steer, throttle, brake]` control.
   - Shape reward around forward progress/speed within limits, lane-center alignment, and terminal penalties for collisions or lane departures.
4. **Compute & Runtime Environment:** On Windows hosts, run CARLA server natively (or in Docker) and ensure GPU acceleration for RL training (via WSL2/Linux for TF 2.16+, TF 2.10 on Windows, or PyTorch CUDA).

---

## 8. Recommended Frontend and Backend Architecture

To support the `Web deployment` goal in `README.md` without coupling UI latency to CARLA's synchronous simulation loop, adopt a decoupled three-tier architecture:

```mermaid
flowchart LR
    UI["Frontend Dashboard<br/>(React + TypeScript + Vite)"]
    API["Backend API Gateway<br/>(FastAPI + Uvicorn + WebSockets)"]
    Worker["Simulation & RL Worker<br/>(Gymnasium Env + DQN/PPO Agent)"]
    CARLA["CARLA Server / 2D Mock Env"]
    Store["Artifacts & Logs<br/>(Checkpoints + SQLite/JSONL)"]

    UI <-->|"REST (Start/Stop/Config/Models)"| API
    UI <---|"WebSocket (Telemetry + JPEG Stream)"| API
    API <-->|"IPC / Queue / Shared State"| Worker
    Worker <-->|"Synchronous Tick + Sensors"| CARLA
    Worker -->|"Save Weights & Metrics"| Store
    API -->|"Query History & Checkpoints"| Store
```

### 8.1 Backend Architecture (Python)
1. **API & Streaming Gateway (`FastAPI` + `Uvicorn`):**
   - **REST Endpoints:**
     - `POST /api/runs/start`, `POST /api/runs/stop`, `POST /api/runs/pause` — lifecycle control for training or inference evaluation.
     - `GET /api/runs`, `GET /api/runs/{id}/metrics` — historical episode rewards, collision rates, loss curves.
     - `GET /api/models` — list available saved checkpoints and training metadata.
     - `PUT /api/config` — update simulator mode (`carla` vs. `mock_2d`), town/weather, agent type (`dqn` / `ppo`), and hyperparameters.
   - **Real-Time Streams (WebSockets):**
     - `WS /ws/telemetry` — pushes throttled (10–20 Hz) JSON packets: `{episode, step, speed_kmh, steer, throttle, brake, reward, cumulative_reward, epsilon, q_values, collision, lane_invasion}`.
     - `WS /ws/video` — pushes binary JPEG-encoded front-camera frames (optionally overlaid with predicted steering vector or Grad-CAM saliency map).
2. **Simulation & Inference Worker (Isolated Process):**
   - Runs the synchronous CARLA loop (or 2D mock environment) and PyTorch/TensorFlow model inference in a dedicated worker process so WebSocket clients never stall simulation ticks.
   - Publishes the latest frame and telemetry snapshot into a non-blocking ring buffer / queue consumed by FastAPI's async broadcasters.
3. **Storage Layer:**
   - **Model Registry:** local `checkpoints/` directory with JSON sidecar metadata (hyperparameters, CARLA town, best eval reward).
   - **Metrics Store:** SQLite (or JSONL + TensorBoard event files in `logs/`) for querying training curves and replay summaries.

### 8.2 Frontend Architecture (Web Dashboard)
- **Recommended Stack:** React + TypeScript + Vite, Tailwind CSS, and ECharts or Recharts for real-time time-series plotting.
- **Core Views:**
  1. **Live Simulation Viewport:** Displays the streamed front RGB camera feed with an HTML5 Canvas HUD overlay (speedometer, steering wheel angle indicator, live Q-value / action probability bars, collision/lane-departure warnings).
  2. **Control & Scenario Panel:** Switch between **Training** and **Evaluation (Autopilot)** modes, pick `Mock 2D` vs. `CARLA` backend, select checkpoint weights, adjust `epsilon` / speed limits, and trigger emergency stop/reset.
  3. **Training Analytics Panel:** Live-updating Reward vs. Episodes chart, rolling average reward, loss curve, epsilon decay curve, and episode termination breakdown (collision vs. timeout vs. goal reached).
  4. **Run & Checkpoint Comparison:** Table of saved runs/checkpoints allowing users to inspect configs, compare metrics, and load a checkpoint directly into the live evaluation viewport.
