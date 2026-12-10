# Phase 4 Report: CNN-Based Perception Integration

## 1. Phase 3 Verification Results

Before starting Phase 4, Phase 3 was verified directly:
- Read `docs/PHASE_3_REPORT.md` and inspected all React dashboard components under `frontend/src/components/` and `frontend/src/App.jsx`.
- Executed `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`: **7/7 tests passed** (`0.037s`).
- Ran `verify_phase3.py` against live Vite (`127.0.0.1:5173`) and FastAPI (`127.0.0.1:8000`): all **12/12 checks passed** (`PHASE_3_PROXY_CHECKS_OK`), verifying cold-start `/api/health` (`0.86s`), CARLA `503` rejection, Start/Stop/Reset, all 6 vehicle controls, obstacle detection, SSE streaming, and real collision detection.

---

## 2. Existing CNN Architecture Details

Inspected `models/cnn_model.py`, `utils/preprocess.py`, `agent/dqn_agent.py`, and `training/train.py` (all untouched):
- **Framework:** TensorFlow / Keras (`tensorflow.keras.models.Sequential`).
- **Definition (`models/cnn_model.py` -> `build_model(input_shape, action_size)`):**
  - `Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3))` -> `MaxPooling2D(2, 2)`
  - `Conv2D(64, (3, 3), activation='relu')` -> `MaxPooling2D(2, 2)`
  - `Flatten()` -> `Dense(128, activation='relu')` -> `Dense(action_size=3, activation='linear')`
  - Compiled with `optimizer='adam'`, `loss='mse'`.
- **Expected Input Dimensions:** `(224, 224, 3)` (`(1, 224, 224, 3)` batched `float32`).
- **Output Format & Capability:** Outputs **3 linear Q-values** (action value regression for discrete driving actions `0, 1, 2`). It does **not** perform object detection and does **not** output bounding boxes or spatial obstacle coordinates.

---

## 3. Model Weights Availability

- **Trained Weights in Repository:** **None.** A recursive scan for `*.h5`, `*.keras`, `*.pb`, `*.onnx`, `*.pt`, `*.pth`, and `*.ckpt` outside `.venv/` and `node_modules/` found zero weight files.
- **Host Runtime Constraint:** On this Windows machine, `tensorflow==2.22.0` is installed in `.venv`, and `numpy`/`opencv-python` load cleanly, but importing `tensorflow` fails with `ImportError: DLL load failed while importing _pywrap_utils_exp: An Application Control policy has blocked this file.` Therefore, real TensorFlow CNN inference **cannot execute on this host** under the current Windows Application Control policy.

---

## 4. Preprocessing Details

`utils/preprocess.py` (`preprocess(image)`) uses OpenCV (`cv2.resize(image, (224, 224))`) and divides pixel values by `255.0`.

In `CNNPerceptionService` (`backend/app/services/perception_service.py`):
- `decode_base64_image()` decodes base64 PNG/JPEG payloads via `cv2.imdecode` and converts BGR -> RGB.
- `validate_frame_array()` enforces a 3-channel `(H, W, 3)` array, rejects `NaN`/`Inf` or empty/invalid shapes with `InvalidImageError` (`HTTP 400`), and normalizes `float` `[0, 1]` inputs back to `uint8` `[0, 255]` before calling `utils/preprocess.py` so `image / 255.0` never double-divides.

---

## 5. Inference Implementation

Created `backend/app/services/perception_service.py` (`CNNPerceptionService`):
- **Cached Loading:** Calls `models.cnn_model.build_model((224, 224, 3), 3)` once in `load_model()` (warmed asynchronously at FastAPI startup via `start_async_init()`), avoiding per-frame model reloading.
- **Weights Enforcement:** Checks `MODEL_WEIGHTS_PATH`, `checkpoints/`, and repo root for `.weights.h5` / `.h5` / `.keras` files. When weights are absent (`allow_untrained=False`), refuses to emit untrained outputs as perception predictions (`status="missing_weights"`).
- **Honest Failure Handling:** When TensorFlow is blocked/unavailable, reports `status="model_unavailable"`, `model_loaded=False`, `inference_successful=False`, and the exact `ImportError` without generating fake predictions.
- **Timing & Output Shaping:** Measures forward-pass duration in milliseconds (`inference_time_ms`), applies softmax over the 3 raw outputs for relative action confidence scores (`confidence_scores`), and explicitly sets `supports_object_detection=False` and `supports_bounding_boxes=False`.

---

## 6. API Endpoints

Added in `backend/app/api/routes.py` with schemas in `backend/app/schemas/api.py`:

| Method | Endpoint | Behavior |
|---|---|---|
| `GET` | `/api/perception/status` | Returns CNN readiness (`model_loaded`, `missing_weights`, `initializing`, or `model_unavailable`), weights path, expected shape, preprocessing, capability flags, and error |
| `POST` | `/api/perception/infer` | Runs preprocessing + CNN inference on `image_base64` or `SimulationManager.get_latest_camera_frame()`; returns `HTTP 400` for invalid/missing frames and structured status (`inference_successful`, `model_unavailable`, `missing_weights`, `inference_failed`) |
| `GET` | `/api/perception/latest` | Returns the latest `PerceptionResultResponse` or current readiness state |

---

## 7. Dashboard Integration

- Added `frontend/src/components/PerceptionSection.jsx` and wired `/api/perception/status`, `/api/perception/infer`, and `/api/perception/latest` in `frontend/src/api/client.js` and `frontend/src/App.jsx` without redesigning the existing Phase 3 layout.
- Displays the input camera frame preview, model/weights status (`CNN Model Not Available` when unavailable), output capability (`Action Q-Values Only (No Boxes)`), measured `Inference Time (ms)`, actual predicted label/confidence scores only when `inference_successful === true`, clear error messages, and a **"Run CNN Inference"** button.
- Explicitly distinguishes CNN perception (`models/cnn_model.py` + `utils/preprocess.py`) from Section E's local geometric obstacle detection (`geometric_simulator_state`).

---

## 8. Test Results

| Test Suite / Check | Result | Details |
|---|---|---|
| Unit Tests (`.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`) | **PASSED (11/11 in 3.582s)** | Verified Phase 2 engine (7 tests) + Phase 4 perception (4 tests): real `load_model()` honest unavailable status on this host, valid PNG decode + invalid base64/shape/`NaN` rejection (`InvalidImageError`), missing-weights gating (`status="missing_weights"`), cached model reuse (`calls=2`), inference timing, and error recovery |
| Frontend Build (`cd frontend && npm run build`) | **PASSED (453 modules, 6.01s)** | Clean production bundle with `PerceptionSection.jsx` |
| Live Phase 4 E2E Proxy Suite (`verify_phase4.py` via Vite `127.0.0.1:5173` -> FastAPI `127.0.0.1:8000`) | **PASSED (exit code 0)** | Verified `GET /api/perception/status` (`HTTP 200`), `POST /api/perception/infer` missing sim frame (`HTTP 400`), invalid base64 (`HTTP 400`), valid base64 PNG (`HTTP 200`, `status=model_unavailable`, `raw_outputs=None`), live `local_fallback` simulation camera frame `[224, 224, 3]` (`HTTP 200`, `frame_source=local_fallback_camera`, `status=model_unavailable`), and `GET /api/perception/latest` (`HTTP 200`) |
| Original Files Integrity (`git diff -- agent/ carla_env/ models/ training/ utils/`) | **PASSED** | Empty diff; original CNN, DQN, CARLA stub, preprocessing, and training script remain untouched |

---

## 9. Known Limitations

1. **Real TensorFlow CNN inference cannot execute on this Windows host:** Windows Application Control blocks TensorFlow's unsigned `.pyd` extensions (`_pywrap_utils_exp.pyd`, `_pywrap_tfe.pyd`), so `CNNPerceptionService` reports `model_unavailable` here. Live TensorFlow execution requires running in an environment where TensorFlow native DLLs are permitted (e.g., Linux/WSL2 or Windows with TensorFlow allowed).
2. **No trained CNN weights exist in the repository:** Even where TensorFlow loads, `weights_loaded` will remain `False` (`status="missing_weights"`) until weights are trained and placed in `checkpoints/` or `MODEL_WEIGHTS_PATH`.
3. **Model capability scope:** `models/cnn_model.py` is a 3-output action Q-value network, not an object detector; it does not produce bounding boxes or obstacle locations.
4. **CARLA camera integration:** Live CARLA camera frames remain unavailable until a CARLA SDK + server is connected.

---

## 10. Windows PowerShell Commands to Run the Project

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`):**
```powershell
cd C:\Users\HP\OneDrive\Desktop\AI-Auto\frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser.
