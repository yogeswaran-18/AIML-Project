import React from "react";
import StatusBadge from "./StatusBadge.jsx";

export const DEMO_SECTIONS = [
  {
    id: "intro",
    stepNumber: 1,
    title: "Project Introduction",
    targetAnchor: "section-project-info",
    summary:
      "AI Autonomous Driving Using Reinforcement Learning integrates CNN visual feature extraction, DQN action selection, a multi-lane simulation engine, persistent SQLite analytics, and an optional CARLA simulator bridge behind a FastAPI + React dashboard.",
    highlights: [
      "Preserves original models/cnn_model.py, agent/dqn_agent.py, utils/preprocess.py, and carla_env/env.py.",
      "Explicitly separates Local 2D Simulation from real CARLA 3D simulation.",
      "Enforces honest status reporting (Not Available) whenever weights, TensorFlow, or CARLA are absent.",
    ],
  },
  {
    id: "architecture",
    stepNumber: 2,
    title: "System Architecture",
    targetAnchor: "section-overview",
    summary:
      "Modular three-tier architecture connecting the React + Recharts UI, FastAPI REST/SSE API layer, SQLite persistence (logs/training_history.db), AI services, and simulation adapters.",
    highlights: [
      "Frontend: React 18, Tailwind CSS, Recharts, SSE stream (/api/simulation/stream) + REST polling.",
      "Backend: FastAPI SimulationManager coordinating LocalFallbackSimulationAdapter, CarlaSimulationAdapter, CNNPerceptionService, DQNAutonomousService, and MetricsService.",
      "Safety: Loopback binding (127.0.0.1), explicit CORS whitelist, mutual exclusion (HTTP 409), and error_safe_stop.",
    ],
  },
  {
    id: "simulation",
    stepNumber: 3,
    title: "Simulation Environment",
    targetAnchor: "section-simulation",
    summary:
      "Multi-lane 2D autonomous driving physics engine (400m road, 3 lanes, static barriers, moving traffic vehicles, starting position, destination, and real-time perspective RGB rendering) plus CARLA adapter.",
    highlights: [
      "Consistent physics time step (dt_sec = 0.2s) computing speed, acceleration, steering, heading, and distance.",
      "Supports Start, Stop, Reset, Manual Hold, Fallback Rule, and Autonomous DQN control modes.",
      "Renders live 224x224 perspective camera frames streamed directly to the dashboard and AI pipeline.",
    ],
  },
  {
    id: "cnn",
    stepNumber: 4,
    title: "Camera Perception Using CNN",
    targetAnchor: "section-perception",
    summary:
      "Processes simulation RGB camera frames via utils/preprocess.py (cv2.resize to 224x224 + /255.0 normalization) into the cached TensorFlow/Keras CNN model (models/cnn_model.py).",
    highlights: [
      "Outputs 3 linear action Q-values (turn_left, maintain_lane, turn_right) — not bounding boxes.",
      "Validates frame shape, dtype scaling, and finite pixels cleanly (InvalidImageError -> HTTP 400).",
      "Refuses to emit untrained predictions unless allow_untrained diagnostic mode is requested.",
    ],
  },
  {
    id: "dqn",
    stepNumber: 5,
    title: "DQN Autonomous Decision-Making",
    targetAnchor: "section-autonomous-dqn",
    summary:
      "Wraps DQNAgent with replay memory (maxlen=2000), synced target Q-network, vectorized Bellman updates, epsilon-greedy decay, and checkpoint save/backup protection.",
    highlights: [
      "Action mapping: 0 -> turn_left, 1 -> maintain_lane, 2 -> turn_right.",
      "Rejects conflicting manual commands (HTTP 409) while autonomous DQN driving is active.",
      "Triggers immediate STOP_VEHICLE safety halt on stop or inference exception.",
    ],
  },
  {
    id: "control",
    stepNumber: 6,
    title: "Vehicle Movement and Control",
    targetAnchor: "section-controls",
    summary:
      "Supports six discrete vehicle commands (accelerate, brake, turn_left, turn_right, maintain_lane, stop_vehicle) across both API/UI buttons and autonomous loops.",
    highlights: [
      "Telemetry streams live speed (km/h), acceleration (m/s^2), steering angle, heading, and (x, y) coordinates.",
      "Manual controls automatically lock while Autonomous DQN mode owns the vehicle.",
      "Emergency Stop halts vehicle velocity cleanly at any point in the presentation.",
    ],
  },
  {
    id: "obstacles",
    stepNumber: 7,
    title: "Obstacle and Collision Monitoring",
    targetAnchor: "section-controls",
    summary:
      "Tracks static and moving obstacles ahead of the ego vehicle with corridor alignment, range distances, collision impact detection, and outer road boundary checks.",
    highlights: [
      "Clearly labeled geometric_simulator_state in Local Simulation (never disguised as CNN object detection).",
      "In Real CARLA mode, switches exclusively to sensor.other.collision and sensor.other.lane_invasion events.",
      "Collision terminates episodes (-10.0 reward) and stops the ego vehicle safely.",
    ],
  },
  {
    id: "analytics",
    stepNumber: 8,
    title: "Training Analytics",
    targetAnchor: "section-analytics",
    summary:
      "Persists every completed training and simulation episode to SQLite (logs/training_history.db) with Recharts visualizations, session filters, episode inspection, and checkpoint tracking.",
    highlights: [
      "Tracks episode reward, running average, loss, epsilon, duration, speed, distance, collisions, and timestamps.",
      "Prevents duplicate records via UNIQUE(session_id, session_episode_index) and preserves history across restarts.",
      "Protects checkpoints/dqn_best.weights.h5 by backing up previous best weights before replacement.",
    ],
  },
  {
    id: "summary",
    stepNumber: 9,
    title: "Final Performance Summary",
    targetAnchor: "section-project-info",
    summary:
      "End-to-end verified system across backend APIs, local multi-lane simulation, SQLite training history, CNN/DQN pipelines, and Presentation Mode.",
    highlights: [
      "Backend unit/integration tests, live HTTP/SSE checks, and React/Recharts JSX bundling verified.",
      "Real CARLA and live TensorFlow execution remain explicitly flagged as Not Available / NOT TESTED on restricted hosts.",
      "Zero fabricated metrics: every chart, sensor feed, and status badge reflects real backend state.",
    ],
  },
];

function displayVal(val, suffix = "") {
  if (val === null || val === undefined || val === "") return "Not Available";
  return `${val}${suffix}`;
}

export default function DemoModeSection({
  demoOpen,
  demoStatus, // "idle" | "running" | "paused"
  demoStepIndex,
  demoBusy,
  backendConnected,
  simStatus,
  telemetry,
  environment,
  perceptionLatest,
  agentAction,
  trainingMetrics,
  onStartDemo,
  onPauseDemo,
  onResumeDemo,
  onResetDemo,
  onPrevSection,
  onNextSection,
  onSelectSection,
  onExitDemo,
  onEmergencyStop,
}) {
  if (!demoOpen) return null;

  const section = DEMO_SECTIONS[demoStepIndex] || DEMO_SECTIONS[0];
  const simModeLabel = !backendConnected
    ? "Not Available"
    : simStatus?.mode === "carla"
    ? "Real CARLA Simulation"
    : simStatus?.mode === "existing_car_env"
    ? "Existing CarEnv Stub"
    : "Local 2D Simulation (Not CARLA)";

  const nearestDist =
    telemetry?.nearest_obstacle_distance_m ?? environment?.nearest_obstacle_distance_m;
  const obstacleCount = environment?.detected_obstacles?.length;
  const collisionLabel = !backendConnected
    ? "Not Available"
    : telemetry?.collision
    ? `Collision (${telemetry.collision_type})`
    : telemetry?.available
    ? "Clear (No Collision)"
    : "Not Available";

  const cnnResult =
    backendConnected && perceptionLatest?.inference_successful
      ? `${perceptionLatest.predicted_label} (${perceptionLatest.inference_time_ms ?? "—"} ms)`
      : "Not Available";

  const dqnActionLabel =
    backendConnected &&
    agentAction?.available &&
    agentAction.selected_action !== null &&
    agentAction.selected_action !== undefined
      ? `${agentAction.selected_action} (${agentAction.mapped_control_action})`
      : "Not Available";

  return (
    <section
      id="section-demo-mode"
      aria-label="Guided Demonstration and Presentation Mode"
      className="rounded-xl border border-sky-500/40 bg-gradient-to-br from-slate-900 via-slate-900 to-sky-950/30 p-5 shadow-xl shadow-black/30"
    >
      {/* Top Presentation Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Phase 9 &middot; Guided Presentation Mode
          </span>
          <h2 className="mt-0.5 text-lg font-bold text-white">
            Step {section.stepNumber} of {DEMO_SECTIONS.length}: {section.title}
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge
            tone={
              demoStatus === "running"
                ? "success"
                : demoStatus === "paused"
                ? "warning"
                : "neutral"
            }
          >
            Demo: {demoStatus === "running" ? "Running" : demoStatus === "paused" ? "Paused" : "Ready"}
          </StatusBadge>
          <StatusBadge tone={backendConnected ? "info" : "danger"}>
            {simModeLabel}
          </StatusBadge>
        </div>
      </div>

      {/* Stepper Navigation Pills */}
      <div className="mt-3 flex flex-wrap gap-1.5">
        {DEMO_SECTIONS.map((item, idx) => {
          const active = idx === demoStepIndex;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(idx)}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                active
                  ? "border-sky-400 bg-sky-500/20 text-sky-200"
                  : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
              }`}
            >
              {item.stepNumber}. {item.title}
            </button>
          );
        })}
      </div>

      {/* Guided Explanation + Live Demonstration Grid */}
      <div className="mt-4 grid gap-5 lg:grid-cols-5">
        {/* Guided Story Card */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-4 lg:col-span-2">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-sky-300">
              Guided Section Overview
            </div>
            <p className="mt-2 text-sm leading-relaxed text-slate-200">{section.summary}</p>
            <ul className="mt-3 space-y-1.5 text-xs text-slate-300">
              {section.highlights.map((pt, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400" />
                  <span>{pt}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-3">
            <a
              href={`#${section.targetAnchor}`}
              className="text-xs font-medium text-sky-400 underline-offset-2 hover:underline"
            >
              Jump to Live Section Below &darr;
            </a>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={demoStepIndex === 0}
                onClick={onPrevSection}
                className="rounded border border-slate-700 bg-slate-900 px-3 py-1 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Previous Section
              </button>
              <button
                type="button"
                disabled={demoStepIndex >= DEMO_SECTIONS.length - 1}
                onClick={onNextSection}
                className="rounded border border-sky-500/50 bg-sky-600/20 px-3 py-1 text-xs font-medium text-sky-200 hover:bg-sky-600/30 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next Section
              </button>
            </div>
          </div>
        </div>

        {/* Live Demonstration Readouts (Actual Backend Data Only) */}
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4 lg:col-span-3">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Live Demonstration Telemetry &amp; AI State
            </span>
            <span className="text-[11px] text-slate-400">
              Live backend values only — unavailable components display Not Available
            </span>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            {/* Live Camera Feed */}
            <div className="flex flex-col rounded border border-slate-800 bg-slate-900/70 p-2.5 sm:row-span-2">
              <div className="mb-1.5 text-[11px] font-medium uppercase text-slate-400">
                Camera Feed
              </div>
              <div className="flex h-32 flex-1 items-center justify-center overflow-hidden rounded border border-slate-800 bg-slate-950">
                {backendConnected && telemetry?.frame_preview_data_url ? (
                  <img
                    src={telemetry.frame_preview_data_url}
                    alt="Live demonstration simulation frame"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <span className="px-2 text-center text-[11px] text-slate-500">
                    Not Available
                  </span>
                )}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="text-[11px] uppercase text-slate-400">Position &amp; Speed</div>
              <div className="mt-1 font-mono text-xs font-semibold text-white">
                {backendConnected && telemetry?.available && telemetry.x !== null
                  ? `(${telemetry.x}, ${telemetry.y}) m`
                  : "Not Available"}
              </div>
              <div className="mt-0.5 font-mono text-xs text-sky-300">
                Speed:{" "}
                {backendConnected && telemetry?.available
                  ? displayVal(telemetry.speed_kmh, " km/h")
                  : "Not Available"}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="text-[11px] uppercase text-slate-400">CNN Perception</div>
              <div className="mt-1 font-mono text-xs font-semibold text-white">
                {cnnResult}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="text-[11px] uppercase text-slate-400">DQN Selected Action</div>
              <div className="mt-1 font-mono text-xs font-semibold text-sky-300">
                {dqnActionLabel}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/70 p-2.5">
              <div className="text-[11px] uppercase text-slate-400">Obstacles &amp; Collision</div>
              <div className="mt-1 font-mono text-xs text-white">
                Nearest:{" "}
                {backendConnected && nearestDist !== null && nearestDist !== undefined
                  ? `${nearestDist} m`
                  : "Not Available"}{" "}
                ({backendConnected && obstacleCount !== undefined ? `${obstacleCount} detected` : "—"})
              </div>
              <div className="mt-0.5 text-[11px] font-semibold text-slate-300">
                Status: {collisionLabel}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/70 p-2.5 sm:col-span-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span>
                  <strong className="text-slate-400">Episode Reward:</strong>{" "}
                  <span className="font-mono text-white">
                    {backendConnected && telemetry?.available
                      ? displayVal(telemetry.cumulative_reward)
                      : "Not Available"}
                  </span>
                </span>
                <span>
                  <strong className="text-slate-400">Recorded Episodes:</strong>{" "}
                  <span className="font-mono text-white">
                    {backendConnected ? trainingMetrics?.total_episodes ?? 0 : "Not Available"}
                  </span>
                </span>
                <span>
                  <strong className="text-slate-400">Historical Avg Reward:</strong>{" "}
                  <span className="font-mono text-white">
                    {backendConnected ? displayVal(trainingMetrics?.average_reward) : "Not Available"}
                  </span>
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Presentation Controls Footer */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-4">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={!backendConnected || demoBusy || demoStatus === "running"}
            onClick={onStartDemo}
            className="rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Start Demo
          </button>
          <button
            type="button"
            disabled={demoBusy || demoStatus !== "running"}
            onClick={onPauseDemo}
            className="rounded-lg bg-amber-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-amber-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Pause Demo
          </button>
          <button
            type="button"
            disabled={!backendConnected || demoBusy || demoStatus !== "paused"}
            onClick={onResumeDemo}
            className="rounded-lg bg-sky-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Resume Demo
          </button>
          <button
            type="button"
            disabled={!backendConnected || demoBusy}
            onClick={onResetDemo}
            className="rounded-lg bg-slate-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-600 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Reset Demo
          </button>
          <button
            type="button"
            disabled={demoBusy}
            onClick={onExitDemo}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Exit Demo
          </button>
        </div>

        <button
          type="button"
          disabled={!backendConnected || demoBusy}
          onClick={onEmergencyStop}
          className="rounded-lg bg-rose-600 px-4 py-2 text-xs font-bold text-white ring-1 ring-rose-400/60 hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-45"
        >
          Emergency Stop Vehicle
        </button>
      </div>
    </section>
  );
}
