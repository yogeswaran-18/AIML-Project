import React from "react";
import StatusBadge from "./StatusBadge.jsx";

const TECH_COMPONENTS = [
  "Convolutional Neural Network (CNN)",
  "Deep Q-Network (DQN)",
  "Reinforcement Learning",
  "Python",
  "FastAPI",
  "React",
  "CARLA Simulator",
];

export default function ProjectInfoSection() {
  return (
    <section
      id="section-project-info"
      aria-label="Project Information"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Phase 9 &middot; Project Information
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            AI Autonomous Driving Using Reinforcement Learning
          </h2>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {TECH_COMPONENTS.map((tech) => (
            <StatusBadge key={tech} tone="info">
              {tech}
            </StatusBadge>
          ))}
        </div>
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
            Problem Statement &amp; Objectives
          </h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            Safe autonomous driving requires mapping visual road observations into steering and
            speed control decisions while monitoring nearby obstacles, lane boundaries, and
            training stability. This system wraps the existing CNN and DQN implementation inside
            an interactive full-stack simulation, analytics, and CARLA integration platform.
          </p>
          <ul className="mt-2.5 list-disc space-y-1 pl-4 text-xs text-slate-400">
            <li>Preserve existing CNN, DQN, preprocessing, and reward logic cleanly.</li>
            <li>Provide real-time simulation monitoring, manual override, and emergency stop.</li>
            <li>Persist episode history &amp; checkpoints without fabricating unavailable metrics.</li>
            <li>Support both Local 2D fallback simulation and optional official CARLA servers.</li>
          </ul>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
            System Architecture &amp; Methodology
          </h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            RGB camera frames are preprocessed via OpenCV (<code>224x224</code> resize +{" "}
            <code>/255.0</code> normalization) into a 2-layer Conv2D Q-network outputting 3 discrete
            actions (<code>0: turn_left</code>, <code>1: maintain_lane</code>,{" "}
            <code>2: turn_right</code>). Experience replay, target Q-network updates, and SQLite
            metrics logging (<code>logs/training_history.db</code>) feed the FastAPI REST/SSE layer
            and React + Recharts dashboard.
          </p>
          <ul className="mt-2.5 list-disc space-y-1 pl-4 text-xs text-slate-400">
            <li>Local engine simulates 3-lane kinematics, static barriers, and traffic vehicles.</li>
            <li>CARLA adapter uses RGB camera, collision, and lane invasion sensors when available.</li>
          </ul>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
            Implemented Features
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-300">
            <li>Multi-lane Local Simulation Engine + 6 vehicle control commands + SSE streaming.</li>
            <li>CNN perception pipeline with image validation and missing-weights safety gates.</li>
            <li>DQN autonomous driving mode, RL training loop, checkpoint backups, and safe stop.</li>
            <li>Persistent SQLite training history, Recharts analytics, and CARLA bridge endpoints.</li>
            <li>Guided Presentation / Demo Mode with non-intrusive step navigation controls.</li>
          </ul>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
            Current Limitations &amp; Future Enhancements
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-300">
            <li>No pretrained CNN/DQN checkpoints ship inside the repository yet.</li>
            <li>CARLA Python SDK and UE4 Server must be installed separately to enable 3D CARLA.</li>
            <li>
              On hosts where Windows Application Control blocks unsigned native binaries,
              TensorFlow/Rollup fail safely with explicit notices instead of faking results.
            </li>
            <li>
              Future: multi-agent traffic scenarios, continuous steering/throttle policy control,
              and automated TensorFlow model training runs on GPU/Linux hosts.
            </li>
          </ul>
        </div>
      </div>
    </section>
  );
}
