import React, { useState } from "react";
import StatusBadge from "./StatusBadge.jsx";

export default function AutonomousAgentSection({
  agentStatus,
  agentAction,
  agentMetrics,
  backendConnected,
  agentBusy,
  onStartAutonomous,
  onStopAutonomous,
  onTrainAgent,
}) {
  const [allowUntrained, setAllowUntrained] = useState(false);

  const loaded = Boolean(backendConnected && agentStatus?.agent_loaded);
  const trained = Boolean(backendConnected && agentStatus?.model_trained);
  const autonomousActive = Boolean(backendConnected && agentStatus?.autonomous_active);
  const trainingActive = Boolean(backendConnected && agentStatus?.training_active);

  const statusTone = !backendConnected
    ? "danger"
    : !loaded
    ? "danger"
    : autonomousActive
    ? "success"
    : trained
    ? "info"
    : "warning";

  const statusText = !backendConnected
    ? "Backend Offline"
    : !loaded
    ? "DQN Not Available"
    : autonomousActive
    ? "Autonomous DQN Active"
    : trained
    ? "Ready (Checkpoint Loaded)"
    : "Untrained (No Checkpoint)";

  return (
    <section
      aria-label="Autonomous DQN Driving Mode"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Phase 5 &middot; Autonomous DQN Decision-Making
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Autonomous Driving Mode &amp; Safety Stop
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={autonomousActive ? "success" : "neutral"}>
            Control Mode: {agentStatus?.control_mode || "idle"}
          </StatusBadge>
          <StatusBadge tone={statusTone}>{statusText}</StatusBadge>
        </div>
      </div>

      {/* Controls & Safety Stop */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-lg border border-slate-800 bg-slate-950/60 p-3.5">
        <div className="space-y-1">
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={allowUntrained}
              disabled={!backendConnected || autonomousActive}
              onChange={(e) => setAllowUntrained(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-900"
            />
            Allow diagnostic autonomous run with untrained weights (never labeled as trained)
          </label>
          <div className="text-[11px] text-slate-400">
            Action Mapping: <code>0 → turn_left</code> &middot; <code>1 → maintain_lane</code> &middot;{" "}
            <code>2 → turn_right</code>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={!backendConnected || agentBusy || autonomousActive}
            onClick={() => onStartAutonomous(allowUntrained)}
            className="rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Start Autonomous Driving
          </button>

          <button
            type="button"
            disabled={!backendConnected || agentBusy}
            onClick={onStopAutonomous}
            className="rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white ring-1 ring-rose-400/50 transition hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Emergency Stop Autonomous
          </button>

          <button
            type="button"
            disabled={!backendConnected || agentBusy || autonomousActive || trainingActive || !loaded}
            onClick={onTrainAgent}
            className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {trainingActive ? "Training..." : "Train DQN (3 Ep)"}
          </button>
        </div>
      </div>

      {/* Agent Readouts */}
      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Agent Status</div>
          <div className="mt-1 text-sm font-semibold text-white">
            {loaded ? agentStatus.training_status : "Not Available"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Selected Action</div>
          <div className="mt-1 font-mono text-sm font-semibold text-sky-300">
            {agentAction?.available && agentAction.selected_action !== null
              ? `${agentAction.selected_action} (${agentAction.mapped_control_action})`
              : "None"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Episode / Step</div>
          <div className="mt-1 font-mono text-sm font-semibold text-white">
            {agentStatus ? `${agentStatus.episode} / ${agentStatus.step}` : "0 / 0"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Current Reward</div>
          <div className="mt-1 font-mono text-sm font-semibold text-white">
            {agentStatus?.current_reward !== null && agentStatus?.current_reward !== undefined
              ? agentStatus.current_reward
              : "—"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Epsilon / Buffer</div>
          <div className="mt-1 font-mono text-sm font-semibold text-white">
            {agentStatus?.epsilon !== null && agentStatus?.epsilon !== undefined
              ? `${agentStatus.epsilon} / ${agentStatus.memory_size}`
              : "Not Available"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Checkpoint</div>
          <div className="mt-1 truncate font-mono text-xs text-slate-200">
            {agentStatus?.checkpoint_path || "None"}
          </div>
        </div>
      </div>

      {(agentStatus?.error || agentAction?.error) && (
        <div className="mt-3 rounded border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
          <strong>DQN Runtime Notice:</strong> {agentStatus?.error || agentAction?.error}
        </div>
      )}

      {agentMetrics && (
        <div className="mt-3 text-xs text-slate-400">
          Training Metrics: {agentMetrics.message}
        </div>
      )}
    </section>
  );
}
