import React from "react";
import StatusBadge from "./StatusBadge.jsx";

const MODE_OPTIONS = [
  {
    value: "local_fallback",
    label: "Local Simulation",
    subtitle: "2D multi-lane engine (not CARLA)",
  },
  {
    value: "carla",
    label: "CARLA Simulator",
    subtitle: "Live CARLA SDK & server connection",
  },
  {
    value: "existing_car_env",
    label: "Existing CarEnv Stub",
    subtitle: "Original carla_env/env.py wrapper",
  },
];

export default function OverviewSection({
  simStatus,
  telemetry,
  health,
  backendConnected,
  streamConnected,
  selectedMode,
  setSelectedMode,
  useAiControl,
  setUseAiControl,
  manualMode,
  setManualMode,
  carlaHost,
  setCarlaHost,
  carlaPort,
  setCarlaPort,
  busy,
  onStart,
  onStop,
  onReset,
}) {
  const modeLabel =
    simStatus?.mode === "carla"
      ? "CARLA"
      : simStatus?.mode === "existing_car_env"
      ? "Existing CarEnv Stub"
      : "Local Simulation";

  const vehicleStatus = !backendConnected
    ? "Disconnected"
    : telemetry?.collision
    ? `Collision (${telemetry.collision_type})`
    : telemetry?.destination_reached
    ? "Destination Reached"
    : simStatus?.running
    ? (telemetry?.speed_kmh || 0) > 0.2
      ? "Moving"
      : "Stationary (Running)"
    : "Idle / Stopped";

  const vehicleTone = !backendConnected
    ? "danger"
    : telemetry?.collision
    ? "danger"
    : telemetry?.destination_reached
    ? "success"
    : simStatus?.running
    ? "info"
    : "neutral";

  return (
    <section
      aria-label="Simulation Overview"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg shadow-black/20"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Section A &middot; Overview
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Simulation &amp; Connection Status
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={backendConnected ? "success" : "danger"}>
            Backend: {backendConnected ? "Connected" : "Disconnected"}
          </StatusBadge>
          <StatusBadge tone={streamConnected && backendConnected ? "info" : "neutral"}>
            Feed: {streamConnected && backendConnected ? "Live SSE" : "Polling"}
          </StatusBadge>
          <StatusBadge tone={simStatus?.running ? "success" : "neutral"}>
            Simulation: {simStatus?.running ? "Running" : "Stopped"}
          </StatusBadge>
          <StatusBadge tone={vehicleTone}>Vehicle: {vehicleStatus}</StatusBadge>
          <StatusBadge tone={simStatus?.mode === "carla" && simStatus?.connected ? "success" : "warning"}>
            Mode: {modeLabel}
          </StatusBadge>
        </div>
      </div>

      {/* Mode Selection */}
      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        {MODE_OPTIONS.map((opt) => {
          const active = selectedMode === opt.value;
          const disabled = !backendConnected || simStatus?.running || busy;
          return (
            <button
              key={opt.value}
              type="button"
              disabled={disabled}
              onClick={() => setSelectedMode(opt.value)}
              className={`rounded-lg border p-3 text-left transition ${
                active
                  ? "border-sky-500 bg-sky-500/10 ring-1 ring-sky-500/40"
                  : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
              } disabled:cursor-not-allowed disabled:opacity-55`}
            >
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium text-white">{opt.label}</span>
                {opt.value === "carla" && (
                  <span className="text-[11px] text-slate-400">
                    {health?.carla_sdk_available ? "SDK OK" : "SDK Absent"}
                  </span>
                )}
              </div>
              <div className="mt-1 text-xs text-slate-400">{opt.subtitle}</div>
            </button>
          );
        })}
      </div>

      {selectedMode === "carla" && (
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <label className="text-xs text-slate-300">
            CARLA Host
            <input
              type="text"
              value={carlaHost}
              onChange={(e) => setCarlaHost(e.target.value)}
              disabled={!backendConnected || simStatus?.running}
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            CARLA Port
            <input
              type="number"
              value={carlaPort}
              onChange={(e) => setCarlaPort(e.target.value)}
              disabled={!backendConnected || simStatus?.running}
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-white"
            />
          </label>
        </div>
      )}

      {/* Lifecycle Controls & Options */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-4">
        <div className="flex flex-wrap gap-4 text-xs text-slate-300">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={useAiControl}
              disabled={!backendConnected || simStatus?.running || manualMode}
              onChange={(e) => setUseAiControl(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-900"
            />
            Prefer AI inference (CNN+DQN) when available
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={manualMode}
              disabled={!backendConnected || simStatus?.running}
              onChange={(e) => setManualMode(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-900"
            />
            Manual Hold Mode
          </label>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={onStart}
            disabled={!backendConnected || busy || simStatus?.running}
            className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Start Simulation
          </button>
          <button
            type="button"
            onClick={onStop}
            disabled={!backendConnected || busy || !simStatus?.running}
            className="rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Stop Simulation
          </button>
          <button
            type="button"
            onClick={onReset}
            disabled={!backendConnected || busy}
            className="rounded-lg bg-slate-700 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-600 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Reset Vehicle
          </button>
        </div>
      </div>
    </section>
  );
}
