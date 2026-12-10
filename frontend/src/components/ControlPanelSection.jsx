import React from "react";
import StatusBadge from "./StatusBadge.jsx";

const CONTROLS = [
  {
    action: "accelerate",
    label: "Accelerate",
    hint: "+Throttle",
    style: "bg-sky-600 hover:bg-sky-500 border-sky-400/30",
  },
  {
    action: "brake",
    label: "Brake",
    hint: "Decelerate",
    style: "bg-amber-600 hover:bg-amber-500 border-amber-400/30",
  },
  {
    action: "turn_left",
    label: "Steer Left",
    hint: "-Angle",
    style: "bg-indigo-600 hover:bg-indigo-500 border-indigo-400/30",
  },
  {
    action: "turn_right",
    label: "Steer Right",
    hint: "+Angle",
    style: "bg-indigo-600 hover:bg-indigo-500 border-indigo-400/30",
  },
  {
    action: "maintain_lane",
    label: "Maintain Lane",
    hint: "Center Steer",
    style: "bg-teal-600 hover:bg-teal-500 border-teal-400/30",
  },
  {
    action: "stop_vehicle",
    label: "Stop Vehicle",
    hint: "Full Halt",
    style: "bg-rose-700 hover:bg-rose-600 border-rose-400/30",
  },
];

export default function ControlPanelSection({
  backendConnected,
  controlBusy,
  autonomousActive,
  currentAction,
  lastControlFeedback,
  onControl,
}) {
  const locked = !backendConnected || controlBusy || autonomousActive;

  return (
    <section
      aria-label="Vehicle Control Panel"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Section D &middot; Control Panel (Manual Mode)
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Manual Vehicle Actions
          </h2>
        </div>
        <StatusBadge tone={autonomousActive ? "warning" : currentAction ? "info" : "neutral"}>
          {autonomousActive ? "Locked (Autonomous Active)" : `Active Action: ${currentAction || "None"}`}
        </StatusBadge>
      </div>

      <p className="mt-2 text-xs text-slate-400">
        {autonomousActive
          ? "Manual controls are locked while Autonomous DQN Driving is active to prevent conflicting commands."
          : <>Each button dispatches <code className="text-sky-300">POST /api/vehicle/control</code> to the active simulation adapter.</>}
      </p>

      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
        {CONTROLS.map((btn) => {
          const isCurrent = currentAction === btn.action;
          return (
            <button
              key={btn.action}
              type="button"
              disabled={locked}
              onClick={() => onControl(btn.action)}
              className={`flex flex-col items-start rounded-lg border px-3.5 py-2.5 text-left text-white transition ${
                btn.style
              } ${
                isCurrent ? "ring-2 ring-white/70" : ""
              } disabled:cursor-not-allowed disabled:opacity-45`}
            >
              <span className="text-sm font-semibold">{btn.label}</span>
              <span className="text-[11px] text-white/80">{btn.hint}</span>
            </button>
          );
        })}
      </div>

      <div className="mt-3 min-h-[1.25rem] text-xs text-slate-400">
        {!backendConnected
          ? "Controls disabled while backend is disconnected."
          : autonomousActive
          ? "Stop Autonomous Driving in the DQN Autonomous panel to regain manual control."
          : lastControlFeedback || "Ready for manual vehicle control commands."}
      </div>
    </section>
  );
}
