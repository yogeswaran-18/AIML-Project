import React from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import StatusBadge from "./StatusBadge.jsx";

function TelemetryCard({ label, value, unit = "", highlightTone = "" }) {
  const toneClass =
    highlightTone === "danger"
      ? "border-rose-500/50 bg-rose-950/30"
      : highlightTone === "success"
      ? "border-emerald-500/40 bg-emerald-950/20"
      : "border-slate-800 bg-slate-950/70";

  return (
    <div className={`rounded-lg border p-3 ${toneClass}`}>
      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
        {label}
      </div>
      <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
        {value !== null && value !== undefined ? `${value}${unit}` : "—"}
      </div>
    </div>
  );
}

export default function TelemetrySection({
  telemetry,
  sessionHistory,
  backendConnected,
}) {
  const hasData = backendConnected && telemetry?.available;
  const posLabel =
    hasData && telemetry.x !== null && telemetry.y !== null
      ? `(${telemetry.x}, ${telemetry.y})`
      : null;

  const collisionText = !hasData
    ? null
    : telemetry.collision
    ? `YES (${telemetry.collision_type})`
    : "Clear";

  return (
    <section
      aria-label="Vehicle Telemetry"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Section C &middot; Vehicle Telemetry
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Live Kinematics &amp; Session Trend
          </h2>
        </div>

        <div className="flex items-center gap-2">
          <StatusBadge tone={hasData ? "info" : "neutral"}>
            Control Source: {hasData ? telemetry.control_source : "idle"}
          </StatusBadge>
          {hasData && telemetry.collision && (
            <StatusBadge tone="danger">Collision Active</StatusBadge>
          )}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
        <TelemetryCard
          label="Speed"
          value={hasData ? telemetry.speed_kmh : null}
          unit=" km/h"
        />
        <TelemetryCard
          label="Acceleration"
          value={hasData ? telemetry.acceleration_mps2 : null}
          unit=" m/s²"
        />
        <TelemetryCard
          label="Steering Angle"
          value={hasData ? telemetry.steering_angle_deg : null}
          unit="°"
        />
        <TelemetryCard
          label="Position (x, y)"
          value={posLabel}
          unit={posLabel ? " m" : ""}
        />
        <TelemetryCard
          label="Heading"
          value={hasData ? telemetry.heading_deg : null}
          unit="°"
        />
        <TelemetryCard
          label="Distance Travelled"
          value={hasData ? telemetry.distance_travelled_m : null}
          unit=" m"
        />
        <TelemetryCard
          label="Collision Status"
          value={collisionText}
          highlightTone={
            !hasData ? "" : telemetry.collision ? "danger" : "success"
          }
        />
      </div>

      <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
        <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
          <span>Live Speed (km/h) &amp; Step Reward</span>
          <span>
            {hasData
              ? `Action: ${telemetry.current_action || "—"} | Remaining to Dest: ${
                  telemetry.destination_distance_m ?? "—"
                } m`
              : "Awaiting simulation steps"}
          </span>
        </div>
        <div className="h-52 w-full">
          {sessionHistory.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sessionHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    color: "#f8fafc",
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="speed"
                  name="Speed (km/h)"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="reward"
                  name="Step Reward"
                  stroke="#38bdf8"
                  strokeWidth={1.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center rounded border border-dashed border-slate-800 text-xs text-slate-500">
              Start the simulation or send a vehicle control action to record live telemetry.
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
