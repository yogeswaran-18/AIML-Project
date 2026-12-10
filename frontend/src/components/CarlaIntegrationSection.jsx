import React from "react";
import StatusBadge from "./StatusBadge.jsx";

const COMMON_MAPS = ["Town01", "Town02", "Town03", "Town04", "Town05"];

function SensorChip({ label, active }) {
  return (
    <div className="flex items-center justify-between rounded border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs">
      <span className="text-slate-300">{label}</span>
      <StatusBadge tone={active ? "success" : "neutral"}>
        {active ? "Active" : "Unavailable"}
      </StatusBadge>
    </div>
  );
}

export default function CarlaIntegrationSection({
  simStatus,
  carlaStatus,
  carlaTelemetry,
  agentStatus,
  backendConnected,
  carlaHost,
  setCarlaHost,
  carlaPort,
  setCarlaPort,
  carlaMap,
  setCarlaMap,
  carlaVehicleFilter,
  setCarlaVehicleFilter,
  carlaBusy,
  onConnectCarla,
  onDisconnectCarla,
  onResetCarla,
}) {
  const sdkInstalled = Boolean(backendConnected && carlaStatus?.carla_sdk_installed);
  const connected = Boolean(backendConnected && carlaStatus?.connected);
  const activeMode = simStatus?.mode || carlaStatus?.active_simulation_mode || "local_fallback";
  const isCarlaMode = activeMode === "carla";
  const sensors = carlaStatus?.sensors || {};
  const mapOptions = carlaStatus?.available_maps?.length
    ? carlaStatus.available_maps
    : COMMON_MAPS;

  const collisionEvents = carlaStatus?.collision_events || [];
  const laneEvents = carlaStatus?.lane_invasion_events || [];

  return (
    <section
      aria-label="Real CARLA Simulator Integration"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Phase 7 &middot; Real CARLA Simulator Integration
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            CARLA Server, World Map, Real Sensors &amp; Autonomous Control
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={isCarlaMode ? "info" : "neutral"}>
            Active Mode: {isCarlaMode ? "Real CARLA Simulation" : "Local Simulation"}
          </StatusBadge>
          <StatusBadge tone={sdkInstalled ? "success" : "warning"}>
            CARLA SDK: {sdkInstalled ? "Installed" : "Not Installed"}
          </StatusBadge>
          <StatusBadge tone={connected ? "success" : "danger"}>
            Server: {connected ? "Connected" : "Disconnected"}
          </StatusBadge>
        </div>
      </div>

      {/* Explicit Configuration & Controls */}
      <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <label className="text-xs text-slate-300">
          CARLA Server Host
          <input
            type="text"
            value={carlaHost}
            onChange={(e) => setCarlaHost(e.target.value)}
            disabled={!backendConnected || connected || carlaBusy}
            className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
          />
        </label>
        <label className="text-xs text-slate-300">
          CARLA Port
          <input
            type="number"
            value={carlaPort}
            onChange={(e) => setCarlaPort(e.target.value)}
            disabled={!backendConnected || connected || carlaBusy}
            className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
          />
        </label>
        <label className="text-xs text-slate-300">
          Selected CARLA Map
          <select
            value={carlaMap}
            onChange={(e) => setCarlaMap(e.target.value)}
            disabled={!backendConnected || connected || carlaBusy}
            className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
          >
            {mapOptions.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-300">
          Vehicle Blueprint Filter
          <input
            type="text"
            value={carlaVehicleFilter}
            onChange={(e) => setCarlaVehicleFilter(e.target.value)}
            disabled={!backendConnected || connected || carlaBusy}
            className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
          />
        </label>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs text-slate-400">
          {connected
            ? `Connected to CARLA ${carlaStatus?.server_version || ""} on ${carlaStatus?.map_name || carlaMap} (Ego ID: ${carlaStatus?.ego_vehicle_id ?? "—"}).`
            : "Local simulation remains active & independent. Connect requires CARLA Python SDK and running server."}
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={!backendConnected || connected || carlaBusy}
            onClick={onConnectCarla}
            className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Connect Real CARLA
          </button>
          <button
            type="button"
            disabled={!backendConnected || !connected || carlaBusy}
            onClick={onResetCarla}
            className="rounded-lg bg-slate-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-600 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Reset CARLA World
          </button>
          <button
            type="button"
            disabled={!backendConnected || !connected || carlaBusy}
            onClick={onDisconnectCarla}
            className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Disconnect CARLA
          </button>
        </div>
      </div>

      {/* Status Cards: Map, Ego Vehicle, DQN Control, Sync Mode */}
      <div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Active CARLA Map</div>
          <div className="mt-1 font-mono text-sm font-semibold text-white">
            {connected ? carlaStatus?.map_name || "Unknown" : "Not Connected"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">Ego Vehicle</div>
          <div className="mt-1 truncate font-mono text-xs font-semibold text-sky-300">
            {connected
              ? `${carlaStatus?.ego_blueprint || "vehicle"} (#${carlaStatus?.ego_vehicle_id ?? "—"})`
              : "Not Spawned"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">CARLA Sync Mode</div>
          <div className="mt-1 font-mono text-sm font-semibold text-white">
            {connected
              ? carlaStatus?.synchronous_mode
                ? `Sync (${carlaStatus?.fixed_delta_seconds}s)`
                : "Async"
              : "Not Available"}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase text-slate-400">DQN Autonomous Control</div>
          <div className="mt-1 font-mono text-xs font-semibold text-white">
            {connected && isCarlaMode && agentStatus?.autonomous_active
              ? "Active on CARLA Vehicle"
              : "Inactive on CARLA"}
          </div>
        </div>
      </div>

      {/* Sensor Readiness & Real CARLA Camera Feed */}
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="mb-2 text-xs font-medium text-slate-300">
            Actual CARLA Camera Feed
          </div>
          <div className="flex h-44 items-center justify-center overflow-hidden rounded border border-slate-800 bg-slate-950">
            {connected && carlaTelemetry?.available && carlaTelemetry?.frame_preview_data_url ? (
              <img
                src={carlaTelemetry.frame_preview_data_url}
                alt="Real CARLA RGB camera feed"
                className="h-full w-full object-cover"
              />
            ) : (
              <span className="px-3 text-center text-xs text-slate-500">
                Not Available — real CARLA RGB camera is not connected. Local 2D simulation frames are never shown as CARLA.
              </span>
            )}
          </div>
        </div>

        <div className="space-y-2">
          <div className="text-xs font-medium text-slate-300">CARLA Sensor Status</div>
          <SensorChip label="RGB Camera (sensor.camera.rgb)" active={Boolean(sensors.rgb_camera)} />
          <SensorChip label="Collision Sensor (sensor.other.collision)" active={Boolean(sensors.collision_sensor)} />
          <SensorChip label="Lane Invasion (sensor.other.lane_invasion)" active={Boolean(sensors.lane_invasion_sensor)} />
          <SensorChip label="Vehicle Telemetry Stream" active={Boolean(sensors.telemetry)} />
        </div>

        <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-xs font-medium text-slate-300">
            CARLA Telemetry &amp; Sensor Events
          </div>
          {connected && carlaTelemetry?.available ? (
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] text-slate-200">
              <div>Speed: {carlaTelemetry.speed_kmh} km/h</div>
              <div>Accel: {carlaTelemetry.acceleration_mps2} m/s²</div>
              <div>Steer: {carlaTelemetry.steer}</div>
              <div>Heading: {carlaTelemetry.heading_deg}°</div>
              <div>X: {carlaTelemetry.x} m</div>
              <div>Y: {carlaTelemetry.y} m</div>
              <div>Collisions: {collisionEvents.length}</div>
              <div>Lane Events: {laneEvents.length}</div>
            </div>
          ) : (
            <div className="text-xs text-slate-500">
              Not Available — connect a live CARLA server to stream vehicle speed, acceleration, steering, position, collisions, and lane invasions.
            </div>
          )}

          {(collisionEvents.length > 0 || laneEvents.length > 0) && (
            <div className="max-h-24 space-y-1 overflow-auto border-t border-slate-800 pt-2 text-[11px]">
              {collisionEvents.slice(-3).map((ev, i) => (
                <div key={`c-${i}`} className="text-rose-300">
                  Collision @ frame {ev.frame}: {ev.other_actor}
                </div>
              ))}
              {laneEvents.slice(-3).map((ev, i) => (
                <div key={`l-${i}`} className="text-amber-300">
                  Lane invasion @ frame {ev.frame}: {(ev.crossed_markings || []).join(", ")}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {carlaStatus?.error && (
        <div className="mt-3 rounded border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
          <strong>CARLA Notice:</strong> {carlaStatus.error}
        </div>
      )}
    </section>
  );
}
