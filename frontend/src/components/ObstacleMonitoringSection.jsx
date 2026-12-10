import React from "react";
import StatusBadge from "./StatusBadge.jsx";

export default function ObstacleMonitoringSection({
  environment,
  telemetry,
  backendConnected,
}) {
  const detected = environment?.detected_obstacles || [];
  const nearestDist = telemetry?.nearest_obstacle_distance_m ?? environment?.nearest_obstacle_distance_m;
  const hasCollision = Boolean(environment?.collision || telemetry?.collision);
  const boundaryViolation = Boolean(
    environment?.road_boundary_violation || telemetry?.road_boundary_violation
  );
  const closeWarning =
    !hasCollision &&
    detected.some((obs) => obs.in_ego_corridor && obs.distance_m <= 18.0);

  return (
    <section
      aria-label="Obstacle Monitoring"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Section E &middot; Obstacle Monitoring
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Geometric Obstacle &amp; Collision Status
          </h2>
        </div>

        <StatusBadge tone="info">
          Source: {environment?.detection_source || "geometric_simulator_state"}
        </StatusBadge>
      </div>

      <div className="mt-2 rounded-md border border-sky-500/20 bg-sky-950/20 px-3 py-2 text-xs text-sky-200">
        Computed from simulator object coordinates (geometric bounding &amp; range check) —{" "}
        <strong>not</strong> CNN visual perception.
      </div>

      {/* Warnings */}
      {backendConnected && hasCollision && (
        <div className="mt-3 rounded-lg border border-rose-500/50 bg-rose-950/60 px-3 py-2 text-xs font-medium text-rose-200">
          COLLISION DETECTED ({environment?.collision_type || telemetry?.collision_type}):{" "}
          {environment?.collided_obstacle_id || "impact registered"}.
        </div>
      )}
      {backendConnected && !hasCollision && boundaryViolation && (
        <div className="mt-3 rounded-lg border border-amber-500/50 bg-amber-950/50 px-3 py-2 text-xs font-medium text-amber-200">
          ROAD BOUNDARY WARNING: Vehicle crossed outer road boundary.
        </div>
      )}
      {backendConnected && closeWarning && (
        <div className="mt-3 rounded-lg border border-amber-500/40 bg-amber-950/40 px-3 py-2 text-xs font-medium text-amber-200">
          PROXIMITY WARNING: Obstacle within 18m inside ego driving corridor.
        </div>
      )}

      <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
        <div className="rounded border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-slate-400">Nearest Distance</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
            {backendConnected && nearestDist !== null && nearestDist !== undefined
              ? `${nearestDist} m`
              : "—"}
          </div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-slate-400">In-Range Count</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
            {backendConnected ? detected.length : "—"}
          </div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-slate-400">Boundary Status</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
            {!backendConnected ? "—" : boundaryViolation ? "Violation" : "Inside"}
          </div>
        </div>
      </div>

      {/* Detected Obstacles Table */}
      <div className="mt-3 max-h-48 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/60">
        {!backendConnected ? (
          <div className="p-4 text-center text-xs text-rose-400">
            Backend disconnected — obstacle data unavailable.
          </div>
        ) : detected.length > 0 ? (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/80 text-slate-400">
              <tr>
                <th className="px-3 py-2">Obstacle</th>
                <th className="px-3 py-2">Position (x, y)</th>
                <th className="px-3 py-2">Distance</th>
                <th className="px-3 py-2">Corridor</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-slate-200">
              {detected.map((obs) => (
                <tr key={obs.id}>
                  <td className="px-3 py-2">
                    <div className="font-medium">{obs.label}</div>
                    <div className="text-[11px] text-slate-400">{obs.kind}</div>
                  </td>
                  <td className="px-3 py-2 font-mono text-slate-300">
                    ({obs.x}, {obs.y}) m
                  </td>
                  <td className="px-3 py-2 font-mono font-semibold">{obs.distance_m} m</td>
                  <td className="px-3 py-2">
                    <StatusBadge tone={obs.in_ego_corridor ? "warning" : "neutral"}>
                      {obs.in_ego_corridor ? "In Path" : "Adjacent"}
                    </StatusBadge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="p-4 text-center text-xs text-slate-500">
            No obstacles detected within forward 65m sensor range.
          </div>
        )}
      </div>
    </section>
  );
}
