import React from "react";
import RoadCanvas from "./RoadCanvas.jsx";
import StatusBadge from "./StatusBadge.jsx";

export default function SimulationViewSection({
  simStatus,
  telemetry,
  environment,
  backendConnected,
}) {
  const mode = simStatus?.mode || "local_fallback";
  const isCarla = mode === "carla" && simStatus?.connected;

  return (
    <section
      aria-label="Simulation View"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Section B &middot; Simulation View
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Road, Lanes, Vehicles &amp; Perspective Feed
          </h2>
        </div>

        <StatusBadge tone={isCarla ? "success" : "warning"}>
          {isCarla
            ? "CARLA Live 3D Simulation"
            : mode === "existing_car_env"
            ? "Existing CarEnv Stub (Synthetic Noise — Not Live CARLA)"
            : "Local 2D Simulation (Not a Real CARLA Environment)"}
        </StatusBadge>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <RoadCanvas environment={environment} backendConnected={backendConnected} />
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span>
              Legend: <span className="text-emerald-400">Green = Ego</span> &middot;{" "}
              <span className="text-sky-400">Blue = Traffic</span> &middot;{" "}
              <span className="text-rose-400">Red = Static Obstacle</span> &middot;{" "}
              <span className="text-amber-300">Yellow Vector = Steering</span>
            </span>
            <span>
              Episode {telemetry?.episode ?? 0} &middot; Step {telemetry?.step ?? 0}
            </span>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-xs font-medium text-slate-300">
            Synthetic Perspective Frame ({mode})
          </div>
          <div className="my-2 flex h-44 items-center justify-center overflow-hidden rounded border border-slate-800 bg-slate-950">
            {!backendConnected ? (
              <span className="px-3 text-center text-xs text-rose-400">
                Backend offline. Reconnect to view frames.
              </span>
            ) : telemetry?.frame_preview_data_url ? (
              <img
                src={telemetry.frame_preview_data_url}
                alt="Simulation perspective view"
                className="h-full w-full object-cover"
              />
            ) : (
              <span className="px-3 text-center text-xs text-slate-500">
                Start or step the Local Simulation to render camera frames.
              </span>
            )}
          </div>
          <div className="text-[11px] text-slate-400">
            {telemetry?.note || "No simulation step executed yet."}
          </div>
        </div>
      </div>
    </section>
  );
}
