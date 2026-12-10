import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import StatusBadge from "./StatusBadge.jsx";

function fmtVal(value, suffix = "") {
  if (value === null || value === undefined) return "Not Available";
  return `${value}${suffix}`;
}

function fmtTimestamp(iso) {
  if (!iso) return "Not Available";
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function EmptyChartBox({ message }) {
  return (
    <div className="flex h-full items-center justify-center rounded border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
      {message}
    </div>
  );
}

const TOOLTIP_STYLE = {
  backgroundColor: "#0f172a",
  borderColor: "#334155",
  color: "#f8fafc",
  fontSize: "12px",
};

export default function TrainingAnalyticsSection({
  trainingStatus,
  trainingMetrics,
  trainingHistory,
  agentStatus,
  backendConnected,
  selectedSessionId,
  onSelectSession,
  selectedEpisodeDetail,
  onInspectEpisode,
}) {
  const [inspectBusy, setInspectBusy] = useState(false);

  const episodes = useMemo(() => {
    if (!backendConnected) return [];
    if (trainingHistory?.episodes?.length) return trainingHistory.episodes;
    if (trainingMetrics?.episodes?.length) return trainingMetrics.episodes;
    return [];
  }, [backendConnected, trainingHistory, trainingMetrics]);

  const checkpoints = useMemo(() => {
    if (!backendConnected) return [];
    return trainingHistory?.checkpoints || trainingMetrics?.checkpoints || [];
  }, [backendConnected, trainingHistory, trainingMetrics]);

  const hasLossData = useMemo(
    () => episodes.some((ep) => ep.loss !== null && ep.loss !== undefined),
    [episodes]
  );

  const hasEpsilonData = useMemo(
    () => episodes.some((ep) => ep.epsilon !== null && ep.epsilon !== undefined),
    [episodes]
  );

  const outcomeDistribution = useMemo(() => {
    if (!episodes.length) return [];
    const counts = { success: 0, collision: 0, timeout: 0, stopped: 0 };
    for (const ep of episodes) {
      const key = ep.outcome || "unknown";
      counts[key] = (counts[key] || 0) + 1;
    }
    return [
      { outcome: "Success", count: counts.success, fill: "#10b981" },
      { outcome: "Collision", count: counts.collision, fill: "#f43f5e" },
      { outcome: "Timeout", count: counts.timeout, fill: "#f59e0b" },
      { outcome: "Stopped", count: counts.stopped, fill: "#64748b" },
    ].filter((item) => item.count > 0 || episodes.length > 0);
  }, [episodes]);

  const totalEpisodes = backendConnected
    ? trainingStatus?.total_episodes ?? trainingMetrics?.total_episodes ?? 0
    : 0;
  const currentEpisode = backendConnected
    ? trainingStatus?.current_episode ?? trainingMetrics?.current_episode ?? null
    : null;
  const avgReward = backendConnected
    ? trainingMetrics?.average_reward ?? trainingStatus?.average_reward ?? null
    : null;
  const successfulEpisodes = backendConnected
    ? trainingMetrics?.successful_episodes ?? trainingStatus?.successful_episodes ?? 0
    : 0;
  const collisionCount = backendConnected
    ? trainingMetrics?.total_collisions ?? trainingStatus?.total_collisions ?? 0
    : 0;

  const handleRowClick = async (epId) => {
    if (!epId || !onInspectEpisode) return;
    setInspectBusy(true);
    try {
      await onInspectEpisode(epId);
    } finally {
      setInspectBusy(false);
    }
  };

  return (
    <section
      aria-label="Training Analytics and Performance Monitoring"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Phase 6 &middot; Training Analytics &amp; Performance Monitoring
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Persistent Episode Analytics, Driving Metrics &amp; Checkpoints
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={trainingStatus?.training_active ? "info" : "neutral"}>
            {trainingStatus?.training_active ? "Training Active" : "Training Idle"}
          </StatusBadge>
          <StatusBadge tone={totalEpisodes > 0 ? "success" : "warning"}>
            {totalEpisodes > 0 ? `${totalEpisodes} Recorded Episode(s)` : "No Training Data"}
          </StatusBadge>
        </div>
      </div>

      {/* A. Training Overview */}
      <div className="mt-4">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          A. Training Overview
        </h3>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="text-[11px] uppercase text-slate-400">Total Episodes</div>
            <div className="mt-1 font-mono text-lg font-semibold text-white">
              {totalEpisodes}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="text-[11px] uppercase text-slate-400">Current Episode</div>
            <div className="mt-1 font-mono text-lg font-semibold text-sky-300">
              {fmtVal(currentEpisode)}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="text-[11px] uppercase text-slate-400">Average Reward</div>
            <div className="mt-1 font-mono text-lg font-semibold text-white">
              {fmtVal(avgReward)}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="text-[11px] uppercase text-slate-400">Successful Episodes</div>
            <div className="mt-1 font-mono text-lg font-semibold text-emerald-400">
              {successfulEpisodes}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="text-[11px] uppercase text-slate-400">Collision Count</div>
            <div className="mt-1 font-mono text-lg font-semibold text-rose-400">
              {collisionCount}
            </div>
          </div>
        </div>
      </div>

      {/* B. Training Charts */}
      <div className="mt-6">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          B. Training Charts (Persisted Backend Data Only)
        </h3>
        <div className="grid gap-4 lg:grid-cols-2">
          {/* Reward per episode */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 text-xs font-medium text-slate-300">
              Reward per Episode
            </div>
            <div className="h-44 w-full">
              {episodes.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={episodes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="episode" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line
                      type="monotone"
                      dataKey="reward"
                      name="Total Reward"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={episodes.length <= 30}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChartBox message="Not Available — no recorded episodes exist yet." />
              )}
            </div>
          </div>

          {/* Average reward trend */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 text-xs font-medium text-slate-300">
              Average Reward Trend
            </div>
            <div className="h-44 w-full">
              {episodes.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={episodes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="episode" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line
                      type="monotone"
                      dataKey="running_average_reward"
                      name="Cumulative Avg Reward"
                      stroke="#10b981"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChartBox message="Not Available — average reward trend requires recorded episodes." />
              )}
            </div>
          </div>

          {/* DQN Loss over time */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 text-xs font-medium text-slate-300">
              DQN Loss over Time
            </div>
            <div className="h-44 w-full">
              {hasLossData ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={episodes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="episode" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line
                      type="monotone"
                      dataKey="loss"
                      name="Mean Episode Loss"
                      stroke="#f59e0b"
                      strokeWidth={2}
                      connectNulls={false}
                      dot={episodes.length <= 30}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChartBox message="Not Available — no DQN loss metrics recorded yet." />
              )}
            </div>
          </div>

          {/* Epsilon decay */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 text-xs font-medium text-slate-300">
              Epsilon Decay
            </div>
            <div className="h-44 w-full">
              {hasEpsilonData ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={episodes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="episode" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line
                      type="monotone"
                      dataKey="epsilon"
                      name="Epsilon"
                      stroke="#a78bfa"
                      strokeWidth={2}
                      connectNulls={false}
                      dot={episodes.length <= 30}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChartBox message="Not Available — no epsilon decay values recorded yet." />
              )}
            </div>
          </div>

          {/* Collision count per episode */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 lg:col-span-2">
            <div className="mb-2 text-xs font-medium text-slate-300">
              Collision Count per Episode
            </div>
            <div className="h-44 w-full">
              {episodes.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={episodes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="episode" stroke="#94a3b8" fontSize={11} />
                    <YAxis allowDecimals={false} stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Bar
                      dataKey="collisions"
                      name="Collisions"
                      fill="#f43f5e"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChartBox message="Not Available — no episode collision data recorded yet." />
              )}
            </div>
          </div>
        </div>
      </div>

      {/* C. Driving Performance */}
      <div className="mt-6">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          C. Driving Performance
        </h3>
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="text-[11px] uppercase text-slate-400">Average Speed</div>
              <div className="mt-1 font-mono text-base font-semibold text-white">
                {fmtVal(trainingMetrics?.average_speed_kmh, " km/h")}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="text-[11px] uppercase text-slate-400">Avg Distance Travelled</div>
              <div className="mt-1 font-mono text-base font-semibold text-white">
                {fmtVal(trainingMetrics?.average_distance_m, " m")}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="text-[11px] uppercase text-slate-400">Avg Episode Duration</div>
              <div className="mt-1 font-mono text-base font-semibold text-white">
                {fmtVal(trainingMetrics?.average_duration_sec, " s")}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="text-[11px] uppercase text-slate-400">
                Avg Train / Inference Time
              </div>
              <div className="mt-1 font-mono text-xs font-semibold text-slate-200">
                Train: {fmtVal(trainingMetrics?.average_training_time_sec, " s")}
                <br />
                Infer: {fmtVal(trainingMetrics?.average_inference_time_ms, " ms")}
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 text-xs font-medium text-slate-300">
              Success / Failure Distribution
            </div>
            <div className="h-36 w-full">
              {outcomeDistribution.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={outcomeDistribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="outcome" stroke="#94a3b8" fontSize={11} />
                    <YAxis allowDecimals={false} stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Bar dataKey="count" name="Episodes" radius={[4, 4, 0, 0]}>
                      {outcomeDistribution.map((entry) => (
                        <Cell key={entry.outcome} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChartBox message="Not Available — no completed episodes recorded yet." />
              )}
            </div>
          </div>
        </div>
      </div>

      {/* D. Training History & Model Checkpoint Management */}
      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 lg:col-span-2">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                D. Training History (Episode-Wise Records)
              </h3>
              <p className="text-[11px] text-slate-400">
                Persisted across restarts in SQLite; click a row to query{" "}
                <code>/api/training/episodes/&#123;episode_id&#125;</code>.
              </p>
            </div>

            <select
              aria-label="Filter training session"
              value={selectedSessionId || ""}
              onChange={(e) => onSelectSession && onSelectSession(e.target.value)}
              disabled={!backendConnected}
              className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200"
            >
              <option value="">All Sessions ({trainingHistory?.total_sessions || 0})</option>
              {(trainingHistory?.sessions || []).map((sess) => (
                <option key={sess.session_id} value={sess.session_id}>
                  {sess.session_id} ({sess.episode_count} ep)
                </option>
              ))}
            </select>
          </div>

          {episodes.length > 0 ? (
            <div className="max-h-64 overflow-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 bg-slate-900 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-2 py-1.5">Ep</th>
                    <th className="px-2 py-1.5">Source</th>
                    <th className="px-2 py-1.5">Outcome</th>
                    <th className="px-2 py-1.5">Reward</th>
                    <th className="px-2 py-1.5">Steps</th>
                    <th className="px-2 py-1.5">Col</th>
                    <th className="px-2 py-1.5">Speed</th>
                    <th className="px-2 py-1.5">Loss</th>
                    <th className="px-2 py-1.5">Epsilon</th>
                    <th className="px-2 py-1.5">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-slate-200">
                  {[...episodes].reverse().map((ep) => (
                    <tr
                      key={ep.episode_id || `${ep.session_id}-${ep.episode}`}
                      onClick={() => handleRowClick(ep.episode_id)}
                      className="cursor-pointer transition hover:bg-slate-800/60"
                    >
                      <td className="px-2 py-1.5 font-mono text-sky-300">
                        #{ep.episode}
                      </td>
                      <td className="px-2 py-1.5 text-[11px]">{ep.source}</td>
                      <td className="px-2 py-1.5">
                        <StatusBadge
                          tone={
                            ep.outcome === "success"
                              ? "success"
                              : ep.outcome === "collision"
                              ? "danger"
                              : "warning"
                          }
                        >
                          {ep.outcome || "unknown"}
                        </StatusBadge>
                      </td>
                      <td className="px-2 py-1.5 font-mono">{ep.reward}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtVal(ep.steps)}</td>
                      <td className="px-2 py-1.5 font-mono">{ep.collisions ?? 0}</td>
                      <td className="px-2 py-1.5 font-mono">
                        {fmtVal(ep.average_speed_kmh, " km/h")}
                      </td>
                      <td className="px-2 py-1.5 font-mono">{fmtVal(ep.loss)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtVal(ep.epsilon)}</td>
                      <td className="px-2 py-1.5 text-[11px] text-slate-400">
                        {fmtTimestamp(ep.completed_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="rounded border border-dashed border-slate-800 p-6 text-center text-xs text-slate-500">
              No training history stored yet. Completed training runs or simulation episodes will
              appear here automatically.
            </div>
          )}

          {selectedEpisodeDetail && (
            <div className="mt-3 rounded border border-sky-500/30 bg-slate-900/90 p-3 text-xs text-slate-200">
              <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-sky-300">
                <span>
                  Episode Detail #{selectedEpisodeDetail.episode.episode} (ID:{" "}
                  {selectedEpisodeDetail.episode.episode_id})
                </span>
                {inspectBusy && <span className="text-[11px] text-slate-400">Loading...</span>}
              </div>
              <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                <div>Avg Reward: {fmtVal(selectedEpisodeDetail.episode.average_reward)}</div>
                <div>Duration: {fmtVal(selectedEpisodeDetail.episode.duration_sec, " s")}</div>
                <div>Distance: {fmtVal(selectedEpisodeDetail.episode.distance_travelled_m, " m")}</div>
                <div>Train Time: {fmtVal(selectedEpisodeDetail.episode.training_time_sec, " s")}</div>
                <div>Infer Latency: {fmtVal(selectedEpisodeDetail.episode.inference_time_ms, " ms")}</div>
                <div>Checkpoint: {selectedEpisodeDetail.episode.checkpoint_name || "None"}</div>
                <div className="col-span-2">
                  Session: {selectedEpisodeDetail.episode.session_id || "Not Available"}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Model Checkpoint Management */}
        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Model Checkpoint Management
          </h3>
          <div className="mt-2 flex flex-wrap gap-2">
            <StatusBadge tone={agentStatus?.weights_loaded ? "success" : "warning"}>
              {agentStatus?.weights_loaded
                ? "Loaded in DQN Agent"
                : "No Checkpoint Loaded"}
            </StatusBadge>
          </div>
          <div className="mt-2 text-[11px] text-slate-400">
            Best checkpoints are updated only on strict episode-reward improvement after backing up
            prior weights to <code>checkpoints/backups/</code>.
          </div>

          {checkpoints.length > 0 ? (
            <div className="mt-3 max-h-60 space-y-2 overflow-auto">
              {checkpoints.map((ckpt, idx) => (
                <div
                  key={ckpt.checkpoint_id || `${ckpt.checkpoint_name}-${idx}`}
                  className="rounded border border-slate-800 bg-slate-900/70 p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono font-semibold text-white">
                      {ckpt.checkpoint_name}
                    </span>
                    <StatusBadge tone={ckpt.is_best ? "success" : "info"}>
                      {ckpt.is_best ? "Best (Verified)" : ckpt.checkpoint_role}
                    </StatusBadge>
                  </div>
                  <div className="mt-1 space-y-0.5 text-[11px] text-slate-400">
                    <div>
                      Episode:{" "}
                      {ckpt.episode !== null && ckpt.episode !== undefined
                        ? `#${ckpt.episode} (ID ${ckpt.episode_id ?? "—"})`
                        : "Not Available"}
                    </div>
                    <div>
                      Episode Reward:{" "}
                      {ckpt.episode_reward !== null && ckpt.episode_reward !== undefined
                        ? ckpt.episode_reward
                        : "Not Available"}
                    </div>
                    <div>Saved: {fmtTimestamp(ckpt.saved_at)}</div>
                    <div>
                      Status:{" "}
                      {ckpt.loaded_in_agent
                        ? "Loaded in Active DQN Agent"
                        : ckpt.exists_on_disk
                        ? "Saved on Disk (Not Loaded)"
                        : "Metadata Only (File Missing)"}
                    </div>
                    {ckpt.backed_up_from && (
                      <div className="truncate text-amber-300">
                        Backup created: {ckpt.backed_up_from}
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="mt-4 rounded border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
              No model checkpoints saved yet.
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
