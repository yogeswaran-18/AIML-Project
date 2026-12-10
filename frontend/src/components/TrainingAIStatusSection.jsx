import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import StatusBadge from "./StatusBadge.jsx";

export default function TrainingAIStatusSection({
  health,
  aiDecision,
  trainingMetrics,
  backendConnected,
}) {
  const cnnStatus = health?.existing_modules?.["models.cnn_model"];
  const dqnStatus = health?.existing_modules?.["agent.dqn_agent"];

  const cnnAvailable = Boolean(backendConnected && cnnStatus?.importable);
  const dqnAvailable = Boolean(backendConnected && dqnStatus?.importable);
  const inferenceAvailable = Boolean(backendConnected && aiDecision?.inference_available);
  const weightsLoaded = Boolean(backendConnected && aiDecision?.weights_loaded);
  const metricsAvailable = Boolean(
    backendConnected && trainingMetrics?.metrics_available && trainingMetrics.episodes?.length
  );

  const qValueChartData =
    inferenceAvailable && Array.isArray(aiDecision?.q_values)
      ? aiDecision.q_values.map((val, idx) => ({
          action: aiDecision.action_labels?.[idx] || `action_${idx}`,
          qValue: Number(val),
        }))
      : [];

  return (
    <section
      aria-label="Training and AI Status"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Section F &middot; Training &amp; AI Status
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            CNN Perception, DQN Agent &amp; Training Metrics
          </h2>
        </div>

        <StatusBadge tone={weightsLoaded ? "success" : "warning"}>
          {weightsLoaded ? "Trained Weights Loaded" : "Untrained (No Checkpoint Loaded)"}
        </StatusBadge>
      </div>

      {/* Explicit Component Status Cards */}
      <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">CNN Model Status</span>
            <StatusBadge tone={cnnAvailable ? "success" : "danger"}>
              {cnnAvailable ? "Available" : "Not Available"}
            </StatusBadge>
          </div>
          <div className="mt-2 text-xs text-slate-300">
            Module: <code className="text-sky-300">models/cnn_model.py</code>
          </div>
          {!cnnAvailable && cnnStatus?.error && (
            <div className="mt-1 line-clamp-2 text-[11px] text-amber-300">
              {cnnStatus.error}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">DQN Agent Status</span>
            <StatusBadge tone={dqnAvailable ? "success" : "danger"}>
              {dqnAvailable ? "Available" : "Not Available"}
            </StatusBadge>
          </div>
          <div className="mt-2 text-xs text-slate-300">
            Module: <code className="text-sky-300">agent/dqn_agent.py</code>
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            Epsilon:{" "}
            {aiDecision?.epsilon !== null && aiDecision?.epsilon !== undefined
              ? aiDecision.epsilon
              : "Not Available"}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Training Status</span>
            <StatusBadge tone={metricsAvailable ? "success" : "neutral"}>
              {metricsAvailable
                ? `${trainingMetrics.total_episodes} Episodes`
                : "Not Available"}
            </StatusBadge>
          </div>
          <div className="mt-2 text-xs text-slate-300">
            {trainingMetrics?.message || "No training logs found."}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Current Model Info</span>
            <StatusBadge tone={inferenceAvailable ? "info" : "neutral"}>
              {inferenceAvailable ? aiDecision.inference_source : "Not Available"}
            </StatusBadge>
          </div>
          <div className="mt-2 text-xs text-slate-300">
            {aiDecision?.model_architecture || "models.cnn_model.build_model + DQNAgent"}
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            Selected Action:{" "}
            {inferenceAvailable && aiDecision?.selected_action !== null
              ? `${aiDecision.selected_action} (${aiDecision.selected_action_label})`
              : "Not Available"}
          </div>
        </div>
      </div>

      {/* Real AI Q-Values & Real Training Curves (Only rendered when real data exists) */}
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
          <div className="mb-2 text-xs font-medium text-slate-300">
            DQN Action Q-Values (Real Inference Only)
          </div>
          <div className="h-48 w-full">
            {qValueChartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={qValueChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="action" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      color: "#f8fafc",
                    }}
                  />
                  <Bar dataKey="qValue" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center rounded border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
                {inferenceAvailable
                  ? "Model initialized; start simulation to evaluate real Q-values."
                  : "Not Available — CNN/DQN inference is unavailable in this runtime; no fake Q-values are displayed."}
              </div>
            )}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
          <div className="mb-2 text-xs font-medium text-slate-300">
            Persisted Training Reward Curve (logs/)
          </div>
          <div className="h-48 w-full">
            {metricsAvailable ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trainingMetrics.episodes}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="episode" stroke="#94a3b8" fontSize={11} />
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
                    dataKey="reward"
                    name="Episode Reward"
                    stroke="#a78bfa"
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center rounded border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
                Not Available — no recorded logs found in <code className="mx-1 text-slate-300">logs/</code>. No fake training chart is generated.
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
