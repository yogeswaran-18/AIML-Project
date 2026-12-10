import React from "react";
import StatusBadge from "./StatusBadge.jsx";

export default function PerceptionSection({
  perceptionStatus,
  perceptionLatest,
  telemetry,
  backendConnected,
  perceptionBusy,
  onRunInference,
}) {
  const modelLoaded = Boolean(backendConnected && perceptionStatus?.model_loaded);
  const weightsLoaded = Boolean(backendConnected && perceptionStatus?.weights_loaded);
  const inferenceOk = Boolean(backendConnected && perceptionLatest?.inference_successful);

  const badgeTone = !backendConnected
    ? "danger"
    : !modelLoaded
    ? "danger"
    : !weightsLoaded
    ? "warning"
    : "success";

  const badgeText = !backendConnected
    ? "Backend Offline"
    : !modelLoaded
    ? "CNN Model Not Available"
    : !weightsLoaded
    ? "CNN Loaded (Missing Weights)"
    : "CNN Model Ready";

  return (
    <section
      aria-label="CNN Perception Pipeline"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-sky-400">
            Phase 4 &middot; CNN Perception Pipeline
          </span>
          <h2 className="mt-0.5 text-lg font-semibold text-white">
            Camera Frame Preprocessing &amp; Existing CNN Inference
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={badgeTone}>{badgeText}</StatusBadge>
          <button
            type="button"
            disabled={!backendConnected || perceptionBusy}
            onClick={onRunInference}
            className="rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {perceptionBusy ? "Running Inference..." : "Run CNN Inference"}
          </button>
        </div>
      </div>

      <div className="mt-3 rounded-md border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs text-slate-300">
        <strong>Pipeline Distinction:</strong> This panel connects{" "}
        <code className="text-sky-300">utils/preprocess.py</code> and{" "}
        <code className="text-sky-300">models/cnn_model.py</code> (3-output DQN action Q-value
        regression; <strong>no object bounding boxes</strong>). Section E above uses local
        simulator geometry (<code className="text-sky-300">geometric_simulator_state</code>).
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        {/* Camera Frame Preview */}
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-xs font-medium text-slate-300">
            Input Camera Frame Preview
          </div>
          <div className="my-2 flex h-40 items-center justify-center overflow-hidden rounded border border-slate-800 bg-slate-950">
            {!backendConnected ? (
              <span className="px-3 text-center text-xs text-rose-400">
                Backend offline.
              </span>
            ) : telemetry?.frame_preview_data_url ? (
              <img
                src={telemetry.frame_preview_data_url}
                alt="Latest camera frame fed to CNN perception"
                className="h-full w-full object-cover"
              />
            ) : (
              <span className="px-3 text-center text-xs text-slate-500">
                No camera frame available yet. Start or step the simulation first.
              </span>
            )}
          </div>
          <div className="text-[11px] text-slate-400">
            Expected Input: {perceptionStatus?.expected_input_shape?.join("×") || "224×224×3"} &middot;{" "}
            {perceptionStatus?.preprocessing || "cv2.resize + /255.0"}
          </div>
        </div>

        {/* Status & Diagnostics */}
        <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs">
          <div className="font-medium text-slate-200">Model &amp; Weights Status</div>
          <div className="flex justify-between border-b border-slate-800/80 py-1">
            <span className="text-slate-400">Framework</span>
            <span className="font-mono text-slate-200">
              {perceptionStatus?.framework || "tensorflow.keras"}
            </span>
          </div>
          <div className="flex justify-between border-b border-slate-800/80 py-1">
            <span className="text-slate-400">Model Loaded</span>
            <span className={modelLoaded ? "text-emerald-300" : "text-rose-300"}>
              {modelLoaded ? "Yes" : "No (Not Available)"}
            </span>
          </div>
          <div className="flex justify-between border-b border-slate-800/80 py-1">
            <span className="text-slate-400">Trained Weights</span>
            <span className={weightsLoaded ? "text-emerald-300" : "text-amber-300"}>
              {weightsLoaded ? "Loaded" : "Missing / None"}
            </span>
          </div>
          <div className="flex justify-between border-b border-slate-800/80 py-1">
            <span className="text-slate-400">Output Capability</span>
            <span className="text-slate-200">
              {perceptionStatus?.supports_object_detection
                ? "Object Detection"
                : "Action Q-Values Only (No Boxes)"}
            </span>
          </div>
          <div className="flex justify-between py-1">
            <span className="text-slate-400">Inference Time</span>
            <span className="font-mono text-slate-200">
              {perceptionLatest?.inference_time_ms !== null &&
              perceptionLatest?.inference_time_ms !== undefined
                ? `${perceptionLatest.inference_time_ms} ms`
                : "Not Available"}
            </span>
          </div>
        </div>

        {/* Actual Perception Output or Honest Error */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs">
          <div>
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-200">Perception Results</span>
              <StatusBadge tone={inferenceOk ? "success" : "neutral"}>
                {perceptionLatest?.status || "idle"}
              </StatusBadge>
            </div>

            {inferenceOk ? (
              <div className="mt-3 space-y-2">
                <div>
                  <span className="text-slate-400">Predicted Class / Action:</span>{" "}
                  <strong className="text-emerald-300">
                    {perceptionLatest.predicted_class_index} ({perceptionLatest.predicted_label})
                  </strong>
                </div>
                <div className="space-y-1">
                  <div className="text-slate-400">Confidence Scores (Softmax over Q-Outputs):</div>
                  {(perceptionLatest.confidence_scores || []).map((score, idx) => (
                    <div key={idx} className="flex items-center justify-between font-mono">
                      <span className="text-slate-300">
                        {perceptionLatest.action_labels?.[idx] || `class_${idx}`}
                      </span>
                      <span className="text-sky-300">{(score * 100).toFixed(2)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="mt-3 rounded border border-dashed border-slate-800 p-3 text-slate-400">
                <div className="font-semibold text-amber-300">
                  {!modelLoaded
                    ? "CNN Model Not Available"
                    : !weightsLoaded
                    ? "Trained Weights Missing"
                    : "No Inference Executed Yet"}
                </div>
                <p className="mt-1">{perceptionLatest?.note || "No fake predictions generated."}</p>
              </div>
            )}
          </div>

          {(perceptionLatest?.error || perceptionStatus?.error) && (
            <div className="mt-2 rounded border border-rose-500/30 bg-rose-950/30 p-2 text-[11px] text-rose-200">
              <strong>Error:</strong> {perceptionLatest?.error || perceptionStatus?.error}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
