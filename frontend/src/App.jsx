import React, { useCallback, useEffect, useState } from "react";
import {
  connectCarla,
  disconnectCarla,
  fetchAgentAction,
  fetchAgentMetrics,
  fetchAgentStatus,
  fetchAIDecision,
  fetchCarlaStatus,
  fetchCarlaTelemetry,
  fetchEnvironmentObstacles,
  fetchHealth,
  fetchLatestPerception,
  fetchPerceptionStatus,
  fetchSimulationStatus,
  fetchTelemetry,
  fetchTrainingEpisodeDetail,
  fetchTrainingHistory,
  fetchTrainingMetrics,
  fetchTrainingStatus,
  resetCarla,
  resetSimulation,
  runPerceptionInference,
  sendVehicleControl,
  startAutonomousAgent,
  startSimulation,
  stopAutonomousAgent,
  stopSimulation,
  subscribeSimulationStream,
  trainAgent,
} from "./api/client";
import AutonomousAgentSection from "./components/AutonomousAgentSection.jsx";
import CarlaIntegrationSection from "./components/CarlaIntegrationSection.jsx";
import ControlPanelSection from "./components/ControlPanelSection.jsx";
import DemoModeSection, { DEMO_SECTIONS } from "./components/DemoModeSection.jsx";
import ObstacleMonitoringSection from "./components/ObstacleMonitoringSection.jsx";
import OverviewSection from "./components/OverviewSection.jsx";
import PerceptionSection from "./components/PerceptionSection.jsx";
import ProjectInfoSection from "./components/ProjectInfoSection.jsx";
import SimulationViewSection from "./components/SimulationViewSection.jsx";
import StatusBadge from "./components/StatusBadge.jsx";
import TelemetrySection from "./components/TelemetrySection.jsx";
import TrainingAIStatusSection from "./components/TrainingAIStatusSection.jsx";
import TrainingAnalyticsSection from "./components/TrainingAnalyticsSection.jsx";

export default function App() {
  const [initialLoading, setInitialLoading] = useState(true);
  const [health, setHealth] = useState(null);
  const [simStatus, setSimStatus] = useState(null);
  const [telemetry, setTelemetry] = useState(null);
  const [environment, setEnvironment] = useState(null);
  const [aiDecision, setAiDecision] = useState(null);
  const [trainingMetrics, setTrainingMetrics] = useState(null);
  const [trainingStatus, setTrainingStatus] = useState(null);
  const [trainingHistory, setTrainingHistory] = useState(null);
  const [selectedSessionId, setSelectedSessionId] = useState("");
  const [selectedEpisodeDetail, setSelectedEpisodeDetail] = useState(null);
  const [perceptionStatus, setPerceptionStatus] = useState(null);
  const [perceptionLatest, setPerceptionLatest] = useState(null);
  const [perceptionBusy, setPerceptionBusy] = useState(false);
  const [agentStatus, setAgentStatus] = useState(null);
  const [agentAction, setAgentAction] = useState(null);
  const [agentMetrics, setAgentMetrics] = useState(null);
  const [agentBusy, setAgentBusy] = useState(false);
  const [sessionHistory, setSessionHistory] = useState([]);

  const [selectedMode, setSelectedMode] = useState("local_fallback");
  const [useAiControl, setUseAiControl] = useState(true);
  const [manualMode, setManualMode] = useState(false);
  const [carlaHost, setCarlaHost] = useState("127.0.0.1");
  const [carlaPort, setCarlaPort] = useState("2000");
  const [carlaMap, setCarlaMap] = useState("Town01");
  const [carlaVehicleFilter, setCarlaVehicleFilter] = useState("vehicle.tesla.model3");
  const [carlaStatus, setCarlaStatus] = useState(null);
  const [carlaTelemetry, setCarlaTelemetry] = useState(null);
  const [carlaBusy, setCarlaBusy] = useState(false);

  const [demoOpen, setDemoOpen] = useState(false);
  const [demoStatus, setDemoStatus] = useState("idle"); // "idle" | "running" | "paused"
  const [demoStepIndex, setDemoStepIndex] = useState(0);
  const [demoBusy, setDemoBusy] = useState(false);
  const [demoOwnsSim, setDemoOwnsSim] = useState(false);

  const [backendConnected, setBackendConnected] = useState(false);
  const [streamConnected, setStreamConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [controlBusy, setControlBusy] = useState(false);
  const [lastControlFeedback, setLastControlFeedback] = useState("");
  const [errorBanner, setErrorBanner] = useState("");

  const pushTelemetryToHistory = useCallback((t) => {
    if (!t?.available || typeof t.step !== "number") return;
    setSessionHistory((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.episode === t.episode && last.step === t.step) {
        return prev;
      }
      const next = [
        ...prev,
        {
          label: `E${t.episode}:S${t.step}`,
          episode: t.episode,
          step: t.step,
          speed: t.speed_kmh ?? 0,
          reward: t.reward ?? 0,
        },
      ];
      return next.slice(-50);
    });
  }, []);

  const loadSnapshot = useCallback(async () => {
    try {
      const [
        h,
        s,
        t,
        env,
        ai,
        metrics,
        trStatus,
        trHistory,
        pStatus,
        pLatest,
        agStatus,
        agAction,
        agMetrics,
        cStatus,
        cTel,
      ] = await Promise.all([
        fetchHealth(),
        fetchSimulationStatus(),
        fetchTelemetry(),
        fetchEnvironmentObstacles(),
        fetchAIDecision(),
        fetchTrainingMetrics(),
        fetchTrainingStatus(),
        fetchTrainingHistory({ sessionId: selectedSessionId || undefined }),
        fetchPerceptionStatus(),
        fetchLatestPerception(),
        fetchAgentStatus(),
        fetchAgentAction(),
        fetchAgentMetrics(),
        fetchCarlaStatus(),
        fetchCarlaTelemetry(),
      ]);
      setHealth(h);
      setSimStatus(s);
      setTelemetry(t);
      setEnvironment(env);
      setAiDecision(ai);
      setTrainingMetrics(metrics);
      setTrainingStatus(trStatus);
      setTrainingHistory(trHistory);
      setPerceptionStatus(pStatus);
      setPerceptionLatest(pLatest);
      setAgentStatus(agStatus);
      setAgentAction(agAction);
      setAgentMetrics(agMetrics);
      setCarlaStatus(cStatus);
      setCarlaTelemetry(cTel);
      setBackendConnected(true);
      pushTelemetryToHistory(t);
    } catch (err) {
      setBackendConnected(false);
      setStreamConnected(false);
      setErrorBanner((prev) => prev || `Cannot reach FastAPI backend: ${err.message}`);
    } finally {
      setInitialLoading(false);
    }
  }, [pushTelemetryToHistory, selectedSessionId]);

  useEffect(() => {
    loadSnapshot();
  }, [loadSnapshot]);

  // Live SSE telemetry & environment stream
  useEffect(() => {
    const unsubscribe = subscribeSimulationStream(
      (packet) => {
        setStreamConnected(true);
        setBackendConnected(true);
        if (packet.status) setSimStatus(packet.status);
        if (packet.telemetry) {
          setTelemetry(packet.telemetry);
          pushTelemetryToHistory(packet.telemetry);
        }
        if (packet.environment) setEnvironment(packet.environment);
      },
      () => {
        setStreamConnected(false);
      }
    );
    return unsubscribe;
  }, [pushTelemetryToHistory]);

  // Periodic health/AI sync & automatic disconnected recovery check
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        if (!backendConnected || !streamConnected) {
          await loadSnapshot();
        } else {
          const [h, ai, trStatus, metrics, trHistory, pStatus, pLatest, agStatus, agAction, cStatus, cTel] =
            await Promise.all([
              fetchHealth(),
              fetchAIDecision(),
              fetchTrainingStatus(),
              fetchTrainingMetrics(),
              fetchTrainingHistory({ sessionId: selectedSessionId || undefined }),
              fetchPerceptionStatus(),
              fetchLatestPerception(),
              fetchAgentStatus(),
              fetchAgentAction(),
              fetchCarlaStatus(),
              fetchCarlaTelemetry(),
            ]);
          setHealth(h);
          setAiDecision(ai);
          setTrainingStatus(trStatus);
          setTrainingMetrics(metrics);
          setTrainingHistory(trHistory);
          setPerceptionStatus(pStatus);
          setPerceptionLatest(pLatest);
          setAgentStatus(agStatus);
          setAgentAction(agAction);
          setCarlaStatus(cStatus);
          setCarlaTelemetry(cTel);
        }
      } catch {
        setBackendConnected(false);
        setStreamConnected(false);
      }
    }, simStatus?.running ? 800 : 2500);
    return () => clearInterval(timer);
  }, [backendConnected, streamConnected, simStatus?.running, loadSnapshot]);

  const handleStart = async () => {
    setBusy(true);
    setErrorBanner("");
    setSessionHistory([]);
    setLastControlFeedback("");
    try {
      const res = await startSimulation({
        mode: selectedMode,
        useAiControl,
        manualMode,
        carlaHost: selectedMode === "carla" ? carlaHost : undefined,
        carlaPort: selectedMode === "carla" ? carlaPort : undefined,
        carlaMap: selectedMode === "carla" ? carlaMap : undefined,
        carlaVehicleFilter: selectedMode === "carla" ? carlaVehicleFilter : undefined,
      });
      setSimStatus(res.status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setErrorBanner("");
    try {
      const res = await stopSimulation();
      setSimStatus(res.status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setErrorBanner("");
    setSessionHistory([]);
    setLastControlFeedback("Simulation reset to starting position.");
    try {
      const res = await resetSimulation();
      setSimStatus(res.status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleControl = async (action) => {
    setControlBusy(true);
    setErrorBanner("");
    try {
      const res = await sendVehicleControl({
        action,
        steps: 1,
        holdManual: manualMode,
      });
      setTelemetry(res.telemetry);
      pushTelemetryToHistory(res.telemetry);
      setLastControlFeedback(res.message);
      const [env, status] = await Promise.all([
        fetchEnvironmentObstacles(),
        fetchSimulationStatus(),
      ]);
      setEnvironment(env);
      setSimStatus(status);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setControlBusy(false);
    }
  };

  const handleRunPerception = async () => {
    setPerceptionBusy(true);
    setErrorBanner("");
    try {
      const res = await runPerceptionInference({
        useLatestSimulationFrame: true,
        allowUntrained: false,
      });
      setPerceptionLatest(res);
      const pStatus = await fetchPerceptionStatus();
      setPerceptionStatus(pStatus);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setPerceptionBusy(false);
    }
  };

  const handleStartAutonomous = async (allowUntrained) => {
    setAgentBusy(true);
    setErrorBanner("");
    try {
      const res = await startAutonomousAgent({
        mode: selectedMode,
        allowUntrained,
        carlaHost: selectedMode === "carla" ? carlaHost : undefined,
        carlaPort: selectedMode === "carla" ? carlaPort : undefined,
      });
      setAgentStatus(res.agent_status);
      setSimStatus(res.simulation_status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setAgentBusy(false);
    }
  };

  const handleStopAutonomous = async () => {
    setAgentBusy(true);
    setErrorBanner("");
    try {
      const res = await stopAutonomousAgent();
      setAgentStatus(res.agent_status);
      setSimStatus(res.simulation_status);
      setLastControlFeedback(res.message);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setAgentBusy(false);
    }
  };

  const handleTrainAgent = async () => {
    setAgentBusy(true);
    setErrorBanner("");
    try {
      const metrics = await trainAgent({ episodes: 3, maxSteps: 40, batchSize: 16 });
      setAgentMetrics(metrics);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setAgentBusy(false);
    }
  };

  const handleSelectSession = async (sessionId) => {
    setSelectedSessionId(sessionId);
    setSelectedEpisodeDetail(null);
    if (!backendConnected) return;
    try {
      const hist = await fetchTrainingHistory({ sessionId: sessionId || undefined });
      setTrainingHistory(hist);
    } catch (err) {
      setErrorBanner(err.message);
    }
  };

  const handleInspectEpisode = async (episodeId) => {
    setErrorBanner("");
    try {
      const detail = await fetchTrainingEpisodeDetail(episodeId);
      setSelectedEpisodeDetail(detail);
    } catch (err) {
      setErrorBanner(err.message);
    }
  };

  const handleConnectCarla = async () => {
    setCarlaBusy(true);
    setErrorBanner("");
    setSessionHistory([]);
    try {
      const res = await connectCarla({
        host: carlaHost,
        port: carlaPort,
        mapName: carlaMap,
        vehicleFilter: carlaVehicleFilter,
        useAiControl,
        manualMode,
      });
      setSimStatus(res.status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setCarlaBusy(false);
    }
  };

  const handleDisconnectCarla = async () => {
    setCarlaBusy(true);
    setErrorBanner("");
    try {
      const res = await disconnectCarla();
      setSimStatus(res.status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setCarlaBusy(false);
    }
  };

  const handleResetCarla = async () => {
    setCarlaBusy(true);
    setErrorBanner("");
    try {
      const res = await resetCarla();
      setSimStatus(res.status);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setCarlaBusy(false);
    }
  };

  const handleStartDemo = async () => {
    setDemoBusy(true);
    setErrorBanner("");
    try {
      if (!simStatus?.running && !simStatus?.autonomous_active) {
        setSessionHistory([]);
        const res = await startSimulation({
          mode: "local_fallback",
          useAiControl: true,
          manualMode: false,
        });
        setSimStatus(res.status);
        setDemoOwnsSim(true);
      } else {
        setDemoOwnsSim(false);
      }
      setDemoStatus("running");
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setDemoBusy(false);
    }
  };

  const handlePauseDemo = async () => {
    setDemoBusy(true);
    setErrorBanner("");
    try {
      if (demoOwnsSim && simStatus?.running && !simStatus?.autonomous_active) {
        const res = await stopSimulation();
        setSimStatus(res.status);
      }
      setDemoStatus("paused");
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setDemoBusy(false);
    }
  };

  const handleResumeDemo = async () => {
    setDemoBusy(true);
    setErrorBanner("");
    try {
      if (demoOwnsSim && !simStatus?.running && !simStatus?.autonomous_active) {
        const res = await startSimulation({
          mode: "local_fallback",
          useAiControl: true,
          manualMode: false,
        });
        setSimStatus(res.status);
      }
      setDemoStatus("running");
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setDemoBusy(false);
    }
  };

  const handleResetDemo = async () => {
    setDemoBusy(true);
    setErrorBanner("");
    try {
      setDemoStepIndex(0);
      setDemoStatus("idle");
      if (!simStatus?.autonomous_active) {
        setSessionHistory([]);
        const res = await resetSimulation();
        setSimStatus(res.status);
      }
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setDemoBusy(false);
    }
  };

  const handleExitDemo = async () => {
    setDemoBusy(true);
    try {
      if (demoOwnsSim && simStatus?.running && !simStatus?.autonomous_active) {
        const res = await stopSimulation();
        setSimStatus(res.status);
      }
      setDemoOwnsSim(false);
      setDemoStatus("idle");
      setDemoOpen(false);
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setDemoBusy(false);
    }
  };

  const handleDemoEmergencyStop = async () => {
    setDemoBusy(true);
    setErrorBanner("");
    try {
      if (simStatus?.autonomous_active || agentStatus?.autonomous_active) {
        const res = await stopAutonomousAgent();
        setAgentStatus(res.agent_status);
        setSimStatus(res.simulation_status);
      } else {
        await sendVehicleControl({ action: "stop_vehicle", steps: 1, holdManual: false });
        if (simStatus?.running) {
          await stopSimulation();
        }
      }
      setDemoStatus("paused");
      setLastControlFeedback("Emergency Stop executed cleanly.");
      await loadSnapshot();
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setDemoBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-900/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-white">
              AI Autonomous Driving Using Reinforcement Learning (CARLA Simulation)
            </h1>
            <p className="text-xs text-slate-400 sm:text-sm">
              Monitoring, Analytics &amp; Presentation Dashboard &middot; FastAPI + React + Recharts
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setDemoOpen((prev) => !prev)}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                demoOpen
                  ? "bg-sky-500 text-white ring-1 ring-sky-300/60"
                  : "border border-sky-500/40 bg-sky-950/50 text-sky-200 hover:bg-sky-900/50"
              }`}
            >
              {demoOpen ? "Hide Demo Mode" : "Open Demo Mode"}
            </button>
            <StatusBadge
              tone={
                !backendConnected
                  ? "danger"
                  : health?.status === "ok"
                  ? "success"
                  : "warning"
              }
            >
              {!backendConnected
                ? "Backend: Offline"
                : health?.status === "ok"
                ? "System: Healthy"
                : "System: Degraded"}
            </StatusBadge>
            <StatusBadge tone={health?.carla_sdk_available ? "success" : "neutral"}>
              {health?.carla_sdk_available ? "CARLA SDK: Ready" : "CARLA SDK: Not Installed"}
            </StatusBadge>
          </div>
        </div>
        {/* Clean Quick-Jump Section Navigation */}
        <nav
          aria-label="Dashboard Section Navigation"
          className="mx-auto flex max-w-7xl flex-wrap gap-2 border-t border-slate-800/80 px-4 py-2 text-xs text-slate-300 sm:px-6"
        >
          {[
            ["#section-overview", "Overview"],
            ["#section-simulation", "Simulation"],
            ["#section-carla", "CARLA"],
            ["#section-telemetry", "Telemetry"],
            ["#section-autonomous-dqn", "DQN Agent"],
            ["#section-controls", "Controls & Obstacles"],
            ["#section-perception", "CNN Perception"],
            ["#section-analytics", "Training Analytics"],
            ["#section-project-info", "Project Info"],
          ].map(([href, label]) => (
            <a
              key={href}
              href={href}
              className="rounded px-2 py-0.5 transition hover:bg-slate-800 hover:text-white"
            >
              {label}
            </a>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        {/* Initial Loading State */}
        {initialLoading && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-sm text-slate-300">
            Connecting to FastAPI backend and inspecting simulation modules...
          </div>
        )}

        {/* Disconnected State */}
        {!initialLoading && !backendConnected && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/50 bg-rose-950/60 px-4 py-3 text-sm text-rose-100"
          >
            <div>
              <strong className="font-semibold">Backend Disconnected:</strong> Unable to reach the
              FastAPI server. Controls are disabled until connection is restored.
            </div>
            <button
              type="button"
              onClick={() => {
                setErrorBanner("");
                loadSnapshot();
              }}
              className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
            >
              Reconnect Now
            </button>
          </div>
        )}

        {/* Action / API Error Banner */}
        {errorBanner && backendConnected && (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-950/50 px-4 py-3 text-sm text-amber-100"
          >
            <span>
              <strong className="font-semibold">Notice:</strong> {errorBanner}
            </span>
            <button
              type="button"
              onClick={() => setErrorBanner("")}
              className="rounded border border-amber-400/40 px-2 py-0.5 text-xs text-amber-200 hover:bg-amber-900/40"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Phase 9: Guided Demonstration & Presentation Mode */}
        <DemoModeSection
          demoOpen={demoOpen}
          demoStatus={demoStatus}
          demoStepIndex={demoStepIndex}
          demoBusy={demoBusy}
          backendConnected={backendConnected}
          simStatus={simStatus}
          telemetry={telemetry}
          environment={environment}
          perceptionLatest={perceptionLatest}
          agentAction={agentAction}
          trainingMetrics={trainingMetrics}
          onStartDemo={handleStartDemo}
          onPauseDemo={handlePauseDemo}
          onResumeDemo={handleResumeDemo}
          onResetDemo={handleResetDemo}
          onPrevSection={() => setDemoStepIndex((idx) => Math.max(0, idx - 1))}
          onNextSection={() =>
            setDemoStepIndex((idx) => Math.min(DEMO_SECTIONS.length - 1, idx + 1))
          }
          onSelectSection={(idx) => setDemoStepIndex(idx)}
          onExitDemo={handleExitDemo}
          onEmergencyStop={handleDemoEmergencyStop}
        />

        {/* Section A: Overview */}
        <div id="section-overview" className="scroll-mt-28">
          <OverviewSection
            simStatus={simStatus}
            telemetry={telemetry}
            health={health}
            backendConnected={backendConnected}
            streamConnected={streamConnected}
            selectedMode={selectedMode}
            setSelectedMode={setSelectedMode}
            useAiControl={useAiControl}
            setUseAiControl={setUseAiControl}
            manualMode={manualMode}
            setManualMode={setManualMode}
            carlaHost={carlaHost}
            setCarlaHost={setCarlaHost}
            carlaPort={carlaPort}
            setCarlaPort={setCarlaPort}
            busy={busy}
            onStart={handleStart}
            onStop={handleStop}
            onReset={handleReset}
          />
        </div>

        {/* Section B: Simulation View */}
        <div id="section-simulation" className="scroll-mt-28">
          <SimulationViewSection
            simStatus={simStatus}
            telemetry={telemetry}
            environment={environment}
            backendConnected={backendConnected}
          />
        </div>

        {/* Phase 7: Real CARLA Simulator Integration */}
        <div id="section-carla" className="scroll-mt-28">
          <CarlaIntegrationSection
            simStatus={simStatus}
            carlaStatus={carlaStatus}
            carlaTelemetry={carlaTelemetry}
            agentStatus={agentStatus}
            backendConnected={backendConnected}
            carlaHost={carlaHost}
            setCarlaHost={setCarlaHost}
            carlaPort={carlaPort}
            setCarlaPort={setCarlaPort}
            carlaMap={carlaMap}
            setCarlaMap={setCarlaMap}
            carlaVehicleFilter={carlaVehicleFilter}
            setCarlaVehicleFilter={setCarlaVehicleFilter}
            carlaBusy={carlaBusy}
            onConnectCarla={handleConnectCarla}
            onDisconnectCarla={handleDisconnectCarla}
            onResetCarla={handleResetCarla}
          />
        </div>

        {/* Section C: Vehicle Telemetry */}
        <div id="section-telemetry" className="scroll-mt-28">
          <TelemetrySection
            telemetry={telemetry}
            sessionHistory={sessionHistory}
            backendConnected={backendConnected}
          />
        </div>

        {/* Phase 5: Autonomous DQN Driving Mode */}
        <div id="section-autonomous-dqn" className="scroll-mt-28">
          <AutonomousAgentSection
            agentStatus={agentStatus}
            agentAction={agentAction}
            agentMetrics={agentMetrics}
            backendConnected={backendConnected}
            agentBusy={agentBusy}
            onStartAutonomous={handleStartAutonomous}
            onStopAutonomous={handleStopAutonomous}
            onTrainAgent={handleTrainAgent}
          />
        </div>

        {/* Section D: Control Panel & Section E: Obstacle Monitoring */}
        <div id="section-controls" className="grid scroll-mt-28 gap-6 lg:grid-cols-2">
          <ControlPanelSection
            backendConnected={backendConnected}
            controlBusy={controlBusy}
            autonomousActive={Boolean(simStatus?.autonomous_active || agentStatus?.autonomous_active)}
            currentAction={telemetry?.current_action}
            lastControlFeedback={lastControlFeedback}
            onControl={handleControl}
          />
          <ObstacleMonitoringSection
            environment={environment}
            telemetry={telemetry}
            backendConnected={backendConnected}
          />
        </div>

        {/* Phase 4: CNN Perception Pipeline */}
        <div id="section-perception" className="scroll-mt-28">
          <PerceptionSection
            perceptionStatus={perceptionStatus}
            perceptionLatest={perceptionLatest}
            telemetry={telemetry}
            backendConnected={backendConnected}
            perceptionBusy={perceptionBusy}
            onRunInference={handleRunPerception}
          />
        </div>

        {/* Section F: Training & AI Status */}
        <TrainingAIStatusSection
          health={health}
          aiDecision={aiDecision}
          trainingMetrics={trainingMetrics}
          backendConnected={backendConnected}
        />

        {/* Phase 6: Training Analytics & Performance Monitoring */}
        <div id="section-analytics" className="scroll-mt-28">
          <TrainingAnalyticsSection
            trainingStatus={trainingStatus}
            trainingMetrics={trainingMetrics}
            trainingHistory={trainingHistory}
            agentStatus={agentStatus}
            backendConnected={backendConnected}
            selectedSessionId={selectedSessionId}
            onSelectSession={handleSelectSession}
            selectedEpisodeDetail={selectedEpisodeDetail}
            onInspectEpisode={handleInspectEpisode}
          />
        </div>

        {/* Phase 9: Project Information */}
        <div className="scroll-mt-28">
          <ProjectInfoSection />
        </div>
      </main>
    </div>
  );
}
