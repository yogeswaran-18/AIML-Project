const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = payload.detail || payload.message || `HTTP ${response.status}`;
    throw new Error(message);
  }
  return payload;
}

export function fetchHealth() {
  return request("/api/health");
}

export function fetchSimulationStatus() {
  return request("/api/simulation/status");
}

export function startSimulation({
  mode,
  useAiControl,
  manualMode = false,
  carlaHost,
  carlaPort,
  carlaMap,
  carlaVehicleFilter,
}) {
  return request("/api/simulation/start", {
    method: "POST",
    body: JSON.stringify({
      mode,
      use_ai_control: useAiControl,
      manual_mode: manualMode,
      ...(carlaHost ? { carla_host: carlaHost } : {}),
      ...(carlaPort ? { carla_port: Number(carlaPort) } : {}),
      ...(carlaMap ? { carla_map: carlaMap } : {}),
      ...(carlaVehicleFilter ? { carla_vehicle_filter: carlaVehicleFilter } : {}),
    }),
  });
}

export function stopSimulation() {
  return request("/api/simulation/stop", { method: "POST" });
}

export function resetSimulation() {
  return request("/api/simulation/reset", { method: "POST" });
}

export function sendVehicleControl({ action, steps = 1, holdManual = false }) {
  return request("/api/vehicle/control", {
    method: "POST",
    body: JSON.stringify({
      action,
      steps,
      hold_manual: holdManual,
    }),
  });
}

export function fetchTelemetry() {
  return request("/api/vehicle/telemetry");
}

export function fetchEnvironmentObstacles() {
  return request("/api/environment/obstacles");
}

export function fetchAIDecision() {
  return request("/api/ai/decision");
}

export function fetchTrainingStatus() {
  return request("/api/training/status");
}

export function fetchTrainingMetrics() {
  return request("/api/training/metrics");
}

export function fetchTrainingHistory({ sessionId, limit } = {}) {
  const params = new URLSearchParams();
  if (sessionId) params.set("session_id", sessionId);
  if (limit) params.set("limit", String(limit));
  const qs = params.toString();
  return request(`/api/training/history${qs ? `?${qs}` : ""}`);
}

export function fetchTrainingEpisodeDetail(episodeId) {
  return request(`/api/training/episodes/${episodeId}`);
}

export function fetchCarlaStatus() {
  return request("/api/carla/status");
}

export function connectCarla({
  host,
  port,
  mapName,
  vehicleFilter,
  synchronousMode = true,
  useAiControl = true,
  manualMode = false,
} = {}) {
  return request("/api/carla/connect", {
    method: "POST",
    body: JSON.stringify({
      ...(host ? { host } : {}),
      ...(port ? { port: Number(port) } : {}),
      ...(mapName ? { map_name: mapName } : {}),
      ...(vehicleFilter ? { vehicle_filter: vehicleFilter } : {}),
      synchronous_mode: synchronousMode,
      use_ai_control: useAiControl,
      manual_mode: manualMode,
    }),
  });
}

export function disconnectCarla() {
  return request("/api/carla/disconnect", { method: "POST" });
}

export function fetchCarlaVehicles() {
  return request("/api/carla/vehicles");
}

export function fetchCarlaTelemetry() {
  return request("/api/carla/telemetry");
}

export function resetCarla() {
  return request("/api/carla/reset", { method: "POST" });
}

export function fetchPerceptionStatus() {
  return request("/api/perception/status");
}

export function runPerceptionInference({
  useLatestSimulationFrame = true,
  imageBase64 = null,
  allowUntrained = false,
} = {}) {
  return request("/api/perception/infer", {
    method: "POST",
    body: JSON.stringify({
      use_latest_simulation_frame: useLatestSimulationFrame,
      image_base64: imageBase64,
      allow_untrained: allowUntrained,
    }),
  });
}

export function fetchLatestPerception() {
  return request("/api/perception/latest");
}

export function fetchAgentStatus() {
  return request("/api/agent/status");
}

export function startAutonomousAgent({
  mode = "local_fallback",
  allowUntrained = false,
  carlaHost,
  carlaPort,
} = {}) {
  return request("/api/agent/start", {
    method: "POST",
    body: JSON.stringify({
      mode,
      allow_untrained: allowUntrained,
      ...(carlaHost ? { carla_host: carlaHost } : {}),
      ...(carlaPort ? { carla_port: Number(carlaPort) } : {}),
    }),
  });
}

export function stopAutonomousAgent() {
  return request("/api/agent/stop", { method: "POST" });
}

export function fetchAgentAction() {
  return request("/api/agent/action");
}

export function fetchAgentMetrics() {
  return request("/api/agent/metrics");
}

export function trainAgent({ episodes = 3, maxSteps = 40, batchSize = 16 } = {}) {
  return request("/api/agent/train", {
    method: "POST",
    body: JSON.stringify({
      episodes,
      max_steps: maxSteps,
      batch_size: batchSize,
    }),
  });
}

export function subscribeSimulationStream(onPacket, onError) {
  const streamUrl = `${API_BASE}/api/simulation/stream`;
  const source = new EventSource(streamUrl);
  source.onmessage = (event) => {
    try {
      const parsed = JSON.parse(event.data);
      onPacket(parsed);
    } catch {
      // Ignore malformed chunk
    }
  };
  source.onerror = (err) => {
    if (onError) onError(err);
  };
  return () => source.close();
}
