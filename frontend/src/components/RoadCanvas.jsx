import React, { useEffect, useRef } from "react";

export default function RoadCanvas({ environment, backendConnected }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;

    ctx.fillStyle = "#0a1120";
    ctx.fillRect(0, 0, W, H);

    if (!backendConnected) {
      ctx.fillStyle = "#f87171";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Backend disconnected — live road view unavailable.", W / 2, H / 2);
      return;
    }

    const road = environment?.road;
    const ego = environment?.ego_vehicle;
    if (!road || !ego) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "No 2D road geometry active for current mode (e.g., CarEnv random-noise stub).",
        W / 2,
        H / 2
      );
      return;
    }

    const windowMeters = 120;
    const viewMinX = Math.max(-5, ego.x - 24);
    const scaleX = W / windowMeters;
    const roadWidthM = road.right_boundary_y - road.left_boundary_y;
    const padY = 28;
    const scaleY = (H - padY * 2) / roadWidthM;

    const toScreenX = (wx) => (wx - viewMinX) * scaleX;
    const toScreenY = (wy) => padY + (wy - road.left_boundary_y) * scaleY;

    // Shoulders
    ctx.fillStyle = "#12261e";
    ctx.fillRect(0, 0, W, toScreenY(road.left_boundary_y));
    ctx.fillRect(0, toScreenY(road.right_boundary_y), W, H - toScreenY(road.right_boundary_y));

    // Asphalt road
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(
      0,
      toScreenY(road.left_boundary_y),
      W,
      toScreenY(road.right_boundary_y) - toScreenY(road.left_boundary_y)
    );

    // Solid outer road boundaries
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2.5;
    [road.left_boundary_y, road.right_boundary_y].forEach((by) => {
      const sy = toScreenY(by);
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(W, sy);
      ctx.stroke();
    });

    // Dashed lane markings
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([12, 10]);
    (road.lane_markings_y || []).forEach((my) => {
      const sy = toScreenY(my);
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(W, sy);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Lane labels
    ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "left";
    (road.lane_centers_y || []).forEach((cy, idx) => {
      ctx.fillText(`Lane ${idx + 1}`, 8, toScreenY(cy) + 3);
    });

    // Start line
    const startX = toScreenX(road.start_position.x);
    if (startX >= 0 && startX <= W) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(startX, toScreenY(road.left_boundary_y));
      ctx.lineTo(startX, toScreenY(road.right_boundary_y));
      ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.fillText("START", startX + 4, toScreenY(road.left_boundary_y) + 13);
    }

    // Destination zone
    const dest = road.destination;
    if (dest) {
      const dx = toScreenX(dest.x);
      const dy = toScreenY(dest.y);
      if (dx >= -35 && dx <= W + 35) {
        ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(dx, dy, Math.max(10, dest.radius_m * scaleX), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#6ee7b7";
        ctx.fillText("DEST", dx - 12, dy - 14);
      }
    }

    const drawBox = (wx, wy, lenM, widM, headingDeg, fill, stroke, label) => {
      const sx = toScreenX(wx);
      const sy = toScreenY(wy);
      const pxLen = Math.max(12, lenM * scaleX);
      const pxWid = Math.max(10, widM * scaleY);
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate((headingDeg * Math.PI) / 180);
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.5;
      ctx.fillRect(-pxLen / 2, -pxWid / 2, pxLen, pxWid);
      ctx.strokeRect(-pxLen / 2, -pxWid / 2, pxLen, pxWid);
      ctx.restore();
      if (label) {
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(label, sx - pxLen / 2, sy - pxWid / 2 - 4);
      }
    };

    // Static obstacles
    (environment.static_obstacles || []).forEach((obs) => {
      drawBox(obs.x, obs.y, obs.length_m, obs.width_m, 0, "#e11d48", "#fda4af", obs.label);
    });

    // Other simulated vehicles
    (environment.traffic_vehicles || []).forEach((veh) => {
      drawBox(veh.x, veh.y, veh.length_m, veh.width_m, 0, "#0284c7", "#7dd3fc", veh.label);
    });

    // Geometric detection range cone & detected target rays
    const ex = toScreenX(ego.x);
    const ey = toScreenY(ego.y);
    ctx.save();
    ctx.translate(ex, ey);
    ctx.rotate((ego.heading_deg * Math.PI) / 180);
    ctx.fillStyle = environment.collision
      ? "rgba(244, 63, 94, 0.18)"
      : "rgba(52, 211, 153, 0.10)";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, 65 * scaleX, -0.24, 0.24);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    (environment.detected_obstacles || []).forEach((det) => {
      if (!det.in_ego_corridor) return;
      ctx.strokeStyle = det.distance_m < 18 ? "#fb7185" : "#fbbf24";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(toScreenX(det.x), toScreenY(det.y));
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // Ego vehicle + steering direction indicator
    drawBox(
      ego.x,
      ego.y,
      ego.length_m,
      ego.width_m,
      ego.heading_deg,
      environment.collision ? "#ef4444" : "#10b981",
      "#ecfdf5",
      "EGO"
    );

    const totalSteerRad = ((ego.heading_deg + ego.steering_angle_deg) * Math.PI) / 180;
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex + Math.cos(totalSteerRad) * 28, ey + Math.sin(totalSteerRad) * 28);
    ctx.stroke();
  }, [environment, backendConnected]);

  return (
    <canvas
      ref={canvasRef}
      width={760}
      height={230}
      className="w-full rounded-lg border border-slate-800 bg-slate-950"
    />
  );
}
