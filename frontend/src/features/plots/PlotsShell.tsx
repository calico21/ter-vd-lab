import React from "react";

export const PlotsShell: React.FC<{ vehicleId: string }> = ({ vehicleId }) => {
  return (
    <div style={{ border: "1px solid #1e2733", padding: "16px", backgroundColor: "#10151c" }}>
      <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>
        SYNCHRONIZED SWEEPS & PLOTS (uPlot SHELL) — {vehicleId}
      </h3>
      <p style={{ fontSize: "12px", color: "#8fa1b3" }}>
        Status: <strong>Phase 1 Pending</strong> (<code>POST /api/v1/kinematics/sweep</code> returns HTTP 501).
      </p>
      <p style={{ fontSize: "12px", color: "#8fa1b3" }}>
        Planned channels: 1D/2D sweeps (heave, roll, pitch, steer, heave×roll, heave×steer) and telemetry replay.
      </p>
    </div>
  );
};
