import React from "react";

export const LoadsShell: React.FC<{ vehicleId: string }> = ({ vehicleId }) => {
  return (
    <div style={{ border: "1px solid #1e2733", padding: "16px", backgroundColor: "#10151c" }}>
      <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>
        PLUCKER 6x6 FORCES, JACOBIAN SENSITIVITY & MONTE CARLO — {vehicleId}
      </h3>
      <p style={{ fontSize: "12px", color: "#8fa1b3" }}>
        Status: <strong>Phase 1 Pending</strong> (<code>/api/v1/kinematics/forces</code>, <code>/sensitivity</code>, <code>/montecarlo</code> return HTTP 501).
      </p>
    </div>
  );
};
