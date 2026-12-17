import React from "react";

export const CorrelationPanel: React.FC<{ vehicleId: string }> = ({ vehicleId }) => {
  return (
    <div style={{ border: "1px solid #1e2733", padding: "16px", backgroundColor: "#10151c" }}>
      <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>
        CORRELATION & TELEMETRY LAB — {vehicleId}
      </h3>
      <p style={{ fontSize: "12px", color: "#8fa1b3" }}>
        Active endpoints: <code>/api/v1/correlation/vault/catalog</code>, <code>/api/v1/correlation/tires/evaluate</code>,{" "}
        <code>/api/v1/correlation/sessions</code>, <code>/api/v1/correlation/trackside/setups</code>, and{" "}
        <code>/ws/telemetry</code>.
      </p>
    </div>
  );
};
