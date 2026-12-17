import React from "react";
import type { VehicleDetailResponse } from "../../types/kinematics";

interface VehiclesPanelProps {
  vehicle: VehicleDetailResponse | null;
  error: string | null;
}

export const VehiclesPanel: React.FC<VehiclesPanelProps> = ({ vehicle, error }) => {
  if (error) {
    return <div style={{ color: "#f56565" }}>Error loading vehicle SSOT: {error}</div>;
  }
  if (!vehicle) {
    return <div style={{ color: "#8fa1b3" }}>Loading SSOT vehicle bundle...</div>;
  }

  const ssot = vehicle.ssot as Record<string, unknown>;
  const manifest = ssot.manifest as Record<string, unknown>;
  const hp = ssot.hardpoints_3d as Record<string, unknown>;

  return (
    <div style={{ display: "grid", gap: "16px", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))" }}>
      <section style={{ border: "1px solid #1e2733", padding: "12px", backgroundColor: "#10151c" }}>
        <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>SSOT MANIFEST</h3>
        <pre style={{ fontSize: "12px", margin: 0, overflowX: "auto" }}>
          {JSON.stringify({ ...manifest, sha256: vehicle.sha256 }, null, 2)}
        </pre>
      </section>
      <section style={{ border: "1px solid #1e2733", padding: "12px", backgroundColor: "#10151c" }}>
        <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>3D HARDPOINTS (ISO 8855, m)</h3>
        <pre style={{ fontSize: "11px", margin: 0, maxHeight: "380px", overflow: "auto" }}>
          {JSON.stringify(hp, null, 2)}
        </pre>
      </section>
    </div>
  );
};
