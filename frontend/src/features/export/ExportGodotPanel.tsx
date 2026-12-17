import React, { useState } from "react";
import { v1Api } from "../../api/client";
import type { ExportPromoteResponse } from "../../types/kinematics";

export const ExportGodotPanel: React.FC<{ vehicleId: string }> = ({ vehicleId }) => {
  const [preview, setPreview] = useState<ExportPromoteResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const runPreview = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await v1Api.promoteExport(vehicleId, true);
      setPreview(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ border: "1px solid #1e2733", padding: "16px", backgroundColor: "#10151c" }}>
      <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>
        EXPORT TO GODOT (../vehicle-dynamics) — {vehicleId}
      </h3>
      <button
        onClick={runPreview}
        disabled={loading}
        style={{
          backgroundColor: "#1b2634",
          color: "#4fd1c5",
          border: "1px solid #2c4a5e",
          padding: "6px 14px",
          cursor: "pointer",
          fontFamily: "inherit",
          marginBottom: "12px",
        }}
      >
        {loading ? "Running dry-run..." : "Preview Dry-Run Export"}
      </button>
      {error && <div style={{ color: "#f56565", fontSize: "12px" }}>{error}</div>}
      {preview && (
        <pre style={{ fontSize: "11px", margin: 0, maxHeight: "360px", overflow: "auto" }}>
          {JSON.stringify(preview, null, 2)}
        </pre>
      )}
    </div>
  );
};
