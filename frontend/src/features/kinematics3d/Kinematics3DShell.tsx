import React from "react";

export const Kinematics3DShell: React.FC<{ vehicleId: string }> = ({ vehicleId }) => {
  return (
    <div style={{ border: "1px solid #1e2733", padding: "16px", backgroundColor: "#10151c" }}>
      <h3 style={{ marginTop: 0, color: "#4fd1c5", fontSize: "13px" }}>
        3D KINEMATICS VIEWPORT (THREE.JS SHELL) — {vehicleId}
      </h3>
      <p style={{ fontSize: "12px", color: "#8fa1b3" }}>
        Status: <strong>Phase 1 Pending</strong> (<code>POST /api/v1/kinematics/solve-point</code> returns HTTP 501).
      </p>
      <p style={{ fontSize: "12px", color: "#8fa1b3" }}>
        Strict architecture rule: zero kinematic or physical math in React/Three.js. This viewport renders only 3D coordinates and vectors returned by Python <code>kinematics_core</code>.
      </p>
    </div>
  );
};
