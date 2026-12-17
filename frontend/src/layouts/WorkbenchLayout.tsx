import React from "react";
import type { WorkbenchTab } from "../store/workbenchStore";

interface WorkbenchLayoutProps {
  activeTab: WorkbenchTab;
  onTabChange: (tab: WorkbenchTab) => void;
  selectedVehicleId: string;
  vehicleIds: string[];
  onVehicleChange: (id: string) => void;
  apiOnline: boolean;
  children: React.ReactNode;
}

const TABS: { id: WorkbenchTab; label: string; phase: "ACTIVE" | "PHASE 1" }[] = [
  { id: "vehicles", label: "Vehicles / Hardpoints", phase: "ACTIVE" },
  { id: "kinematics3d", label: "3D Kinematics Viewer", phase: "PHASE 1" },
  { id: "plots", label: "Sweeps & Plots", phase: "PHASE 1" },
  { id: "loads", label: "Plucker Loads & MC", phase: "PHASE 1" },
  { id: "correlation", label: "Correlation / Telemetry", phase: "ACTIVE" },
  { id: "export", label: "Export to Godot", phase: "ACTIVE" },
];

export const WorkbenchLayout: React.FC<WorkbenchLayoutProps> = ({
  activeTab,
  onTabChange,
  selectedVehicleId,
  vehicleIds,
  onVehicleChange,
  apiOnline,
  children,
}) => {
  return (
    <div
      style={{
        minHeight: "100vh",
        backgroundColor: "#0b0e12",
        color: "#d9e1ea",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
        fontVariantNumeric: "tabular-nums",
        display: "flex",
        flexDirection: "column",
      }}
    >
      <header
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "10px 16px",
          borderBottom: "1px solid #1e2733",
          backgroundColor: "#10151c",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
          <span style={{ fontWeight: 700, letterSpacing: "0.06em", color: "#4fd1c5" }}>
            TER-VD-LAB // WORKBENCH
          </span>
          <label style={{ fontSize: "12px", color: "#8fa1b3" }}>
            VEHICLE:{" "}
            <select
              value={selectedVehicleId}
              onChange={(e) => onVehicleChange(e.target.value)}
              style={{
                backgroundColor: "#161d26",
                color: "#e2e8f0",
                border: "1px solid #2d3748",
                padding: "4px 8px",
                fontFamily: "inherit",
              }}
            >
              {vehicleIds.map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div style={{ fontSize: "12px", color: apiOnline ? "#48bb78" : "#f56565" }}>
          API: {apiOnline ? "ONLINE (/api/v1)" : "OFFLINE"}
        </div>
      </header>

      <nav
        style={{
          display: "flex",
          gap: "4px",
          padding: "6px 16px",
          borderBottom: "1px solid #1e2733",
          backgroundColor: "#0e1319",
          flexWrap: "wrap",
        }}
      >
        {TABS.map((t) => {
          const active = t.id === activeTab;
          return (
            <button
              key={t.id}
              onClick={() => onTabChange(t.id)}
              style={{
                backgroundColor: active ? "#1b2634" : "transparent",
                color: active ? "#4fd1c5" : "#8fa1b3",
                border: active ? "1px solid #2c4a5e" : "1px solid transparent",
                padding: "6px 12px",
                fontSize: "12px",
                cursor: "pointer",
                fontFamily: "inherit",
              }}
            >
              {t.label}{" "}
              <span style={{ fontSize: "10px", opacity: 0.7 }}>[{t.phase}]</span>
            </button>
          );
        })}
      </nav>

      <main style={{ flex: 1, padding: "16px" }}>{children}</main>
    </div>
  );
};
