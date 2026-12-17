import type {
  ExportPromoteResponse,
  VehicleDetailResponse,
  VehicleSummary,
} from "../types/kinematics";

const DEFAULT_API_BASE = "http://localhost:8000";

export function getApiBaseUrl(): string {
  const env = (import.meta as unknown as { env?: Record<string, string | undefined> }).env;
  return (env?.VITE_API_BASE_URL ?? DEFAULT_API_BASE).replace(/\/$/, "");
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export const v1Api = {
  health: () => requestJson<{ status: string; version: string }>("/api/v1/health"),
  listVehicles: () => requestJson<VehicleSummary[]>("/api/v1/vehicles"),
  getVehicle: (vehicleId: string) =>
    requestJson<VehicleDetailResponse>(`/api/v1/vehicles/${encodeURIComponent(vehicleId)}`),
  promoteExport: (vehicleId: string, dryRun = true) =>
    requestJson<ExportPromoteResponse>("/api/v1/export/promote", {
      method: "POST",
      body: JSON.stringify({ vehicle_id: vehicleId, dry_run: dryRun }),
    }),
  kinematicsSolvePoint: (payload: Record<string, unknown>) =>
    requestJson<unknown>("/api/v1/kinematics/solve-point", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
