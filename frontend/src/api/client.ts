/**
 * src/api/client.ts
 *
 * Dual-mode REST client for /api/v1/... (exact OpenAPI contract).
 * - Mock mode (default in AI Studio preview when VITE_USE_MOCK !== 'false'):
 *   hydrates MockBackendStore from /assets/aistudio/mock_snapshot_bundle_82dc1e53.json.
 * - Live API mode: sends requests to VITE_API_BASE_URL (default '/api/v1') with AbortController.
 * - Clean HTTP 422 / 501 handling without fabricating results.
 */

import type {
  CornerForceResult,
  ExportPromoteRequest,
  ExportPromoteResponse,
  Hardpoints3DSchema,
  HealthResponse,
  KinematicsEndpointResponse,
  KinematicsPointRequest,
  LapCompareResponse,
  LapData,
  LapSummary,
  LiveRecordingRequest,
  LiveSessionStatus,
  LiveTelemetryPacket,
  MockSnapshotBundle,
  MonteCarloRequest,
  MonteCarloResult,
  OptimizationJobCreate,
  OptimizationJobRecord,
  PackagingConstraintsSchema,
  PromoteCandidateRequest,
  RevisionDiffResponse,
  SensitivityRequest,
  SensitivityResult,
  SetupCreateRequest,
  SetupEntry,
  SolvePointResult,
  Sweep1DRequest,
  Sweep2DRequest,
  SweepResult,
  TargetMetricMetadata,
  TargetSolveRequest,
  TargetSolveResponse,
  TelemetryReplayRequest,
  VehicleCreateRequest,
  VehicleDetailResponse,
  VehicleManifest,
  VehiclePatchRequest,
  VehicleRevisionCreate,
  VehicleRevisionRecord,
  VehicleSummary,
} from '../types/api.ts';
import { ApiError, MockBackendStore } from './mockStore.ts';

export { ApiError };

export class NotImplemented501Error extends ApiError {
  constructor(endpoint: string, detail?: string) {
    super(501, detail || `Endpoint ${endpoint} aún no implementado en el backend (HTTP 501).`);
  }
}

const ENV_USE_MOCK = import.meta.env.VITE_USE_MOCK;
// Default to mock preview in AI Studio unless explicitly set to 'false'
let useMockMode: boolean = ENV_USE_MOCK === undefined ? true : ENV_USE_MOCK === 'true';

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '/api/v1';

function getApiBase(): string {
  const trimmed = RAW_API_BASE.replace(/\/+$/, '');
  if (trimmed.endsWith('/api/v1')) return trimmed;
  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    return `${trimmed}/api/v1`;
  }
  return trimmed || '/api/v1';
}

let mockStorePromise: Promise<MockBackendStore> | null = null;
let mockStoreInstance: MockBackendStore | null = null;

export function isMockMode(): boolean {
  return useMockMode;
}

export function setMockMode(enabled: boolean): void {
  useMockMode = enabled;
}

export async function getMockStore(): Promise<MockBackendStore> {
  if (mockStoreInstance) return mockStoreInstance;
  if (!mockStorePromise) {
    mockStorePromise = fetch('/assets/aistudio/mock_snapshot_bundle_82dc1e53.json')
      .then((res) => {
        if (!res.ok) throw new Error(`No se pudo cargar mock_snapshot_bundle.json (${res.status})`);
        return res.json() as Promise<MockSnapshotBundle>;
      })
      .then((bundle) => {
        mockStoreInstance = new MockBackendStore(bundle);
        return mockStoreInstance;
      });
  }
  return mockStorePromise;
}

async function fetchJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const url = `${getApiBase()}${path}`;
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init.headers || {}),
    },
  });

  if (res.status === 501) {
    let detail = '';
    try {
      const body = (await res.json()) as { detail?: string };
      detail = body.detail ?? '';
    } catch {
      // ignore
    }
    throw new NotImplemented501Error(path, detail);
  }

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string | Array<{ loc?: unknown[]; msg?: string }> | unknown };
      if (typeof body.detail === 'string') {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        detail = body.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc.join('.') : '';
            return loc ? `${loc}: ${item.msg ?? JSON.stringify(item)}` : (item.msg ?? JSON.stringify(item));
          })
          .join(' | ');
      } else {
        detail = JSON.stringify(body.detail ?? body);
      }
    } catch {
      // ignore
    }
    throw new ApiError(res.status, detail);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export const apiClient = {
  async getHealth(): Promise<HealthResponse> {
    if (useMockMode) return (await getMockStore()).getHealth();
    return fetchJson<HealthResponse>('/health');
  },

  async listVehicles(): Promise<VehicleSummary[]> {
    if (useMockMode) return (await getMockStore()).listVehicles();
    return fetchJson<VehicleSummary[]>('/vehicles');
  },

  async createVehicle(req: VehicleCreateRequest): Promise<VehicleManifest> {
    if (useMockMode) return (await getMockStore()).createVehicle(req);
    return fetchJson<VehicleManifest>('/vehicles', { method: 'POST', body: JSON.stringify(req) });
  },

  async getVehicle(vehicleId: string): Promise<VehicleDetailResponse> {
    if (useMockMode) return (await getMockStore()).getVehicle(vehicleId);
    return fetchJson<VehicleDetailResponse>(`/vehicles/${encodeURIComponent(vehicleId)}`);
  },

  async patchVehicle(vehicleId: string, req: VehiclePatchRequest): Promise<VehicleManifest> {
    if (useMockMode) return (await getMockStore()).patchVehicle(vehicleId, req);
    return fetchJson<VehicleManifest>(`/vehicles/${encodeURIComponent(vehicleId)}`, {
      method: 'PATCH',
      body: JSON.stringify(req),
    });
  },

  async getHardpoints(vehicleId: string): Promise<Hardpoints3DSchema> {
    if (useMockMode) return (await getMockStore()).getHardpoints(vehicleId);
    return fetchJson<Hardpoints3DSchema>(`/vehicles/${encodeURIComponent(vehicleId)}/hardpoints`);
  },

  async putHardpoints(vehicleId: string, hp: Hardpoints3DSchema): Promise<Hardpoints3DSchema> {
    if (useMockMode) return (await getMockStore()).putHardpoints(vehicleId, hp);
    return fetchJson<Hardpoints3DSchema>(`/vehicles/${encodeURIComponent(vehicleId)}/hardpoints`, {
      method: 'PUT',
      body: JSON.stringify(hp),
    });
  },

  async getConstraints(vehicleId: string): Promise<PackagingConstraintsSchema> {
    if (useMockMode) return (await getMockStore()).getConstraints(vehicleId);
    return fetchJson<PackagingConstraintsSchema>(`/vehicles/${encodeURIComponent(vehicleId)}/constraints`);
  },

  async putConstraints(vehicleId: string, pc: PackagingConstraintsSchema): Promise<PackagingConstraintsSchema> {
    if (useMockMode) return (await getMockStore()).putConstraints(vehicleId, pc);
    return fetchJson<PackagingConstraintsSchema>(`/vehicles/${encodeURIComponent(vehicleId)}/constraints`, {
      method: 'PUT',
      body: JSON.stringify(pc),
    });
  },

  async listRevisions(vehicleId: string): Promise<VehicleRevisionRecord[]> {
    if (useMockMode) return (await getMockStore()).listRevisions(vehicleId);
    return fetchJson<VehicleRevisionRecord[]>(`/vehicles/${encodeURIComponent(vehicleId)}/revisions`);
  },

  async createRevision(vehicleId: string, req: VehicleRevisionCreate): Promise<VehicleRevisionRecord> {
    if (useMockMode) return (await getMockStore()).createRevision(vehicleId, req);
    return fetchJson<VehicleRevisionRecord>(`/vehicles/${encodeURIComponent(vehicleId)}/revisions`, {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  async diffRevisions(vehicleId: string, revA: string, revB: string): Promise<RevisionDiffResponse> {
    if (useMockMode) return (await getMockStore()).diffRevisions(vehicleId, revA, revB);
    const qs = new URLSearchParams({ rev_a: revA, rev_b: revB });
    return fetchJson<RevisionDiffResponse>(`/vehicles/${encodeURIComponent(vehicleId)}/revisions/diff?${qs}`);
  },

  async listSetups(vehicleId: string): Promise<SetupEntry[]> {
    if (useMockMode) return (await getMockStore()).listSetups(vehicleId);
    return fetchJson<SetupEntry[]>(`/vehicles/${encodeURIComponent(vehicleId)}/setups`);
  },

  async createSetup(vehicleId: string, req: SetupCreateRequest): Promise<SetupEntry> {
    if (useMockMode) return (await getMockStore()).createSetup(vehicleId, req);
    return fetchJson<SetupEntry>(`/vehicles/${encodeURIComponent(vehicleId)}/setups`, {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  async putSetup(vehicleId: string, setupId: string, data: Record<string, unknown>): Promise<SetupEntry> {
    if (useMockMode) return (await getMockStore()).putSetup(vehicleId, setupId, data);
    return fetchJson<SetupEntry>(
      `/vehicles/${encodeURIComponent(vehicleId)}/setups/${encodeURIComponent(setupId)}`,
      { method: 'PUT', body: JSON.stringify(data) },
    );
  },

  async deleteSetup(vehicleId: string, setupId: string): Promise<void> {
    if (useMockMode) return (await getMockStore()).deleteSetup(vehicleId, setupId);
    await fetchJson<void>(
      `/vehicles/${encodeURIComponent(vehicleId)}/setups/${encodeURIComponent(setupId)}`,
      { method: 'DELETE' },
    );
  },

  /* ==================== KINEMATICS ==================== */

  async solvePoint(
    req: KinematicsPointRequest,
    signal?: AbortSignal,
  ): Promise<KinematicsEndpointResponse<SolvePointResult>> {
    if (useMockMode) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      return (await getMockStore()).solvePoint(req);
    }
    return fetchJson<KinematicsEndpointResponse<SolvePointResult>>('/kinematics/solve-point', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  },

  async sweep(
    req: Sweep1DRequest | Sweep2DRequest | TelemetryReplayRequest,
    signal?: AbortSignal,
  ): Promise<KinematicsEndpointResponse<SweepResult>> {
    if (useMockMode) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      return (await getMockStore()).sweep(req);
    }
    return fetchJson<KinematicsEndpointResponse<SweepResult>>('/kinematics/sweep', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  },

  async forces(
    req: KinematicsPointRequest,
    signal?: AbortSignal,
  ): Promise<KinematicsEndpointResponse<CornerForceResult[]>> {
    if (useMockMode) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      return (await getMockStore()).forces(req);
    }
    return fetchJson<KinematicsEndpointResponse<CornerForceResult[]>>('/kinematics/forces', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  },

  async sensitivity(req: SensitivityRequest): Promise<KinematicsEndpointResponse<SensitivityResult>> {
    if (useMockMode) return (await getMockStore()).sensitivity(req);
    return fetchJson<KinematicsEndpointResponse<SensitivityResult>>('/kinematics/sensitivity', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  async montecarlo(req: MonteCarloRequest): Promise<KinematicsEndpointResponse<MonteCarloResult>> {
    if (useMockMode) return (await getMockStore()).montecarlo(req);
    return fetchJson<KinematicsEndpointResponse<MonteCarloResult>>('/kinematics/montecarlo', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  async listTargetMetrics(): Promise<TargetMetricMetadata[]> {
    if (useMockMode) return (await getMockStore()).listTargetMetrics();
    return fetchJson<TargetMetricMetadata[]>('/kinematics/target-metrics');
  },

  async solveTargets(
    req: TargetSolveRequest,
    signal?: AbortSignal,
  ): Promise<KinematicsEndpointResponse<TargetSolveResponse>> {
    if (useMockMode) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      return (await getMockStore()).solveTargets(req);
    }
    return fetchJson<KinematicsEndpointResponse<TargetSolveResponse>>('/kinematics/solve-targets', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  },

  async traceIsoCurve(
    req: TargetSolveRequest,
    signal?: AbortSignal,
  ): Promise<KinematicsEndpointResponse<TargetSolveResponse>> {
    if (useMockMode) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      return (await getMockStore()).traceIsoCurve(req);
    }
    return fetchJson<KinematicsEndpointResponse<TargetSolveResponse>>('/kinematics/trace-iso-curve', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  },

  /* ==================== OPTIMIZATIONS ==================== */

  async listOptimizations(vehicleId?: string): Promise<OptimizationJobRecord[]> {
    if (useMockMode) return (await getMockStore()).listOptimizations(vehicleId);
    const qs = vehicleId ? `?vehicle_id=${encodeURIComponent(vehicleId)}` : '';
    return fetchJson<OptimizationJobRecord[]>(`/optimizations${qs}`);
  },

  async getOptimization(jobId: string): Promise<OptimizationJobRecord> {
    if (useMockMode) return (await getMockStore()).getOptimization(jobId);
    return fetchJson<OptimizationJobRecord>(`/optimizations/${encodeURIComponent(jobId)}`);
  },

  async createOptimization(req: OptimizationJobCreate): Promise<OptimizationJobRecord> {
    if (useMockMode) return (await getMockStore()).createOptimization(req);
    return fetchJson<OptimizationJobRecord>('/optimizations', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  async cancelOptimization(jobId: string): Promise<OptimizationJobRecord> {
    if (useMockMode) return (await getMockStore()).cancelOptimization(jobId);
    return fetchJson<OptimizationJobRecord>(`/optimizations/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
  },

  async promoteCandidate(jobId: string, req: PromoteCandidateRequest): Promise<Record<string, unknown>> {
    if (useMockMode) return (await getMockStore()).promoteCandidate(jobId, req);
    return fetchJson<Record<string, unknown>>(`/optimizations/${encodeURIComponent(jobId)}/promote`, {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  /* ==================== EXPORT ==================== */

  async exportPromote(req: ExportPromoteRequest): Promise<ExportPromoteResponse> {
    if (useMockMode) return (await getMockStore()).exportPromote(req);
    return fetchJson<ExportPromoteResponse>('/export/promote', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  /* ==================== LIVE ==================== */

  async getLiveStatus(): Promise<LiveSessionStatus> {
    if (useMockMode) return (await getMockStore()).getLiveStatus();
    return fetchJson<LiveSessionStatus>('/live/status');
  },

  async getLiveLatest(): Promise<LiveTelemetryPacket | null> {
    if (useMockMode) return (await getMockStore()).getLiveLatest();
    return fetchJson<LiveTelemetryPacket | null>('/live/latest');
  },

  async getLiveBuffer(seconds = 20, maxPoints = 600): Promise<LiveTelemetryPacket[]> {
    if (useMockMode) return (await getMockStore()).getLiveBuffer(seconds, maxPoints);
    return fetchJson<LiveTelemetryPacket[]>(`/live/buffer?seconds=${seconds}&max_points=${maxPoints}`);
  },

  async listLiveLaps(): Promise<LapSummary[]> {
    if (useMockMode) return (await getMockStore()).listLiveLaps();
    return fetchJson<LapSummary[]>('/live/laps');
  },

  async getLiveLap(lapNumber: number): Promise<LapData> {
    if (useMockMode) return (await getMockStore()).getLiveLap(lapNumber);
    return fetchJson<LapData>(`/live/laps/${lapNumber}`);
  },

  async compareLiveLaps(lapA: number, lapB: number): Promise<LapCompareResponse> {
    if (useMockMode) return (await getMockStore()).compareLiveLaps(lapA, lapB);
    return fetchJson<LapCompareResponse>(`/live/laps/compare?lap_a=${lapA}&lap_b=${lapB}`);
  },

  async resetLiveLap(): Promise<LapSummary | null> {
    if (useMockMode) return (await getMockStore()).resetLiveLap();
    return fetchJson<LapSummary | null>('/live/lap-reset', { method: 'POST' });
  },

  async setLiveRecording(req: LiveRecordingRequest): Promise<LiveSessionStatus> {
    if (useMockMode) return (await getMockStore()).setLiveRecording(req);
    return fetchJson<LiveSessionStatus>('/live/recording', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  },

  async clearLiveBuffer(): Promise<LiveSessionStatus> {
    if (useMockMode) return (await getMockStore()).clearLiveBuffer();
    return fetchJson<LiveSessionStatus>('/live/clear', { method: 'POST' });
  },

  async resolveLiveKinematicsPose(): Promise<KinematicsEndpointResponse<SolvePointResult>> {
    if (useMockMode) return (await getMockStore()).resolveLiveKinematicsPose();
    return fetchJson<KinematicsEndpointResponse<SolvePointResult>>('/live/kinematics-pose', {
      method: 'POST',
    });
  },
};
