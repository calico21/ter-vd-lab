/**
 * src/api/mockStore.ts
 *
 * Stateful in-memory backend emulator powered strictly by the Python-computed
 * mock_snapshot_bundle_82dc1e53.json.
 * ZERO physics, kinematics, statics, or Target Solver math are computed here.
 */

import type {
  CornerForceResult,
  CornerId,
  CornerKinematicsState,
  ExportPromoteRequest,
  ExportPromoteResponse,
  HardpointName,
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
  MockVehicleBundleEntry,
  MockVehicleKinematics,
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
  Vec3,
  VehicleCreateRequest,
  VehicleDetailResponse,
  VehicleManifest,
  VehiclePatchRequest,
  VehicleRevisionCreate,
  VehicleRevisionRecord,
  VehicleSummary,
} from '../types/api.ts';
import { computeHardpointDeltas, getCornerHardpointCoordsM, getSweepAxis1 } from '../lib/frames.ts';

export class ApiError extends Error {
  status: number;
  detail: string;
  constructor(status: number, detail: string) {
    super(`HTTP ${status}: ${detail}`);
    this.status = status;
    this.detail = detail;
  }
}

function deepClone<T>(obj: T): T {
  return JSON.parse(JSON.stringify(obj)) as T;
}

function pseudoSha256(input: string): string {
  // Deterministic non-cryptographic hex digest for in-memory mock revisions
  let h1 = 0xdeadbeef ^ input.length;
  let h2 = 0x41c6ce57 ^ input.length;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  const part = (n: number) => ((n >>> 0).toString(16)).padStart(8, '0');
  const hex = `${part(h1)}${part(h2)}${part(h1 ^ h2)}${part(h1 + h2)}`;
  return (hex + hex).slice(0, 64);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3 | null | undefined, b: Vec3 | null | undefined, t: number): Vec3 | null {
  if (!a && !b) return null;
  if (!a) return b ? [...b] as Vec3 : null;
  if (!b) return [...a] as Vec3;
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function nearestIndex(arr: number[], target: number): number {
  if (!arr.length) return 0;
  let best = 0;
  let bestDist = Math.abs(arr[0] - target);
  for (let i = 1; i < arr.length; i++) {
    const d = Math.abs(arr[i] - target);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

interface VehicleRecordState {
  vehicle_id: string;
  sha256: string;
  manifest: VehicleManifest;
  hardpoints_3d: Hardpoints3DSchema;
  packaging_constraints: PackagingConstraintsSchema;
  revisions: VehicleRevisionRecord[];
  setups: SetupEntry[];
  sourceKinematicsKey: string;
}

export class MockBackendStore {
  private bundle: MockSnapshotBundle;
  private vehicles: Map<string, VehicleRecordState> = new Map();
  private optimizations: OptimizationJobRecord[] = [];
  private liveStatus: LiveSessionStatus;
  private liveLaps: LapData[];
  private liveLapCompare: LapCompareResponse;
  private liveBuffer: LiveTelemetryPacket[] = [];
  private liveCursorIdx = 0;

  constructor(bundle: MockSnapshotBundle) {
    this.bundle = deepClone(bundle);
    this.initFromBundle();
    this.liveStatus = deepClone(this.bundle.live_sample.status);
    this.liveLaps = deepClone(this.bundle.live_sample.laps);
    this.liveLapCompare = deepClone(this.bundle.live_sample.lap_compare);
    this.buildInitialLiveBuffer();
  }

  private initFromBundle(): void {
    const defaultSetupsByVehicle: Record<string, SetupEntry[]> = {
      ter27_4wd: [
        {
          setup_id: 'skidpad',
          data: {
            spring_front_n_mm: 52.5,
            spring_rear_n_mm: 61.3,
            arb_front_blade: 'Medium (45°)',
            arb_rear_blade: 'Stiff (75°)',
            ride_height_front_mm: 28.0,
            ride_height_rear_mm: 31.0,
            camber_shim_front_mm: 1.5,
            camber_shim_rear_mm: 1.0,
            tire_pressure_front_bar: 0.78,
            tire_pressure_rear_bar: 0.80,
            brake_bias_front_pct: 58.0,
            tv_map: 'TV_SKIDPAD_NEUTRAL',
          },
        },
        {
          setup_id: 'autocross',
          data: {
            spring_front_n_mm: 58.0,
            spring_rear_n_mm: 65.0,
            arb_front_blade: 'Soft (20°)',
            arb_rear_blade: 'Medium (55°)',
            ride_height_front_mm: 26.5,
            ride_height_rear_mm: 30.0,
            camber_shim_front_mm: 2.0,
            camber_shim_rear_mm: 1.25,
            tire_pressure_front_bar: 0.82,
            tire_pressure_rear_bar: 0.84,
            brake_bias_front_pct: 61.5,
            tv_map: 'TV_AX_AGILE_4WD',
          },
        },
        {
          setup_id: 'endurance',
          data: {
            spring_front_n_mm: 48.0,
            spring_rear_n_mm: 56.0,
            arb_front_blade: 'Soft (15°)',
            arb_rear_blade: 'Medium (45°)',
            ride_height_front_mm: 30.0,
            ride_height_rear_mm: 33.0,
            camber_shim_front_mm: 1.0,
            camber_shim_rear_mm: 0.75,
            tire_pressure_front_bar: 0.76,
            tire_pressure_rear_bar: 0.78,
            brake_bias_front_pct: 60.0,
            tv_map: 'TV_ENDURANCE_EFF',
          },
        },
      ],
      ter26_rwd: [
        {
          setup_id: 'fsg_baseline',
          data: {
            spring_front_n_mm: 44.0,
            spring_rear_n_mm: 52.5,
            arb_front_blade: 'Medium (40°)',
            arb_rear_blade: 'Soft (25°)',
            ride_height_front_mm: 29.0,
            ride_height_rear_mm: 32.0,
            camber_shim_front_mm: 1.25,
            camber_shim_rear_mm: 1.0,
            tire_pressure_front_bar: 0.80,
            tire_pressure_rear_bar: 0.82,
            brake_bias_front_pct: 62.0,
            tv_map: 'RWD_DIFF_OPEN',
          },
        },
      ],
    };

    for (const [vid, raw] of Object.entries(this.bundle.vehicles)) {
      const entry = raw as MockVehicleBundleEntry;
      const baseRev: VehicleRevisionRecord = entry.sample_revision
        ? {
            ...deepClone(entry.sample_revision),
            payload_files: {
              manifest: deepClone(entry.manifest),
              hardpoints_3d: deepClone(entry.hardpoints_3d),
              packaging_constraints: deepClone(entry.packaging_constraints),
            },
          }
        : {
            revision_id: 'rev_0001',
            parent_revision_id: null,
            created_at_iso: this.bundle.generated_at_utc,
            author: 'ssot_baseline',
            label: 'Initial SSOT baseline',
            sha256: entry.sha256,
            status: entry.manifest.status,
            payload_files: {
              manifest: deepClone(entry.manifest),
              hardpoints_3d: deepClone(entry.hardpoints_3d),
              packaging_constraints: deepClone(entry.packaging_constraints),
            },
          };

      this.vehicles.set(vid, {
        vehicle_id: vid,
        sha256: entry.sha256,
        manifest: deepClone(entry.manifest),
        hardpoints_3d: deepClone(entry.hardpoints_3d),
        packaging_constraints: deepClone(entry.packaging_constraints),
        revisions: [baseRev],
        setups: deepClone(defaultSetupsByVehicle[vid] ?? [
          {
            setup_id: 'baseline',
            data: {
              spring_front_n_mm: 50.0,
              spring_rear_n_mm: 58.0,
              ride_height_front_mm: 28.0,
              ride_height_rear_mm: 31.0,
              brake_bias_front_pct: 60.0,
            },
          },
        ]),
        sourceKinematicsKey: this.bundle.kinematics[vid] ? vid : 'ter27_4wd',
      });
    }

    this.optimizations = deepClone(this.bundle.optimization_jobs_preview ?? []);
  }

  private buildInitialLiveBuffer(): void {
    const lap = this.liveLaps[this.liveLaps.length - 1] ?? this.liveLaps[0];
    const latest = this.bundle.live_sample.latest;
    if (!lap) {
      this.liveBuffer = [{ ...deepClone(latest), synthetic_preview: true }];
      return;
    }

    const n = lap.dist_m.length;
    const frames: LiveTelemetryPacket[] = [];
    for (let i = 0; i < n; i++) {
      const vx = lap.vx_ms[i] ?? 15;
      const ayG = lap.ay_g[i] ?? 0;
      const ay = ayG * 9.81;
      const prevVx = i > 0 ? lap.vx_ms[i - 1] : vx;
      const dt = i > 0 ? Math.max(0.05, (lap.t_s[i] ?? 0) - (lap.t_s[i - 1] ?? 0)) : 0.18;
      const ax = (vx - prevVx) / dt;
      const throttle = ax > 0.2 ? Math.min(1, ax / 9.0 + 0.25) : 0;
      const brake = ax < -0.5 ? Math.min(1, Math.abs(ax) / 14.0) : 0;
      const steer = Math.max(-0.55, Math.min(0.55, ayG * 0.18));
      const baseFz = 680 + (vx * vx) * 0.42;
      const latShift = ayG * 240;
      const longShift = (ax / 9.81) * 180;
      const fzFl = Math.max(120, baseFz - latShift - longShift);
      const fzFr = Math.max(120, baseFz + latShift - longShift);
      const fzRl = Math.max(120, baseFz - latShift + longShift);
      const fzRr = Math.max(120, baseFz + latShift + longShift);
      const dzFl = (fzFl - 680) * 0.00002;
      const dzFr = (fzFr - 680) * 0.00002;
      const dzRl = (fzRl - 680) * 0.00002;
      const dzRr = (fzRr - 680) * 0.00002;
      const pDc = throttle > 0 ? Math.min(80, throttle * vx * 3.1) : -Math.min(25, brake * vx * 1.4);
      const stalled = i >= Math.floor(n * 0.62) && i <= Math.floor(n * 0.66);

      frames.push({
        schema_version: 1,
        t_sim_s: Number((lap.t_s[i] ?? i * 0.18).toFixed(3)),
        seq: i + 1,
        vehicle_id: this.liveStatus.active_vehicle_id ?? 'ter27_4wd',
        setup_name: this.liveStatus.active_setup_name ?? 'skidpad',
        export_sha256: this.vehicles.get('ter27_4wd')?.sha256 ?? null,
        track_name: this.liveStatus.active_track ?? 'FSG Autocross (Preview)',
        drive_mode: '4WD_TV',
        lap_number: lap.summary.lap_number,
        lap_time_s: Number((lap.t_s[i] ?? 0).toFixed(3)),
        dist_m: lap.dist_m[i] ?? 0,
        pos_ros: [lap.pos_x[i] ?? 0, lap.pos_y[i] ?? 0],
        yaw_rad: steer * 1.6,
        cones_hit: lap.summary.cones_hit,
        vx,
        vy: -ayG * 0.28,
        wz: ay / Math.max(vx, 4),
        ax,
        ay,
        az: 9.81,
        roll_rad: ayG * 0.014,
        pitch_rad: -(ax / 9.81) * 0.009,
        throttle,
        brake,
        steer_rad: steer,
        delta_z_m: [dzFl, dzFr, dzRl, dzRr],
        wheel_steer_rad: [steer * 0.34, steer * 0.31, 0, 0],
        camber_rad: [-0.035, -0.035, -0.026, -0.026],
        fz_n: [fzFl, fzFr, fzRl, fzRr],
        fx_n: [
          throttle * 180 - brake * 650,
          throttle * 180 - brake * 650,
          throttle * 420 - brake * 410,
          throttle * 420 - brake * 410,
        ],
        fy_n: [ay * 58, ay * 74, ay * 64, ay * 84],
        t_tire_c: [
          58 + Math.abs(ayG) * 7,
          62 + Math.abs(ayG) * 9,
          56 + Math.abs(ayG) * 6,
          60 + Math.abs(ayG) * 8,
        ],
        t_disc_c: [
          165 + brake * 190,
          172 + brake * 195,
          130 + brake * 115,
          134 + brake * 120,
        ],
        z_front_m: stalled ? 0.017 : 0.027 - (vx * vx) * 0.000012,
        z_rear_m: 0.031 - (vx * vx) * 0.00001,
        front_stalled: stalled,
        p_dc_kw: pDc,
        v_dc_v: 565 - Math.max(0, pDc) * 0.45,
        soc: Math.max(0.1, 0.88 - (i / n) * 0.024),
        mz_req_nm: ayG * 210,
        wz_ref_rads: ay / Math.max(vx, 4),
        tc_active: throttle > 0.82 && Math.abs(ayG) > 1.05,
        abs_active: brake > 0.78,
        mu_hat: 1.38,
        synthetic_preview: true,
      });
    }
    this.liveBuffer = frames;
    this.liveCursorIdx = frames.length - 1;
  }

  private getVehicleOrThrow(vehicleId: string): VehicleRecordState {
    const rec = this.vehicles.get(vehicleId);
    if (!rec) {
      throw new ApiError(404, `Vehicle '${vehicleId}' not found`);
    }
    return rec;
  }

  private getKinematicsPack(vehicleId: string): MockVehicleKinematics {
    const rec = this.vehicles.get(vehicleId);
    const key = rec?.sourceKinematicsKey ?? (this.bundle.kinematics[vehicleId] ? vehicleId : 'ter27_4wd');
    return this.bundle.kinematics[key] ?? this.bundle.kinematics.ter27_4wd;
  }

  getHealth(): HealthResponse {
    return {
      status: 'ok',
      version: '1.0.0-mock-preview',
      udp_connected: this.liveStatus.connected,
      telemetry_source: 'mock_snapshot_bundle',
      active_ws_clients: 1,
      godot_udp_port: this.liveStatus.bind_port,
      godot_cmd_port: 9877,
      grip_profiles: {},
    };
  }

  listVehicles(): VehicleSummary[] {
    return Array.from(this.vehicles.values()).map((v) => ({
      vehicle_id: v.vehicle_id,
      manifest: deepClone(v.manifest),
      sha256: v.sha256,
    }));
  }

  getVehicle(vehicleId: string): VehicleDetailResponse {
    const v = this.getVehicleOrThrow(vehicleId);
    return {
      vehicle_id: v.vehicle_id,
      sha256: v.sha256,
      ssot: {
        manifest: deepClone(v.manifest),
        hardpoints_3d: deepClone(v.hardpoints_3d),
        packaging_constraints: deepClone(v.packaging_constraints),
      },
    };
  }

  createVehicle(req: VehicleCreateRequest): VehicleManifest {
    const id = req.vehicle_id.trim();
    if (!id) throw new ApiError(422, 'vehicle_id is required');
    if (this.vehicles.has(id)) throw new ApiError(409, `Vehicle '${id}' already exists`);

    const sourceId = req.source_vehicle_id || '_template';
    const src = this.getVehicleOrThrow(sourceId);
    const manifest: VehicleManifest = {
      ...deepClone(src.manifest),
      vehicle_id: id,
      display_name: req.display_name?.trim() || id,
      status: req.status ?? 'draft',
    };
    const hp = deepClone(src.hardpoints_3d);
    const pc = deepClone(src.packaging_constraints);
    const sha = pseudoSha256(JSON.stringify({ manifest, hp, pc }));
    const now = new Date().toISOString();

    this.vehicles.set(id, {
      vehicle_id: id,
      sha256: sha,
      manifest,
      hardpoints_3d: hp,
      packaging_constraints: pc,
      revisions: [
        {
          revision_id: 'rev_0001',
          parent_revision_id: null,
          created_at_iso: now,
          author: 'ter_vd_lab_ui',
          label: `Clonado desde ${sourceId}`,
          sha256: sha,
          status: manifest.status,
          payload_files: {
            manifest: deepClone(manifest),
            hardpoints_3d: deepClone(hp),
            packaging_constraints: deepClone(pc),
          },
        },
      ],
      setups: deepClone(src.setups),
      sourceKinematicsKey: src.sourceKinematicsKey,
    });
    return deepClone(manifest);
  }

  patchVehicle(vehicleId: string, req: VehiclePatchRequest): VehicleManifest {
    const v = this.getVehicleOrThrow(vehicleId);
    if (v.manifest.status === 'frozen_release' && req.status !== 'draft' && req.status !== 'validated') {
      throw new ApiError(409, `Vehicle '${vehicleId}' is frozen_release and cannot be modified`);
    }
    if (req.display_name !== undefined && req.display_name !== null) {
      v.manifest.display_name = req.display_name;
    }
    if (req.status !== undefined && req.status !== null) {
      v.manifest.status = req.status;
    }
    if (req.godot_export_enabled !== undefined && req.godot_export_enabled !== null) {
      v.manifest.godot_export_enabled = req.godot_export_enabled;
    }
    if (req.notes !== undefined) {
      v.manifest.notes = req.notes;
    }
    v.sha256 = pseudoSha256(JSON.stringify({ m: v.manifest, h: v.hardpoints_3d, c: v.packaging_constraints }));
    return deepClone(v.manifest);
  }

  getHardpoints(vehicleId: string): Hardpoints3DSchema {
    return deepClone(this.getVehicleOrThrow(vehicleId).hardpoints_3d);
  }

  putHardpoints(vehicleId: string, hp: Hardpoints3DSchema): Hardpoints3DSchema {
    const v = this.getVehicleOrThrow(vehicleId);
    if (v.manifest.status === 'frozen_release') {
      throw new ApiError(409, `Vehicle '${vehicleId}' is frozen_release (read-only)`);
    }
    v.hardpoints_3d = deepClone(hp);
    v.sha256 = pseudoSha256(JSON.stringify({ m: v.manifest, h: v.hardpoints_3d, c: v.packaging_constraints }));
    return deepClone(v.hardpoints_3d);
  }

  getConstraints(vehicleId: string): PackagingConstraintsSchema {
    return deepClone(this.getVehicleOrThrow(vehicleId).packaging_constraints);
  }

  putConstraints(vehicleId: string, pc: PackagingConstraintsSchema): PackagingConstraintsSchema {
    const v = this.getVehicleOrThrow(vehicleId);
    if (v.manifest.status === 'frozen_release') {
      throw new ApiError(409, `Vehicle '${vehicleId}' is frozen_release (read-only)`);
    }
    v.packaging_constraints = deepClone(pc);
    v.sha256 = pseudoSha256(JSON.stringify({ m: v.manifest, h: v.hardpoints_3d, c: v.packaging_constraints }));
    return deepClone(v.packaging_constraints);
  }

  listRevisions(vehicleId: string): VehicleRevisionRecord[] {
    return deepClone(this.getVehicleOrThrow(vehicleId).revisions);
  }

  createRevision(vehicleId: string, req: VehicleRevisionCreate): VehicleRevisionRecord {
    const v = this.getVehicleOrThrow(vehicleId);
    const nextNum = v.revisions.length + 1;
    const revId = `rev_${String(nextNum).padStart(4, '0')}`;
    const parentId = v.revisions.length ? v.revisions[v.revisions.length - 1].revision_id : null;
    const sha = pseudoSha256(JSON.stringify({ m: v.manifest, h: v.hardpoints_3d, c: v.packaging_constraints, revId }));
    const record: VehicleRevisionRecord = {
      revision_id: revId,
      parent_revision_id: parentId,
      created_at_iso: new Date().toISOString(),
      author: req.author || 'ter_vd_lab_engineer',
      label: req.label,
      notes: req.notes ?? null,
      sha256: sha,
      status: v.manifest.status,
      summary_kpis: {},
      payload_files: {
        manifest: deepClone(v.manifest),
        hardpoints_3d: deepClone(v.hardpoints_3d),
        packaging_constraints: deepClone(v.packaging_constraints),
      },
    };
    v.revisions.push(record);
    v.sha256 = sha;
    return deepClone(record);
  }

  diffRevisions(vehicleId: string, revAId: string, revBId: string): RevisionDiffResponse {
    const v = this.getVehicleOrThrow(vehicleId);
    const revA = v.revisions.find((r) => r.revision_id === revAId);
    const revB = v.revisions.find((r) => r.revision_id === revBId);
    if (!revA || !revB) {
      throw new ApiError(404, `Revision '${!revA ? revAId : revBId}' not found`);
    }
    const hpA = (revA.payload_files?.hardpoints_3d ?? v.hardpoints_3d) as Hardpoints3DSchema;
    const hpB = (revB.payload_files?.hardpoints_3d ?? v.hardpoints_3d) as Hardpoints3DSchema;
    const mA = (revA.payload_files?.manifest ?? v.manifest) as VehicleManifest;
    const mB = (revB.payload_files?.manifest ?? v.manifest) as VehicleManifest;

    const changed_fields: Record<string, { a: unknown; b: unknown }> = {};
    for (const k of ['display_name', 'status', 'tire_variant', 'drivetrain_layout', 'notes'] as const) {
      if (mA[k] !== mB[k]) {
        changed_fields[`manifest.${k}`] = { a: mA[k], b: mB[k] };
      }
    }

    return {
      vehicle_id: vehicleId,
      rev_a: revAId,
      rev_b: revBId,
      hardpoint_deltas: computeHardpointDeltas(hpA, hpB),
      changed_fields,
    };
  }

  listSetups(vehicleId: string): SetupEntry[] {
    return deepClone(this.getVehicleOrThrow(vehicleId).setups);
  }

  getSetup(vehicleId: string, setupId: string): SetupEntry {
    const v = this.getVehicleOrThrow(vehicleId);
    const s = v.setups.find((e) => e.setup_id === setupId);
    if (!s) throw new ApiError(404, `Setup '${setupId}' not found`);
    return deepClone(s);
  }

  createSetup(vehicleId: string, req: SetupCreateRequest): SetupEntry {
    const v = this.getVehicleOrThrow(vehicleId);
    if (v.setups.some((e) => e.setup_id === req.setup_id)) {
      throw new ApiError(409, `Setup '${req.setup_id}' already exists`);
    }
    const entry: SetupEntry = { setup_id: req.setup_id, data: deepClone(req.data) };
    v.setups.push(entry);
    return deepClone(entry);
  }

  putSetup(vehicleId: string, setupId: string, data: Record<string, unknown>): SetupEntry {
    const v = this.getVehicleOrThrow(vehicleId);
    const idx = v.setups.findIndex((e) => e.setup_id === setupId);
    const entry: SetupEntry = { setup_id: setupId, data: deepClone(data) };
    if (idx >= 0) v.setups[idx] = entry;
    else v.setups.push(entry);
    return deepClone(entry);
  }

  deleteSetup(vehicleId: string, setupId: string): void {
    const v = this.getVehicleOrThrow(vehicleId);
    const idx = v.setups.findIndex((e) => e.setup_id === setupId);
    if (idx < 0) throw new ApiError(404, `Setup '${setupId}' not found`);
    v.setups.splice(idx, 1);
  }

  /* ==================== KINEMATICS (Python Snapshots Only) ==================== */

  solvePoint(req: KinematicsPointRequest): KinematicsEndpointResponse<SolvePointResult> {
    const pack = this.getKinematicsPack(req.vehicle_id);
    const staticSnap = deepClone(pack.solve_point_static);
    const cornerSnap = deepClone(pack.solve_point_cornering);

    const heave = req.heave_m ?? 0;
    const roll = req.roll_rad ?? 0;
    const pitch = req.pitch_rad ?? 0;
    const steer = req.steer_wheel_rad ?? 0;

    // Determine blend factor between the two precomputed Python poses (static vs cornering)
    // Strictly UI snapshot interpolation in mock preview — ZERO kinematic math.
    const cState = cornerSnap.state;
    const rollFrac = Math.abs(cState.roll_rad) > 1e-6 ? roll / cState.roll_rad : 0;
    const steerFrac = Math.abs(cState.steer_wheel_rad) > 1e-6 ? steer / cState.steer_wheel_rad : 0;
    const heaveFrac = heave / 0.025;
    const blend = Math.max(-1.2, Math.min(1.5, Math.abs(roll) > 1e-4 ? rollFrac : Math.abs(steer) > 1e-4 ? steerFrac : 0));

    const out = deepClone(staticSnap);
    out.vehicle_id = req.vehicle_id;
    out.state.heave_m = heave;
    out.state.roll_rad = roll;
    out.state.pitch_rad = pitch;
    out.state.steer_wheel_rad = steer;
    if (req.contact_mode) {
      out.state.auxiliary_geometry.contact_mode = req.contact_mode;
    }

    // Lookup nearest precomputed Python sweep index for KPI channels
    const swHeave = pack.sweep_heave;
    const swRoll = pack.sweep_roll;
    const swSteer = pack.sweep_steer;
    const hIdx = nearestIndex(getSweepAxis1(swHeave.axes), heave);
    const rIdx = nearestIndex(getSweepAxis1(swRoll.axes), roll);
    const sIdx = nearestIndex(getSweepAxis1(swSteer.axes), steer);

    const activeSweep =
      Math.abs(steer) > 1e-4
        ? { sw: swSteer, idx: sIdx }
        : Math.abs(roll) > 1e-4
          ? { sw: swRoll, idx: rIdx }
          : { sw: swHeave, idx: hIdx };

    const hpOverride = req.hardpoints_override ?? this.vehicles.get(req.vehicle_id)?.hardpoints_3d ?? null;
    const baseHp = this.bundle.vehicles[this.vehicles.get(req.vehicle_id)?.sourceKinematicsKey ?? 'ter27_4wd']?.hardpoints_3d ?? null;

    const corners: CornerId[] = ['FL', 'FR', 'RL', 'RR'];
    for (const cid of corners) {
      const cA = staticSnap.state.corners[cid];
      const cB = cornerSnap.state.corners[cid];
      const dst = out.state.corners[cid];
      const cLow = cid.toLowerCase();

      if (Math.abs(blend) > 1e-4) {
        dst.wheel_center_m = lerpVec3(cA.wheel_center_m, cB.wheel_center_m, blend) ?? dst.wheel_center_m;
        dst.contact_patch_m = lerpVec3(cA.contact_patch_m, cB.contact_patch_m, blend) ?? dst.contact_patch_m;
        dst.lbj_m = lerpVec3(cA.lbj_m, cB.lbj_m, blend) ?? dst.lbj_m;
        dst.ubj_m = lerpVec3(cA.ubj_m, cB.ubj_m, blend) ?? dst.ubj_m;
        dst.tie_outer_m = lerpVec3(cA.tie_outer_m, cB.tie_outer_m, blend) ?? dst.tie_outer_m;
        dst.pushrod_wishbone_m = lerpVec3(cA.pushrod_wishbone_m, cB.pushrod_wishbone_m, blend);
        dst.pushrod_rocker_m = lerpVec3(cA.pushrod_rocker_m, cB.pushrod_rocker_m, blend);
        dst.damper_rocker_m = lerpVec3(cA.damper_rocker_m, cB.damper_rocker_m, blend);
        dst.arb_link_rocker_m = lerpVec3(cA.arb_link_rocker_m, cB.arb_link_rocker_m, blend);
        dst.arb_arm_tip_m = lerpVec3(cA.arb_arm_tip_m, cB.arb_arm_tip_m, blend);
        dst.wheel_axis_dir = lerpVec3(cA.wheel_axis_dir, cB.wheel_axis_dir, blend) ?? dst.wheel_axis_dir;
        dst.kingpin_axis_dir = lerpVec3(cA.kingpin_axis_dir, cB.kingpin_axis_dir, blend) ?? dst.kingpin_axis_dir;
      }

      // Apply pure vertical heave/pitch preview offset to outboard nodes (display preview only)
      const isFront = cid === 'FL' || cid === 'FR';
      const pitchDz = (isFront ? 0.77 : -0.77) * pitch;
      const dzPreview = heave + pitchDz;
      if (Math.abs(dzPreview) > 1e-6) {
        const shiftZ = (pt: Vec3 | null): Vec3 | null => (pt ? [pt[0], pt[1], pt[2] + dzPreview] : null);
        dst.wheel_center_m = shiftZ(dst.wheel_center_m)!;
        dst.contact_patch_m = shiftZ(dst.contact_patch_m)!;
        dst.lbj_m = shiftZ(dst.lbj_m)!;
        dst.ubj_m = shiftZ(dst.ubj_m)!;
        dst.tie_outer_m = shiftZ(dst.tie_outer_m)!;
        dst.pushrod_wishbone_m = shiftZ(dst.pushrod_wishbone_m);
        dst.wheel_travel_m = dzPreview;
      }

      // Bind exact precomputed Python sweep channel readouts at nearest sweep index
      const ch = activeSweep.sw.channels;
      const idx = activeSweep.idx;
      if (typeof ch[`camber_${cLow}_rad`]?.[idx] === 'number') {
        dst.camber_rad = ch[`camber_${cLow}_rad`][idx] as number;
      }
      if (typeof ch[`toe_${cLow}_rad`]?.[idx] === 'number') {
        dst.toe_rad = ch[`toe_${cLow}_rad`][idx] as number;
      }
      if (typeof ch[`spring_stroke_${cLow}_m`]?.[idx] === 'number') {
        dst.spring_stroke_m = ch[`spring_stroke_${cLow}_m`][idx] as number;
      }
      if (typeof ch[`rocker_${cLow}_rad`]?.[idx] === 'number') {
        dst.rocker_angle_rad = ch[`rocker_${cLow}_rad`][idx] as number;
      }
      if (typeof ch[`mr_spring_${cLow}`]?.[idx] === 'number') {
        dst.mr_spring = ch[`mr_spring_${cLow}`][idx] as number;
      }

      // Attach Monte Carlo nominal KPIs from Python snapshot for caster/kpi/scrub/trail
      const mcMean = pack.montecarlo_300?.kpi_mean;
      if (mcMean) {
        dst.caster_rad = mcMean.caster_rad;
        dst.kpi_rad = mcMean.kpi_rad;
        dst.scrub_radius_m = mcMean.scrub_radius_m;
        dst.mechanical_trail_m = mcMean.mechanical_trail_m;
      }

      // Reflect direct hardpoint edits visually on chassis/outboard anchor coordinates (zero solver math)
      if (hpOverride && baseHp) {
        const mapField: Array<[HardpointName, keyof CornerKinematicsState]> = [
          ['lca_front', 'lca_front_m'],
          ['lca_rear', 'lca_rear_m'],
          ['uca_front', 'uca_front_m'],
          ['uca_rear', 'uca_rear_m'],
          ['tie_inner', 'tie_inner_m'],
          ['rocker_pivot', 'rocker_pivot_m'],
          ['rocker_axis_p1', 'rocker_axis_p1_m'],
          ['damper_chassis', 'damper_chassis_m'],
          ['arb_chassis_piv', 'arb_chassis_piv_m'],
          ['lbj', 'lbj_m'],
          ['ubj', 'ubj_m'],
          ['tie_outer', 'tie_outer_m'],
          ['pushrod_wishbone', 'pushrod_wishbone_m'],
          ['pushrod_rocker', 'pushrod_rocker_m'],
          ['damper_rocker', 'damper_rocker_m'],
          ['arb_link_rocker', 'arb_link_rocker_m'],
          ['arb_arm_tip', 'arb_arm_tip_m'],
        ];
        for (const [hpField, stateField] of mapField) {
          const cur = getCornerHardpointCoordsM(hpOverride, cid, hpField).coords_m;
          const orig = getCornerHardpointCoordsM(baseHp, cid, hpField).coords_m;
          const existing = dst[stateField] as Vec3 | null;
          if (cur && orig && existing) {
            const dx = cur[0] - orig[0];
            const dy = cur[1] - orig[1];
            const dz = cur[2] - orig[2];
            if (Math.abs(dx) + Math.abs(dy) + Math.abs(dz) > 1e-7) {
              (dst as unknown as Record<string, Vec3>)[stateField] = [
                existing[0] + dx,
                existing[1] + dy,
                existing[2] + dz,
              ];
            }
          }
        }
      }
    }

    const ch = activeSweep.sw.channels;
    const idx = activeSweep.idx;
    if (typeof ch.h_rc_front_m?.[idx] === 'number') {
      out.state.auxiliary_geometry.h_rc_front_m = ch.h_rc_front_m[idx] as number;
    }
    if (typeof ch.h_rc_rear_m?.[idx] === 'number') {
      out.state.auxiliary_geometry.h_rc_rear_m = ch.h_rc_rear_m[idx] as number;
    }
    if (typeof ch.ackermann_pct?.[idx] === 'number') {
      out.state.auxiliary_geometry.ackermann_pct = ch.ackermann_pct[idx] as number;
    }

    return {
      vehicle_id: req.vehicle_id,
      model_level: req.model_level ?? 'rigid',
      schema_version: '1.0.0',
      cache_hit: Math.abs(heaveFrac) < 1e-4 && Math.abs(blend) < 1e-4,
      solve_time_ms: 0.42,
      max_residual_m: out.max_residual_m,
      result: out,
    };
  }

  sweep(req: Sweep1DRequest | Sweep2DRequest | TelemetryReplayRequest): KinematicsEndpointResponse<SweepResult> {
    const pack = this.getKinematicsPack(req.vehicle_id);
    let chosen: SweepResult;

    if ('mode' in req) {
      if (req.mode === 'roll') chosen = deepClone(pack.sweep_roll);
      else if (req.mode === 'steer') chosen = deepClone(pack.sweep_steer);
      else if (req.mode === 'heave_x_steer' || req.mode === 'heave_x_roll') {
        chosen = deepClone(pack.sweep_heave_x_steer_9x9);
        chosen.mode = req.mode;
      } else {
        chosen = deepClone(pack.sweep_heave);
        chosen.mode = req.mode;
      }
    } else {
      // Telemetry replay request: map sample count onto precomputed heave sweep snapshots
      const base = deepClone(pack.sweep_heave);
      const baseAxis = getSweepAxis1(base.axes);
      const samples = req.heave_samples_m?.FL ?? [];
      const count = samples.length || baseAxis.length;
      const newAxis = samples.length ? samples.map((_, i) => i) : baseAxis;
      const mappedChannels: Record<string, Array<number | boolean>> = {};
      for (const [k, arr] of Object.entries(base.channels)) {
        mappedChannels[k] = Array.from({ length: count }, (_, i) => {
          const hVal = samples[i] ?? 0;
          const idx = nearestIndex(baseAxis, hVal);
          return arr[idx];
        });
      }
      chosen = {
        vehicle_id: req.vehicle_id,
        mode: 'telemetry_replay',
        model_level: req.model_level ?? 'rigid',
        axes: { axis1: newAxis },
        channels: mappedChannels,
        converged_all: true,
        max_residual_m: base.max_residual_m,
      };
    }

    chosen.vehicle_id = req.vehicle_id;
    return {
      vehicle_id: req.vehicle_id,
      model_level: req.model_level ?? 'rigid',
      schema_version: '1.0.0',
      cache_hit: true,
      solve_time_ms: 1.85,
      max_residual_m: chosen.max_residual_m,
      result: chosen,
    };
  }

  forces(req: KinematicsPointRequest): KinematicsEndpointResponse<CornerForceResult[]> {
    const pack = this.getKinematicsPack(req.vehicle_id);
    const flForce = req.tire_forces_n?.FL;
    const isBraking = flForce ? Math.abs(flForce[0]) > Math.abs(flForce[1]) : false;
    const base = deepClone(isBraking ? pack.forces_1p2g_braking : pack.forces_1p5g_cornering);
    for (const c of base) {
      c.vehicle_id = req.vehicle_id;
    }
    return {
      vehicle_id: req.vehicle_id,
      model_level: req.model_level ?? 'rigid',
      schema_version: '1.0.0',
      cache_hit: true,
      solve_time_ms: 0.94,
      max_residual_m: base[0]?.equilibrium_residual ?? 1e-13,
      result: base,
    };
  }

  sensitivity(req: SensitivityRequest): KinematicsEndpointResponse<SensitivityResult> {
    const pack = this.getKinematicsPack(req.vehicle_id);
    const res = deepClone(pack.sensitivity_bump_steer);
    res.vehicle_id = req.vehicle_id;
    if (req.target_kpi) res.target_kpi = req.target_kpi;
    return {
      vehicle_id: req.vehicle_id,
      model_level: 'rigid',
      schema_version: '1.0.0',
      cache_hit: true,
      solve_time_ms: 4.12,
      max_residual_m: 1e-12,
      result: res,
    };
  }

  montecarlo(req: MonteCarloRequest): KinematicsEndpointResponse<MonteCarloResult> {
    const pack = this.getKinematicsPack(req.vehicle_id);
    const res = deepClone(pack.montecarlo_300);
    res.vehicle_id = req.vehicle_id;
    return {
      vehicle_id: req.vehicle_id,
      model_level: 'rigid',
      schema_version: '1.0.0',
      cache_hit: true,
      solve_time_ms: 18.4,
      max_residual_m: 1e-12,
      result: res,
    };
  }

  /* ==================== OPTIMIZATIONS ==================== */

  listOptimizations(vehicleId?: string): OptimizationJobRecord[] {
    const list = vehicleId
      ? this.optimizations.filter((j) => j.vehicle_id === vehicleId)
      : this.optimizations;
    return deepClone(list);
  }

  getOptimization(jobId: string): OptimizationJobRecord {
    const j = this.optimizations.find((x) => x.job_id === jobId);
    if (!j) throw new ApiError(404, `Optimization job '${jobId}' not found`);
    return deepClone(j);
  }

  createOptimization(req: OptimizationJobCreate): OptimizationJobRecord {
    const now = new Date().toISOString();
    const id = `opt_${String(this.optimizations.length + 1).padStart(4, '0')}`;
    const rec: OptimizationJobRecord = {
      job_id: id,
      vehicle_id: req.vehicle_id,
      label: req.label || 'Untitled Optimization Job',
      tags: req.tags ?? [],
      status: 'not_implemented',
      created_at_iso: now,
      updated_at_iso: now,
      progress_pct: 0,
      message: 'Backend execution queued (HTTP 501 / Phase 3 solver pending in live server; preview candidates available in opt_preview_0001).',
      request: deepClone(req),
      candidates: [],
    };
    this.optimizations.unshift(rec);
    return deepClone(rec);
  }

  cancelOptimization(jobId: string): OptimizationJobRecord {
    const j = this.optimizations.find((x) => x.job_id === jobId);
    if (!j) throw new ApiError(404, `Optimization job '${jobId}' not found`);
    j.status = 'cancelled';
    j.updated_at_iso = new Date().toISOString();
    return deepClone(j);
  }

  promoteCandidate(jobId: string, req: PromoteCandidateRequest): Record<string, unknown> {
    const job = this.optimizations.find((x) => x.job_id === jobId);
    if (!job) throw new ApiError(404, `Optimization job '${jobId}' not found`);
    const cand = job.candidates.find((c) => c.candidate_id === req.candidate_id);
    if (!cand) throw new ApiError(404, `Candidate '${req.candidate_id}' not found`);

    const v = this.getVehicleOrThrow(job.vehicle_id);
    if (v.manifest.status === 'frozen_release') {
      throw new ApiError(409, `Vehicle '${job.vehicle_id}' is frozen_release`);
    }

    // Apply candidate variables like "front_left.tie_inner.z": 0.148
    for (const [pathKey, val] of Object.entries(cand.variables)) {
      const [axleKey, hpName, axis] = pathKey.split('.');
      const axisIdx: 0 | 1 | 2 | null = axis === 'x' ? 0 : axis === 'y' ? 1 : axis === 'z' ? 2 : null;
      if ((axleKey === 'front_left' || axleKey === 'rear_left') && axisIdx !== null) {
        const entry = v.hardpoints_3d[axleKey][hpName as HardpointName];
        if (entry?.coords_m) {
          const next: Vec3 = [...entry.coords_m] as Vec3;
          next[axisIdx] = val;
          entry.coords_m = next;
        }
      }
    }
    v.sha256 = pseudoSha256(JSON.stringify({ m: v.manifest, h: v.hardpoints_3d, c: v.packaging_constraints }));

    let createdRevision: VehicleRevisionRecord | null = null;
    if (req.create_revision) {
      createdRevision = this.createRevision(job.vehicle_id, {
        author: 'optimizer_promote',
        label: `Promoted ${job.job_id}/${cand.candidate_id}`,
        notes: `Variables aplicadas: ${Object.keys(cand.variables).join(', ')}`,
      });
    }

    return {
      promoted: true,
      vehicle_id: job.vehicle_id,
      candidate_id: cand.candidate_id,
      revision_id: createdRevision?.revision_id ?? null,
      sha256: v.sha256,
    };
  }

  /* ==================== EXPORT ==================== */

  exportPromote(req: ExportPromoteRequest): ExportPromoteResponse {
    const v = this.getVehicleOrThrow(req.vehicle_id);
    const dryRun = req.dry_run !== false;
    const allowDraft = Boolean(req.allow_draft);

    if (v.manifest.status === 'draft' && !allowDraft) {
      throw new ApiError(
        409,
        `Export bloqueado: el vehículo '${req.vehicle_id}' está en estado 'draft'. Activa 'allow_draft' explícitamente para continuar.`,
      );
    }

    const files = [
      'manifest.json',
      'hardpoints_3d.json',
      'packaging_constraints.json',
      'suspension_lut.json',
      'tire_params.json',
      'aero_map.json',
      'powertrain.json',
    ];

    const fileHashes: Record<string, string> = {};
    for (const f of files) {
      fileHashes[f] = pseudoSha256(`${v.vehicle_id}:${v.sha256}:${f}`);
    }

    return {
      vehicle_id: req.vehicle_id,
      dry_run: dryRun,
      applied: !dryRun,
      target_dir: `../vehicle-dynamics/src/mirena_sim/Scenes/Vehicle/Config/vehicles/${req.vehicle_id}`,
      files,
      manifest: {
        schema_version: '1.0.0',
        vehicle_id: req.vehicle_id,
        status: v.manifest.status,
        tire_variant: v.manifest.tire_variant,
        bundle_sha256: v.sha256,
        file_sha256: fileHashes,
        exported_at_utc: new Date().toISOString(),
      },
    };
  }

  /* ==================== LIVE TELEMETRY ==================== */

  getLiveStatus(): LiveSessionStatus {
    return deepClone(this.liveStatus);
  }

  getLiveLatest(): LiveTelemetryPacket | null {
    if (!this.liveBuffer.length) return null;
    return deepClone(this.liveBuffer[this.liveCursorIdx % this.liveBuffer.length]);
  }

  nextMockLiveFrame(): LiveTelemetryPacket {
    this.liveCursorIdx = (this.liveCursorIdx + 1) % Math.max(1, this.liveBuffer.length);
    this.liveStatus.packets_received += 1;
    this.liveStatus.last_packet_age_s = 0.016;
    const pkt = deepClone(this.liveBuffer[this.liveCursorIdx]);
    this.liveStatus.current_lap = pkt.lap_number ?? this.liveStatus.current_lap;
    return pkt;
  }

  getLiveBuffer(seconds = 20, maxPoints = 600): LiveTelemetryPacket[] {
    const sliceLen = Math.min(this.liveBuffer.length, Math.max(10, Math.min(maxPoints, Math.round(seconds * 10))));
    return deepClone(this.liveBuffer.slice(-sliceLen));
  }

  listLiveLaps(): LapSummary[] {
    return deepClone(this.liveLaps.map((l) => l.summary));
  }

  getLiveLap(lapNumber: number): LapData {
    const lap = this.liveLaps.find((l) => l.summary.lap_number === lapNumber);
    if (!lap) throw new ApiError(404, `Lap ${lapNumber} not found`);
    return deepClone(lap);
  }

  compareLiveLaps(lapA: number, lapB: number): LapCompareResponse {
    if (
      this.liveLapCompare.lap_a === lapA &&
      this.liveLapCompare.lap_b === lapB
    ) {
      return deepClone(this.liveLapCompare);
    }
    if (
      this.liveLapCompare.lap_a === lapB &&
      this.liveLapCompare.lap_b === lapA
    ) {
      return {
        lap_a: lapA,
        lap_b: lapB,
        dist_m: [...this.liveLapCompare.dist_m],
        delta_t_s: this.liveLapCompare.delta_t_s.map((v) => -v),
        vx_a_ms: [...this.liveLapCompare.vx_b_ms],
        vx_b_ms: [...this.liveLapCompare.vx_a_ms],
        ay_a_g: [...this.liveLapCompare.ay_b_g],
        ay_b_g: [...this.liveLapCompare.ay_a_g],
      };
    }
    const la = this.getLiveLap(lapA);
    const lb = this.getLiveLap(lapB);
    const n = Math.min(la.dist_m.length, lb.dist_m.length);
    return {
      lap_a: lapA,
      lap_b: lapB,
      dist_m: la.dist_m.slice(0, n),
      delta_t_s: Array.from({ length: n }, (_, i) => (la.t_s[i] ?? 0) - (lb.t_s[i] ?? 0)),
      vx_a_ms: la.vx_ms.slice(0, n),
      vx_b_ms: lb.vx_ms.slice(0, n),
      ay_a_g: la.ay_g.slice(0, n),
      ay_b_g: lb.ay_g.slice(0, n),
    };
  }

  resetLiveLap(): LapSummary | null {
    this.liveStatus.current_lap = (this.liveStatus.current_lap ?? 1) + 1;
    return this.liveLaps[this.liveLaps.length - 1]?.summary ?? null;
  }

  setLiveRecording(req: LiveRecordingRequest): LiveSessionStatus {
    this.liveStatus.recording_enabled = req.enabled;
    this.liveStatus.recording_path = req.enabled
      ? `recordings/${req.label || 'session'}_${Date.now()}.jsonl`
      : null;
    return deepClone(this.liveStatus);
  }

  clearLiveBuffer(): LiveSessionStatus {
    this.liveStatus.packets_received = 0;
    this.liveStatus.packets_dropped = 0;
    return deepClone(this.liveStatus);
  }

  resolveLiveKinematicsPose(): KinematicsEndpointResponse<SolvePointResult> {
    const pkt = this.getLiveLatest();
    const vid = pkt?.vehicle_id || this.liveStatus.active_vehicle_id || 'ter27_4wd';
    const avgDz = pkt?.delta_z_m?.length
      ? pkt.delta_z_m.reduce((a, b) => a + b, 0) / pkt.delta_z_m.length
      : 0;
    return this.solvePoint({
      vehicle_id: vid,
      heave_m: avgDz,
      roll_rad: pkt?.roll_rad ?? 0,
      pitch_rad: pkt?.pitch_rad ?? 0,
      steer_wheel_rad: pkt?.steer_rad ?? 0,
    });
  }

  /* ==================== TARGET SOLVER (Precomputed Python Samples Only) ==================== */

  listTargetMetrics(): TargetMetricMetadata[] {
    return deepClone(this.bundle.target_metrics_catalog ?? []);
  }

  private matchTargetSolverSample(
    req: TargetSolveRequest,
    forceIsoCurve: boolean,
  ): KinematicsEndpointResponse<TargetSolveResponse> {
    if (!req.free_variables || req.free_variables.length === 0) {
      throw new ApiError(422, 'free_variables: Debe seleccionar al menos una variable libre.');
    }
    if (!req.conditions || req.conditions.length === 0) {
      throw new ApiError(422, 'conditions: Debe definir al menos una condición objetivo.');
    }

    const samples = this.bundle.target_solver_samples ?? {};
    const wantsIso = forceIsoCurve || Boolean(req.trace_iso_curve);
    const hasAntiDive45 = req.conditions.some(
      (c) =>
        c.metric === 'anti_dive_pct' &&
        (c.operator ?? '==') === '==' &&
        typeof c.target === 'number' &&
        Math.abs(c.target - 45) <= 0.5,
    );
    const onPlaneCount = req.conditions.filter((c) => c.metric === 'on_plane').length;
    const isTer26 = req.vehicle_id === 'ter26_rwd';

    // Exact preset 2: anti_dive_iso_curve (25 3D iso-curve points on ter26_rwd)
    const hasUcaFrontFree = req.free_variables.some((fv) => fv.hardpoint === 'uca_front');
    if (
      isTer26 &&
      wantsIso &&
      hasAntiDive45 &&
      hasUcaFrontFree &&
      req.conditions.length === 1 &&
      samples.anti_dive_iso_curve
    ) {
      const sample = deepClone(samples.anti_dive_iso_curve);
      const maxRes = sample.condition_results.reduce(
        (m, r) => Math.max(m, Math.abs(r.residual)),
        0,
      );
      return {
        vehicle_id: sample.vehicle_id,
        model_level: 'rigid',
        schema_version: this.bundle.schema_version,
        cache_hit: true,
        solve_time_ms: sample.solve_time_ms,
        max_residual_m: maxRes,
        result: sample,
      };
    }

    // Exact preset 1: anti_dive_on_plane (anti_dive_pct == 45% + 2 on_plane conditions on ter26_rwd)
    const hasUcaRearFree = req.free_variables.some((fv) => fv.hardpoint === 'uca_rear');
    if (
      isTer26 &&
      !wantsIso &&
      hasAntiDive45 &&
      onPlaneCount === 2 &&
      req.conditions.length === 3 &&
      hasUcaFrontFree &&
      hasUcaRearFree &&
      samples.anti_dive_on_plane
    ) {
      const sample = deepClone(samples.anti_dive_on_plane);
      const maxRes = sample.condition_results.reduce(
        (m, r) => Math.max(m, Math.abs(r.residual)),
        0,
      );
      return {
        vehicle_id: sample.vehicle_id,
        model_level: 'rigid',
        schema_version: this.bundle.schema_version,
        cache_hit: true,
        solve_time_ms: sample.solve_time_ms,
        max_residual_m: maxRes,
        result: sample,
      };
    }

    throw new ApiError(
      501,
      'Modo MOCK PREVIEW: la resolución de combinaciones arbitrarias requiere el backend FastAPI (VITE_USE_MOCK=false). Carga uno de los dos ejemplos reales calculados en Python sobre ter26_rwd ("Anti-Dive + Plano" o "Iso-Curva").',
    );
  }

  solveTargets(req: TargetSolveRequest): KinematicsEndpointResponse<TargetSolveResponse> {
    return this.matchTargetSolverSample(req, false);
  }

  traceIsoCurve(req: TargetSolveRequest): KinematicsEndpointResponse<TargetSolveResponse> {
    return this.matchTargetSolverSample(req, true);
  }
}
