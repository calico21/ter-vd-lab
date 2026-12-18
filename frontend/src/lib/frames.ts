/**
 * src/lib/frames.ts
 *
 * Pure display-unit conversion and coordinate-frame helper.
 * STRICT ARCHITECTURAL RULE: ZERO physics, kinematics, or solver math lives here.
 *
 * Frame convention:
 * - ISO 8855 (Python backend): +X forward, +Y left, +Z up (right-handed).
 * - Three.js Y-up (WebGL viewport): +X forward, +Y up, +Z right (right-handed).
 *   Bijection: (x_iso, y_iso, z_iso) <-> (x_iso, z_iso, -y_iso)
 *   Check determinant: det([[1,0,0],[0,0,1],[0,-1,0]]) = +1 (preserves right-handedness).
 */

import type {
  AxleHardpoints3D,
  ConditionSpec,
  CornerId,
  FreeVariableSpec,
  Hardpoint3D,
  HardpointDelta,
  HardpointName,
  Hardpoints3DSchema,
  PlaneDefinitionMode,
  ReferenceGeometry,
  ReferenceGeometryUiItem,
  TargetSolveRequest,
  Vec3,
} from '../types/api.ts';
import { HARDPOINT_FIELD_NAMES } from '../types/api.ts';

export const M_TO_MM = 1000;
export const MM_TO_M = 0.001;
export const RAD_TO_DEG = 180 / Math.PI;
export const DEG_TO_RAD = Math.PI / 180;

export function mToMm(meters: number): number {
  return meters * M_TO_MM;
}

export function mmToM(millimeters: number): number {
  return millimeters * MM_TO_M;
}

export function radToDeg(radians: number): number {
  return radians * RAD_TO_DEG;
}

export function degToRad(degrees: number): number {
  return degrees * DEG_TO_RAD;
}

/**
 * Convert a 3D position or direction vector from ISO 8855 (+X fwd, +Y left, +Z up)
 * to Three.js right-handed Y-up (+X fwd, +Y up, +Z right).
 */
export function isoToThree(v: Vec3): Vec3 {
  return [v[0], v[2], v[1] === 0 ? 0 : -v[1]];
}

/**
 * Inverse transform from Three.js right-handed Y-up back to ISO 8855.
 */
export function threeToIso(v: Vec3): Vec3 {
  return [v[0], v[2] === 0 ? 0 : -v[2], v[1]];
}

export function normalizeZero(val: number): number {
  return Math.abs(val) < 1e-9 ? 0 : val;
}

/**
 * Format a numeric value safely with fixed decimals, showing em-dash when null/NaN.
 */
export function fmtFixed(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const clean = normalizeZero(val);
  const s = clean.toFixed(digits);
  return s === `-0.${'0'.repeat(digits)}` || s === '-0' ? (0).toFixed(digits) : s;
}

export function fmtSigned(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const clean = normalizeZero(val);
  const raw = clean.toFixed(digits);
  const zeroStr = (0).toFixed(digits);
  const s = raw === `-${zeroStr}` || raw === '-0' ? zeroStr : raw;
  return clean > 0 && s !== zeroStr ? `+${s}` : s;
}

export function getSweepAxis1(axes?: Record<string, number[]> | null): number[] {
  if (!axes) return [];
  const preferred = axes.axis1 ?? axes.heave ?? axes.roll ?? axes.pitch ?? axes.steer ?? axes.sample;
  if (Array.isArray(preferred)) return preferred;
  const first = Object.values(axes).find((v) => Array.isArray(v));
  return first ?? [];
}

export function getSweepAxis2(axes?: Record<string, number[]> | null): number[] | null {
  if (!axes) return null;
  if (Array.isArray(axes.axis2)) return axes.axis2;
  const vals = Object.values(axes).filter((v) => Array.isArray(v));
  return vals.length >= 2 ? vals[1] : null;
}

export type HardpointSubsystem =
  | 'wishbones'
  | 'steering'
  | 'pushrod_rocker'
  | 'heave_roll'
  | 'wheel';

export const HARDPOINT_SUBSYSTEM_GROUPS: Array<{
  id: HardpointSubsystem;
  label: string;
  fields: HardpointName[];
}> = [
  {
    id: 'wishbones',
    label: 'Wishbones (Trapecios)',
    fields: ['lca_front', 'lca_rear', 'lbj', 'uca_front', 'uca_rear', 'ubj'],
  },
  {
    id: 'steering',
    label: 'Steering (Dirección)',
    fields: ['tie_inner', 'tie_outer'],
  },
  {
    id: 'pushrod_rocker',
    label: 'Pushrod / Rocker / Damper / ARB',
    fields: [
      'pushrod_wishbone',
      'pushrod_rocker',
      'rocker_pivot',
      'rocker_axis_p1',
      'damper_rocker',
      'damper_chassis',
      'arb_link_rocker',
      'arb_arm_tip',
      'arb_chassis_piv',
    ],
  },
  {
    id: 'heave_roll',
    label: 'Heave / Roll (Desacoplado)',
    fields: ['heave_rocker_pnt', 'heave_chassis_pnt', 'roll_rocker_pnt', 'roll_chassis_pnt'],
  },
  {
    id: 'wheel',
    label: 'Wheel (Rueda)',
    fields: ['wheel_center', 'contact_patch'],
  },
];

/**
 * Retrieve displayed [x, y, z] coordinates in meters for any corner (FL, FR, RL, RR)
 * using the axle's left-side definition + right_overrides_m (or Y-mirror display rule).
 */
export function getCornerHardpointCoordsM(
  hp: Hardpoints3DSchema,
  corner: CornerId,
  field: HardpointName,
): { coords_m: Vec3 | null; entry: Hardpoint3D | null; isMirroredRight: boolean } {
  const isFront = corner === 'FL' || corner === 'FR';
  const isRight = corner === 'FR' || corner === 'RR';
  const axle: AxleHardpoints3D = isFront ? hp.front_left : hp.rear_left;
  const entry = (axle[field] ?? null) as Hardpoint3D | null;

  if (!entry || !entry.defined || !entry.coords_m) {
    return { coords_m: null, entry, isMirroredRight: isRight };
  }

  if (!isRight) {
    return { coords_m: entry.coords_m, entry, isMirroredRight: false };
  }

  const override = axle.right_overrides_m?.[field];
  if (override) {
    return { coords_m: override, entry, isMirroredRight: false };
  }

  // Standard ISO 8855 Y-mirror for right side display
  const [x, y, z] = entry.coords_m;
  return { coords_m: [x, -y, z], entry, isMirroredRight: true };
}

/**
 * Immutably update a hardpoint coordinate (in meters) for a given corner,
 * honoring the L<->R symmetry toggle.
 */
export function updateHardpointCoordsM(
  hp: Hardpoints3DSchema,
  corner: CornerId,
  field: HardpointName,
  newCoordsM: Vec3,
  symmetryLR: boolean,
): Hardpoints3DSchema {
  const isFront = corner === 'FL' || corner === 'FR';
  const isRight = corner === 'FR' || corner === 'RR';
  const axleKey = isFront ? 'front_left' : 'rear_left';
  const prevAxle = hp[axleKey];
  const prevEntry = (prevAxle[field] ?? {
    defined: true,
    coords_m: [0, 0, 0] as Vec3,
    provenance: 'estimated' as const,
    source: 'ui_edit',
  }) as Hardpoint3D;

  const nextOverrides = { ...(prevAxle.right_overrides_m ?? {}) };

  let nextEntry: Hardpoint3D = prevEntry;

  if (symmetryLR) {
    // Symmetric edit: canonical left-side coordinate is updated and any right override cleared
    const leftCoords: Vec3 = isRight
      ? [newCoordsM[0], -newCoordsM[1], newCoordsM[2]]
      : [newCoordsM[0], newCoordsM[1], newCoordsM[2]];
    nextEntry = { ...prevEntry, defined: true, coords_m: leftCoords };
    delete nextOverrides[field];
  } else {
    // Asymmetric edit
    if (isRight) {
      nextOverrides[field] = [newCoordsM[0], newCoordsM[1], newCoordsM[2]];
    } else {
      // Preserve existing right side coordinate before changing left side
      if (!nextOverrides[field] && prevEntry.coords_m) {
        nextOverrides[field] = [prevEntry.coords_m[0], -prevEntry.coords_m[1], prevEntry.coords_m[2]];
      }
      nextEntry = { ...prevEntry, defined: true, coords_m: [newCoordsM[0], newCoordsM[1], newCoordsM[2]] };
    }
  }

  return {
    ...hp,
    symmetry_rule: symmetryLR && Object.keys(nextOverrides).length === 0 ? 'mirror_y' : 'explicit',
    [axleKey]: {
      ...prevAxle,
      [field]: nextEntry,
      right_overrides_m: nextOverrides,
    },
  };
}

/**
 * Pure UI coordinate diff helper (mm) between two Hardpoints3DSchema snapshots.
 * Used for dirty-cell highlighting and offline mock revision diffs.
 */
export function computeHardpointDeltas(
  a: Hardpoints3DSchema,
  b: Hardpoints3DSchema,
  epsMm = 1e-4,
): HardpointDelta[] {
  const deltas: HardpointDelta[] = [];
  for (const axleKey of ['front_left', 'rear_left'] as const) {
    const axleA = a[axleKey];
    const axleB = b[axleKey];
    for (const field of HARDPOINT_FIELD_NAMES) {
      const ca = axleA[field]?.coords_m ?? null;
      const cb = axleB[field]?.coords_m ?? null;
      if (!ca && !cb) continue;
      if (ca && cb) {
        const dx = mToMm(cb[0] - ca[0]);
        const dy = mToMm(cb[1] - ca[1]);
        const dz = mToMm(cb[2] - ca[2]);
        const norm = Math.hypot(dx, dy, dz);
        if (norm > epsMm) {
          deltas.push({
            axle: axleKey,
            hardpoint: field,
            coords_a_m: ca,
            coords_b_m: cb,
            delta_mm: [dx, dy, dz],
            norm_delta_mm: norm,
          });
        }
      } else {
        deltas.push({
          axle: axleKey,
          hardpoint: field,
          coords_a_m: ca,
          coords_b_m: cb,
          delta_mm: null,
          norm_delta_mm: null,
        });
      }
    }
  }
  return deltas;
}

export interface ParsedTelemetryReplay {
  heave_samples_m: Record<CornerId, number[]>;
  steer_wheel_samples_rad: number[];
  sampleCount: number;
}

/**
 * Parse a simple JSON or CSV telemetry replay payload containing wheel displacements
 * [FL, FR, RL, RR] (in meters) and steering wheel angle (rad).
 */
export function parseTelemetryReplayText(raw: string): ParsedTelemetryReplay {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error('Archivo vacío');
  }

  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    const parsed = JSON.parse(trimmed) as unknown;
    if (Array.isArray(parsed)) {
      const FL: number[] = [];
      const FR: number[] = [];
      const RL: number[] = [];
      const RR: number[] = [];
      const steer: number[] = [];
      for (const row of parsed) {
        const r = row as Record<string, number>;
        FL.push(Number(r.FL ?? r.fl ?? r.delta_z_fl ?? 0));
        FR.push(Number(r.FR ?? r.fr ?? r.delta_z_fr ?? 0));
        RL.push(Number(r.RL ?? r.rl ?? r.delta_z_rl ?? 0));
        RR.push(Number(r.RR ?? r.rr ?? r.delta_z_rr ?? 0));
        steer.push(Number(r.steer_rad ?? r.steer ?? r.steer_wheel_rad ?? 0));
      }
      if (FL.length === 0) throw new Error('Array JSON sin muestras');
      return {
        heave_samples_m: { FL, FR, RL, RR },
        steer_wheel_samples_rad: steer,
        sampleCount: FL.length,
      };
    }

    const obj = parsed as Record<string, unknown>;
    const hs = (obj.heave_samples_m ?? obj) as Record<string, number[]>;
    const FL = Array.isArray(hs.FL) ? hs.FL.map(Number) : [];
    const FR = Array.isArray(hs.FR) ? hs.FR.map(Number) : FL.slice();
    const RL = Array.isArray(hs.RL) ? hs.RL.map(Number) : FL.slice();
    const RR = Array.isArray(hs.RR) ? hs.RR.map(Number) : FL.slice();
    const steer = Array.isArray(obj.steer_wheel_samples_rad)
      ? (obj.steer_wheel_samples_rad as number[]).map(Number)
      : FL.map(() => 0);
    if (FL.length === 0) {
      throw new Error('JSON debe incluir heave_samples_m.{FL,FR,RL,RR} o filas [{FL,FR,RL,RR,steer_rad}]');
    }
    return {
      heave_samples_m: { FL, FR, RL, RR },
      steer_wheel_samples_rad: steer,
      sampleCount: FL.length,
    };
  }

  // CSV parsing: header FL,FR,RL,RR,steer_rad (case-insensitive)
  const lines = trimmed
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));
  if (lines.length < 2) {
    throw new Error('CSV debe incluir cabecera (FL,FR,RL,RR,steer_rad) y al menos 1 fila');
  }
  const headers = lines[0].split(/[,;\t]+/).map((h) => h.trim().toLowerCase());
  const idxFl = headers.findIndex((h) => h === 'fl' || h === 'delta_z_fl' || h === 'heave_fl');
  const idxFr = headers.findIndex((h) => h === 'fr' || h === 'delta_z_fr' || h === 'heave_fr');
  const idxRl = headers.findIndex((h) => h === 'rl' || h === 'delta_z_rl' || h === 'heave_rl');
  const idxRr = headers.findIndex((h) => h === 'rr' || h === 'delta_z_rr' || h === 'heave_rr');
  const idxSt = headers.findIndex((h) => h.includes('steer'));

  const FL: number[] = [];
  const FR: number[] = [];
  const RL: number[] = [];
  const RR: number[] = [];
  const steer: number[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(/[,;\t]+/).map((c) => Number(c.trim()));
    if (cols.some((c) => Number.isNaN(c))) continue;
    FL.push(cols[idxFl >= 0 ? idxFl : 0] ?? 0);
    FR.push(cols[idxFr >= 0 ? idxFr : 1] ?? 0);
    RL.push(cols[idxRl >= 0 ? idxRl : 2] ?? 0);
    RR.push(cols[idxRr >= 0 ? idxRr : 3] ?? 0);
    steer.push(cols[idxSt >= 0 ? idxSt : 4] ?? 0);
  }

  if (FL.length === 0) {
    throw new Error('No se encontraron filas numéricas válidas en el CSV');
  }

  return {
    heave_samples_m: { FL, FR, RL, RR },
    steer_wheel_samples_rad: steer,
    sampleCount: FL.length,
  };
}

/* ==================== TARGET SOLVER PURE DISPLAY & SERIALIZATION HELPERS ==================== */

/**
 * Format tiny solver residuals in scientific notation (e.g. 3.47e-11)
 * so sub-nanometer tolerances are never masked as 0.00.
 */
export function fmtSci(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return val.toExponential(digits);
}

/**
 * Detect which plane definition mode a ReferenceGeometry definition uses.
 */
export function detectPlaneMode(def: Record<string, unknown>): PlaneDefinitionMode {
  if ('p1' in def && 'p2' in def && 'p3' in def) return 'three_points';
  if ('a' in def && 'b' in def && 'c' in def && 'd' in def) return 'equation';
  return 'point_normal';
}

/**
 * Build a plane definition in ISO 8855 meters from millimeter UI inputs.
 */
export function buildPlaneDefinitionM(
  mode: PlaneDefinitionMode,
  input: {
    pointMm?: Vec3;
    normal?: Vec3;
    p1Mm?: Vec3;
    p2Mm?: Vec3;
    p3Mm?: Vec3;
    abcdMm?: [number, number, number, number];
  },
): Record<string, unknown> {
  if (mode === 'three_points') {
    const p1 = input.p1Mm ?? [100, 245, 240];
    const p2 = input.p2Mm ?? [-100, 245, 240];
    const p3 = input.p3Mm ?? [0, 245, 340];
    return {
      p1: [mmToM(p1[0]), mmToM(p1[1]), mmToM(p1[2])],
      p2: [mmToM(p2[0]), mmToM(p2[1]), mmToM(p2[2])],
      p3: [mmToM(p3[0]), mmToM(p3[1]), mmToM(p3[2])],
    };
  }
  if (mode === 'equation') {
    const [a, b, c, dMm] = input.abcdMm ?? [0, 1, 0, -245];
    return { a, b, c, d: mmToM(dMm) };
  }
  const pt = input.pointMm ?? [0, 245, 240];
  const n = input.normal ?? [0, 1, 0];
  return {
    point: [mmToM(pt[0]), mmToM(pt[1]), mmToM(pt[2])],
    normal: [n[0], n[1], n[2]],
  };
}

/**
 * Extract display anchor point (m) and unit normal (ISO 8855) solely for
 * rendering a translucent plane quad in Viewport3D (pure display helper).
 */
export function extractPlaneVisualFrameM(
  def: Record<string, unknown>,
): { pointM: Vec3; normal: Vec3 } | null {
  const norm = (v: Vec3): Vec3 | null => {
    const len = Math.hypot(v[0], v[1], v[2]);
    if (!Number.isFinite(len) || len < 1e-9) return null;
    return [v[0] / len, v[1] / len, v[2] / len];
  };

  if (Array.isArray(def.point) && Array.isArray(def.normal)) {
    const p = def.point as Vec3;
    const n = norm(def.normal as Vec3);
    if (!n) return null;
    return { pointM: [Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0], normal: n };
  }
  if (Array.isArray(def.p1) && Array.isArray(def.p2) && Array.isArray(def.p3)) {
    const p1 = (def.p1 as number[]).map(Number) as Vec3;
    const p2 = (def.p2 as number[]).map(Number) as Vec3;
    const p3 = (def.p3 as number[]).map(Number) as Vec3;
    const u: Vec3 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    const v: Vec3 = [p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]];
    const n = norm([
      u[1] * v[2] - u[2] * v[1],
      u[2] * v[0] - u[0] * v[2],
      u[0] * v[1] - u[1] * v[0],
    ]);
    if (!n) return null;
    const centroid: Vec3 = [
      (p1[0] + p2[0] + p3[0]) / 3,
      (p1[1] + p2[1] + p3[1]) / 3,
      (p1[2] + p2[2] + p3[2]) / 3,
    ];
    return { pointM: centroid, normal: n };
  }
  if (
    typeof def.a === 'number' &&
    typeof def.b === 'number' &&
    typeof def.c === 'number' &&
    typeof def.d === 'number'
  ) {
    const a = def.a;
    const b = def.b;
    const c = def.c;
    const d = def.d;
    const sq = a * a + b * b + c * c;
    if (sq < 1e-12) return null;
    const len = Math.sqrt(sq);
    // Point on plane closest to typical front suspension center (0, 0, 0.24)
    const ref: Vec3 = [0, 0, 0.24];
    const signedDist = (a * ref[0] + b * ref[1] + c * ref[2] + d) / sq;
    const pt: Vec3 = [
      ref[0] - a * signedDist,
      ref[1] - b * signedDist,
      ref[2] - c * signedDist,
    ];
    return { pointM: pt, normal: [a / len, b / len, c / len] };
  }
  return null;
}

/**
 * Strip UI-only fields from ReferenceGeometryUiItem list to comply with
 * OpenAPI additionalProperties: false on ReferenceGeometry.
 */
export function serializeReferenceGeometries(
  items: ReferenceGeometryUiItem[],
): ReferenceGeometry[] {
  return items
    .filter((item) => item.enabled)
    .map((item) => ({
      id: item.id,
      label: item.label ?? null,
      type: item.type,
      definition: item.definition,
      provenance: item.provenance ?? 'cad_nominal',
    }));
}

/**
 * Build a strictly OpenAPI-compliant TargetSolveRequest payload.
 */
export function buildTargetSolveRequest(params: {
  vehicle_id: string;
  hardpoints_override?: Hardpoints3DSchema | null;
  free_variables: FreeVariableSpec[];
  conditions: ConditionSpec[];
  reference_geometries: ReferenceGeometryUiItem[];
  mode: TargetSolveRequest['mode'];
  multi_start: number;
  max_iters: number;
  tol: number;
  trace_iso_curve: boolean;
  iso_curve_points: number;
  compute_sensitivity: boolean;
}): TargetSolveRequest {
  const cleanConditions: ConditionSpec[] = params.conditions.map((c) => {
    const out: ConditionSpec = {
      id: c.id,
      label: c.label ?? null,
      kind: c.kind,
      metric: c.metric,
      corner: c.corner ?? 'FL',
      hardpoints_involved: c.hardpoints_involved ?? [],
      operator: c.operator ?? '==',
      target: c.target ?? 0,
      scale: c.scale ?? null,
      hard: c.hard ?? true,
      weight: c.weight ?? 1.0,
      reference_id: c.reference_id ?? null,
      params: c.params ?? {},
    };
    if (c.pose_context) {
      out.pose_context = {
        heave_m: c.pose_context.heave_m ?? 0,
        roll_rad: c.pose_context.roll_rad ?? 0,
        pitch_rad: c.pose_context.pitch_rad ?? 0,
        steer_rad: c.pose_context.steer_rad ?? 0,
        contact_mode: c.pose_context.contact_mode ?? 'rigid_contact_patch',
        ext_force_n: c.pose_context.ext_force_n ?? null,
        ext_moment_nm: c.pose_context.ext_moment_nm ?? null,
      };
    }
    return out;
  });

  const cleanFreeVars: FreeVariableSpec[] = params.free_variables.map((fv) => ({
    corner: fv.corner ?? 'front_axle',
    hardpoint: fv.hardpoint,
    axes: fv.axes && fv.axes.length > 0 ? fv.axes : ['x', 'y', 'z'],
    symmetry_mirror_y: fv.symmetry_mirror_y ?? true,
    bounds_mm: fv.bounds_mm ?? {},
    step_weight: fv.step_weight ?? 1.0,
    fixed_manifold: fv.fixed_manifold ?? null,
    manifold_ref_id: fv.fixed_manifold ? (fv.manifold_ref_id ?? null) : null,
  }));

  return {
    vehicle_id: params.vehicle_id,
    hardpoints_override: params.hardpoints_override ?? null,
    free_variables: cleanFreeVars,
    conditions: cleanConditions,
    mode: params.mode ?? 'min_perturbation',
    multi_start: Math.max(1, Math.min(16, Math.round(params.multi_start || 1))),
    max_iters: Math.max(10, Math.min(2000, Math.round(params.max_iters || 200))),
    tol: params.tol > 0 && params.tol <= 0.01 ? params.tol : 1e-8,
    reference_geometries: serializeReferenceGeometries(params.reference_geometries),
    trace_iso_curve: Boolean(params.trace_iso_curve),
    iso_curve_points: Math.max(5, Math.min(101, Math.round(params.iso_curve_points || 31))),
    compute_sensitivity: Boolean(params.compute_sensitivity),
  };
}

/**
 * Parse a dot-qualified hardpoint key (e.g. "front_left.uca_front" or "FL.uca_front")
 * into CornerId + HardpointName.
 */
export function parseQualifiedHardpointKey(
  key: string,
): { corner: CornerId; field: HardpointName } | null {
  const parts = key.split('.');
  if (parts.length !== 2) return null;
  const [prefix, field] = parts;
  const cornerMap: Record<string, CornerId> = {
    front_left: 'FL',
    front_right: 'FR',
    rear_left: 'RL',
    rear_right: 'RR',
    FL: 'FL',
    FR: 'FR',
    RL: 'RL',
    RR: 'RR',
  };
  const corner = cornerMap[prefix];
  if (!corner) return null;
  return { corner, field: field as HardpointName };
}

/**
 * Immutably apply a map of dot-qualified hardpoint coordinates (in meters)
 * such as solved_hardpoints_m or iso_curve_points[i] onto Hardpoints3DSchema.
 */
export function applyQualifiedHardpointsMap(
  base: Hardpoints3DSchema,
  hardpointsMap: Record<string, Vec3>,
  symmetryLR = true,
): Hardpoints3DSchema {
  let next = base;
  for (const [qualKey, coords] of Object.entries(hardpointsMap)) {
    const parsed = parseQualifiedHardpointKey(qualKey);
    if (!parsed || !Array.isArray(coords) || coords.length !== 3) continue;
    next = updateHardpointCoordsM(next, parsed.corner, parsed.field, coords, symmetryLR);
  }
  return next;
}
