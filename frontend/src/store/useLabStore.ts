/**
 * src/store/useLabStore.ts
 *
 * Central Zustand store synchronizing Vehicle A/B, Revisions, Contact Mode,
 * Mock/Live API toggle, editable Hardpoint draft, Motion Scrubber, 3D layers,
 * solver telemetry, and Live UDP summary across all 7 workspaces.
 */

import { create } from 'zustand';
import type {
  ConditionSpec,
  ContactMode,
  CornerForceResult,
  FreeVariableSpec,
  Hardpoints3DSchema,
  LiveSessionStatus,
  PackagingConstraintsSchema,
  ReferenceGeometryUiItem,
  SolvePointResult,
  SweepMode,
  SweepResult,
  TargetMetricMetadata,
  TargetPresetKey,
  TargetSolveResponse,
  TargetSolverMode,
  VehicleRevisionRecord,
  VehicleSummary,
  WorkspaceId,
} from '../types/api.ts';
import { ApiError, NotImplemented501Error, apiClient, isMockMode, setMockMode } from '../api/client.ts';
import {
  applyQualifiedHardpointsMap,
  buildTargetSolveRequest,
  computeHardpointDeltas,
} from '../lib/frames.ts';

export type KinematicsLeftMode = 'hardpoints' | 'target_solver';

export interface Viewport3DLayers {
  kingpin: boolean;
  rollCenter: boolean;
  svsa: boolean;
  ghostB: boolean;
  plucker: boolean;
  packaging: boolean;
  refGeometries: boolean;
  hardpointDeltas: boolean;
  isoCurve: boolean;
}

export interface SolverTelemetry {
  solve_time_ms: number | null;
  cache_hit: boolean;
  max_residual_m: number | null;
  loading: boolean;
  error: string | null;
}

export interface LabState {
  // Navigation & Global Mode
  workspace: WorkspaceId;
  mockMode: boolean;
  contactMode: ContactMode;

  // Vehicles & Revisions
  vehicles: VehicleSummary[];
  vehicleAId: string;
  vehicleBId: string | null;
  revisionsA: VehicleRevisionRecord[];
  activeRevisionAId: string | null;

  // Hardpoints & Constraints (Design A)
  savedHardpointsA: Hardpoints3DSchema | null;
  draftHardpointsA: Hardpoints3DSchema | null;
  dirtyHardpointCount: number;
  symmetryLR: boolean;
  constraintsA: PackagingConstraintsSchema | null;

  // Synchronized Motion Scrubber (shared between 3D Kinematics and Sweeps)
  motionMode: SweepMode;
  heaveM: number;
  rollRad: number;
  pitchRad: number;
  steerWheelRad: number;
  scrubberPlaying: boolean;
  sweepCursorIndex: number | null;

  // Solver Outputs
  solvePointA: SolvePointResult | null;
  solvePointB: SolvePointResult | null;
  forcesA: CornerForceResult[] | null;
  sweepA: SweepResult | null;
  sweepB: SweepResult | null;
  solverTelemetry: SolverTelemetry;

  // 3D Layers & Camera preset
  layers: Viewport3DLayers;
  cameraPreset: 'ISO' | 'Front' | 'Side' | 'Top' | 'FL' | 'RL';
  cameraPresetSeq: number;

  // Live UDP Compact Summary (for TopBar pill)
  liveStatus: LiveSessionStatus | null;

  // Global toast / error banner
  bannerNotice: { kind: 'info' | 'warn' | 'error' | '501'; text: string } | null;

  // Target Solver (Inverse Hardpoint Kinematics)
  kinematicsLeftMode: KinematicsLeftMode;
  targetMetricsCatalog: TargetMetricMetadata[];
  targetReferenceGeometries: ReferenceGeometryUiItem[];
  targetConditions: ConditionSpec[];
  targetFreeVariables: FreeVariableSpec[];
  targetSolverMode: TargetSolverMode;
  targetMultiStart: number;
  targetMaxIters: number;
  targetTol: number;
  targetTraceIsoCurve: boolean;
  targetIsoCurvePointsCount: number;
  targetComputeSensitivity: boolean;
  targetResult: TargetSolveResponse | null;
  targetActivePreset: TargetPresetKey | null;
  targetLoading: boolean;
  targetError: { status?: number; title: string; detail: string; isMockLimitation?: boolean } | null;
  targetUndoHardpoints: Hardpoints3DSchema | null;
  targetIsoIndex: number;

  // Actions
  setWorkspace: (ws: WorkspaceId) => void;
  setKinematicsLeftMode: (mode: KinematicsLeftMode) => void;
  openTargetSolverInKinematics: () => void;
  toggleMockMode: (enabled: boolean) => Promise<void>;
  setContactMode: (mode: ContactMode) => Promise<void>;
  setVehicleA: (vehicleId: string) => Promise<void>;
  setVehicleB: (vehicleId: string | null) => Promise<void>;
  setActiveRevisionA: (revId: string) => void;
  setSymmetryLR: (sym: boolean) => void;
  setDraftHardpointsA: (hp: Hardpoints3DSchema) => void;
  discardHardpointDraft: () => Promise<void>;
  saveHardpointDraft: () => Promise<void>;
  createRevisionFromDraft: (label: string, notes?: string) => Promise<void>;
  setConstraintsA: (pc: PackagingConstraintsSchema, persist?: boolean) => Promise<void>;

  setMotionMode: (mode: SweepMode) => void;
  setMotionPose: (pose: Partial<{ heaveM: number; rollRad: number; pitchRad: number; steerWheelRad: number; sweepCursorIndex: number | null }>) => void;
  setScrubberPlaying: (playing: boolean) => void;
  toggleLayer: (layer: keyof Viewport3DLayers) => void;
  setLayerEnabled: (layer: keyof Viewport3DLayers, enabled: boolean) => void;
  setCameraPreset: (preset: LabState['cameraPreset']) => void;
  setForcesA: (forces: CornerForceResult[] | null) => void;
  setLiveStatus: (status: LiveSessionStatus | null) => void;
  setBannerNotice: (notice: LabState['bannerNotice']) => void;

  // Target Solver Actions
  setTargetReferenceGeometries: (items: ReferenceGeometryUiItem[]) => void;
  setTargetConditions: (conds: ConditionSpec[]) => void;
  setTargetFreeVariables: (vars: FreeVariableSpec[]) => void;
  setTargetSolverConfig: (
    patch: Partial<{
      targetSolverMode: TargetSolverMode;
      targetMultiStart: number;
      targetMaxIters: number;
      targetTol: number;
      targetTraceIsoCurve: boolean;
      targetIsoCurvePointsCount: number;
      targetComputeSensitivity: boolean;
    }>,
  ) => void;
  loadTargetPreset: (preset: TargetPresetKey) => Promise<void>;
  runTargetSolver: (forceIsoCurve?: boolean) => Promise<void>;
  applyTargetSolutionToDraft: () => Promise<void>;
  undoTargetSolution: () => Promise<void>;
  setTargetIsoIndex: (index: number) => Promise<void>;
  clearTargetError: () => void;

  // Bootstrap & Data Refresh
  bootstrap: () => Promise<void>;
  refreshVehicles: () => Promise<void>;
  refreshSolvePoint: (signal?: AbortSignal) => Promise<void>;
  refreshSweeps: (mode?: SweepMode) => Promise<void>;
}

let activeSolveController: AbortController | null = null;
let activeTargetController: AbortController | null = null;

function createPresetConfig(preset: TargetPresetKey): {
  geometries: ReferenceGeometryUiItem[];
  conditions: ConditionSpec[];
  freeVariables: FreeVariableSpec[];
  traceIso: boolean;
  isoPoints: number;
} {
  if (preset === 'anti_dive_iso_curve') {
    return {
      geometries: [
        {
          id: 'chassis_y245',
          label: 'Mamparo chasis Y=245 mm',
          type: 'plane',
          definition: { point: [0.0, 0.245, 0.26], normal: [0.0, 1.0, 0.0] },
          provenance: 'cad_nominal',
          enabled: true,
          visible: true,
          planeMode: 'point_normal',
        },
      ],
      conditions: [
        {
          id: 'ad_45',
          label: 'Anti-Dive delantero 45%',
          kind: 'kpi',
          metric: 'anti_dive_pct',
          corner: 'FL',
          hardpoints_involved: [],
          operator: '==',
          target: 45,
          hard: true,
          weight: 1.0,
          reference_id: null,
          params: {},
        },
      ],
      freeVariables: [
        {
          corner: 'front_axle',
          hardpoint: 'uca_front',
          axes: ['x', 'z'],
          symmetry_mirror_y: true,
          bounds_mm: { x: [-40, 40], z: [-45, 45] },
          step_weight: 1.0,
          fixed_manifold: 'plane',
          manifold_ref_id: 'chassis_y245',
        },
      ],
      traceIso: true,
      isoPoints: 25,
    };
  }
  return {
    geometries: [
      {
        id: 'chassis_y245',
        label: 'Mamparo chasis Y=245 mm',
        type: 'plane',
        definition: { point: [0.0, 0.245, 0.24], normal: [0.0, 1.0, 0.0] },
        provenance: 'cad_nominal',
        enabled: true,
        visible: true,
        planeMode: 'point_normal',
      },
    ],
    conditions: [
      {
        id: 'ad_45',
        label: 'Anti-Dive delantero 45%',
        kind: 'kpi',
        metric: 'anti_dive_pct',
        corner: 'FL',
        hardpoints_involved: [],
        operator: '==',
        target: 45,
        hard: true,
        weight: 1.0,
        reference_id: null,
        params: {},
      },
      {
        id: 'pl_f',
        label: 'UCA Front en plano Y=245',
        kind: 'geometry',
        metric: 'on_plane',
        corner: 'FL',
        hardpoints_involved: ['front_left.uca_front'],
        operator: '==',
        target: 0,
        hard: true,
        weight: 1.0,
        reference_id: 'chassis_y245',
        params: {},
      },
      {
        id: 'pl_r',
        label: 'UCA Rear en plano Y=245',
        kind: 'geometry',
        metric: 'on_plane',
        corner: 'FL',
        hardpoints_involved: ['front_left.uca_rear'],
        operator: '==',
        target: 0,
        hard: true,
        weight: 1.0,
        reference_id: 'chassis_y245',
        params: {},
      },
    ],
    freeVariables: [
      {
        corner: 'front_axle',
        hardpoint: 'uca_front',
        axes: ['x', 'y', 'z'],
        symmetry_mirror_y: true,
        bounds_mm: { x: [-25, 25], y: [-15, 15], z: [-30, 30] },
        step_weight: 1.0,
        fixed_manifold: null,
        manifold_ref_id: null,
      },
      {
        corner: 'front_axle',
        hardpoint: 'uca_rear',
        axes: ['x', 'y', 'z'],
        symmetry_mirror_y: true,
        bounds_mm: { x: [-25, 25], y: [-15, 15], z: [-30, 30] },
        step_weight: 1.0,
        fixed_manifold: null,
        manifold_ref_id: null,
      },
    ],
    traceIso: false,
    isoPoints: 25,
  };
}

export const useLabStore = create<LabState>((set, get) => ({
  workspace: 'kinematics',
  mockMode: isMockMode(),
  contactMode: 'rigid_contact_patch',

  vehicles: [],
  vehicleAId: 'ter27_4wd',
  vehicleBId: 'ter26_rwd',
  revisionsA: [],
  activeRevisionAId: null,

  savedHardpointsA: null,
  draftHardpointsA: null,
  dirtyHardpointCount: 0,
  symmetryLR: true,
  constraintsA: null,

  motionMode: 'heave',
  heaveM: 0,
  rollRad: 0,
  pitchRad: 0,
  steerWheelRad: 0,
  scrubberPlaying: false,
  sweepCursorIndex: null,

  solvePointA: null,
  solvePointB: null,
  forcesA: null,
  sweepA: null,
  sweepB: null,
  solverTelemetry: {
    solve_time_ms: null,
    cache_hit: false,
    max_residual_m: null,
    loading: false,
    error: null,
  },

  layers: {
    kingpin: true,
    rollCenter: true,
    svsa: false,
    ghostB: false,
    plucker: false,
    packaging: false,
    refGeometries: true,
    hardpointDeltas: true,
    isoCurve: true,
  },
  cameraPreset: 'ISO',
  cameraPresetSeq: 0,

  liveStatus: null,
  bannerNotice: null,

  kinematicsLeftMode: 'hardpoints',
  targetMetricsCatalog: [],
  targetReferenceGeometries: createPresetConfig('anti_dive_on_plane').geometries,
  targetConditions: createPresetConfig('anti_dive_on_plane').conditions,
  targetFreeVariables: createPresetConfig('anti_dive_on_plane').freeVariables,
  targetSolverMode: 'min_perturbation',
  targetMultiStart: 1,
  targetMaxIters: 200,
  targetTol: 1e-8,
  targetTraceIsoCurve: false,
  targetIsoCurvePointsCount: 25,
  targetComputeSensitivity: false,
  targetResult: null,
  targetActivePreset: 'anti_dive_on_plane',
  targetLoading: false,
  targetError: null,
  targetUndoHardpoints: null,
  targetIsoIndex: 0,

  setWorkspace: (ws) => set({ workspace: ws }),
  setKinematicsLeftMode: (mode) => set({ kinematicsLeftMode: mode }),
  openTargetSolverInKinematics: () =>
    set((s) => ({
      workspace: 'kinematics',
      kinematicsLeftMode: 'target_solver',
      layers: {
        ...s.layers,
        refGeometries: true,
        hardpointDeltas: true,
        isoCurve: true,
      },
    })),

  toggleMockMode: async (enabled) => {
    setMockMode(enabled);
    set({ mockMode: enabled, bannerNotice: null });
    await get().bootstrap();
  },

  setContactMode: async (mode) => {
    set({ contactMode: mode });
    await get().refreshSolvePoint();
    await get().refreshSweeps();
  },

  setVehicleA: async (vehicleId) => {
    set({ vehicleAId: vehicleId, bannerNotice: null });
    try {
      const [hp, pc, revs] = await Promise.all([
        apiClient.getHardpoints(vehicleId),
        apiClient.getConstraints(vehicleId),
        apiClient.listRevisions(vehicleId),
      ]);
      const latestRev = revs.length ? revs[revs.length - 1].revision_id : null;
      set({
        savedHardpointsA: hp,
        draftHardpointsA: hp,
        dirtyHardpointCount: 0,
        constraintsA: pc,
        revisionsA: revs,
        activeRevisionAId: latestRev,
      });
      await Promise.all([get().refreshSolvePoint(), get().refreshSweeps()]);
    } catch (err) {
      set({
        bannerNotice: { kind: 'error', text: `Error cargando ${vehicleId}: ${(err as Error).message}` },
      });
    }
  },

  setVehicleB: async (vehicleId) => {
    set({ vehicleBId: vehicleId });
    if (!vehicleId) {
      set({ solvePointB: null, sweepB: null });
      return;
    }
    await Promise.all([get().refreshSolvePoint(), get().refreshSweeps()]);
  },

  setActiveRevisionA: (revId) => {
    set({ activeRevisionAId: revId });
  },

  setSymmetryLR: (sym) => set({ symmetryLR: sym }),

  setDraftHardpointsA: (hp) => {
    const saved = get().savedHardpointsA;
    const dirty = saved ? computeHardpointDeltas(saved, hp).length : 0;
    set({ draftHardpointsA: hp, dirtyHardpointCount: dirty });
  },

  discardHardpointDraft: async () => {
    const saved = get().savedHardpointsA;
    if (!saved) return;
    set({ draftHardpointsA: JSON.parse(JSON.stringify(saved)), dirtyHardpointCount: 0 });
    await get().refreshSolvePoint();
  },

  saveHardpointDraft: async () => {
    const { vehicleAId, draftHardpointsA } = get();
    if (!draftHardpointsA) return;
    try {
      const saved = await apiClient.putHardpoints(vehicleAId, draftHardpointsA);
      set({
        savedHardpointsA: saved,
        draftHardpointsA: saved,
        dirtyHardpointCount: 0,
        bannerNotice: { kind: 'info', text: `Borrador de hardpoints guardado para ${vehicleAId}.` },
      });
      await get().refreshVehicles();
      await get().refreshSolvePoint();
    } catch (err) {
      set({ bannerNotice: { kind: 'error', text: (err as Error).message } });
    }
  },

  createRevisionFromDraft: async (label, notes) => {
    const { vehicleAId, dirtyHardpointCount } = get();
    try {
      if (dirtyHardpointCount > 0) {
        await get().saveHardpointDraft();
      }
      const rev = await apiClient.createRevision(vehicleAId, {
        author: 'engineer_ui',
        label: label || 'Revision snapshot',
        notes: notes ?? null,
      });
      const revs = await apiClient.listRevisions(vehicleAId);
      set({
        revisionsA: revs,
        activeRevisionAId: rev.revision_id,
        bannerNotice: { kind: 'info', text: `Revisión inmutable ${rev.revision_id} creada (${rev.sha256.slice(0, 8)}).` },
      });
      await get().refreshVehicles();
    } catch (err) {
      set({ bannerNotice: { kind: 'error', text: (err as Error).message } });
    }
  },

  setConstraintsA: async (pc, persist = false) => {
    set({ constraintsA: pc });
    if (persist) {
      try {
        const saved = await apiClient.putConstraints(get().vehicleAId, pc);
        set({
          constraintsA: saved,
          bannerNotice: { kind: 'info', text: `Restricciones de packaging actualizadas para ${get().vehicleAId}.` },
        });
      } catch (err) {
        set({ bannerNotice: { kind: 'error', text: (err as Error).message } });
      }
    }
  },

  setMotionMode: (mode) => {
    set({
      motionMode: mode,
      heaveM: 0,
      rollRad: 0,
      pitchRad: 0,
      steerWheelRad: 0,
      sweepCursorIndex: null,
    });
    void get().refreshSolvePoint();
    void get().refreshSweeps(mode);
  },

  setMotionPose: (pose) => {
    set((s) => ({
      heaveM: pose.heaveM !== undefined ? pose.heaveM : s.heaveM,
      rollRad: pose.rollRad !== undefined ? pose.rollRad : s.rollRad,
      pitchRad: pose.pitchRad !== undefined ? pose.pitchRad : s.pitchRad,
      steerWheelRad: pose.steerWheelRad !== undefined ? pose.steerWheelRad : s.steerWheelRad,
      sweepCursorIndex: pose.sweepCursorIndex !== undefined ? pose.sweepCursorIndex : s.sweepCursorIndex,
    }));
  },

  setScrubberPlaying: (playing) => set({ scrubberPlaying: playing }),

  toggleLayer: (layer) =>
    set((s) => ({
      layers: { ...s.layers, [layer]: !s.layers[layer] },
    })),

  setLayerEnabled: (layer, enabled) =>
    set((s) => ({
      layers: { ...s.layers, [layer]: enabled },
    })),

  setCameraPreset: (preset) =>
    set((s) => ({ cameraPreset: preset, cameraPresetSeq: s.cameraPresetSeq + 1 })),

  setForcesA: (forces) => set({ forcesA: forces }),

  setLiveStatus: (status) => set({ liveStatus: status }),

  setBannerNotice: (notice) => set({ bannerNotice: notice }),

  /* ==================== TARGET SOLVER ACTIONS ==================== */

  setTargetReferenceGeometries: (items) =>
    set({ targetReferenceGeometries: items, targetActivePreset: null }),

  setTargetConditions: (conds) =>
    set({ targetConditions: conds, targetActivePreset: null }),

  setTargetFreeVariables: (vars) =>
    set({ targetFreeVariables: vars, targetActivePreset: null }),

  setTargetSolverConfig: (patch) => set((s) => ({ ...s, ...patch })),

  clearTargetError: () => set({ targetError: null }),

  loadTargetPreset: async (preset) => {
    const cfg = createPresetConfig(preset);
    const hasTer26 = get().vehicles.some((v) => v.vehicle_id === 'ter26_rwd');
    if (hasTer26 && get().vehicleAId !== 'ter26_rwd') {
      await get().setVehicleA('ter26_rwd');
    }
    set((s) => ({
      targetReferenceGeometries: cfg.geometries,
      targetConditions: cfg.conditions,
      targetFreeVariables: cfg.freeVariables,
      targetTraceIsoCurve: cfg.traceIso,
      targetIsoCurvePointsCount: cfg.isoPoints,
      targetSolverMode: 'min_perturbation',
      targetActivePreset: preset,
      targetError: null,
      targetIsoIndex: 0,
      layers: {
        ...s.layers,
        refGeometries: true,
        hardpointDeltas: true,
        isoCurve: true,
      },
    }));
    await get().runTargetSolver(preset === 'anti_dive_iso_curve');
  },

  runTargetSolver: async (forceIsoCurve = false) => {
    if (activeTargetController) activeTargetController.abort();
    const ctrl = new AbortController();
    activeTargetController = ctrl;

    const state = get();
    const req = buildTargetSolveRequest({
      vehicle_id: state.vehicleAId,
      hardpoints_override: state.dirtyHardpointCount > 0 ? state.draftHardpointsA : null,
      free_variables: state.targetFreeVariables,
      conditions: state.targetConditions,
      reference_geometries: state.targetReferenceGeometries,
      mode: state.targetSolverMode,
      multi_start: state.targetMultiStart,
      max_iters: state.targetMaxIters,
      tol: state.targetTol,
      trace_iso_curve: forceIsoCurve || state.targetTraceIsoCurve,
      iso_curve_points: state.targetIsoCurvePointsCount,
      compute_sensitivity: state.targetComputeSensitivity,
    });

    set({ targetLoading: true, targetError: null });
    try {
      const resp = forceIsoCurve
        ? await apiClient.traceIsoCurve(req, ctrl.signal)
        : await apiClient.solveTargets(req, ctrl.signal);
      if (ctrl.signal.aborted) return;

      const midIsoIdx =
        resp.result.iso_curve_points.length > 0
          ? Math.floor(resp.result.iso_curve_points.length / 2)
          : 0;

      set((s) => ({
        targetResult: resp.result,
        targetLoading: false,
        targetError: null,
        targetIsoIndex: midIsoIdx,
        solverTelemetry: {
          ...s.solverTelemetry,
          solve_time_ms: resp.solve_time_ms,
          cache_hit: resp.cache_hit,
        },
        layers: {
          ...s.layers,
          refGeometries: true,
          hardpointDeltas: true,
          isoCurve: resp.result.iso_curve_points.length > 0 ? true : s.layers.isoCurve,
        },
      }));
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      if (err instanceof NotImplemented501Error || (err instanceof ApiError && err.status === 501)) {
        const isMock = get().mockMode;
        set({
          targetLoading: false,
          targetError: {
            status: 501,
            title: isMock
              ? 'Modo MOCK PREVIEW: resolución arbitraria requiere FastAPI (VITE_USE_MOCK=false)'
              : 'Endpoint no implementado (HTTP 501)',
            detail: err.detail,
            isMockLimitation: isMock,
          },
        });
      } else if (err instanceof ApiError) {
        set({
          targetLoading: false,
          targetError: {
            status: err.status,
            title:
              err.status === 422
                ? 'Error de validación de solicitud (HTTP 422)'
                : `Error del servidor (HTTP ${err.status})`,
            detail: err.detail,
          },
        });
      } else {
        set({
          targetLoading: false,
          targetError: {
            title: 'Error al ejecutar Target Solver',
            detail: (err as Error).message,
          },
        });
      }
    }
  },

  applyTargetSolutionToDraft: async () => {
    const state = get();
    const vehicleA = state.vehicles.find((v) => v.vehicle_id === state.vehicleAId);
    if (vehicleA?.manifest.status === 'frozen_release') {
      set({
        bannerNotice: {
          kind: 'warn',
          text: 'Vehículo en estado frozen_release: aplicación a borrador bloqueada.',
        },
      });
      return;
    }
    if (!state.targetResult || !state.draftHardpointsA) return;

    const prevDraft = state.draftHardpointsA;
    const anySym = state.targetFreeVariables.some((v) => v.symmetry_mirror_y !== false);
    const patched = applyQualifiedHardpointsMap(
      prevDraft,
      state.targetResult.solved_hardpoints_m,
      anySym,
    );
    const dirty = state.savedHardpointsA
      ? computeHardpointDeltas(state.savedHardpointsA, patched).length
      : 0;
    set({
      targetUndoHardpoints: prevDraft,
      draftHardpointsA: patched,
      dirtyHardpointCount: dirty,
      bannerNotice: {
        kind: 'info',
        text: `Solución aplicada al borrador de ${state.vehicleAId} (${Object.keys(state.targetResult.solved_hardpoints_m).length} hardpoints).`,
      },
    });
    await get().refreshSolvePoint();
  },

  undoTargetSolution: async () => {
    const state = get();
    if (!state.targetUndoHardpoints && !state.targetResult) return;
    let restored: Hardpoints3DSchema | null = state.targetUndoHardpoints;
    if (!restored && state.draftHardpointsA && state.targetResult) {
      const anySym = state.targetFreeVariables.some((v) => v.symmetry_mirror_y !== false);
      restored = applyQualifiedHardpointsMap(
        state.draftHardpointsA,
        state.targetResult.original_hardpoints_m,
        anySym,
      );
    }
    if (!restored) return;
    const dirty = state.savedHardpointsA
      ? computeHardpointDeltas(state.savedHardpointsA, restored).length
      : 0;
    set({
      draftHardpointsA: restored,
      dirtyHardpointCount: dirty,
      targetUndoHardpoints: null,
      bannerNotice: {
        kind: 'info',
        text: 'Hardpoints restaurados al estado anterior (original_hardpoints_m).',
      },
    });
    await get().refreshSolvePoint();
  },

  setTargetIsoIndex: async (index) => {
    const state = get();
    const pts = state.targetResult?.iso_curve_points ?? [];
    if (pts.length === 0) return;
    const clamped = Math.max(0, Math.min(pts.length - 1, index));
    set({ targetIsoIndex: clamped });

    if (!state.draftHardpointsA) return;
    if (activeSolveController) activeSolveController.abort();
    const ctrl = new AbortController();
    activeSolveController = ctrl;

    const anySym = state.targetFreeVariables.some((v) => v.symmetry_mirror_y !== false);
    const previewHp = applyQualifiedHardpointsMap(state.draftHardpointsA, pts[clamped], anySym);
    try {
      const resA = await apiClient.solvePoint(
        {
          vehicle_id: state.vehicleAId,
          heave_m: state.heaveM,
          roll_rad: state.rollRad,
          pitch_rad: state.pitchRad,
          steer_wheel_rad: state.steerWheelRad,
          contact_mode: state.contactMode,
          hardpoints_override: previewHp,
        },
        ctrl.signal,
      );
      if (ctrl.signal.aborted) return;
      set((s) => ({
        solvePointA: resA.result,
        solverTelemetry: {
          ...s.solverTelemetry,
          solve_time_ms: resA.solve_time_ms,
          cache_hit: resA.cache_hit,
          max_residual_m: resA.result.max_residual_m,
        },
      }));
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
    }
  },

  refreshVehicles: async () => {
    const list = await apiClient.listVehicles();
    set({ vehicles: list });
  },

  refreshSolvePoint: async (externalSignal?: AbortSignal) => {
    if (activeSolveController && !externalSignal) {
      activeSolveController.abort();
    }
    const ctrl = externalSignal ? null : new AbortController();
    if (ctrl) activeSolveController = ctrl;
    const signal = externalSignal ?? ctrl?.signal;

    const {
      vehicleAId,
      vehicleBId,
      contactMode,
      heaveM,
      rollRad,
      pitchRad,
      steerWheelRad,
      draftHardpointsA,
      dirtyHardpointCount,
    } = get();

    set((s) => ({
      solverTelemetry: { ...s.solverTelemetry, loading: true, error: null },
    }));

    try {
      const reqA = apiClient.solvePoint(
        {
          vehicle_id: vehicleAId,
          model_level: 'rigid',
          contact_mode: contactMode,
          heave_m: heaveM,
          roll_rad: rollRad,
          pitch_rad: pitchRad,
          steer_wheel_rad: steerWheelRad,
          hardpoints_override: dirtyHardpointCount > 0 ? draftHardpointsA : null,
        },
        signal,
      );

      const reqB = vehicleBId
        ? apiClient.solvePoint(
            {
              vehicle_id: vehicleBId,
              model_level: 'rigid',
              contact_mode: contactMode,
              heave_m: heaveM,
              roll_rad: rollRad,
              pitch_rad: pitchRad,
              steer_wheel_rad: steerWheelRad,
            },
            signal,
          )
        : Promise.resolve(null);

      const [resA, resB] = await Promise.all([reqA, reqB]);
      if (signal?.aborted) return;

      set({
        solvePointA: resA.result,
        solvePointB: resB ? resB.result : null,
        solverTelemetry: {
          solve_time_ms: resA.solve_time_ms,
          cache_hit: resA.cache_hit,
          max_residual_m: resA.max_residual_m,
          loading: false,
          error: null,
        },
      });
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      set((s) => ({
        solverTelemetry: {
          ...s.solverTelemetry,
          loading: false,
          error: (err as Error).message,
        },
      }));
    }
  },

  refreshSweeps: async (explicitMode?: SweepMode) => {
    const mode = explicitMode ?? get().motionMode;
    if (mode === 'telemetry_replay') return;
    const { vehicleAId, vehicleBId, contactMode } = get();

    const buildReq = (vid: string) => {
      if (mode === 'heave_x_steer') {
        return {
          vehicle_id: vid,
          mode: 'heave_x_steer' as const,
          model_level: 'rigid' as const,
          contact_mode: contactMode,
          axis1_min: -0.025,
          axis1_max: 0.025,
          axis1_points: 9,
          axis2_min: -0.4,
          axis2_max: 0.4,
          axis2_points: 9,
        };
      }
      if (mode === 'heave_x_roll') {
        return {
          vehicle_id: vid,
          mode: 'heave_x_roll' as const,
          model_level: 'rigid' as const,
          contact_mode: contactMode,
          axis1_min: -0.025,
          axis1_max: 0.025,
          axis1_points: 9,
          axis2_min: -0.04,
          axis2_max: 0.04,
          axis2_points: 9,
        };
      }
      const ranges: Record<string, [number, number]> = {
        heave: [-0.025, 0.025],
        roll: [-0.04, 0.04],
        pitch: [-0.03, 0.03],
        steer: [-0.5, 0.5],
      };
      const [min_val, max_val] = ranges[mode] ?? [-0.025, 0.025];
      return {
        vehicle_id: vid,
        mode,
        model_level: 'rigid' as const,
        contact_mode: contactMode,
        min_val,
        max_val,
        num_points: 25,
      };
    };

    try {
      const [swA, swB] = await Promise.all([
        apiClient.sweep(buildReq(vehicleAId)),
        vehicleBId ? apiClient.sweep(buildReq(vehicleBId)) : Promise.resolve(null),
      ]);
      set({
        sweepA: swA.result,
        sweepB: swB ? swB.result : null,
      });
    } catch (err) {
      set({ bannerNotice: { kind: 'error', text: `Error en barrido: ${(err as Error).message}` } });
    }
  },

  bootstrap: async () => {
    try {
      const list = await apiClient.listVehicles();
      const preferredA = list.some((v) => v.vehicle_id === 'ter27_4wd')
        ? 'ter27_4wd'
        : list[0]?.vehicle_id || 'ter27_4wd';
      const preferredB = list.some((v) => v.vehicle_id === 'ter26_rwd')
        ? 'ter26_rwd'
        : null;

      set({
        vehicles: list,
        vehicleAId: preferredA,
        vehicleBId: preferredB,
      });

      const [hp, pc, revs, forcesRes, liveSt, metricsCatalog] = await Promise.all([
        apiClient.getHardpoints(preferredA),
        apiClient.getConstraints(preferredA),
        apiClient.listRevisions(preferredA),
        apiClient.forces({ vehicle_id: preferredA }).catch(() => null),
        apiClient.getLiveStatus().catch(() => null),
        apiClient.listTargetMetrics().catch(() => []),
      ]);

      set({
        savedHardpointsA: hp,
        draftHardpointsA: hp,
        dirtyHardpointCount: 0,
        constraintsA: pc,
        revisionsA: revs,
        activeRevisionAId: revs.length ? revs[revs.length - 1].revision_id : null,
        forcesA: forcesRes?.result ?? null,
        liveStatus: liveSt,
        targetMetricsCatalog: metricsCatalog,
      });

      await Promise.all([get().refreshSolvePoint(), get().refreshSweeps()]);
    } catch (err) {
      set({
        bannerNotice: {
          kind: 'error',
          text: `Fallo al inicializar API (${get().mockMode ? 'MOCK' : 'LIVE'}): ${(err as Error).message}`,
        },
      });
    }
  },
}));
