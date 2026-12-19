/**
 * Literal TypeScript contract matching /public/assets/aistudio/openapi_aa03f878.json
 * and Python kinematics_core outputs in mock_snapshot_bundle_3e1d740b.json.
 */

export type Vec3 = [number, number, number];
export type CornerId = 'FL' | 'FR' | 'RL' | 'RR';
export type AxleSideKey = 'front_left' | 'rear_left';

export type VehicleStatus = 'draft' | 'validated' | 'frozen_release';
export type DrivetrainLayout = 'rwd_2wd' | 'awd_4wd' | 'fwd_2wd';
export type TireVariant = 'R20' | 'R25B';
export type Provenance = 'measured' | 'cad_nominal' | 'calibrated' | 'estimated' | 'assumed';
export type FrameId = 'iso_8855' | 'godot_local' | 'sae_j670' | 'optimum_k';
export type SymmetryRule = 'mirror_y' | 'explicit';
export type ActuationTopology =
  | 'pushrod_coilover'
  | 'pullrod_coilover'
  | 'decoupled_heave_roll'
  | 'unspecified';
export type ContactMode = 'wheel_center' | 'rigid_contact_patch' | 'tire_bottom_plane';
export type KinematicsModelLevel = 'rigid' | 'elastokinematic' | 'coupled_dynamic';
export type SweepMode =
  | 'heave'
  | 'roll'
  | 'pitch'
  | 'steer'
  | 'heave_x_roll'
  | 'heave_x_steer'
  | 'telemetry_replay';
export type ToleranceClass = 'cnc' | 'insert' | 'welded';
export type OptimizationJobStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'not_implemented';
export type OptimizationSolverMode =
  | 'pareto_nsga2'
  | 'nlp_ift_ipopt'
  | 'hybrid_pareto_then_ipopt'
  | 'shim_advisor';

export interface HealthResponse {
  status?: string;
  version: string;
  udp_connected: boolean;
  telemetry_source: string;
  active_ws_clients: number;
  godot_udp_port?: number;
  godot_cmd_port?: number;
  grip_profiles: Record<string, unknown>;
}

export interface VehicleManifest {
  schema_version?: string;
  vehicle_id: string;
  display_name: string;
  status: VehicleStatus;
  drivetrain_layout: DrivetrainLayout;
  tire_variant: TireVariant;
  godot_export_enabled?: boolean;
  notes?: string | null;
}

export interface VehicleSummary {
  vehicle_id: string;
  manifest: VehicleManifest;
  sha256: string;
}

export interface VehicleCreateRequest {
  vehicle_id: string;
  source_vehicle_id?: string;
  display_name?: string | null;
  status?: VehicleStatus;
}

export interface VehiclePatchRequest {
  display_name?: string | null;
  status?: VehicleStatus | null;
  godot_export_enabled?: boolean | null;
  notes?: string | null;
}

export interface VehicleDetailResponse {
  vehicle_id: string;
  sha256: string;
  ssot: {
    manifest?: VehicleManifest;
    hardpoints_3d?: Hardpoints3DSchema;
    packaging_constraints?: PackagingConstraintsSchema;
    [key: string]: unknown;
  };
}

export interface Hardpoint3D {
  defined: boolean;
  coords_m: Vec3 | null;
  provenance: Provenance;
  source?: string | null;
}

export const HARDPOINT_FIELD_NAMES = [
  'lca_front',
  'lca_rear',
  'lbj',
  'uca_front',
  'uca_rear',
  'ubj',
  'tie_inner',
  'tie_outer',
  'wheel_center',
  'contact_patch',
  'pushrod_wishbone',
  'pushrod_rocker',
  'rocker_pivot',
  'rocker_axis_p1',
  'damper_rocker',
  'damper_chassis',
  'arb_link_rocker',
  'arb_arm_tip',
  'arb_chassis_piv',
  'heave_rocker_pnt',
  'heave_chassis_pnt',
  'roll_rocker_pnt',
  'roll_chassis_pnt',
] as const;

export type HardpointName = (typeof HARDPOINT_FIELD_NAMES)[number];

export interface AxleHardpoints3D {
  defined: boolean;
  actuation_topology: ActuationTopology;
  pushrod_attachment?: string | null;
  lca_front?: Hardpoint3D | null;
  lca_rear?: Hardpoint3D | null;
  lbj?: Hardpoint3D | null;
  uca_front?: Hardpoint3D | null;
  uca_rear?: Hardpoint3D | null;
  ubj?: Hardpoint3D | null;
  tie_inner?: Hardpoint3D | null;
  tie_outer?: Hardpoint3D | null;
  wheel_center?: Hardpoint3D | null;
  contact_patch?: Hardpoint3D | null;
  pushrod_wishbone?: Hardpoint3D | null;
  pushrod_rocker?: Hardpoint3D | null;
  rocker_pivot?: Hardpoint3D | null;
  rocker_axis_p1?: Hardpoint3D | null;
  damper_rocker?: Hardpoint3D | null;
  damper_chassis?: Hardpoint3D | null;
  arb_link_rocker?: Hardpoint3D | null;
  arb_arm_tip?: Hardpoint3D | null;
  arb_chassis_piv?: Hardpoint3D | null;
  heave_rocker_pnt?: Hardpoint3D | null;
  heave_chassis_pnt?: Hardpoint3D | null;
  roll_rocker_pnt?: Hardpoint3D | null;
  roll_chassis_pnt?: Hardpoint3D | null;
  right_overrides_m?: Record<string, Vec3>;
}

export interface Hardpoints3DSchema {
  schema_version?: string;
  frame?: FrameId;
  origin_description?: string;
  units?: string;
  symmetry_rule?: SymmetryRule;
  wheelbase_m: number;
  track_front_m: number;
  track_rear_m: number;
  nominal_wheel_radius_m: number;
  front_left: AxleHardpoints3D;
  rear_left: AxleHardpoints3D;
  notes?: string | null;
}

export interface HalfspacePolytopeConstraint {
  id: string;
  hardpoint: string;
  A: number[][];
  b: number[];
  provenance?: Provenance;
  notes?: string | null;
}

export interface CylinderEnvelopeConstraint {
  id: string;
  target: string;
  axis_origin_m: Vec3;
  axis_dir: Vec3;
  radius_min_m: number;
  radius_max_m: number;
  radius_end_m?: number | null;
  axial_min_m: number;
  axial_max_m: number;
  keep_inside: boolean;
  provenance?: Provenance;
}

export interface SphereKeepoutConstraint {
  id: string;
  target: string;
  center_m: Vec3;
  radius_m: number;
  provenance?: Provenance;
}

export interface SdfMeshRef {
  defined: boolean;
  mesh_path?: string | null;
  sdf_grid_path?: string | null;
  provenance?: Provenance;
}

export interface SegmentClearanceConstraint {
  id: string;
  link_a: [string, string];
  link_b: [string, string];
  radius_a_m: number;
  radius_b_m: number;
  min_clearance_m: number;
  provenance?: Provenance;
}

export interface BallJointConeConstraint {
  id: string;
  joint_hardpoint: string;
  clevis_nominal_dir: Vec3;
  max_angle_deg: number;
  provenance?: Provenance;
}

export interface SymmetryLinkConstraint {
  id: string;
  hardpoints: string[];
  plane?: string;
  provenance?: Provenance;
}

export interface CoplanarityGroupConstraint {
  id: string;
  hardpoints: string[];
  tolerance_m?: number;
  provenance?: Provenance;
}

export interface ManufacturingToleranceSpec {
  hardpoint: string;
  sigma_xyz_m: Vec3;
  tolerance_class?: ToleranceClass;
  provenance?: Provenance;
}

export interface PackagingConstraintsSchema {
  schema_version?: string;
  defined: boolean;
  halfspace_polytopes: HalfspacePolytopeConstraint[];
  cylinder_envelopes: CylinderEnvelopeConstraint[];
  sphere_keepouts: SphereKeepoutConstraint[];
  sdf_mesh_ref?: SdfMeshRef;
  segment_clearances: SegmentClearanceConstraint[];
  ball_joint_cones: BallJointConeConstraint[];
  symmetry_links: SymmetryLinkConstraint[];
  coplanarity_groups: CoplanarityGroupConstraint[];
  manufacturing_tolerances: ManufacturingToleranceSpec[];
  notes?: string | null;
}

export interface VehicleRevisionCreate {
  author?: string;
  label: string;
  notes?: string | null;
}

export interface VehicleRevisionRecord {
  revision_id: string;
  parent_revision_id?: string | null;
  created_at_iso: string;
  author: string;
  label: string;
  notes?: string | null;
  sha256: string;
  status: string;
  summary_kpis?: Record<string, number | string>;
  payload_files?: Record<string, unknown>;
}

export interface HardpointDelta {
  axle: string;
  hardpoint: string;
  coords_a_m?: Vec3 | null;
  coords_b_m?: Vec3 | null;
  delta_mm?: Vec3 | null;
  norm_delta_mm?: number | null;
}

export interface RevisionDiffResponse {
  vehicle_id: string;
  rev_a: string;
  rev_b: string;
  hardpoint_deltas: HardpointDelta[];
  changed_fields: Record<string, { a: unknown; b: unknown }>;
}

export interface SetupEntry {
  setup_id: string;
  data: Record<string, unknown>;
}

export interface SetupCreateRequest {
  setup_id: string;
  data: Record<string, unknown>;
}

/* ==================== KINEMATICS ==================== */

export interface KinematicsPointRequest {
  vehicle_id: string;
  model_level?: KinematicsModelLevel;
  contact_mode?: ContactMode;
  heave_m?: number;
  roll_rad?: number;
  pitch_rad?: number;
  steer_wheel_rad?: number;
  hardpoints_override?: Hardpoints3DSchema | null;
  tire_forces_n?: Record<string, Vec3> | null;
  tire_moments_nm?: Record<string, Vec3> | null;
}

export interface Sweep1DRequest {
  vehicle_id: string;
  mode: SweepMode;
  model_level?: KinematicsModelLevel;
  contact_mode?: ContactMode;
  hardpoints_override?: Hardpoints3DSchema | null;
  min_val: number;
  max_val: number;
  num_points?: number;
}

export interface Sweep2DRequest {
  vehicle_id: string;
  mode: 'heave_x_roll' | 'heave_x_steer';
  model_level?: KinematicsModelLevel;
  contact_mode?: ContactMode;
  hardpoints_override?: Hardpoints3DSchema | null;
  axis1_min: number;
  axis1_max: number;
  axis1_points?: number;
  axis2_min: number;
  axis2_max: number;
  axis2_points?: number;
}

export interface TelemetryReplayRequest {
  vehicle_id: string;
  telemetry_source_id?: string;
  model_level?: KinematicsModelLevel;
  heave_samples_m?: Record<CornerId, number[]> | null;
  steer_wheel_samples_rad?: number[] | null;
  max_samples?: number | null;
}

export interface SensitivityRequest {
  vehicle_id: string;
  target_kpi?: string;
  axle?: 'front' | 'rear';
  perturbation_m?: number;
}

export interface MonteCarloRequest {
  vehicle_id: string;
  num_samples?: number;
  sigma_hardpoint_m?: number;
  axle?: 'front' | 'rear';
  seed?: number;
}

export interface CornerKinematicsState {
  corner: CornerId;
  wheel_travel_m: number;
  steer_rack_m: number;
  camber_rad: number;
  toe_rad: number;
  wheel_center_m: Vec3;
  contact_patch_m: Vec3;
  lbj_m: Vec3;
  ubj_m: Vec3;
  tie_outer_m: Vec3;
  pushrod_wishbone_m: Vec3 | null;
  pushrod_rocker_m: Vec3 | null;
  rocker_angle_rad: number;
  spring_stroke_m: number;
  heave_stroke_m: number | null;
  roll_stroke_m: number | null;
  wheel_axis_dir: Vec3;
  kingpin_axis_dir: Vec3;
  lca_front_m: Vec3;
  lca_rear_m: Vec3;
  uca_front_m: Vec3;
  uca_rear_m: Vec3;
  tie_inner_m: Vec3;
  rocker_pivot_m: Vec3 | null;
  rocker_axis_p1_m: Vec3 | null;
  damper_rocker_m: Vec3 | null;
  damper_chassis_m: Vec3 | null;
  arb_link_rocker_m: Vec3 | null;
  arb_arm_tip_m: Vec3 | null;
  arb_chassis_piv_m: Vec3 | null;
  heave_rocker_pnt_m?: Vec3 | null;
  heave_chassis_pnt_m?: Vec3 | null;
  roll_rocker_pnt_m?: Vec3 | null;
  roll_chassis_pnt_m?: Vec3 | null;
  closure_residual_m: number;
  converged: boolean;
  sigma_min: number;
  kappa_j: number;
  reason?: string | null;
  // Optional solver-supplied geometric KPIs
  caster_rad?: number;
  kpi_rad?: number;
  scrub_radius_m?: number;
  mechanical_trail_m?: number;
  mr_spring?: number;
  mr_heave?: number;
  mr_arb?: number;
  anti_dive_pct?: number;
  anti_squat_pct?: number;
  ic_m?: Vec3 | null;
  svsa_ic_m?: Vec3 | null;
}

export interface AuxiliaryGeometry {
  frame: string;
  contact_mode: ContactMode;
  wheelbase_m: number;
  track_front_m: number;
  track_rear_m: number;
  roll_center_front_m?: Vec3;
  roll_center_rear_m?: Vec3;
  rc_front_m?: Vec3;
  rc_rear_m?: Vec3;
  ic_front_m?: Vec3;
  ic_rear_m?: Vec3;
  h_rc_front_m?: number;
  h_rc_rear_m?: number;
  y_rc_front_m?: number;
  y_rc_rear_m?: number;
  ackermann_pct?: number | null;
  anti_dive_front_pct?: number;
  anti_lift_front_pct?: number;
  anti_squat_rear_pct?: number;
  svsa_front?: Record<string, unknown>;
  svsa_rear?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface SolvePointResult {
  vehicle_id: string;
  model_level: string;
  state: {
    heave_m: number;
    roll_rad: number;
    pitch_rad: number;
    steer_wheel_rad: number;
    corners: Record<CornerId, CornerKinematicsState>;
    auxiliary_geometry: AuxiliaryGeometry;
  };
  converged: boolean;
  iterations: number;
  max_residual_m: number;
  synthetic_preview?: boolean;
}

export interface SweepResult {
  vehicle_id: string;
  mode: SweepMode;
  model_level: string;
  axes: Record<string, number[]>;
  channels: Record<string, Array<number | boolean>>;
  converged_all: boolean;
  max_residual_m: number;
}

export interface CornerForceResult {
  vehicle_id: string;
  corner: CornerId;
  axial_forces_n: Record<string, number>;
  unit_vectors: Record<string, Vec3>;
  spring_force_n: number;
  heave_force_n?: number | null;
  rocker_reaction_n: Vec3;
  rocker_moment_nm: Vec3;
  equilibrium_residual: number;
  condition_number_kappa: number;
}

export interface SensitivityResult {
  vehicle_id: string;
  target_kpi: string;
  jacobian_by_hardpoint: Record<string, Vec3>;
  ranked_hardpoints: string[];
}

export interface MonteCarloResult {
  vehicle_id: string;
  num_samples: number;
  convergence_rate: number;
  kpi_mean: Record<string, number>;
  kpi_std: Record<string, number>;
  kpi_p05: Record<string, number>;
  kpi_p50: Record<string, number>;
  kpi_p95: Record<string, number>;
  samples_by_kpi?: Record<string, number[]>;
}

export interface KinematicsEndpointResponse<T = unknown> {
  vehicle_id: string;
  model_level: string;
  schema_version: string;
  cache_hit: boolean;
  solve_time_ms: number;
  max_residual_m: number;
  result: T;
}

/* ==================== OPTIMIZATIONS ==================== */

export interface DesignVariableSpec {
  axle?: string;
  hardpoint: string;
  axis: 'x' | 'y' | 'z';
  lower_bound_m: number;
  upper_bound_m: number;
  symmetry_mirror_y?: boolean;
}

export interface ObjectiveSpec {
  metric: string;
  direction?: 'minimize' | 'maximize' | 'target';
  weight?: number;
  target?: number | null;
}

export interface ConstraintSpec {
  name: string;
  kind?: string;
  lower?: number | null;
  upper?: number | null;
}

export interface OptimizationSolverConfig {
  mode?: OptimizationSolverMode;
  poses_grid?: Record<string, unknown>;
  seed?: number;
  robustness_k_sigma?: number;
  max_iters?: number;
  use_telemetry_occupancy_weights?: boolean;
}

export interface ActiveConstraintStatus {
  name: string;
  value: number;
  limit: number;
  lambda_value?: number;
  is_active?: boolean;
}

export interface OptimizationCandidate {
  candidate_id: string;
  variables: Record<string, number>;
  kpis: Record<string, number>;
  objectives: Record<string, number>;
  feasible: boolean;
  active_constraints?: ActiveConstraintStatus[];
  pareto_rank?: number;
  synthetic_preview?: boolean;
}

export interface OptimizationJobCreate {
  vehicle_id: string;
  label?: string;
  tags?: string[];
  design_variables: DesignVariableSpec[];
  objectives: ObjectiveSpec[];
  constraints?: ConstraintSpec[];
  solver_config?: OptimizationSolverConfig;
}

export interface OptimizationJobRecord {
  job_id: string;
  vehicle_id: string;
  label: string;
  tags?: string[];
  status: OptimizationJobStatus;
  created_at_iso: string;
  updated_at_iso: string;
  progress_pct?: number;
  message?: string | null;
  mode?: string | null;
  seed?: number | null;
  current_generation?: number;
  error_detail?: string | null;
  started_at_iso?: string | null;
  finished_at_iso?: string | null;
  best_summary?: Record<string, unknown>;
  undefined_packaging_constraints?: string[];
  synthetic_preview?: boolean;
  request: OptimizationJobCreate;
  candidates: OptimizationCandidate[];
}

export interface PromoteCandidateRequest {
  candidate_id: string;
  create_revision?: boolean;
}

/* ==================== EXPORT ==================== */

export interface ExportPromoteRequest {
  vehicle_id: string;
  dry_run?: boolean;
  allow_draft?: boolean;
}

export interface ExportPromoteResponse {
  vehicle_id: string;
  dry_run: boolean;
  applied: boolean;
  target_dir: string;
  files: string[];
  manifest: Record<string, unknown>;
}

/* ==================== LIVE TELEMETRY ==================== */

export interface LiveSessionStatus {
  listening: boolean;
  connected: boolean;
  bind_host: string;
  bind_port: number;
  packets_received: number;
  packets_dropped: number;
  last_packet_age_s?: number | null;
  effective_hz?: number;
  active_vehicle_id?: string | null;
  active_setup_name?: string | null;
  export_sha256?: string | null;
  active_track?: string | null;
  current_lap?: number;
  recording_enabled?: boolean;
  recording_path?: string | null;
}

export interface LiveTelemetryPacket {
  schema_version?: number;
  t_sim_s?: number;
  seq?: number;
  vehicle_id?: string;
  setup_name?: string;
  export_sha256?: string | null;
  track_name?: string;
  drive_mode?: string;
  lap_number?: number;
  lap_time_s?: number;
  dist_m?: number;
  pos_ros?: [number, number] | number[];
  yaw_rad?: number;
  cones_hit?: number;
  vx?: number;
  vy?: number;
  wz?: number;
  ax?: number;
  ay?: number;
  az?: number;
  roll_rad?: number;
  pitch_rad?: number;
  throttle?: number;
  brake?: number;
  steer_rad?: number;
  delta_z_m?: number[];
  wheel_steer_rad?: number[];
  camber_rad?: number[];
  fz_n?: number[];
  fx_n?: number[];
  fy_n?: number[];
  mz_nm?: number[];
  kappa?: number[];
  alpha_rad?: number[];
  omega_rads?: number[];
  t_tire_c?: number[];
  t_disc_c?: number[];
  t_drive_nm?: number[];
  t_regen_nm?: number[];
  t_mech_nm?: number[];
  z_front_m?: number;
  z_rear_m?: number;
  front_stalled?: boolean;
  p_dc_kw?: number;
  v_dc_v?: number;
  soc?: number;
  mz_req_nm?: number;
  wz_ref_rads?: number;
  tc_active?: boolean;
  abs_active?: boolean;
  mu_hat?: number;
  synthetic_preview?: boolean;
}

export interface LapSummary {
  lap_number: number;
  lap_time_s: number;
  sample_count: number;
  distance_m: number;
  v_max_ms: number;
  peak_ay_g: number;
  peak_brake_g: number;
  energy_kwh: number;
  diffuser_stall_pct: number;
  front_sat_pct: number;
  rear_sat_pct: number;
  cones_hit: number;
  best_lap?: boolean;
  synthetic_preview?: boolean;
}

export interface LapData {
  summary: LapSummary;
  dist_m: number[];
  t_s: number[];
  vx_ms: number[];
  ay_g: number[];
  ax_g?: number[];
  steer_rad?: number[];
  throttle?: number[];
  brake?: number[];
  pos_x: number[];
  pos_y: number[];
  delta_z_m?: number[][];
}

export interface LapCompareResponse {
  lap_a: number;
  lap_b: number;
  dist_m: number[];
  delta_t_s: number[];
  vx_a_ms: number[];
  vx_b_ms: number[];
  ay_a_g: number[];
  ay_b_g: number[];
}

export interface LiveRecordingRequest {
  enabled: boolean;
  label?: string | null;
}

export type LiveWsMessage =
  | { type: 'frame'; data: LiveTelemetryPacket }
  | { type: 'lap_completed'; data: LapSummary };

/* ==================== TARGET SOLVER (INVERSE KINEMATICS) ==================== */

export type TargetMetricKind = 'kpi' | 'geometry' | 'plucker';

export interface TargetMetricMetadata {
  metric: string;
  kind: TargetMetricKind;
  unit: string;
  description: string;
  typical_range?: [number, number] | null;
  requires_pose_context?: boolean;
  requires_reference_geometry?: boolean;
  external_params?: string[];
}

export type ReferenceGeometryType = 'plane' | 'line' | 'cylinder';

export interface ReferenceGeometry {
  id: string;
  label?: string | null;
  type: ReferenceGeometryType;
  definition: Record<string, unknown>;
  provenance?: Provenance;
}

export type PlaneDefinitionMode = 'point_normal' | 'three_points' | 'equation';

export interface ReferenceGeometryUiItem extends ReferenceGeometry {
  enabled: boolean;
  visible: boolean;
  planeMode?: PlaneDefinitionMode;
}

export type TargetCornerScope = 'FL' | 'FR' | 'RL' | 'RR' | 'front_axle' | 'rear_axle';

export type ConditionOperator = '==' | '<=' | '>=' | 'between';

export interface PoseContext {
  heave_m?: number;
  roll_rad?: number;
  pitch_rad?: number;
  steer_rad?: number;
  contact_mode?: ContactMode;
  ext_force_n?: Vec3 | null;
  ext_moment_nm?: Vec3 | null;
}

export interface ConditionSpec {
  id: string;
  label?: string | null;
  kind: TargetMetricKind;
  metric: string;
  corner?: TargetCornerScope | null;
  hardpoints_involved?: string[];
  operator?: ConditionOperator;
  target?: number | [number, number];
  scale?: number | null;
  hard?: boolean;
  weight?: number;
  pose_context?: PoseContext;
  reference_id?: string | null;
  params?: Record<string, unknown>;
}

export type AxisName = 'x' | 'y' | 'z';

export interface FreeVariableSpec {
  corner?: TargetCornerScope;
  hardpoint: string;
  axes?: AxisName[];
  symmetry_mirror_y?: boolean;
  bounds_mm?: Partial<Record<AxisName, [number, number]>>;
  step_weight?: number;
  fixed_manifold?: 'plane' | 'line' | null;
  manifold_ref_id?: string | null;
}

export type TargetSolverMode =
  | 'min_perturbation'
  | 'best_compromise_lsq'
  | 'feasibility_restoration';

export interface TargetSolveRequest {
  vehicle_id: string;
  hardpoints_override?: Hardpoints3DSchema | null;
  free_variables: FreeVariableSpec[];
  conditions: ConditionSpec[];
  mode?: TargetSolverMode;
  multi_start?: number;
  max_iters?: number;
  tol?: number;
  reference_geometries?: ReferenceGeometry[];
  trace_iso_curve?: boolean;
  iso_curve_points?: number;
  compute_sensitivity?: boolean;
}

export interface TargetConditionResult {
  id: string;
  label?: string | null;
  metric: string;
  operator: ConditionOperator | string;
  actual: number;
  target: number | [number, number];
  residual: number;
  normalized_residual: number;
  slack: number;
  lagrange_multiplier: number;
  active: boolean;
  passed: boolean;
}

export interface TargetSolveResponse {
  vehicle_id: string;
  converged: boolean;
  feasible: boolean;
  dof_free: number;
  num_equalities: number;
  dof_surplus: number;
  rank_status: string;
  solve_time_ms: number;
  iterations: number;
  solver_backend: string;
  min_upright_sigma_min?: number | null;
  original_hardpoints_m: Record<string, Vec3>;
  solved_hardpoints_m: Record<string, Vec3>;
  deltas_mm: Record<string, Vec3>;
  condition_results: TargetConditionResult[];
  conflict_diagnosis: Array<string | Record<string, unknown>>;
  sensitivity_dp_dtarget: Record<string, Record<string, number>>;
  iso_curve_points: Array<Record<string, Vec3>>;
  updated_kpis: {
    before: Record<string, number>;
    after: Record<string, number>;
  };
}

export type TargetPresetKey = 'anti_dive_on_plane' | 'anti_dive_iso_curve';

/* ==================== MOCK BUNDLE ==================== */

export interface MockVehicleBundleEntry {
  vehicle_id: string;
  sha256: string;
  manifest: VehicleManifest;
  hardpoints_3d: Hardpoints3DSchema;
  packaging_constraints: PackagingConstraintsSchema;
  sample_revision?: VehicleRevisionRecord;
}

export interface MockVehicleKinematics {
  solve_point_static: SolvePointResult;
  solve_point_cornering: SolvePointResult;
  sweep_heave: SweepResult;
  sweep_roll: SweepResult;
  sweep_steer: SweepResult;
  sweep_heave_x_steer_9x9: SweepResult;
  forces_1p5g_cornering: CornerForceResult[];
  forces_1p2g_braking: CornerForceResult[];
  sensitivity_bump_steer: SensitivityResult;
  montecarlo_300: MonteCarloResult;
}

export interface MockSnapshotBundle {
  schema_version: string;
  generated_at_utc: string;
  vehicles: Record<string, MockVehicleBundleEntry>;
  kinematics: Record<string, MockVehicleKinematics>;
  optimization_jobs_preview: OptimizationJobRecord[];
  target_metrics_catalog?: TargetMetricMetadata[];
  target_solver_samples?: Record<string, TargetSolveResponse>;
  live_sample: {
    synthetic_preview: boolean;
    status: LiveSessionStatus;
    laps: LapData[];
    lap_compare: LapCompareResponse;
    latest: LiveTelemetryPacket;
  };
}

export type WorkspaceId =
  | 'kinematics'
  | 'sweeps'
  | 'loads'
  | 'garage'
  | 'optimizer'
  | 'export'
  | 'live';
