export type VehicleStatus = "draft" | "validated" | "frozen_release";
export type DrivetrainLayout = "rwd_2wd" | "awd_4wd" | "fwd_2wd";
export type TireVariant = "R20" | "R25B";

export interface VehicleManifest {
  schema_version: string;
  vehicle_id: string;
  display_name: string;
  status: VehicleStatus;
  drivetrain_layout: DrivetrainLayout;
  tire_variant: TireVariant;
  godot_export_enabled: boolean;
  notes?: string | null;
}

export interface VehicleSummary {
  vehicle_id: string;
  manifest: VehicleManifest;
  sha256: string;
}

export interface VehicleDetailResponse {
  vehicle_id: string;
  sha256: string;
  ssot: Record<string, unknown>;
}

export interface ExportPromoteResponse {
  vehicle_id: string;
  dry_run: boolean;
  applied: boolean;
  target_dir: string;
  files: string[];
  manifest: {
    schema_version: string;
    vehicle_id: string;
    source_status: string;
    source_git_commit: string;
    exported_at_utc: string;
    dry_run: boolean;
    files: Record<string, { sha256: string; bytes: number }>;
  };
}

export interface Phase1NotImplementedError {
  status: "not_implemented";
  phase: "phase_1_pending";
  endpoint: string;
  message: string;
}
