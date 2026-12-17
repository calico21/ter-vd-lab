export type WorkbenchTab =
  | "vehicles"
  | "kinematics3d"
  | "plots"
  | "loads"
  | "correlation"
  | "export";

export interface WorkbenchState {
  activeTab: WorkbenchTab;
  selectedVehicleId: string;
}

export const DEFAULT_WORKBENCH_STATE: WorkbenchState = {
  activeTab: "vehicles",
  selectedVehicleId: "ter27_4wd",
};
