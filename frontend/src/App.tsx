import React, { useEffect, useState } from "react";
import { v1Api } from "./api/client";
import { CorrelationPanel } from "./features/correlation/CorrelationPanel";
import { ExportGodotPanel } from "./features/export/ExportGodotPanel";
import { Kinematics3DShell } from "./features/kinematics3d/Kinematics3DShell";
import { LoadsShell } from "./features/loads/LoadsShell";
import { PlotsShell } from "./features/plots/PlotsShell";
import { VehiclesPanel } from "./features/vehicles/VehiclesPanel";
import { WorkbenchLayout } from "./layouts/WorkbenchLayout";
import { DEFAULT_WORKBENCH_STATE, type WorkbenchTab } from "./store/workbenchStore";
import type { VehicleDetailResponse } from "./types/kinematics";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>(DEFAULT_WORKBENCH_STATE.activeTab);
  const [selectedVehicleId, setSelectedVehicleId] = useState<string>(
    DEFAULT_WORKBENCH_STATE.selectedVehicleId
  );
  const [vehicleIds, setVehicleIds] = useState<string[]>(["ter26_rwd", "ter27_4wd"]);
  const [vehicleDetail, setVehicleDetail] = useState<VehicleDetailResponse | null>(null);
  const [vehicleError, setVehicleError] = useState<string | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean>(false);

  useEffect(() => {
    v1Api
      .health()
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));

    v1Api
      .listVehicles()
      .then((list) => {
        if (list.length > 0) {
          setVehicleIds(list.map((v) => v.vehicle_id));
        }
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    setVehicleError(null);
    v1Api
      .getVehicle(selectedVehicleId)
      .then(setVehicleDetail)
      .catch((err) => {
        setVehicleDetail(null);
        setVehicleError(err instanceof Error ? err.message : String(err));
      });
  }, [selectedVehicleId]);

  return (
    <WorkbenchLayout
      activeTab={activeTab}
      onTabChange={setActiveTab}
      selectedVehicleId={selectedVehicleId}
      vehicleIds={vehicleIds}
      onVehicleChange={setSelectedVehicleId}
      apiOnline={apiOnline}
    >
      {activeTab === "vehicles" && <VehiclesPanel vehicle={vehicleDetail} error={vehicleError} />}
      {activeTab === "kinematics3d" && <Kinematics3DShell vehicleId={selectedVehicleId} />}
      {activeTab === "plots" && <PlotsShell vehicleId={selectedVehicleId} />}
      {activeTab === "loads" && <LoadsShell vehicleId={selectedVehicleId} />}
      {activeTab === "correlation" && <CorrelationPanel vehicleId={selectedVehicleId} />}
      {activeTab === "export" && <ExportGodotPanel vehicleId={selectedVehicleId} />}
    </WorkbenchLayout>
  );
};

export default App;
