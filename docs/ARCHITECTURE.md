# `ter-vd-lab` Architecture

## Separation of Concerns

1. **SSOT (`vehicles/<vehicle_id>/`)**: Single Source of Truth for vehicle parameters, 3D hardpoints, compliance, and setups. Draft vehicles (`status: "draft"`) remain isolated from Driverless.
2. **Pure Math & Contracts (`kinematics_core/`)**: Zero web or Godot dependencies. Holds coordinate frame transforms, Pydantic v2 schemas, SSOT loaders, and Phase 1 solver/sweep/Plücker/B-spline contracts.
3. **Correlation & Dynamics (`vd_correlation_lab/`)**: 14-DOF vehicle models, Pacejka MF6.2 + PINN tires, Torque Vectoring, CasADi OCP/LTS, and trackside correlation tools.
4. **Backend (`api/`)**: Versioned FastAPI (`/api/v1/...`) serving SSOT data, SHA-256 cached results, correlation endpoints, and controlled export previews.
5. **Frontend (`frontend/`)**: React + TypeScript + Vite + Three.js running in native Windows GPU browser. **Strict rule:** zero physical or kinematic math in React/Three.js; frontend only renders coordinates, vectors, and metrics returned by Python.
6. **Controlled Bridge (`scripts/export_to_godot.py`)**: The only authorized path publishing validated vehicles to `../vehicle-dynamics/src/mirena_sim/Scenes/Vehicle/Config/vehicles/<vehicle_id>/`.
