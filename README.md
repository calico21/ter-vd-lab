# `ter-vd-lab` — Vehicle Dynamics & 3D Kinematics R&D Workbench

Independent R&D repository for Tecnun eRacing (`TeR26`, `TeR27`, and future vehicle concepts).

## Architecture

- `vehicles/` — **Single Source of Truth (SSOT)** for vehicle parameters, 3D hardpoints, compliance, and setups.
- `kinematics_core/` — Pure Python 3D kinematics, coordinate frame transforms (ISO 8855 / Godot / SAE J670 / OptimumKinematics), Pydantic v2 SSOT schemas, and Phase 1 solver/sweep/Plücker/B-spline contracts.
- `vd_correlation_lab/` — 14-DOF vehicle models, Pacejka MF6.2 + PINN tire models, Torque Vectoring, CasADi OCP/LTS, and trackside correlation tools.
- `api/` — Versioned FastAPI backend (`/api/v1/...`) with deterministic SHA-256 caching.
- `frontend/` — React + TypeScript + Vite + Three.js technical workbench (MoTeC i2 dark aesthetic).
- `scripts/export_to_godot.py` — Controlled bridge publishing validated vehicles to `../vehicle-dynamics`.

## Quick Commands

```bash
# Validate all SSOT vehicles
python3 scripts/validate_vehicle_ssot.py

# Dry-run export to Godot
python3 scripts/export_to_godot.py --vehicle ter26_rwd --dry-run

# Run infrastructure tests
pytest tests/ -q

# Start dev servers (API + Frontend)
./scripts/dev.sh
```
