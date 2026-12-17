# Vehicle SSOT Schemas (`kinematics_core/schemas/`)

Every vehicle under `vehicles/<vehicle_id>/` must provide:

1. `manifest.json` — `schema_version`, `vehicle_id`, `display_name`, `status` (`draft` | `validated` | `frozen_release`), `drivetrain_layout`, `tire_variant` (`R20` | `R25B`), `godot_export_enabled`.
2. `hardpoints_3d.json` — 3D coordinates in ISO 8855 meters with explicit `provenance` (`measured`, `cad_nominal`, `calibrated`, `estimated`, `assumed`) and `defined: true|false`.
3. `vehicle.json` — Mass, sprung/unsprung mass, wheelbase, tracks, CG height, inertia tensor.
4. `suspension.json` — Spring/ARB/damper rates, motion ratios, kinematic LUTs.
5. `steering.json` — Max steer angle, steering ratio, Ackermann factor, steering compliance.
6. `tires.json` — Radius, inertia, Pacejka/PINN flags, and strict `tire_compound` (`R20` or `R25B`, must match `manifest.json`).
7. `brakes.json` — Brake bias and hydraulic/thermal parameters.
8. `powertrain.json` — Motor/inverter/differential parameters.
9. `aero.json` — Lift/drag/aero balance parameters.
10. `compliance.json` — 6×6 corner compliance matrices with explicit `mode` (`rigid_only` default vs `elastokinematic`).
11. `sensor_calibration.json` — Sensor hygiene / EKF calibration metadata.
