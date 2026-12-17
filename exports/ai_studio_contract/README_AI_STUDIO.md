# Google AI Studio Contract Bundle

- `openapi.json`: Full FastAPI OpenAPI 3.1 contract (`/api/v1/...`).
- `mock_snapshot_bundle.json`: Real `kinematics_core` solver outputs for `ter26_rwd` and `ter27_4wd` (optimization Pareto candidates marked `synthetic_preview: true`).

## Environment Variables
- `VITE_USE_MOCK=true` (preview with `mock_snapshot_bundle.json` inside AI Studio)
- `VITE_API_BASE_URL=http://localhost:8000` (live FastAPI backend)

## Integration Rule
- Zero physical or kinematic math in TypeScript/React/Three.js: render only coordinates, vectors, and KPIs returned by Python.
- Export generated UI from AI Studio into `ter-vd-lab/frontend/src/`.
