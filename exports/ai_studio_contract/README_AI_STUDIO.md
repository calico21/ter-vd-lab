# Google AI Studio Contract Bundle

- `openapi.json`: Full FastAPI OpenAPI 3.1 contract (`/api/v1/...`, including `/api/v1/live/...`).
- `mock_snapshot_bundle.json`: Real `kinematics_core` solver outputs for `ter26_rwd` and `ter27_4wd`; optimization Pareto candidates and `live_sample` laps carry `"synthetic_preview": true`.

## Environment Variables & Windows <-> WSL2 Networking
- `VITE_USE_MOCK=true` (preview offline with `mock_snapshot_bundle.json`)
- `VITE_API_BASE_URL=http://localhost:8000` (REST API)
- `VITE_WS_URL=ws://localhost:8000/api/v1/live/ws` (WebSocket stream; Vite proxy forwards `/api` with `ws: true`)

## WebSocket `/api/v1/live/ws` Message Format
- `{"type": "frame", "data": LiveTelemetryPacket}` (30-60 Hz throttled)
- `{"type": "lap_completed", "data": LapSummary}`

## Integration Rule
- Zero physical or kinematic math in TypeScript/React/Three.js.
