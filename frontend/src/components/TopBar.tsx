import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { useLabStore } from '../store/useLabStore.ts';
import type { ContactMode, WorkspaceId } from '../types/api.ts';
import { PreviewTag } from './NoticeBanner.tsx';

const WORKSPACES: Array<{
  id: WorkspaceId;
  num: string;
  label: string;
}> = [
  { id: 'kinematics', num: '01', label: 'Cinemática 3D' },
  { id: 'sweeps', num: '02', label: 'Barridos y Gráficas' },
  { id: 'loads', num: '03', label: 'Cargas y Robustez' },
  { id: 'garage', num: '04', label: 'Garaje y Revisiones' },
  { id: 'optimizer', num: '05', label: 'Packaging y Optimizador' },
  { id: 'export', num: '06', label: 'Exportar Godot' },
  { id: 'live', num: '07', label: 'Live Sim y Vueltas' },
];

const STATUS_META: Record<string, { label: string; dot: string; text: string }> = {
  draft: { label: 'DRAFT', dot: 'bg-[var(--warn)]', text: 'text-[var(--warn)]' },
  validated: { label: 'VALIDATED', dot: 'bg-[var(--ok)]', text: 'text-[var(--ok)]' },
  frozen_release: {
    label: 'FROZEN',
    dot: 'bg-[var(--accent-gold)]',
    text: 'text-[var(--accent-gold-bright)]',
  },
};

export const TopBar: React.FC = () => {
  const {
    workspace,
    setWorkspace,
    vehicles,
    vehicleAId,
    vehicleBId,
    setVehicleA,
    setVehicleB,
    revisionsA,
    activeRevisionAId,
    setActiveRevisionA,
    contactMode,
    setContactMode,
    mockMode,
    toggleMockMode,
    solverTelemetry,
    liveStatus,
  } = useLabStore();

  const vehicleA = vehicles.find((v) => v.vehicle_id === vehicleAId);
  const vehicleB = vehicles.find((v) => v.vehicle_id === vehicleBId);
  const tireMismatch =
    Boolean(vehicleA && vehicleB) &&
    vehicleA!.manifest.tire_variant !== vehicleB!.manifest.tire_variant;

  const statusKey = vehicleA?.manifest.status ?? 'draft';
  const statusMeta = STATUS_META[statusKey] ?? STATUS_META.draft;
  const liveConnected = Boolean(liveStatus?.connected);

  return (
    <header className="shrink-0 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)] select-none">
      {/* Row 1: 40px Global Engineering Context Bar */}
      <div className="flex items-center justify-between gap-3 px-3 h-10 border-b border-[var(--line-hairline)] overflow-x-auto">
        {/* Left: Official Brand Lockup + Mode Indicator */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="flex items-center gap-2 pr-3 border-r border-[var(--line-hairline)]">
            <img
              src="/ter-logo.svg"
              alt="Tecnun eRacing"
              className="h-[22px] w-auto shrink-0 block"
            />
            <div className="flex items-baseline gap-2">
              <span className="text-[12px] font-semibold uppercase tracking-[0.04em] text-[var(--text-primary)] leading-none">
                TeR-KINEMATICS
              </span>
              <span className="hidden 2xl:inline text-[9px] font-mono-tabular uppercase tracking-[0.08em] text-[var(--text-muted)] leading-none">
                TECNUN eRACING · VD LAB
              </span>
            </div>
            {mockMode && (
              <span className="ml-1">
                <PreviewTag kind="mock" />
              </span>
            )}
          </div>

          {/* Flat Inline Selectors separated by crisp hairlines */}
          <div className="flex items-center gap-2.5 text-[10px]">
            {/* Vehicle A */}
            <label className="flex items-center gap-1">
              <span className="font-mono-tabular font-semibold text-[var(--accent-gold)]">A:</span>
              <select
                aria-label="Vehículo A"
                value={vehicleAId}
                onChange={(e) => void setVehicleA(e.target.value)}
                className="vd-select-inline text-[11px]"
              >
                {vehicles.map((v) => (
                  <option key={v.vehicle_id} value={v.vehicle_id}>
                    {v.vehicle_id} · {v.manifest.tire_variant}
                  </option>
                ))}
              </select>
            </label>

            {/* Minimalist Status Dot */}
            {vehicleA && (
              <span
                className={`inline-flex items-center gap-1.5 font-mono-tabular text-[9px] tracking-[0.06em] ${statusMeta.text}`}
                title={`Estado SSOT: ${vehicleA.manifest.status}`}
              >
                <span className={`vd-dot ${statusMeta.dot}`} />
                {statusMeta.label}
              </span>
            )}

            <span className="h-3.5 w-[1px] bg-[var(--line-hairline)]" />

            {/* Revision A */}
            <label className="flex items-center gap-1">
              <span className="font-mono-tabular uppercase text-[var(--text-muted)]">REV:</span>
              <select
                aria-label="Revisión"
                value={activeRevisionAId ?? ''}
                onChange={(e) => setActiveRevisionA(e.target.value)}
                className="vd-select-inline text-[11px] text-[var(--text-secondary)]"
              >
                {revisionsA.map((r) => (
                  <option key={r.revision_id} value={r.revision_id}>
                    {r.revision_id}
                  </option>
                ))}
              </select>
            </label>

            <span className="h-3.5 w-[1px] bg-[var(--line-hairline)]" />

            {/* Vehicle B (Ghost) */}
            <label className="flex items-center gap-1">
              <span className="font-mono-tabular font-semibold text-[var(--series-b)]">B:</span>
              <select
                aria-label="Vehículo B Fantasma"
                value={vehicleBId ?? ''}
                onChange={(e) => void setVehicleB(e.target.value || null)}
                className="vd-select-inline text-[11px] text-[var(--series-b)]"
              >
                <option value="">Sin fantasma</option>
                {vehicles.map((v) => (
                  <option key={v.vehicle_id} value={v.vehicle_id}>
                    {v.vehicle_id} · {v.manifest.tire_variant}
                  </option>
                ))}
              </select>
            </label>

            {tireMismatch && (
              <span
                className="inline-flex items-center gap-1 font-mono-tabular text-[9px] text-[var(--warn)]"
                title={`Comparando ${vehicleA?.manifest.tire_variant} contra ${vehicleB?.manifest.tire_variant}`}
              >
                <AlertTriangle className="w-3 h-3" />
                {vehicleA?.manifest.tire_variant}≠{vehicleB?.manifest.tire_variant}
              </span>
            )}

            <span className="h-3.5 w-[1px] bg-[var(--line-hairline)]" />

            {/* Contact Mode */}
            <label className="flex items-center gap-1">
              <span className="font-mono-tabular uppercase text-[var(--text-muted)]">CONTACTO:</span>
              <select
                aria-label="Modo de contacto"
                value={contactMode}
                onChange={(e) => void setContactMode(e.target.value as ContactMode)}
                className="vd-select-inline text-[11px] text-[var(--text-secondary)]"
              >
                <option value="rigid_contact_patch">rigid_contact_patch</option>
                <option value="wheel_center">wheel_center</option>
                <option value="tire_bottom_plane">tire_bottom_plane</option>
              </select>
            </label>
          </div>
        </div>

        {/* Right: Compact Solver Telemetry + Mode Switch + UDP Status */}
        <div className="flex items-center gap-3 shrink-0 font-mono-tabular text-[10px]">
          {/* Solver Telemetry Readout (flat text, zero box) */}
          <div className="hidden xl:flex items-center gap-2 text-[var(--text-muted)]">
            <span>
              <strong className="text-[var(--text-primary)] font-medium">
                {solverTelemetry.solve_time_ms !== null
                  ? `${solverTelemetry.solve_time_ms.toFixed(2)} ms`
                  : '—'}
              </strong>
            </span>
            <span>·</span>
            <span>
              <strong className="text-[var(--text-secondary)] font-medium">
                {solverTelemetry.max_residual_m !== null
                  ? `${solverTelemetry.max_residual_m.toExponential(1)} m`
                  : '—'}
              </strong>
            </span>
            <span>·</span>
            <span className={solverTelemetry.cache_hit ? 'text-[var(--ok)]' : 'text-[var(--text-muted)]'}>
              {solverTelemetry.cache_hit ? 'HIT' : 'MISS'}
            </span>
          </div>

          <span className="hidden xl:inline-block h-3.5 w-[1px] bg-[var(--line-hairline)]" />

          {/* Flat Mock / Live API Switch */}
          <div className="flex items-center gap-2 text-[10px] uppercase tracking-[0.06em]">
            <button
              type="button"
              onClick={() => {
                if (!mockMode) void toggleMockMode(true);
              }}
              className={`cursor-pointer transition-colors ${
                mockMode
                  ? 'text-[var(--accent-gold-bright)] font-semibold'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
              }`}
            >
              MOCK
            </button>
            <span className="text-[var(--line-strong)]">/</span>
            <button
              type="button"
              onClick={() => {
                if (mockMode) void toggleMockMode(false);
              }}
              className={`cursor-pointer transition-colors ${
                !mockMode
                  ? 'text-[var(--ok)] font-semibold'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
              }`}
            >
              LIVE
            </button>
          </div>

          <span className="h-3.5 w-[1px] bg-[var(--line-hairline)]" />

          {/* Minimalist UDP Live Status Trigger */}
          <button
            type="button"
            onClick={() => setWorkspace('live')}
            className="inline-flex items-center gap-1.5 text-[10px] cursor-pointer hover:text-[var(--text-primary)] transition-colors"
            title="Abrir Workspace 7: Live Sim y Análisis de Vueltas"
          >
            <span className={`vd-dot ${liveConnected ? 'bg-[var(--ok)]' : 'bg-[var(--err)]'}`} />
            <span className={liveConnected ? 'text-[var(--text-primary)] font-medium' : 'text-[var(--text-secondary)]'}>
              UDP
            </span>
            <span className={liveConnected ? 'text-[var(--ok)]' : 'text-[var(--err)]'}>
              {liveConnected ? `${Math.round(liveStatus?.effective_hz ?? 0)}Hz` : 'OFF'}
            </span>
            <span className="text-[var(--text-muted)]">L{liveStatus?.current_lap ?? 0}</span>
          </button>
        </div>
      </div>

      {/* Row 2: 32px Flush Workspace Tabs with 2px Gold Active Underline */}
      <nav
        aria-label="Workspaces"
        className="flex items-center h-8 px-2 bg-[var(--bg-app)] overflow-x-auto"
      >
        {WORKSPACES.map((ws) => {
          const active = workspace === ws.id;
          return (
            <button
              key={ws.id}
              type="button"
              onClick={() => setWorkspace(ws.id)}
              className={`flex items-center gap-1.5 px-3 h-full text-[11px] border-b-2 transition-colors cursor-pointer shrink-0 ${
                active
                  ? 'border-[var(--accent-gold)] text-[var(--text-primary)] font-medium'
                  : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <span
                className={`font-mono-tabular text-[9px] ${
                  active ? 'text-[var(--accent-gold)]' : 'text-[var(--text-muted)]'
                }`}
              >
                {ws.num}
              </span>
              <span>{ws.label}</span>
            </button>
          );
        })}
      </nav>
    </header>
  );
};
