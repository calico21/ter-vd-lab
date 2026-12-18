import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { useLabStore } from '../store/useLabStore.ts';
import type { ContactMode } from '../types/api.ts';

const STATUS_META: Record<string, { label: string; dot: string; text: string }> = {
  draft: { label: 'DRAFT', dot: 'bg-[var(--warn)]', text: 'text-[var(--warn)]' },
  validated: { label: 'VALIDATED', dot: 'bg-[var(--ok)]', text: 'text-[var(--ok)]' },
  frozen_release: {
    label: 'FROZEN',
    dot: 'bg-[var(--gold)]',
    text: 'text-[var(--accent-gold-bright)]',
  },
};

export const TopBar: React.FC = () => {
  const {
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
  } = useLabStore();

  const vehicleA = vehicles.find((v) => v.vehicle_id === vehicleAId);
  const vehicleB = vehicles.find((v) => v.vehicle_id === vehicleBId);
  const tireMismatch =
    Boolean(vehicleA && vehicleB) &&
    vehicleA!.manifest.tire_variant !== vehicleB!.manifest.tire_variant;

  const statusKey = vehicleA?.manifest.status ?? 'draft';
  const statusMeta = STATUS_META[statusKey] ?? STATUS_META.draft;

  return (
    <header className="h-[34px] shrink-0 bg-[var(--bg-surface)] border-b border-[var(--border)] px-3 flex items-center justify-between gap-3 select-none">
      {/* Left: Brand Lockup + Vehicle/Rev/Compare/Contact Controls */}
      <div className="flex items-center gap-3 min-w-0 overflow-x-auto">
        <div className="flex items-center gap-2 pr-3 border-r border-[var(--border)] shrink-0">
          <img
            src="/ter-logo.svg"
            alt="TeR"
            className="h-[18px] w-auto shrink-0 block"
          />
          <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[var(--text)] leading-none">
            TeR-KINEMATICS
          </span>
        </div>

        <div className="flex items-center gap-2 text-[10px] shrink-0">
          <label className="flex items-center gap-1">
            <span className="font-mono-tabular font-semibold text-[var(--gold)]">A</span>
            <select
              aria-label="Vehicle A"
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

          {vehicleA && (
            <span
              className={`inline-flex items-center gap-1 font-mono-tabular text-[9px] tracking-[0.06em] ${statusMeta.text}`}
              title={`SSOT Status: ${vehicleA.manifest.status}`}
            >
              <span className={`vd-dot ${statusMeta.dot}`} />
              {statusMeta.label}
            </span>
          )}

          <span className="h-3 w-[1px] bg-[var(--border)]" />

          <label className="flex items-center gap-1">
            <span className="font-mono-tabular uppercase text-[var(--text-muted)]">Rev</span>
            <select
              aria-label="Revision"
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

          <span className="h-3 w-[1px] bg-[var(--border)]" />

          <label className="flex items-center gap-1">
            <span className="font-mono-tabular font-semibold text-[var(--series-b)]">B</span>
            <select
              aria-label="Compare Vehicle B"
              value={vehicleBId ?? ''}
              onChange={(e) => void setVehicleB(e.target.value || null)}
              className="vd-select-inline text-[11px] text-[var(--series-b)]"
            >
              <option value="">None</option>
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
              title={`Comparing ${vehicleA?.manifest.tire_variant} vs ${vehicleB?.manifest.tire_variant}`}
            >
              <AlertTriangle className="w-3 h-3" />
              Tire Δ
            </span>
          )}

          <span className="h-3 w-[1px] bg-[var(--border)]" />

          <label className="flex items-center gap-1">
            <span className="font-mono-tabular uppercase text-[var(--text-muted)]">Contact</span>
            <select
              aria-label="Contact Mode"
              value={contactMode}
              onChange={(e) => void setContactMode(e.target.value as ContactMode)}
              className="vd-select-inline text-[11px] text-[var(--text-secondary)]"
            >
              <option value="rigid_contact_patch">Rigid CP</option>
              <option value="loaded_tire_radius">Loaded R</option>
            </select>
          </label>
        </div>
      </div>

      {/* Right: Discrete Mock / Live Switch */}
      <button
        type="button"
        onClick={() => void toggleMockMode(!mockMode)}
        title="Switch between Live FastAPI (/api/v1) and offline Mock Snapshot"
        className={`h-[22px] px-2 border text-[10px] font-mono-tabular uppercase tracking-[0.06em] cursor-pointer transition-colors shrink-0 ${
          mockMode
            ? 'border-[var(--warn)]/60 text-[var(--warn)] bg-[var(--warn-dim)]'
            : 'border-[var(--border)] text-[var(--text-secondary)] hover:border-[var(--line-strong)] hover:text-[var(--text)]'
        }`}
      >
        {mockMode ? 'Mock' : 'Live'}
      </button>
    </header>
  );
};
