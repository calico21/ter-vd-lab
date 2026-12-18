import React, { useEffect, useRef, useState } from 'react';
import { Lock, RotateCcw, Save, Tag } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import type { CornerId, HardpointName, Provenance, Vec3 } from '../../types/api.ts';
import {
  HARDPOINT_SUBSYSTEM_GROUPS,
  fmtFixed,
  getCornerHardpointCoordsM,
  mmToM,
  mToMm,
  updateHardpointCoordsM,
} from '../../lib/frames.ts';

const CORNERS: CornerId[] = ['FL', 'FR', 'RL', 'RR'];

const PROV_DOT: Record<Provenance, string> = {
  measured: 'bg-[var(--ok)]',
  cad_nominal: 'bg-[var(--text-faint)]',
  calibrated: 'bg-[var(--gold)]',
  estimated: 'bg-[var(--warn)]',
  assumed: 'bg-[var(--err)]',
};

const HardpointCellInput: React.FC<{
  valueMm: number;
  disabled: boolean;
  modified: boolean;
  ariaLabel: string;
  onCommit: (mmValue: number) => void;
}> = ({ valueMm, disabled, modified, ariaLabel, onCommit }) => {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(() => fmtFixed(valueMm, 2));

  useEffect(() => {
    if (!editing) {
      setText(fmtFixed(valueMm, 2));
    }
  }, [valueMm, editing]);

  const parseDecimal = (raw: string): number | null => {
    const normalized = raw.trim().replace(/,/g, '.');
    if (normalized === '' || normalized === '-' || normalized === '.' || normalized === '-.') {
      return null;
    }
    const n = Number(normalized);
    return Number.isFinite(n) ? n : null;
  };

  return (
    <input
      type="text"
      inputMode="decimal"
      lang="en"
      disabled={disabled}
      aria-label={ariaLabel}
      value={editing ? text : fmtFixed(valueMm, 2)}
      onFocus={(e) => {
        setEditing(true);
        setText(fmtFixed(valueMm, 2));
        e.currentTarget.select();
      }}
      onChange={(e) => {
        const next = e.target.value.replace(/,/g, '.');
        if (!/^-?\d*\.?\d*$/.test(next)) return;
        setText(next);
        const parsed = parseDecimal(next);
        if (parsed !== null) {
          onCommit(parsed);
        }
      }}
      onBlur={() => {
        const parsed = parseDecimal(text);
        if (parsed !== null) {
          onCommit(parsed);
        }
        setEditing(false);
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') {
          e.currentTarget.blur();
        } else if (e.key === 'Escape') {
          setText(fmtFixed(valueMm, 2));
          setEditing(false);
          e.currentTarget.blur();
        }
      }}
      className={`vd-input-line w-full text-right text-[10px] font-mono-tabular ${
        modified
          ? '!border-b-[var(--accent-gold)] !text-[var(--accent-gold-bright)] font-semibold'
          : ''
      }`}
    />
  );
};

export const HardpointEditor: React.FC = () => {
  const {
    vehicles,
    vehicleAId,
    savedHardpointsA,
    draftHardpointsA,
    dirtyHardpointCount,
    symmetryLR,
    setSymmetryLR,
    setDraftHardpointsA,
    discardHardpointDraft,
    saveHardpointDraft,
    createRevisionFromDraft,
    refreshSolvePoint,
  } = useLabStore();

  const [corner, setCorner] = useState<CornerId>('FL');
  const [revModalOpen, setRevModalOpen] = useState(false);
  const [revLabel, setRevLabel] = useState('');
  const [revNotes, setRevNotes] = useState('');
  const debounceRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const vehicleA = vehicles.find((v) => v.vehicle_id === vehicleAId);
  const isFrozen = vehicleA?.manifest.status === 'frozen_release';

  useEffect(() => {
    return () => {
      if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
      if (abortRef.current) abortRef.current.abort();
    };
  }, []);

  const handleAxisChange = (field: HardpointName, axisIdx: 0 | 1 | 2, mmValue: number) => {
    if (!draftHardpointsA || isFrozen || !Number.isFinite(mmValue)) return;
    const { coords_m } = getCornerHardpointCoordsM(draftHardpointsA, corner, field);
    if (!coords_m) return;
    const nextCoords: Vec3 = [...coords_m] as Vec3;
    nextCoords[axisIdx] = mmToM(mmValue);
    const updated = updateHardpointCoordsM(draftHardpointsA, corner, field, nextCoords, symmetryLR);
    setDraftHardpointsA(updated);

    if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      if (abortRef.current) abortRef.current.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      void refreshSolvePoint(ctrl.signal);
    }, 160);
  };

  const isCellModified = (field: HardpointName, axisIdx: 0 | 1 | 2): boolean => {
    if (!savedHardpointsA || !draftHardpointsA) return false;
    const a = getCornerHardpointCoordsM(savedHardpointsA, corner, field).coords_m;
    const b = getCornerHardpointCoordsM(draftHardpointsA, corner, field).coords_m;
    if (!a || !b) return false;
    return Math.abs(mToMm(b[axisIdx] - a[axisIdx])) > 0.005;
  };

  return (
    <div className="flex flex-col flex-1 min-h-0 bg-[var(--bg-app)] overflow-hidden">
      {/* Header + Flat Corner Underline Tabs */}
      <div className="border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] shrink-0">
        <div className="flex items-center justify-between px-3 py-1.5 border-b border-[var(--line-subtle)]">
          <div className="flex items-center gap-2">
            <span className="vd-sec-hdr">Hardpoints [mm]</span>
            {dirtyHardpointCount > 0 && (
              <span className="inline-flex items-center gap-1 text-[9px] font-mono-tabular text-[var(--accent-gold-bright)]">
                <span className="vd-dot bg-[var(--accent-gold)]" />
                {dirtyHardpointCount} mod
              </span>
            )}
          </div>
          <label className="flex items-center gap-1.5 text-[10px] text-[var(--text-secondary)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={symmetryLR}
              disabled={isFrozen}
              onChange={(e) => setSymmetryLR(e.target.checked)}
            />
            <span>Symmetry L↔R</span>
          </label>
        </div>

        {/* Flush Corner Selector (zero inner box) */}
        <div className="grid grid-cols-4 bg-[var(--bg-app)]">
          {CORNERS.map((c) => (
            <button
              key={c}
              type="button"
              onClick={() => setCorner(c)}
              className={`py-1 text-[10px] font-mono-tabular font-semibold cursor-pointer border-b-2 transition-colors ${
                corner === c
                  ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              {c}
            </button>
          ))}
        </div>

        {isFrozen && (
          <div className="flex items-center gap-1.5 px-3 py-1 text-[10px] border-t border-[var(--line-subtle)] border-l-2 border-l-[var(--accent-gold)] bg-[var(--bg-elevated)] text-[var(--accent-gold-bright)] font-mono-tabular">
            <Lock className="w-3 h-3 shrink-0" />
            <span>frozen_release: read-only</span>
          </div>
        )}
      </div>

      {/* Single Sticky X / Y / Z (mm) Header */}
      <div className="grid grid-cols-[136px_1fr_1fr_1fr] items-center px-3 py-1 bg-[var(--bg-surface)] border-b border-[var(--border)] text-[9px] font-mono-tabular uppercase tracking-[0.06em] text-[var(--text-muted)] shrink-0">
        <span>Node</span>
        <span className="text-right pr-1">X (mm)</span>
        <span className="text-right pr-1">Y (mm)</span>
        <span className="text-right pr-1">Z (mm)</span>
      </div>

      {/* Scrollable Flat Subsystem Precision Tables */}
      <div className="flex-1 overflow-y-auto">
        {!draftHardpointsA ? (
          <div className="text-[var(--text-muted)] text-[11px] p-3">Loading hardpoints...</div>
        ) : (
          HARDPOINT_SUBSYSTEM_GROUPS.map((group) => {
            const visibleRows = group.fields
              .map((field) => ({
                field,
                ...getCornerHardpointCoordsM(draftHardpointsA, corner, field),
              }))
              .filter((row) => row.coords_m !== null);

            if (visibleRows.length === 0) return null;

            return (
              <div key={group.id} className="border-b border-[var(--line-hairline)]">
                <div className="px-3 py-1 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)]">
                  <span className="vd-sec-hdr">{group.label}</span>
                </div>
                <table className="w-full border-collapse">
                  <tbody>
                    {visibleRows.map(({ field, coords_m, entry }) => {
                      const prov = entry?.provenance ?? 'cad_nominal';
                      const dotCls = PROV_DOT[prov] ?? PROV_DOT.cad_nominal;
                      return (
                        <tr
                          key={field}
                          className="border-b last:border-b-0 border-[var(--line-subtle)] hover:bg-[var(--bg-hover)] transition-colors"
                        >
                          <td className="pl-3 pr-1.5 py-0.5 align-middle w-[136px] min-w-[136px]">
                            <div className="flex items-center justify-between gap-1.5">
                              <span
                                className="font-mono-tabular text-[10px] text-[var(--text-secondary)] truncate"
                                title={field}
                              >
                                {field}
                              </span>
                              <span
                                className={`w-[5px] h-[5px] rounded-full shrink-0 opacity-80 ${dotCls}`}
                                title={`Provenance: ${prov}`}
                              />
                            </div>
                          </td>
                          {([0, 1, 2] as const).map((axisIdx) => {
                            const valMm = mToMm(coords_m![axisIdx]);
                            const modified = isCellModified(field, axisIdx);
                            return (
                              <td key={axisIdx} className="px-1 py-0.5">
                                <HardpointCellInput
                                  valueMm={valMm}
                                  disabled={isFrozen}
                                  modified={modified}
                                  ariaLabel={`${corner} ${field} ${['X', 'Y', 'Z'][axisIdx]} mm`}
                                  onCommit={(num) => handleAxisChange(field, axisIdx, num)}
                                />
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            );
          })
        )}
      </div>

      {/* Inline Create Revision Drawer */}
      {revModalOpen && (
        <div className="px-3 py-2 border-t border-[var(--line-hairline)] bg-[var(--bg-elevated)] space-y-1.5 shrink-0">
          <div className="vd-sec-hdr text-[var(--accent-gold-bright)]">
            Create Immutable Revision
          </div>
          <input
            type="text"
            placeholder="Label (e.g. Front bump steer tuning)"
            value={revLabel}
            onChange={(e) => setRevLabel(e.target.value)}
            className="vd-input w-full"
          />
          <input
            type="text"
            placeholder="Optional technical notes..."
            value={revNotes}
            onChange={(e) => setRevNotes(e.target.value)}
            className="vd-input w-full"
          />
          <div className="flex justify-end gap-1.5">
            <button type="button" onClick={() => setRevModalOpen(false)} className="vd-btn">
              Cancel
            </button>
            <button
              type="button"
              onClick={async () => {
                await createRevisionFromDraft(revLabel || 'Hardpoint update', revNotes);
                setRevLabel('');
                setRevNotes('');
                setRevModalOpen(false);
              }}
              className="vd-btn vd-btn-gold"
            >
              Confirm Revision
            </button>
          </div>
        </div>
      )}

      {/* Footer Actions — Single solid gold primary CTA */}
      <div className="px-2.5 py-2 border-t border-[var(--line-hairline)] bg-[var(--bg-elevated)] flex items-center justify-between gap-1.5 shrink-0">
        <button
          type="button"
          disabled={isFrozen || dirtyHardpointCount === 0}
          onClick={() => void discardHardpointDraft()}
          className="vd-btn flex-1 text-[10px]"
        >
          <RotateCcw className="w-3 h-3" />
          Discard
        </button>
        <button
          type="button"
          disabled={isFrozen || dirtyHardpointCount === 0}
          onClick={() => void saveHardpointDraft()}
          className="vd-btn vd-btn-gold flex-1 text-[10px]"
        >
          <Save className="w-3 h-3" />
          Save
        </button>
        <button
          type="button"
          disabled={isFrozen}
          onClick={() => setRevModalOpen((v) => !v)}
          className="vd-btn flex-1 text-[10px]"
        >
          <Tag className="w-3 h-3" />
          Revision
        </button>
      </div>
    </div>
  );
};
