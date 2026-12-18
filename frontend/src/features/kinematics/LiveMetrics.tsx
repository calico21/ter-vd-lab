import React, { useState } from 'react';
import { useLabStore } from '../../store/useLabStore.ts';
import type { CornerId } from '../../types/api.ts';
import { fmtFixed, fmtSigned, mToMm, radToDeg } from '../../lib/frames.ts';

const CORNERS: CornerId[] = ['FL', 'FR', 'RL', 'RR'];

export const LiveMetrics: React.FC = () => {
  const { solvePointA, solvePointB, vehicleBId, dirtyHardpointCount } = useLabStore();
  const [selectedCorner, setSelectedCorner] = useState<CornerId>('FL');

  const stA = solvePointA?.state;
  const stB = solvePointB?.state;
  const cA = stA?.corners?.[selectedCorner];
  const cB = stB?.corners?.[selectedCorner];
  const auxA = stA?.auxiliary_geometry;
  const auxB = stB?.auxiliary_geometry;

  const isFront = selectedCorner === 'FL' || selectedCorner === 'FR';
  const hRcA = isFront ? auxA?.h_rc_front_m : auxA?.h_rc_rear_m;
  const hRcB = isFront ? auxB?.h_rc_front_m : auxB?.h_rc_rear_m;
  const yRcA = isFront ? auxA?.y_rc_front_m : auxA?.y_rc_rear_m;

  const rows: Array<{
    label: string;
    valA: string;
    valB?: string;
    unit: string;
    highlight?: boolean;
  }> = [
    {
      label: 'Camber',
      valA: cA ? fmtSigned(radToDeg(cA.camber_rad), 2) : '—',
      valB: cB ? fmtSigned(radToDeg(cB.camber_rad), 2) : undefined,
      unit: 'deg',
      highlight: dirtyHardpointCount > 0,
    },
    {
      label: 'Toe',
      valA: cA ? fmtSigned(radToDeg(cA.toe_rad), 3) : '—',
      valB: cB ? fmtSigned(radToDeg(cB.toe_rad), 3) : undefined,
      unit: 'deg',
      highlight: dirtyHardpointCount > 0,
    },
    {
      label: 'Caster',
      valA: cA?.caster_rad !== undefined ? fmtFixed(radToDeg(cA.caster_rad), 2) : '—',
      valB: cB?.caster_rad !== undefined ? fmtFixed(radToDeg(cB.caster_rad), 2) : undefined,
      unit: 'deg',
    },
    {
      label: 'KPI',
      valA: cA?.kpi_rad !== undefined ? fmtFixed(radToDeg(cA.kpi_rad), 2) : '—',
      valB: cB?.kpi_rad !== undefined ? fmtFixed(radToDeg(cB.kpi_rad), 2) : undefined,
      unit: 'deg',
    },
    {
      label: 'Scrub Radius',
      valA: cA?.scrub_radius_m !== undefined ? fmtFixed(mToMm(cA.scrub_radius_m), 2) : '—',
      valB: cB?.scrub_radius_m !== undefined ? fmtFixed(mToMm(cB.scrub_radius_m), 2) : undefined,
      unit: 'mm',
    },
    {
      label: 'Mech. Trail',
      valA:
        cA?.mechanical_trail_m !== undefined ? fmtFixed(mToMm(cA.mechanical_trail_m), 2) : '—',
      valB:
        cB?.mechanical_trail_m !== undefined ? fmtFixed(mToMm(cB.mechanical_trail_m), 2) : undefined,
      unit: 'mm',
    },
    {
      label: isFront ? 'h_RC Front' : 'h_RC Rear',
      valA: hRcA !== undefined ? fmtFixed(mToMm(hRcA), 2) : '—',
      valB: hRcB !== undefined ? fmtFixed(mToMm(hRcB), 2) : undefined,
      unit: 'mm',
      highlight: dirtyHardpointCount > 0,
    },
    {
      label: 'Migración Lat. RC',
      valA: yRcA !== undefined ? fmtSigned(mToMm(yRcA), 2) : '0.00',
      unit: 'mm',
    },
    {
      label: 'MR Spring',
      valA: cA?.mr_spring !== undefined ? fmtFixed(cA.mr_spring, 3) : '—',
      valB: cB?.mr_spring !== undefined ? fmtFixed(cB.mr_spring, 3) : undefined,
      unit: '—',
    },
    {
      label: 'MR Heave / ARB',
      valA:
        cA?.mr_heave !== undefined || cA?.mr_arb !== undefined
          ? `${fmtFixed(cA?.mr_heave, 2)} / ${fmtFixed(cA?.mr_arb, 2)}`
          : '—',
      unit: '—',
    },
    {
      label: 'Spring Stroke',
      valA: cA ? fmtSigned(mToMm(cA.spring_stroke_m), 2) : '—',
      valB: cB ? fmtSigned(mToMm(cB.spring_stroke_m), 2) : undefined,
      unit: 'mm',
    },
    {
      label: 'Rocker Angle',
      valA: cA ? fmtSigned(radToDeg(cA.rocker_angle_rad), 2) : '—',
      valB: cB ? fmtSigned(radToDeg(cB.rocker_angle_rad), 2) : undefined,
      unit: 'deg',
    },
    {
      label: 'Ackermann',
      valA:
        auxA?.ackermann_pct !== undefined && auxA?.ackermann_pct !== null
          ? fmtFixed(auxA.ackermann_pct, 1)
          : '—',
      valB:
        auxB?.ackermann_pct !== undefined && auxB?.ackermann_pct !== null
          ? fmtFixed(auxB.ackermann_pct, 1)
          : undefined,
      unit: '%',
    },
    {
      label: isFront ? 'Anti-Dive' : 'Anti-Squat',
      valA: isFront
        ? auxA?.anti_dive_front_pct !== undefined && auxA?.anti_dive_front_pct !== null
          ? fmtFixed(auxA.anti_dive_front_pct, 1)
          : '—'
        : auxA?.anti_squat_rear_pct !== undefined && auxA?.anti_squat_rear_pct !== null
          ? fmtFixed(auxA.anti_squat_rear_pct, 1)
          : '—',
      valB: isFront
        ? auxB?.anti_dive_front_pct !== undefined && auxB?.anti_dive_front_pct !== null
          ? fmtFixed(auxB.anti_dive_front_pct, 1)
          : undefined
        : auxB?.anti_squat_rear_pct !== undefined && auxB?.anti_squat_rear_pct !== null
          ? fmtFixed(auxB.anti_squat_rear_pct, 1)
          : undefined,
      unit: '%',
      highlight: dirtyHardpointCount > 0,
    },
  ];

  const sigmaMin = cA?.sigma_min ?? null;
  const kappaJ = cA?.kappa_j ?? null;
  const residual = solvePointA?.max_residual_m ?? cA?.closure_residual_m ?? null;

  return (
    <aside className="flex flex-col h-full bg-[var(--bg-app)] border-l border-[var(--line-hairline)] w-[280px] shrink-0 overflow-hidden">
      {/* Header + Flush Corner Underline Selector */}
      <div className="border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] shrink-0">
        <div className="flex items-center justify-between px-3 py-1.5 border-b border-[var(--line-subtle)]">
          <span className="vd-sec-hdr">Métricas en Vivo</span>
          <span
            className={`inline-flex items-center gap-1.5 text-[9px] font-mono-tabular tracking-[0.06em] ${
              solvePointA?.converged ? 'text-[var(--ok)]' : 'text-[var(--err)]'
            }`}
          >
            <span
              className={`vd-dot ${
                solvePointA?.converged ? 'bg-[var(--ok)]' : 'bg-[var(--err)]'
              }`}
            />
            {solvePointA?.converged ? 'CONVERGED' : 'NO CONV'}
          </span>
        </div>

        <div className="grid grid-cols-4 bg-[var(--bg-app)]">
          {CORNERS.map((c) => (
            <button
              key={c}
              type="button"
              onClick={() => setSelectedCorner(c)}
              className={`py-1 text-[10px] font-mono-tabular font-semibold cursor-pointer border-b-2 transition-colors ${
                selectedCorner === c
                  ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              {c}
            </button>
          ))}
        </div>
      </div>

      {/* Main Flat Precision KPI Table + Seamless Conditioning & 4-Corner Sections (ZERO sub-cards) */}
      <div className="flex-1 overflow-y-auto">
        <table className="w-full border-collapse font-mono-tabular text-[11px]">
          <thead>
            <tr className="border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
              <th className="text-left pl-3 pr-1 py-1 font-medium">KPI</th>
              <th className="text-right px-1.5 py-1 font-medium text-[var(--accent-gold)]">A</th>
              {vehicleBId && (
                <th className="text-right px-1.5 py-1 font-medium text-[var(--series-b)]">B</th>
              )}
              <th className="text-right pl-1 pr-3 py-1 font-medium w-[34px]">Un.</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.label}
                className="border-b border-[var(--line-subtle)] hover:bg-[var(--bg-hover)] transition-colors"
              >
                <td className="pl-3 pr-1 py-1 text-[var(--text-secondary)] font-sans text-[11px]">
                  {r.label}
                </td>
                <td
                  className={`px-1.5 py-1 text-right font-medium ${
                    r.highlight ? 'text-[var(--accent-gold-bright)]' : 'text-[var(--text-primary)]'
                  }`}
                >
                  {r.valA}
                </td>
                {vehicleBId && (
                  <td className="px-1.5 py-1 text-right text-[var(--series-b)]">
                    {r.valB ?? '—'}
                  </td>
                )}
                <td className="pl-1 pr-3 py-1 text-right text-[9px] text-[var(--text-muted)]">
                  {r.unit}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        {/* Numerical Conditioning integrated seamlessly via hairline divider */}
        <div className="border-t border-[var(--line-hairline)]">
          <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr">
            Condicionamiento Solver · {selectedCorner}
          </div>
          <div className="grid grid-cols-3 divide-x divide-[var(--line-subtle)] font-mono-tabular text-[10px]">
            <div className="px-2.5 py-1.5">
              <div className="text-[9px] text-[var(--text-muted)]">Residuo</div>
              <div className="text-[var(--ok)] font-medium mt-0.5">
                {residual !== null ? residual.toExponential(1) : '—'}
              </div>
              <div className="text-[8px] text-[var(--text-muted)]">m</div>
            </div>
            <div className="px-2.5 py-1.5">
              <div className="text-[9px] text-[var(--text-muted)]">σ_min(J)</div>
              <div
                className={`font-medium mt-0.5 ${
                  sigmaMin !== null && sigmaMin < 0.05
                    ? 'text-[var(--err)]'
                    : 'text-[var(--text-primary)]'
                }`}
              >
                {sigmaMin !== null ? fmtFixed(sigmaMin, 4) : '—'}
              </div>
              <div className="text-[8px] text-[var(--text-muted)]">sing.</div>
            </div>
            <div className="px-2.5 py-1.5">
              <div className="text-[9px] text-[var(--text-muted)]">κ(J)</div>
              <div
                className={`font-medium mt-0.5 ${
                  kappaJ !== null && kappaJ > 50
                    ? 'text-[var(--warn)]'
                    : 'text-[var(--text-primary)]'
                }`}
              >
                {kappaJ !== null ? fmtFixed(kappaJ, 2) : '—'}
              </div>
              <div className="text-[8px] text-[var(--text-muted)]">cond</div>
            </div>
          </div>
        </div>

        {/* 4-Corner Quick Summary Table (flush, zero cards) */}
        <div className="border-t border-[var(--line-hairline)]">
          <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr">
            Resumen 4 Esquinas
          </div>
          <table className="w-full border-collapse font-mono-tabular text-[10px]">
            <thead>
              <tr className="border-b border-[var(--line-subtle)] text-[9px] text-[var(--text-muted)]">
                <th className="text-left pl-3 py-1 font-medium">Esq.</th>
                <th className="text-right px-2 py-1 font-medium">Camber</th>
                <th className="text-right pr-3 py-1 font-medium">Toe</th>
              </tr>
            </thead>
            <tbody>
              {CORNERS.map((cid) => {
                const cc = stA?.corners?.[cid];
                const isActive = cid === selectedCorner;
                return (
                  <tr
                    key={cid}
                    onClick={() => setSelectedCorner(cid)}
                    className={`border-b last:border-b-0 border-[var(--line-subtle)] cursor-pointer transition-colors ${
                      isActive
                        ? 'bg-[var(--bg-elevated)] border-l-2 border-l-[var(--accent-gold)]'
                        : 'hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <td
                      className={`pl-3 py-1 font-semibold ${
                        isActive ? 'text-[var(--accent-gold-bright)]' : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      {cid}
                    </td>
                    <td className="px-2 py-1 text-right text-[var(--text-primary)]">
                      {cc ? `${fmtSigned(radToDeg(cc.camber_rad), 2)}°` : '—'}
                    </td>
                    <td className="pr-3 py-1 text-right text-[var(--text-secondary)]">
                      {cc ? `${fmtSigned(radToDeg(cc.toe_rad), 2)}°` : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </aside>
  );
};
