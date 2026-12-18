import React from 'react';
import { AlertTriangle } from 'lucide-react';
import type { TargetPresetKey, TargetSolveResponse } from '../../types/api.ts';
import { fmtFixed, fmtSci, fmtSigned, mToMm } from '../../lib/frames.ts';

interface TargetDiagnosticsPanelProps {
  result: TargetSolveResponse | null;
  error: { status?: number; title: string; detail: string; isMockLimitation?: boolean } | null;
  onDismissError: () => void;
  onLoadPreset: (preset: TargetPresetKey) => void;
}

export const TargetDiagnosticsPanel: React.FC<TargetDiagnosticsPanelProps> = ({
  result,
  error,
  onDismissError,
  onLoadPreset,
}) => {
  const getStatusMeta = (res: TargetSolveResponse) => {
    if (res.rank_status?.toLowerCase().includes('singular')) {
      return {
        label: 'SINGULAR',
        dot: 'bg-[var(--err)]',
        text: 'text-[var(--err)]',
      };
    }
    if (res.feasible && res.converged) {
      return {
        label: 'FACTIBLE',
        dot: 'bg-[var(--ok)]',
        text: 'text-[var(--ok)]',
      };
    }
    return {
      label: 'INFACTIBLE — COMPROMISO',
      dot: 'bg-[var(--warn)]',
      text: 'text-[var(--warn)]',
    };
  };

  return (
    <div className="divide-y divide-[var(--line-hairline)]">
      {/* Explicit HTTP 422 / 501 / Mock Limitation Error Block */}
      {error && (
        <div
          className={`px-3 py-2.5 bg-[var(--bg-elevated)] border-l-2 space-y-1.5 text-[10px] ${
            error.status === 422
              ? 'border-l-[var(--err)] text-[var(--err)]'
              : 'border-l-[var(--warn)] text-[var(--warn)]'
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span>{error.title}</span>
            </div>
            <button
              type="button"
              onClick={onDismissError}
              className="text-[9px] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              Cerrar
            </button>
          </div>
          <div className="font-mono-tabular text-[10px] leading-snug text-[var(--text-secondary)] break-words">
            {error.detail}
          </div>
          {error.isMockLimitation && (
            <div className="flex flex-wrap gap-1.5 pt-1">
              <button
                type="button"
                onClick={() => onLoadPreset('anti_dive_on_plane')}
                className="vd-btn vd-btn-primary text-[9px]"
              >
                Cargar: Anti-Dive + Plano
              </button>
              <button
                type="button"
                onClick={() => onLoadPreset('anti_dive_iso_curve')}
                className="vd-btn vd-btn-primary text-[9px]"
              >
                Cargar: Iso-Curva
              </button>
            </div>
          )}
        </div>
      )}

      {!result ? (
        <div className="px-3 py-4 text-[10px] text-[var(--text-muted)] space-y-1.5">
          <div className="font-semibold text-[var(--text-secondary)] uppercase tracking-[0.06em]">
            Sin resultado de Target Solver todavía
          </div>
          <div className="leading-relaxed">
            Carga uno de los ejemplos reales calculados en Python o configura condiciones y pulsa{' '}
            <strong className="text-[var(--accent-gold-bright)] font-medium">Resolver Puntos</strong> /{' '}
            <strong className="text-[var(--text-primary)] font-medium">Trazar Iso-Curva</strong>.
          </div>
        </div>
      ) : (
        <>
          {/* 1. Flat Solver Status & DOF Summary Strip */}
          {(() => {
            const st = getStatusMeta(result);
            return (
              <div className="bg-[var(--bg-app)]">
                <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] flex items-center justify-between gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 text-[10px] font-mono-tabular font-semibold tracking-[0.06em] ${st.text}`}
                  >
                    <span className={`vd-dot ${st.dot}`} />
                    {st.label}
                  </span>
                  <span className="font-mono-tabular text-[10px] text-[var(--text-muted)]">
                    {result.solver_backend} · {result.vehicle_id}
                  </span>
                </div>

                <div className="grid grid-cols-4 divide-x divide-[var(--line-subtle)] border-b border-[var(--line-subtle)] font-mono-tabular text-[9px]">
                  <div className="px-2.5 py-1.5">
                    <div className="text-[var(--text-muted)]">DOF libres</div>
                    <div className="text-[var(--text-primary)] font-semibold text-[11px] mt-0.5">
                      {result.dof_free}
                    </div>
                  </div>
                  <div className="px-2.5 py-1.5">
                    <div className="text-[var(--text-muted)]">Igualdades</div>
                    <div className="text-[var(--text-primary)] font-semibold text-[11px] mt-0.5">
                      {result.num_equalities}
                    </div>
                  </div>
                  <div className="px-2.5 py-1.5">
                    <div className="text-[var(--text-muted)]">Excedente</div>
                    <div className="text-[var(--accent-gold-bright)] font-semibold text-[11px] mt-0.5">
                      {result.dof_surplus >= 0 ? `+${result.dof_surplus}` : result.dof_surplus}
                    </div>
                  </div>
                  <div className="px-2.5 py-1.5">
                    <div className="text-[var(--text-muted)]">Rango</div>
                    <div
                      className="text-[var(--text-secondary)] truncate mt-0.5 text-[10px]"
                      title={result.rank_status}
                    >
                      {result.rank_status}
                    </div>
                  </div>
                </div>

                <div className="px-3 py-1.5 flex items-center justify-between text-[9px] font-mono-tabular text-[var(--text-muted)]">
                  <span>
                    Iter: <strong className="text-[var(--text-primary)]">{result.iterations}</strong>
                  </span>
                  <span>
                    Tiempo:{' '}
                    <strong className="text-[var(--text-primary)]">
                      {fmtFixed(result.solve_time_ms, 2)} ms
                    </strong>
                  </span>
                  <span>
                    σ_min(J):{' '}
                    <strong className="text-[var(--ok)]">
                      {fmtFixed(result.min_upright_sigma_min, 4)}
                    </strong>
                  </span>
                  {result.iso_curve_points.length > 0 && (
                    <span className="text-[var(--accent-gold-bright)] font-semibold">
                      Iso: {result.iso_curve_points.length} pts
                    </span>
                  )}
                </div>
              </div>
            );
          })()}

          {/* 2. Conflict Diagnosis Block */}
          {(!result.feasible || result.conflict_diagnosis.length > 0) && (
            <div className="px-3 py-2 bg-[var(--bg-elevated)] border-l-2 border-l-[var(--err)] space-y-1 text-[10px]">
              <div className="font-semibold text-[var(--err)] flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5" />
                Diagnóstico de Conflictos
              </div>
              {result.conflict_diagnosis.length === 0 ? (
                <div className="text-[var(--text-secondary)] font-mono-tabular text-[9px]">
                  El solver devolvió solución de compromiso sin factibilidad estricta. Revisa holguras (slack) y cotas de variables libres.
                </div>
              ) : (
                <ul className="list-disc pl-4 space-y-0.5 font-mono-tabular text-[9px] text-[var(--text-secondary)]">
                  {result.conflict_diagnosis.map((item, i) => (
                    <li key={i}>
                      {typeof item === 'string' ? item : JSON.stringify(item)}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {/* 3. Hardpoints Before vs After [mm] */}
          <div>
            <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr">
              Hardpoints · Antes vs Después [mm]
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse font-mono-tabular text-[9px]">
                <thead>
                  <tr className="border-b border-[var(--line-subtle)] text-[var(--text-muted)] text-right">
                    <th className="text-left pl-3 pr-1 py-1 font-medium">Punto</th>
                    <th className="px-1 py-1 font-medium">Original (X,Y,Z)</th>
                    <th className="px-1 py-1 font-medium">Resuelto (X,Y,Z)</th>
                    <th className="pl-1 pr-3 py-1 font-medium">Δ (X,Y,Z)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.keys(result.solved_hardpoints_m).map((key) => {
                    const orig = result.original_hardpoints_m[key];
                    const solved = result.solved_hardpoints_m[key];
                    const delta = result.deltas_mm[key] ?? [
                      orig ? mToMm(solved[0] - orig[0]) : 0,
                      orig ? mToMm(solved[1] - orig[1]) : 0,
                      orig ? mToMm(solved[2] - orig[2]) : 0,
                    ];
                    const mag = Math.hypot(delta[0], delta[1], delta[2]);
                    const modified = mag > 0.01;
                    const shortKey = key
                      .replace(/^front_left\./, 'FL.')
                      .replace(/^front_right\./, 'FR.')
                      .replace(/^rear_left\./, 'RL.')
                      .replace(/^rear_right\./, 'RR.');
                    return (
                      <tr
                        key={key}
                        className={`border-b last:border-b-0 border-[var(--line-subtle)] ${
                          modified ? 'bg-[var(--accent-gold-dim)]/40' : ''
                        }`}
                      >
                        <td
                          className="pl-3 pr-1 py-1 text-left text-[var(--text-primary)] font-medium whitespace-nowrap"
                          title={key}
                        >
                          {shortKey}
                        </td>
                        <td className="px-1 py-1 text-right text-[var(--text-muted)] whitespace-nowrap">
                          {orig
                            ? `${fmtFixed(mToMm(orig[0]), 1)},${fmtFixed(mToMm(orig[1]), 1)},${fmtFixed(mToMm(orig[2]), 1)}`
                            : '—'}
                        </td>
                        <td className="px-1 py-1 text-right text-[var(--text-secondary)] whitespace-nowrap">
                          {`${fmtFixed(mToMm(solved[0]), 1)},${fmtFixed(mToMm(solved[1]), 1)},${fmtFixed(mToMm(solved[2]), 1)}`}
                        </td>
                        <td className="pl-1 pr-3 py-1 text-right whitespace-nowrap">
                          <span
                            className={
                              modified
                                ? 'text-[var(--accent-gold-bright)] font-semibold'
                                : 'text-[var(--text-muted)]'
                            }
                          >
                            {`${fmtSigned(delta[0], 1)}, ${fmtSigned(delta[1], 1)}, ${fmtSigned(delta[2], 1)}`}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* 4. Condition Results Table (strict scientific residual notation) */}
          <div>
            <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr">
              Resultados por Condición
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse font-mono-tabular text-[9px]">
                <thead>
                  <tr className="border-b border-[var(--line-subtle)] text-[var(--text-muted)] text-right">
                    <th className="text-left pl-3 pr-1 py-1 font-medium">ID / Métrica</th>
                    <th className="px-1 py-1 font-medium">Actual</th>
                    <th className="px-1 py-1 font-medium">Obj.</th>
                    <th className="px-1 py-1 font-medium">Residual</th>
                    <th className="px-1 py-1 font-medium">Slack / λ</th>
                    <th className="pl-1 pr-3 py-1 font-medium">Estado</th>
                  </tr>
                </thead>
                <tbody>
                  {result.condition_results.map((cr) => {
                    const targetStr = Array.isArray(cr.target)
                      ? `[${cr.target[0]}, ${cr.target[1]}]`
                      : String(cr.target);
                    return (
                      <tr
                        key={cr.id}
                        className="border-b last:border-b-0 border-[var(--line-subtle)] hover:bg-[var(--bg-hover)]"
                      >
                        <td className="pl-3 pr-1 py-1.5 text-left">
                          <div className="text-[var(--text-primary)] font-medium">
                            {cr.label || cr.id}
                          </div>
                          <div className="text-[var(--text-muted)]">
                            {cr.metric} {cr.operator}
                          </div>
                        </td>
                        <td className="px-1 py-1.5 text-right text-[var(--text-primary)]">
                          {fmtFixed(cr.actual, 3)}
                        </td>
                        <td className="px-1 py-1.5 text-right text-[var(--text-muted)]">
                          {targetStr}
                        </td>
                        <td className="px-1 py-1.5 text-right">
                          <div className="text-[var(--accent-gold-bright)]">
                            {fmtSci(cr.residual, 2)}
                          </div>
                          <div className="text-[var(--text-muted)] text-[8px]">
                            norm {fmtSci(cr.normalized_residual, 1)}
                          </div>
                        </td>
                        <td className="px-1 py-1.5 text-right text-[var(--text-secondary)]">
                          <div>s={fmtSci(cr.slack, 1)}</div>
                          <div className="text-[8px] text-[var(--text-muted)]">
                            λ={fmtFixed(cr.lagrange_multiplier, 2)}
                          </div>
                        </td>
                        <td className="pl-1 pr-3 py-1.5 text-right whitespace-nowrap">
                          <div className="flex flex-col items-end gap-0.5">
                            <span
                              className={`inline-flex items-center gap-1 text-[8px] tracking-[0.06em] ${
                                cr.passed ? 'text-[var(--ok)]' : 'text-[var(--err)]'
                              }`}
                            >
                              <span
                                className={`vd-dot ${
                                  cr.passed ? 'bg-[var(--ok)]' : 'bg-[var(--err)]'
                                }`}
                              />
                              {cr.passed ? 'OK' : 'FALLO'}
                            </span>
                            {cr.active && (
                              <span className="text-[8px] tracking-[0.05em] text-[var(--warn)]">
                                ACTIVA
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* 5. Updated KPIs Before vs After */}
          {Object.keys(result.updated_kpis?.after ?? {}).length > 0 && (
            <div>
              <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr">
                KPIs Actualizados · Antes → Después
              </div>
              <table className="w-full border-collapse font-mono-tabular text-[9px]">
                <thead>
                  <tr className="border-b border-[var(--line-subtle)] text-[var(--text-muted)] text-right">
                    <th className="text-left pl-3 pr-1 py-1 font-medium">Canal / Condición</th>
                    <th className="px-1.5 py-1 font-medium">Antes</th>
                    <th className="px-1.5 py-1 font-medium">Después</th>
                    <th className="pl-1.5 pr-3 py-1 font-medium">Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(result.updated_kpis.after).map(([k, afterVal]) => {
                    const beforeVal = result.updated_kpis.before[k];
                    const diff = typeof beforeVal === 'number' ? afterVal - beforeVal : null;
                    return (
                      <tr
                        key={k}
                        className="border-b last:border-b-0 border-[var(--line-subtle)] hover:bg-[var(--bg-hover)]"
                      >
                        <td className="pl-3 pr-1 py-1 text-left text-[var(--text-secondary)]">
                          {k}
                        </td>
                        <td className="px-1.5 py-1 text-right text-[var(--text-muted)]">
                          {fmtFixed(beforeVal, 3)}
                        </td>
                        <td className="px-1.5 py-1 text-right text-[var(--ok)] font-semibold">
                          {fmtFixed(afterVal, 3)}
                        </td>
                        <td className="pl-1.5 pr-3 py-1 text-right text-[var(--accent-gold-bright)]">
                          {diff !== null ? fmtSigned(diff, 3) : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* 6. Sensitivity Matrix ∂p/∂target */}
          {Object.keys(result.sensitivity_dp_dtarget ?? {}).length > 0 && (
            <div>
              <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr">
                Sensibilidad ∂p / ∂target
              </div>
              <div className="divide-y divide-[var(--line-subtle)] font-mono-tabular text-[9px]">
                {Object.entries(result.sensitivity_dp_dtarget).map(([varKey, map]) => (
                  <div key={varKey} className="flex justify-between gap-2 px-3 py-1">
                    <span className="text-[var(--text-secondary)]">{varKey}</span>
                    <span className="text-[var(--text-primary)]">
                      {Object.entries(map)
                        .map(([tKey, v]) => `${tKey}: ${fmtSci(v, 2)}`)
                        .join(' · ')}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
