import React, { useState } from 'react';
import {
  Check,
  Crosshair,
  Loader2,
  Lock,
  Play,
  RotateCcw,
  Spline,
  Tag,
} from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import type { TargetSolverMode } from '../../types/api.ts';
import { PreviewTag } from '../../components/NoticeBanner.tsx';
import { ReferenceGeometryPanel } from './ReferenceGeometryPanel.tsx';
import { ConditionBuilder } from './ConditionBuilder.tsx';
import { FreeVariablesTable } from './FreeVariablesTable.tsx';
import { TargetDiagnosticsPanel } from './TargetDiagnosticsPanel.tsx';

interface TargetSolverPanelProps {
  layout?: 'sidebar' | 'wide';
  onJumpTo3D?: () => void;
}

export const TargetSolverPanel: React.FC<TargetSolverPanelProps> = ({
  layout = 'sidebar',
  onJumpTo3D,
}) => {
  const {
    vehicles,
    vehicleAId,
    mockMode,
    targetMetricsCatalog,
    targetReferenceGeometries,
    targetConditions,
    targetFreeVariables,
    targetSolverMode,
    targetMultiStart,
    targetMaxIters,
    targetTol,
    targetTraceIsoCurve,
    targetIsoCurvePointsCount,
    targetComputeSensitivity,
    targetResult,
    targetActivePreset,
    targetLoading,
    targetError,
    targetUndoHardpoints,
    setTargetReferenceGeometries,
    setTargetConditions,
    setTargetFreeVariables,
    setTargetSolverConfig,
    loadTargetPreset,
    runTargetSolver,
    applyTargetSolutionToDraft,
    undoTargetSolution,
    clearTargetError,
    createRevisionFromDraft,
  } = useLabStore();

  const [subTab, setSubTab] = useState<'config' | 'diagnostics'>('config');
  const [revOpen, setRevOpen] = useState(false);
  const [revLabel, setRevLabel] = useState('');

  const vehicleA = vehicles.find((v) => v.vehicle_id === vehicleAId);
  const isFrozen = vehicleA?.manifest.status === 'frozen_release';

  const handleRun = async (forceIso: boolean) => {
    await runTargetSolver(forceIso);
    if (layout === 'sidebar') setSubTab('diagnostics');
  };

  const handleLoadPreset = async (preset: 'anti_dive_on_plane' | 'anti_dive_iso_curve') => {
    await loadTargetPreset(preset);
    if (layout === 'sidebar') setSubTab('diagnostics');
  };

  const configSections = (
    <div>
      {/* Flat Solver Parameters Strip (zero box wrapper) */}
      <section className="px-3 py-2 border-b border-[var(--line-hairline)] bg-[var(--bg-app)] space-y-2 font-mono-tabular text-[10px]">
        <div className="grid grid-cols-12 gap-2">
          <label className="col-span-6 space-y-0.5">
            <span className="text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)] block">
              Modo solver
            </span>
            <select
              value={targetSolverMode}
              onChange={(e) =>
                setTargetSolverConfig({
                  targetSolverMode: e.target.value as TargetSolverMode,
                })
              }
              className="vd-select-inline w-full text-[10px] border-b border-[var(--line-subtle)]"
            >
              <option value="min_perturbation">min_perturbation</option>
              <option value="best_compromise_lsq">best_compromise_lsq</option>
              <option value="feasibility_restoration">feasibility_restoration</option>
            </select>
          </label>
          <label className="col-span-2 space-y-0.5">
            <span className="text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)] block text-right">
              Multi
            </span>
            <input
              type="number"
              min={1}
              max={16}
              value={targetMultiStart}
              onChange={(e) =>
                setTargetSolverConfig({ targetMultiStart: Number(e.target.value) || 1 })
              }
              className="vd-input-line w-full text-right text-[10px]"
            />
          </label>
          <label className="col-span-2 space-y-0.5">
            <span className="text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)] block text-right">
              Iters
            </span>
            <input
              type="number"
              min={10}
              max={2000}
              step={10}
              value={targetMaxIters}
              onChange={(e) =>
                setTargetSolverConfig({ targetMaxIters: Number(e.target.value) || 200 })
              }
              className="vd-input-line w-full text-right text-[10px]"
            />
          </label>
          <label className="col-span-2 space-y-0.5">
            <span className="text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)] block text-right">
              Tol
            </span>
            <input
              type="number"
              step={1e-8}
              value={targetTol}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (!Number.isNaN(v) && v > 0) setTargetSolverConfig({ targetTol: v });
              }}
              className="vd-input-line w-full text-right text-[10px]"
            />
          </label>
        </div>

        <div className="flex items-center justify-between gap-2 flex-wrap pt-0.5">
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-1.5 text-[10px] text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={targetTraceIsoCurve}
                onChange={(e) =>
                  setTargetSolverConfig({ targetTraceIsoCurve: e.target.checked })
                }
              />
              <span>Trazar iso-curva</span>
            </label>
            {targetTraceIsoCurve && (
              <label className="flex items-center gap-1 text-[9px] text-[var(--text-muted)]">
                <span>pts:</span>
                <input
                  type="number"
                  min={5}
                  max={101}
                  value={targetIsoCurvePointsCount}
                  onChange={(e) =>
                    setTargetSolverConfig({
                      targetIsoCurvePointsCount: Number(e.target.value) || 25,
                    })
                  }
                  className="vd-input-line w-12 text-right text-[10px]"
                />
              </label>
            )}
          </div>
          <label className="flex items-center gap-1.5 text-[10px] text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={targetComputeSensitivity}
              onChange={(e) =>
                setTargetSolverConfig({ targetComputeSensitivity: e.target.checked })
              }
            />
            <span>∂p/∂target</span>
          </label>
        </div>
      </section>

      <ReferenceGeometryPanel
        items={targetReferenceGeometries}
        onChange={setTargetReferenceGeometries}
      />
      <ConditionBuilder
        catalog={targetMetricsCatalog}
        conditions={targetConditions}
        referenceGeometries={targetReferenceGeometries}
        onChange={setTargetConditions}
      />
      <FreeVariablesTable
        variables={targetFreeVariables}
        referenceGeometries={targetReferenceGeometries}
        onChange={setTargetFreeVariables}
      />
    </div>
  );

  const diagnosticsSection = (
    <TargetDiagnosticsPanel
      result={targetResult}
      error={targetError}
      onDismissError={clearTargetError}
      onLoadPreset={(p) => void handleLoadPreset(p)}
    />
  );

  return (
    <div className="flex flex-col h-full min-h-0 bg-[var(--bg-app)] overflow-hidden">
      {/* Compact Command Header */}
      <div className="border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] shrink-0">
        <div className="px-3 py-2 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 min-w-0">
              <Crosshair className="w-3.5 h-3.5 text-[var(--accent-gold)] shrink-0" />
              <span className="vd-sec-hdr text-[var(--text-primary)] truncate">
                Target Solver · {vehicleAId}
              </span>
              {mockMode && <PreviewTag kind="mock" />}
            </div>
            {onJumpTo3D && (
              <button
                type="button"
                onClick={onJumpTo3D}
                className="vd-btn vd-btn-ghost text-[10px] px-1.5 py-0.5 text-[var(--accent-gold-bright)]"
              >
                Ver en 3D
              </button>
            )}
          </div>

          {/* Preset Loaders (restrained hairline buttons) */}
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              disabled={targetLoading}
              onClick={() => void handleLoadPreset('anti_dive_on_plane')}
              className={`vd-btn text-[10px] py-1 ${
                targetActivePreset === 'anti_dive_on_plane' ? 'vd-btn-primary' : ''
              }`}
            >
              Ejemplo: Anti-Dive + Plano
            </button>
            <button
              type="button"
              disabled={targetLoading}
              onClick={() => void handleLoadPreset('anti_dive_iso_curve')}
              className={`vd-btn text-[10px] py-1 ${
                targetActivePreset === 'anti_dive_iso_curve' ? 'vd-btn-primary' : ''
              }`}
            >
              Ejemplo: Iso-Curva
            </button>
          </div>

          {/* Execution Bar: ONE solid gold CTA (Resolver Puntos) + hairline secondary */}
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              disabled={targetLoading}
              onClick={() => void handleRun(false)}
              className="vd-btn vd-btn-gold text-[10px] py-1"
            >
              {targetLoading ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <Play className="w-3 h-3" />
              )}
              Resolver Puntos
            </button>
            <button
              type="button"
              disabled={targetLoading}
              onClick={() => void handleRun(true)}
              className="vd-btn text-[10px] py-1"
            >
              <Spline className="w-3 h-3 text-[var(--accent-gold)]" />
              Trazar Iso-Curva
            </button>
          </div>

          {isFrozen && (
            <div className="flex items-center gap-1.5 pl-2 py-0.5 text-[10px] border-l-2 border-[var(--accent-gold)] text-[var(--accent-gold-bright)] font-mono-tabular">
              <Lock className="w-3 h-3 shrink-0" />
              <span>frozen_release: simulación permitida, Guardar / Aplicar bloqueado</span>
            </div>
          )}
        </div>

        {/* Flush Sub-Tab Switch (Configuración | Diagnóstico) */}
        {layout === 'sidebar' && (
          <div className="grid grid-cols-2 border-t border-[var(--line-hairline)] bg-[var(--bg-app)]">
            <button
              type="button"
              onClick={() => setSubTab('config')}
              className={`py-1.5 text-[10px] font-mono-tabular cursor-pointer border-r border-[var(--line-hairline)] border-b-2 transition-colors ${
                subTab === 'config'
                  ? 'border-b-[var(--accent-gold)] text-[var(--text-primary)] font-semibold'
                  : 'border-b-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Configuración ({targetConditions.length}c / {targetFreeVariables.length}v)
            </button>
            <button
              type="button"
              onClick={() => setSubTab('diagnostics')}
              className={`py-1.5 text-[10px] font-mono-tabular cursor-pointer border-b-2 flex items-center justify-center gap-1.5 transition-colors ${
                subTab === 'diagnostics'
                  ? 'border-b-[var(--accent-gold)] text-[var(--text-primary)] font-semibold'
                  : 'border-b-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              <span>Diagnóstico</span>
              {targetResult && (
                <span
                  className={`vd-dot ${
                    targetResult.feasible ? 'bg-[var(--ok)]' : 'bg-[var(--warn)]'
                  }`}
                />
              )}
              {targetError && <span className="vd-dot bg-[var(--err)]" />}
            </button>
          </div>
        )}
      </div>

      {/* Main Content Area (edge-to-edge, zero nested padding boxes) */}
      {layout === 'sidebar' ? (
        <div className="flex-1 overflow-y-auto">
          {subTab === 'config' ? configSections : diagnosticsSection}
        </div>
      ) : (
        <div className="flex-1 min-h-0 grid grid-cols-1 xl:grid-cols-12 divide-y xl:divide-y-0 xl:divide-x divide-[var(--line-hairline)] overflow-hidden">
          <div className="xl:col-span-6 overflow-y-auto">{configSections}</div>
          <div className="xl:col-span-6 overflow-y-auto">{diagnosticsSection}</div>
        </div>
      )}

      {/* Inline Create Revision Drawer */}
      {revOpen && !isFrozen && (
        <div className="px-3 py-2 border-t border-[var(--line-hairline)] bg-[var(--bg-elevated)] space-y-1.5 shrink-0">
          <div className="vd-sec-hdr text-[var(--accent-gold-bright)]">
            Crear Revisión desde Target Solver
          </div>
          <input
            type="text"
            placeholder="Etiqueta (ej. Anti-dive 45% sobre plano Y=245)"
            value={revLabel}
            onChange={(e) => setRevLabel(e.target.value)}
            className="vd-input w-full"
          />
          <div className="flex justify-end gap-1.5">
            <button type="button" onClick={() => setRevOpen(false)} className="vd-btn">
              Cancelar
            </button>
            <button
              type="button"
              onClick={async () => {
                if (targetResult) {
                  await applyTargetSolutionToDraft();
                }
                await createRevisionFromDraft(
                  revLabel || `Target Solver (${targetResult?.solver_backend ?? 'inverse'})`,
                );
                setRevLabel('');
                setRevOpen(false);
              }}
              className="vd-btn vd-btn-gold"
            >
              Confirmar Revisión
            </button>
          </div>
        </div>
      )}

      {/* Bottom Apply / Undo / Create Revision Bar (restrained hairline buttons) */}
      <div className="px-2.5 py-2 border-t border-[var(--line-hairline)] bg-[var(--bg-elevated)] flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          disabled={isFrozen || !targetResult}
          onClick={() => void applyTargetSolutionToDraft()}
          title={
            isFrozen
              ? 'Guardar / Aplicar bloqueado sobre vehículo frozen_release'
              : 'Aplicar hardpoints resueltos al borrador'
          }
          className="vd-btn vd-btn-primary flex-1 text-[10px]"
        >
          <Check className="w-3 h-3" />
          Aplicar a Borrador
        </button>

        <button
          type="button"
          disabled={!targetUndoHardpoints}
          onClick={() => void undoTargetSolution()}
          title="Restaurar original_hardpoints_m en un clic"
          className="vd-btn text-[10px]"
        >
          <RotateCcw className="w-3 h-3" />
          Deshacer
        </button>

        <button
          type="button"
          disabled={isFrozen || !targetResult}
          onClick={() => setRevOpen((v) => !v)}
          title={
            isFrozen
              ? 'Guardar / Aplicar bloqueado sobre vehículo frozen_release'
              : 'Guardar solución como revisión inmutable'
          }
          className="vd-btn text-[10px]"
        >
          <Tag className="w-3 h-3" />
          Revisión
        </button>
      </div>
    </div>
  );
};
