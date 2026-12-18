import React from 'react';
import { Plus, Trash2 } from 'lucide-react';
import type {
  AxisName,
  FreeVariableSpec,
  ReferenceGeometryUiItem,
  TargetCornerScope,
} from '../../types/api.ts';
import { HARDPOINT_FIELD_NAMES } from '../../types/api.ts';

interface FreeVariablesTableProps {
  variables: FreeVariableSpec[];
  referenceGeometries: ReferenceGeometryUiItem[];
  onChange: (next: FreeVariableSpec[]) => void;
}

const CORNERS: TargetCornerScope[] = ['front_axle', 'rear_axle', 'FL', 'FR', 'RL', 'RR'];
const AXES: AxisName[] = ['x', 'y', 'z'];

export const FreeVariablesTable: React.FC<FreeVariablesTableProps> = ({
  variables,
  referenceGeometries,
  onChange,
}) => {
  const totalDofEstimate = variables.reduce((acc, fv) => acc + (fv.axes?.length ?? 3), 0);

  const addVariable = () => {
    onChange([
      ...variables,
      {
        corner: 'front_axle',
        hardpoint: 'lca_front',
        axes: ['x', 'z'],
        symmetry_mirror_y: true,
        bounds_mm: { x: [-25, 25], z: [-25, 25] },
        step_weight: 1.0,
        fixed_manifold: null,
        manifold_ref_id: null,
      },
    ]);
  };

  const updateAt = (idx: number, patch: Partial<FreeVariableSpec>) => {
    onChange(variables.map((v, i) => (i === idx ? { ...v, ...patch } : v)));
  };

  const toggleAxis = (idx: number, axis: AxisName) => {
    const cur = variables[idx];
    const existing = cur.axes ?? ['x', 'y', 'z'];
    const has = existing.includes(axis);
    const nextAxes = has ? existing.filter((a) => a !== axis) : [...existing, axis];
    if (nextAxes.length === 0) return;
    const nextBounds = { ...(cur.bounds_mm ?? {}) };
    if (!has && !nextBounds[axis]) {
      nextBounds[axis] = [-25, 25];
    }
    updateAt(idx, { axes: nextAxes, bounds_mm: nextBounds });
  };

  const updateBound = (idx: number, axis: AxisName, boundIdx: 0 | 1, val: number) => {
    const cur = variables[idx];
    const prev = cur.bounds_mm?.[axis] ?? [-25, 25];
    const nextPair: [number, number] = boundIdx === 0 ? [val, prev[1]] : [prev[0], val];
    updateAt(idx, {
      bounds_mm: {
        ...(cur.bounds_mm ?? {}),
        [axis]: nextPair,
      },
    });
  };

  return (
    <section className="border-b border-[var(--line-hairline)]">
      {/* Section Header */}
      <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] flex items-center justify-between gap-1">
        <div className="flex items-center gap-2">
          <span className="vd-sec-hdr">3. Variables Libres</span>
          <span className="font-mono-tabular text-[9px] text-[var(--accent-gold)]">
            ~{totalDofEstimate} DOF
          </span>
        </div>
        <button
          type="button"
          onClick={addVariable}
          className="vd-btn vd-btn-ghost text-[9px] px-1.5 py-0.5"
        >
          <Plus className="w-2.5 h-2.5" />
          Variable
        </button>
      </div>

      {/* Flat Precision Rows (ZERO nested coordinate boxes) */}
      <div className="divide-y divide-[var(--line-subtle)]">
        {variables.length === 0 && (
          <div className="px-3 py-2 text-[10px] text-[var(--text-muted)]">
            Añade al menos un hardpoint libre para que el solver pueda desplazarlo.
          </div>
        )}

        {variables.map((fv, idx) => {
          const activeAxes = fv.axes ?? ['x', 'y', 'z'];
          const manifold = fv.fixed_manifold ?? null;
          const matchingRefs = referenceGeometries.filter(
            (g) => !manifold || g.type === manifold,
          );

          return (
            <div
              key={`${fv.hardpoint}_${idx}`}
              className="px-3 py-2 space-y-1.5 font-mono-tabular text-[10px] hover:bg-[var(--bg-hover)] transition-colors"
            >
              {/* Row 1: Corner | Hardpoint | Axes | Sim.Y | Delete */}
              <div className="flex items-center gap-1.5 flex-wrap">
                <select
                  value={fv.corner ?? 'front_axle'}
                  onChange={(e) => updateAt(idx, { corner: e.target.value as TargetCornerScope })}
                  className="vd-select-inline text-[10px] w-[86px] text-[var(--text-secondary)] border-b border-[var(--line-subtle)]"
                  title="Esquina / Eje"
                >
                  {CORNERS.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>

                <select
                  value={fv.hardpoint}
                  onChange={(e) => updateAt(idx, { hardpoint: e.target.value })}
                  className="vd-select-inline text-[10px] flex-1 min-w-[92px] text-[var(--text-primary)] font-medium border-b border-[var(--line-subtle)]"
                  title="Hardpoint"
                >
                  {HARDPOINT_FIELD_NAMES.map((hp) => (
                    <option key={hp} value={hp}>
                      {hp}
                    </option>
                  ))}
                </select>

                {/* Inline Axis Toggles (gold underline when active, zero outer box) */}
                <div className="flex items-center gap-1">
                  {AXES.map((ax) => {
                    const checked = activeAxes.includes(ax);
                    return (
                      <button
                        key={ax}
                        type="button"
                        onClick={() => toggleAxis(idx, ax)}
                        className={`px-1 py-0.5 text-[9px] uppercase cursor-pointer border-b transition-colors ${
                          checked
                            ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)] font-semibold'
                            : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                        }`}
                      >
                        {ax}
                      </button>
                    );
                  })}
                </div>

                <label
                  className="flex items-center gap-1 text-[9px] text-[var(--text-secondary)] cursor-pointer"
                  title="Simetría espejo Y (symmetry_mirror_y)"
                >
                  <input
                    type="checkbox"
                    checked={fv.symmetry_mirror_y !== false}
                    onChange={(e) => updateAt(idx, { symmetry_mirror_y: e.target.checked })}
                  />
                  <span>Sim.Y</span>
                </label>

                <button
                  type="button"
                  onClick={() => onChange(variables.filter((_, i) => i !== idx))}
                  className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)] cursor-pointer ml-auto"
                  title="Eliminar variable"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>

              {/* Row 2: Flat inline min..max bounds per active axis (mm) */}
              <div className="grid grid-cols-3 gap-2">
                {activeAxes.map((ax) => {
                  const pair = fv.bounds_mm?.[ax] ?? [-25, 25];
                  return (
                    <div
                      key={ax}
                      className="flex items-center gap-1 border-b border-[var(--line-subtle)] pb-0.5"
                    >
                      <span className="text-[9px] uppercase text-[var(--accent-gold)] w-3">
                        {ax}
                      </span>
                      <input
                        type="number"
                        step={5}
                        value={pair[0]}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) updateBound(idx, ax, 0, v);
                        }}
                        className="bg-transparent text-[var(--text-primary)] text-[10px] text-right w-full outline-none"
                        title={`Límite inf. ${ax.toUpperCase()} [mm]`}
                      />
                      <span className="text-[var(--text-muted)] text-[9px]">..</span>
                      <input
                        type="number"
                        step={5}
                        value={pair[1]}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) updateBound(idx, ax, 1, v);
                        }}
                        className="bg-transparent text-[var(--text-primary)] text-[10px] text-right w-full outline-none"
                        title={`Límite sup. ${ax.toUpperCase()} [mm]`}
                      />
                    </div>
                  );
                })}
              </div>

              {/* Row 3: step_weight + fixed_manifold + manifold_ref_id */}
              <div className="grid grid-cols-12 gap-1.5 items-center text-[9px]">
                <label className="col-span-4 flex items-center gap-1 text-[var(--text-muted)]">
                  <span>w_step</span>
                  <input
                    type="number"
                    step={0.1}
                    min={0.01}
                    value={fv.step_weight ?? 1}
                    onChange={(e) => {
                      const v = parseFloat(e.target.value);
                      if (!Number.isNaN(v) && v > 0) updateAt(idx, { step_weight: v });
                    }}
                    className="vd-input-line w-full text-right text-[9px]"
                  />
                </label>

                <select
                  value={manifold ?? ''}
                  onChange={(e) => {
                    const val = (e.target.value || null) as 'plane' | 'line' | null;
                    updateAt(idx, {
                      fixed_manifold: val,
                      manifold_ref_id: val
                        ? (referenceGeometries.find((g) => g.type === val)?.id ?? null)
                        : null,
                    });
                  }}
                  className="vd-select-inline col-span-4 text-[9px] text-[var(--text-secondary)] border-b border-[var(--line-subtle)]"
                  title="Variedad fija (fixed_manifold)"
                >
                  <option value="">Variedad: libre</option>
                  <option value="plane">plane</option>
                  <option value="line">line</option>
                </select>

                <select
                  disabled={!manifold}
                  value={fv.manifold_ref_id ?? ''}
                  onChange={(e) => updateAt(idx, { manifold_ref_id: e.target.value || null })}
                  className="vd-select-inline col-span-4 text-[9px] text-[var(--series-b)] border-b border-[var(--line-subtle)] disabled:opacity-35"
                  title="ID de referencia para fixed_manifold"
                >
                  <option value="">ref_id...</option>
                  {matchingRefs.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.id}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};
