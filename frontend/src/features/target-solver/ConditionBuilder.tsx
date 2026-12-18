import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Plus, Trash2 } from 'lucide-react';
import type {
  ConditionOperator,
  ConditionSpec,
  ContactMode,
  ReferenceGeometryUiItem,
  TargetCornerScope,
  TargetMetricMetadata,
  Vec3,
} from '../../types/api.ts';
import { HARDPOINT_FIELD_NAMES } from '../../types/api.ts';
import { degToRad, fmtFixed, mmToM, mToMm, radToDeg } from '../../lib/frames.ts';

interface ConditionBuilderProps {
  catalog: TargetMetricMetadata[];
  conditions: ConditionSpec[];
  referenceGeometries: ReferenceGeometryUiItem[];
  onChange: (next: ConditionSpec[]) => void;
}

const CORNERS: TargetCornerScope[] = ['FL', 'FR', 'RL', 'RR', 'front_axle', 'rear_axle'];
const OPERATORS: ConditionOperator[] = ['==', '<=', '>=', 'between'];

// Flat 2px left-stripe color coding (ZERO loud purple/green/cyan pills)
const KIND_META: Record<
  TargetMetricMetadata['kind'],
  { label: string; stripe: string; text: string }
> = {
  kpi: {
    label: 'KPI',
    stripe: 'border-l-[var(--accent-gold)]',
    text: 'text-[var(--accent-gold)]',
  },
  plucker: {
    label: 'PLK',
    stripe: 'border-l-[var(--text-primary)]',
    text: 'text-[var(--text-primary)]',
  },
  geometry: {
    label: 'GEOM',
    stripe: 'border-l-[var(--series-b)]',
    text: 'text-[var(--series-b)]',
  },
};

const CORNER_PREFIX_MAP: Record<string, string> = {
  FL: 'front_left',
  FR: 'front_right',
  RL: 'rear_left',
  RR: 'rear_right',
  front_axle: 'front_left',
  rear_axle: 'rear_left',
};

export const ConditionBuilder: React.FC<ConditionBuilderProps> = ({
  catalog,
  conditions,
  referenceGeometries,
  onChange,
}) => {
  const [selectedMetricToAdd, setSelectedMetricToAdd] = useState<string>(
    catalog[0]?.metric ?? 'anti_dive_pct',
  );
  const [openPoseMap, setOpenPoseMap] = useState<Record<string, boolean>>({});

  const catalogByMetric = useMemo(() => {
    const map = new Map<string, TargetMetricMetadata>();
    for (const m of catalog) map.set(m.metric, m);
    return map;
  }, [catalog]);

  const groupedCatalog = useMemo(() => {
    const kpi = catalog.filter((m) => m.kind === 'kpi');
    const plucker = catalog.filter((m) => m.kind === 'plucker');
    const geometry = catalog.filter((m) => m.kind === 'geometry');
    return { kpi, plucker, geometry };
  }, [catalog]);

  const addCondition = () => {
    const meta = catalogByMetric.get(selectedMetricToAdd) ?? catalog[0];
    const metric = meta?.metric ?? selectedMetricToAdd;
    const kind = meta?.kind ?? 'kpi';
    const nextIdx = conditions.length + 1;
    const defaultTarget =
      meta?.typical_range && meta.typical_range.length === 2
        ? Number(((meta.typical_range[0] + meta.typical_range[1]) * 0.5).toFixed(3))
        : 0;

    const firstRefId = referenceGeometries.find((g) => g.enabled)?.id ?? null;

    const newCond: ConditionSpec = {
      id: `${metric.slice(0, 8)}_${nextIdx}`,
      label: `${metric} objetivo`,
      kind,
      metric,
      corner: 'FL',
      hardpoints_involved: kind === 'geometry' ? ['front_left.uca_front'] : [],
      operator: '==',
      target: kind === 'geometry' && metric === 'on_plane' ? 0 : defaultTarget,
      hard: true,
      weight: 1.0,
      reference_id: meta?.requires_reference_geometry ? firstRefId : null,
      params: {},
      pose_context: meta?.requires_pose_context
        ? {
            heave_m: 0,
            roll_rad: 0,
            pitch_rad: 0,
            steer_rad: 0,
            contact_mode: 'rigid_contact_patch',
            ext_force_n: kind === 'plucker' ? [0, 3500, 2200] : null,
            ext_moment_nm: null,
          }
        : undefined,
    };

    onChange([...conditions, newCond]);
  };

  const updateAt = (index: number, patch: Partial<ConditionSpec>) => {
    onChange(conditions.map((c, i) => (i === index ? { ...c, ...patch } : c)));
  };

  const removeAt = (index: number) => {
    onChange(conditions.filter((_, i) => i !== index));
  };

  const qualifiedHardpointOptions = useMemo(() => {
    const out: string[] = [];
    for (const prefix of ['front_left', 'front_right', 'rear_left', 'rear_right']) {
      for (const hp of HARDPOINT_FIELD_NAMES) {
        out.push(`${prefix}.${hp}`);
      }
    }
    return out;
  }, []);

  return (
    <section className="border-b border-[var(--line-hairline)]">
      {/* Section Header + Inline Add Condition Bar */}
      <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] space-y-1.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <span className="vd-sec-hdr">2. Condiciones Objetivo</span>
            <span className="font-mono-tabular text-[9px] text-[var(--text-muted)]">
              ({conditions.length})
            </span>
          </div>
          <span className="font-mono-tabular text-[9px] text-[var(--text-muted)]">
            {catalog.length} métricas
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <select
            aria-label="Seleccionar métrica a añadir"
            value={selectedMetricToAdd}
            onChange={(e) => setSelectedMetricToAdd(e.target.value)}
            className="vd-select flex-1 font-mono-tabular text-[10px] min-w-0"
          >
            <optgroup label={`KPI físico (${groupedCatalog.kpi.length})`}>
              {groupedCatalog.kpi.map((m) => (
                <option key={m.metric} value={m.metric}>
                  {m.metric} [{m.unit}]
                </option>
              ))}
            </optgroup>
            <optgroup label={`Plücker (${groupedCatalog.plucker.length})`}>
              {groupedCatalog.plucker.map((m) => (
                <option key={m.metric} value={m.metric}>
                  {m.metric} [{m.unit}]
                </option>
              ))}
            </optgroup>
            <optgroup label={`Geometría / Pertenencia (${groupedCatalog.geometry.length})`}>
              {groupedCatalog.geometry.map((m) => (
                <option key={m.metric} value={m.metric}>
                  {m.metric} [{m.unit}]
                </option>
              ))}
            </optgroup>
          </select>
          <button
            type="button"
            onClick={addCondition}
            className="vd-btn vd-btn-primary text-[10px] shrink-0"
          >
            <Plus className="w-3 h-3" />
            Añadir
          </button>
        </div>
      </div>

      {/* Column Labels Strip */}
      {conditions.length > 0 && (
        <div className="grid grid-cols-12 gap-1 px-3 py-1 bg-[var(--bg-app)] border-b border-[var(--line-subtle)] font-mono-tabular text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
          <span className="col-span-3">ID</span>
          <span className="col-span-2">Esq.</span>
          <span className="col-span-2">Op</span>
          <span className="col-span-3 text-right">Objetivo</span>
          <span className="col-span-2 text-right">Peso</span>
        </div>
      )}

      {/* Flat Precision Table Rows (ZERO nested cards, ZERO colored pills) */}
      <div className="divide-y divide-[var(--line-subtle)]">
        {conditions.length === 0 && (
          <div className="px-3 py-2 text-[10px] text-[var(--text-muted)]">
            Sin condiciones activas. Selecciona una métrica del catálogo y pulsa &quot;+ Añadir&quot;.
          </div>
        )}

        {conditions.map((cond, idx) => {
          const meta = catalogByMetric.get(cond.metric);
          const kindMeta = KIND_META[cond.kind] ?? KIND_META.kpi;
          const op = cond.operator ?? '==';
          const isBetween = op === 'between';
          const poseOpen = Boolean(openPoseMap[cond.id]);
          const isHard = cond.hard !== false;

          const targetMin = Array.isArray(cond.target) ? cond.target[0] : (cond.target ?? 0);
          const targetMax = Array.isArray(cond.target) ? cond.target[1] : (cond.target ?? 0);

          const needsRef = Boolean(meta?.requires_reference_geometry) || cond.kind === 'geometry';
          const defaultPrefix = CORNER_PREFIX_MAP[cond.corner ?? 'FL'] ?? 'front_left';

          return (
            <div
              key={`${cond.id}_${idx}`}
              className={`border-l-2 ${kindMeta.stripe} px-2.5 py-2 space-y-1.5 hover:bg-[var(--bg-hover)] transition-colors`}
            >
              {/* Row 1: Metric name + kind code + Hard/Soft text dot + delete */}
              <div className="flex items-center justify-between gap-1.5">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className={`font-mono-tabular text-[9px] tracking-[0.06em] ${kindMeta.text}`}>
                    {kindMeta.label}
                  </span>
                  <span
                    className="font-mono-tabular text-[11px] font-medium text-[var(--text-primary)] truncate"
                    title={meta?.description}
                  >
                    {cond.metric}
                  </span>
                  {meta?.unit && (
                    <span className="font-mono-tabular text-[9px] text-[var(--text-muted)]">
                      [{meta.unit}]
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => updateAt(idx, { hard: !isHard })}
                    className={`inline-flex items-center gap-1 text-[9px] font-mono-tabular tracking-[0.05em] cursor-pointer ${
                      isHard ? 'text-[var(--ok)]' : 'text-[var(--warn)]'
                    }`}
                    title="Alternar restricción Dura vs Blanda"
                  >
                    <span
                      className={`vd-dot ${isHard ? 'bg-[var(--ok)]' : 'bg-[var(--warn)]'}`}
                    />
                    {isHard ? 'DURA' : 'BLANDA'}
                  </button>
                  <button
                    type="button"
                    onClick={() => removeAt(idx)}
                    className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)] cursor-pointer"
                    title="Eliminar condición"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              </div>

              {/* Row 2: Aligned Precision Columns (ID | Corner | Op | Target | Weight) */}
              <div className="grid grid-cols-12 gap-1 items-center font-mono-tabular text-[10px]">
                <input
                  type="text"
                  value={cond.id}
                  onChange={(e) => updateAt(idx, { id: e.target.value })}
                  className="vd-input-line col-span-3 text-[10px] text-[var(--text-secondary)]"
                  title="ID de condición"
                />
                <select
                  value={cond.corner ?? 'FL'}
                  onChange={(e) => updateAt(idx, { corner: e.target.value as TargetCornerScope })}
                  className="vd-select-inline col-span-2 text-[10px] border-b border-[var(--line-subtle)]"
                  title="Esquina / Eje"
                >
                  {CORNERS.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
                <select
                  value={op}
                  onChange={(e) => {
                    const nextOp = e.target.value as ConditionOperator;
                    if (nextOp === 'between') {
                      const base = typeof cond.target === 'number' ? cond.target : 0;
                      updateAt(idx, { operator: nextOp, target: [base - 1, base + 1] });
                    } else {
                      const scalar = Array.isArray(cond.target)
                        ? cond.target[0]
                        : (cond.target ?? 0);
                      updateAt(idx, { operator: nextOp, target: scalar });
                    }
                  }}
                  className="vd-select-inline col-span-2 text-[10px] border-b border-[var(--line-subtle)] text-[var(--accent-gold-bright)]"
                  title="Operador"
                >
                  {OPERATORS.map((o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
                  ))}
                </select>

                {isBetween ? (
                  <div className="col-span-3 grid grid-cols-2 gap-1">
                    <input
                      type="number"
                      step="any"
                      value={targetMin}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        if (!Number.isNaN(v)) updateAt(idx, { target: [v, targetMax] });
                      }}
                      className="vd-input-line text-right text-[10px]"
                      title="Objetivo mínimo"
                    />
                    <input
                      type="number"
                      step="any"
                      value={targetMax}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        if (!Number.isNaN(v)) updateAt(idx, { target: [targetMin, v] });
                      }}
                      className="vd-input-line text-right text-[10px]"
                      title="Objetivo máximo"
                    />
                  </div>
                ) : (
                  <input
                    type="number"
                    step="any"
                    value={typeof cond.target === 'number' ? cond.target : targetMin}
                    onChange={(e) => {
                      const v = parseFloat(e.target.value);
                      if (!Number.isNaN(v)) updateAt(idx, { target: v });
                    }}
                    className="vd-input-line col-span-3 text-right text-[10px] !text-[var(--accent-gold-bright)] font-semibold"
                    title={`Objetivo (${meta?.unit ?? ''})`}
                  />
                )}

                <input
                  type="number"
                  step={0.1}
                  min={0}
                  value={cond.weight ?? 1}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    if (!Number.isNaN(v) && v >= 0) updateAt(idx, { weight: v });
                  }}
                  className="vd-input-line col-span-2 text-right text-[10px] text-[var(--text-secondary)]"
                  title="Peso relativo (weight)"
                />
              </div>

              {/* Row 3: Geometry bindings when applicable */}
              {needsRef && (
                <div className="grid grid-cols-12 gap-1.5 items-center text-[10px] font-mono-tabular">
                  <select
                    value={cond.reference_id ?? ''}
                    onChange={(e) => updateAt(idx, { reference_id: e.target.value || null })}
                    className="vd-select-inline col-span-5 text-[10px] text-[var(--series-b)] border-b border-[var(--line-subtle)]"
                    title="Geometría de referencia (reference_id)"
                  >
                    <option value="">Ref. geométrica...</option>
                    {referenceGeometries.map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.id} ({g.type})
                      </option>
                    ))}
                  </select>

                  <select
                    value={cond.hardpoints_involved?.[0] ?? `${defaultPrefix}.uca_front`}
                    onChange={(e) => {
                      const val = e.target.value;
                      const rest = (cond.hardpoints_involved ?? []).slice(1);
                      updateAt(idx, { hardpoints_involved: val ? [val, ...rest] : [] });
                    }}
                    className="vd-select-inline col-span-7 text-[10px] text-[var(--text-secondary)] border-b border-[var(--line-subtle)]"
                    title="Hardpoint implicado (hardpoints_involved)"
                  >
                    {qualifiedHardpointOptions.map((hp) => (
                      <option key={hp} value={hp}>
                        {hp}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {/* Row 4: Metadata + Collapsible pose_context */}
              <div className="flex items-center justify-between gap-2 text-[9px] font-mono-tabular">
                <button
                  type="button"
                  onClick={() => setOpenPoseMap((m) => ({ ...m, [cond.id]: !m[cond.id] }))}
                  className="flex items-center gap-1 text-[var(--text-muted)] hover:text-[var(--accent-gold-bright)] cursor-pointer"
                >
                  {poseOpen ? (
                    <ChevronDown className="w-3 h-3" />
                  ) : (
                    <ChevronRight className="w-3 h-3" />
                  )}
                  <span>
                    pose_context{meta?.requires_pose_context ? ' (req.)' : ''}
                  </span>
                </button>
                {meta?.typical_range && (
                  <span className="text-[var(--text-muted)] truncate">
                    rango {meta.typical_range[0]}..{meta.typical_range[1]} {meta.unit}
                  </span>
                )}
              </div>

              {poseOpen && (
                <div className="pl-2.5 pt-1.5 border-l border-[var(--line-strong)] space-y-1.5 text-[9px] font-mono-tabular">
                  <div className="grid grid-cols-4 gap-1.5">
                    <label className="space-y-0.5">
                      <span className="text-[var(--text-muted)] block text-right">Heave mm</span>
                      <input
                        type="number"
                        step={1}
                        value={Number(fmtFixed(mToMm(cond.pose_context?.heave_m ?? 0), 1))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) {
                            updateAt(idx, {
                              pose_context: { ...(cond.pose_context ?? {}), heave_m: mmToM(v) },
                            });
                          }
                        }}
                        className="vd-input-line w-full text-right text-[10px]"
                      />
                    </label>
                    <label className="space-y-0.5">
                      <span className="text-[var(--text-muted)] block text-right">Roll deg</span>
                      <input
                        type="number"
                        step={0.2}
                        value={Number(fmtFixed(radToDeg(cond.pose_context?.roll_rad ?? 0), 2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) {
                            updateAt(idx, {
                              pose_context: { ...(cond.pose_context ?? {}), roll_rad: degToRad(v) },
                            });
                          }
                        }}
                        className="vd-input-line w-full text-right text-[10px]"
                      />
                    </label>
                    <label className="space-y-0.5">
                      <span className="text-[var(--text-muted)] block text-right">Pitch deg</span>
                      <input
                        type="number"
                        step={0.2}
                        value={Number(fmtFixed(radToDeg(cond.pose_context?.pitch_rad ?? 0), 2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) {
                            updateAt(idx, {
                              pose_context: {
                                ...(cond.pose_context ?? {}),
                                pitch_rad: degToRad(v),
                              },
                            });
                          }
                        }}
                        className="vd-input-line w-full text-right text-[10px]"
                      />
                    </label>
                    <label className="space-y-0.5">
                      <span className="text-[var(--text-muted)] block text-right">Steer deg</span>
                      <input
                        type="number"
                        step={1}
                        value={Number(fmtFixed(radToDeg(cond.pose_context?.steer_rad ?? 0), 1))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) {
                            updateAt(idx, {
                              pose_context: {
                                ...(cond.pose_context ?? {}),
                                steer_rad: degToRad(v),
                              },
                            });
                          }
                        }}
                        className="vd-input-line w-full text-right text-[10px]"
                      />
                    </label>
                  </div>

                  <div className="grid grid-cols-12 gap-1.5 items-center">
                    <span className="col-span-4 text-[var(--text-muted)]">contact_mode</span>
                    <select
                      value={cond.pose_context?.contact_mode ?? 'rigid_contact_patch'}
                      onChange={(e) =>
                        updateAt(idx, {
                          pose_context: {
                            ...(cond.pose_context ?? {}),
                            contact_mode: e.target.value as ContactMode,
                          },
                        })
                      }
                      className="vd-select-inline col-span-8 text-[9px] border-b border-[var(--line-subtle)]"
                    >
                      <option value="rigid_contact_patch">rigid_contact_patch</option>
                      <option value="wheel_center">wheel_center</option>
                      <option value="tire_bottom_plane">tire_bottom_plane</option>
                    </select>
                  </div>

                  <div className="grid grid-cols-12 gap-1.5 items-center">
                    <span className="col-span-3 text-[var(--text-muted)]">F_ext [N]</span>
                    {([0, 1, 2] as const).map((a) => {
                      const fVec: Vec3 = cond.pose_context?.ext_force_n ?? [0, 0, 0];
                      return (
                        <input
                          key={a}
                          type="number"
                          step={50}
                          value={fVec[a]}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            if (Number.isNaN(v)) return;
                            const nextF: Vec3 = [...fVec] as Vec3;
                            nextF[a] = v;
                            updateAt(idx, {
                              pose_context: { ...(cond.pose_context ?? {}), ext_force_n: nextF },
                            });
                          }}
                          className="vd-input-line col-span-3 text-right text-[10px]"
                          placeholder={['Fx', 'Fy', 'Fz'][a]}
                        />
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
};
