import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Eye, EyeOff, Plus, Trash2 } from 'lucide-react';
import type {
  PlaneDefinitionMode,
  Provenance,
  ReferenceGeometryType,
  ReferenceGeometryUiItem,
  Vec3,
} from '../../types/api.ts';
import { buildPlaneDefinitionM, detectPlaneMode, fmtFixed, mmToM, mToMm } from '../../lib/frames.ts';

interface ReferenceGeometryPanelProps {
  items: ReferenceGeometryUiItem[];
  onChange: (items: ReferenceGeometryUiItem[]) => void;
}

const PROV_OPTIONS: Provenance[] = [
  'cad_nominal',
  'measured',
  'calibrated',
  'estimated',
  'assumed',
];

const TYPE_META: Record<ReferenceGeometryType, { label: string; stripe: string; text: string }> = {
  plane: {
    label: 'PLANO',
    stripe: 'border-l-[var(--accent-gold)]',
    text: 'text-[var(--accent-gold)]',
  },
  line: {
    label: 'RECTA',
    stripe: 'border-l-[var(--warn)]',
    text: 'text-[var(--warn)]',
  },
  cylinder: {
    label: 'CILINDRO',
    stripe: 'border-l-[var(--series-b)]',
    text: 'text-[var(--series-b)]',
  },
};

function asVec3(val: unknown, fallback: Vec3): Vec3 {
  if (Array.isArray(val) && val.length === 3) {
    return [Number(val[0]) || 0, Number(val[1]) || 0, Number(val[2]) || 0];
  }
  return fallback;
}

export const ReferenceGeometryPanel: React.FC<ReferenceGeometryPanelProps> = ({
  items,
  onChange,
}) => {
  const [expandedId, setExpandedId] = useState<string | null>(items[0]?.id ?? null);

  const addGeometry = (type: ReferenceGeometryType) => {
    const idx = items.length + 1;
    let newItem: ReferenceGeometryUiItem;
    if (type === 'plane') {
      newItem = {
        id: `plane_${idx}`,
        label: `Plano ref. ${idx}`,
        type: 'plane',
        definition: buildPlaneDefinitionM('point_normal', {
          pointMm: [0, 245, 240],
          normal: [0, 1, 0],
        }),
        provenance: 'cad_nominal',
        enabled: true,
        visible: true,
        planeMode: 'point_normal',
      };
    } else if (type === 'line') {
      newItem = {
        id: `axis_${idx}`,
        label: `Eje / Recta ${idx}`,
        type: 'line',
        definition: {
          origin: [0, 0.245, 0.24],
          direction: [1, 0, 0],
        },
        provenance: 'cad_nominal',
        enabled: true,
        visible: true,
      };
    } else {
      newItem = {
        id: `rim_10in_${idx}`,
        label: `Interior llanta 10" (${idx})`,
        type: 'cylinder',
        definition: {
          axis_origin: [0, 0.57, 0.2032],
          axis_dir: [0, 1, 0],
          radius_m: 0.122,
        },
        provenance: 'cad_nominal',
        enabled: true,
        visible: true,
      };
    }
    onChange([...items, newItem]);
    setExpandedId(newItem.id);
  };

  const updateAt = (index: number, patch: Partial<ReferenceGeometryUiItem>) => {
    const next = items.map((item, i) => (i === index ? { ...item, ...patch } : item));
    onChange(next);
  };

  const removeAt = (index: number) => {
    onChange(items.filter((_, i) => i !== index));
  };

  const renderVec3Mm = (
    label: string,
    vecM: Vec3,
    onVecChangeM: (v: Vec3) => void,
    isDirection = false,
  ) => (
    <div className="grid grid-cols-12 gap-1.5 items-center">
      <span className="col-span-3 text-[9px] font-mono-tabular text-[var(--text-muted)] truncate">
        {label}
      </span>
      {([0, 1, 2] as const).map((axis) => {
        const displayVal = isDirection ? vecM[axis] : mToMm(vecM[axis]);
        return (
          <input
            key={axis}
            type="number"
            step={isDirection ? 0.1 : 1}
            value={Number(fmtFixed(displayVal, isDirection ? 3 : 2))}
            onChange={(e) => {
              const num = parseFloat(e.target.value);
              if (Number.isNaN(num)) return;
              const next: Vec3 = [...vecM] as Vec3;
              next[axis] = isDirection ? num : mmToM(num);
              onVecChangeM(next);
            }}
            aria-label={`${label} ${['X', 'Y', 'Z'][axis]}`}
            className="vd-input-line col-span-3 text-right text-[10px]"
          />
        );
      })}
    </div>
  );

  return (
    <section className="border-b border-[var(--line-hairline)]">
      {/* Flat Section Header */}
      <div className="px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] flex items-center justify-between gap-1">
        <div className="flex items-center gap-1.5">
          <span className="vd-sec-hdr">1. Geometrías de Referencia</span>
          <span className="font-mono-tabular text-[9px] text-[var(--text-muted)]">
            ({items.length})
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => addGeometry('plane')}
            className="vd-btn vd-btn-ghost text-[9px] px-1.5 py-0.5"
          >
            <Plus className="w-2.5 h-2.5" />
            Plano
          </button>
          <button
            type="button"
            onClick={() => addGeometry('line')}
            className="vd-btn vd-btn-ghost text-[9px] px-1.5 py-0.5"
          >
            <Plus className="w-2.5 h-2.5" />
            Recta
          </button>
          <button
            type="button"
            onClick={() => addGeometry('cylinder')}
            className="vd-btn vd-btn-ghost text-[9px] px-1.5 py-0.5"
          >
            <Plus className="w-2.5 h-2.5" />
            Cilindro
          </button>
        </div>
      </div>

      {/* Flat Precision Rows */}
      <div className="divide-y divide-[var(--line-subtle)]">
        {items.length === 0 && (
          <div className="px-3 py-2 text-[10px] text-[var(--text-muted)]">
            Sin entidades de referencia. Añade un plano, recta o cilindro (ej. interior llanta 10&quot;).
          </div>
        )}

        {items.map((item, idx) => {
          const isOpen = expandedId === item.id;
          const typeMeta = TYPE_META[item.type];
          const prov = item.provenance ?? 'cad_nominal';
          const planeMode: PlaneDefinitionMode =
            item.planeMode ?? detectPlaneMode(item.definition);

          return (
            <div key={`${item.id}_${idx}`} className={`border-l-2 ${typeMeta.stripe}`}>
              {/* Summary Row */}
              <div className="px-2.5 py-1.5 flex items-center justify-between gap-1 hover:bg-[var(--bg-hover)] transition-colors">
                <div className="flex items-center gap-1.5 min-w-0">
                  <button
                    type="button"
                    onClick={() => setExpandedId(isOpen ? null : item.id)}
                    className="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                    aria-label="Expandir geometría"
                  >
                    {isOpen ? (
                      <ChevronDown className="w-3 h-3" />
                    ) : (
                      <ChevronRight className="w-3 h-3" />
                    )}
                  </button>
                  <input
                    type="checkbox"
                    checked={item.enabled}
                    onChange={(e) => updateAt(idx, { enabled: e.target.checked })}
                    title="Activar/desactivar en el solver"
                  />
                  <span
                    className={`text-[9px] font-mono-tabular tracking-[0.06em] w-[52px] shrink-0 ${typeMeta.text}`}
                  >
                    {typeMeta.label}
                  </span>
                  <span className="font-mono-tabular text-[10px] text-[var(--text-primary)] truncate">
                    {item.id}
                  </span>
                  {item.label && (
                    <span className="text-[10px] text-[var(--text-muted)] truncate hidden sm:inline">
                      · {item.label}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <span className="text-[8px] font-mono-tabular uppercase tracking-[0.05em] text-[var(--text-muted)]">
                    {prov.replace('_nominal', '')}
                  </span>
                  <button
                    type="button"
                    onClick={() => updateAt(idx, { visible: !item.visible })}
                    className={`p-0.5 cursor-pointer transition-colors ${
                      item.visible
                        ? 'text-[var(--accent-gold)]'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                    }`}
                    title={item.visible ? 'Ocultar en 3D' : 'Mostrar en 3D'}
                  >
                    {item.visible ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                  </button>
                  <button
                    type="button"
                    onClick={() => removeAt(idx)}
                    className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)] cursor-pointer"
                    title="Eliminar geometría"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              </div>

              {/* Expanded Flat Editor */}
              {isOpen && (
                <div className="px-3 pb-2.5 pt-1.5 bg-[var(--bg-elevated)] border-t border-[var(--line-subtle)] space-y-2">
                  <div className="grid grid-cols-12 gap-1.5">
                    <input
                      type="text"
                      value={item.id}
                      onChange={(e) => updateAt(idx, { id: e.target.value })}
                      placeholder="id"
                      className="vd-input-line col-span-4 text-[10px]"
                    />
                    <input
                      type="text"
                      value={item.label ?? ''}
                      onChange={(e) => updateAt(idx, { label: e.target.value })}
                      placeholder="Etiqueta"
                      className="vd-input-line col-span-5 text-[10px]"
                    />
                    <select
                      value={prov}
                      onChange={(e) => updateAt(idx, { provenance: e.target.value as Provenance })}
                      className="vd-select-inline col-span-3 text-[9px] text-[var(--text-secondary)] border-b border-[var(--line-subtle)]"
                    >
                      {PROV_OPTIONS.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                  </div>

                  {item.type === 'plane' && (
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2 text-[9px] font-mono-tabular border-b border-[var(--line-subtle)] pb-1">
                        <span className="text-[var(--text-muted)] uppercase">Modo:</span>
                        {(
                          [
                            ['point_normal', 'Punto + Normal'],
                            ['three_points', '3 Puntos'],
                            ['equation', 'ax+by+cz+d=0'],
                          ] as const
                        ).map(([mKey, mLabel]) => (
                          <button
                            key={mKey}
                            type="button"
                            onClick={() => {
                              const def = buildPlaneDefinitionM(mKey, {});
                              updateAt(idx, { planeMode: mKey, definition: def });
                            }}
                            className={`pb-0.5 cursor-pointer border-b transition-colors ${
                              planeMode === mKey
                                ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)] font-semibold'
                                : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                            }`}
                          >
                            {mLabel}
                          </button>
                        ))}
                      </div>

                      {planeMode === 'point_normal' && (
                        <div className="space-y-1">
                          {renderVec3Mm(
                            'Punto [mm]',
                            asVec3(item.definition.point, [0, 0.245, 0.24]),
                            (v) =>
                              updateAt(idx, {
                                definition: {
                                  point: v,
                                  normal: asVec3(item.definition.normal, [0, 1, 0]),
                                },
                              }),
                          )}
                          {renderVec3Mm(
                            'Normal [-]',
                            asVec3(item.definition.normal, [0, 1, 0]),
                            (v) =>
                              updateAt(idx, {
                                definition: {
                                  point: asVec3(item.definition.point, [0, 0.245, 0.24]),
                                  normal: v,
                                },
                              }),
                            true,
                          )}
                        </div>
                      )}

                      {planeMode === 'three_points' && (
                        <div className="space-y-1">
                          {renderVec3Mm(
                            'P1 [mm]',
                            asVec3(item.definition.p1, [0.1, 0.245, 0.24]),
                            (v) => updateAt(idx, { definition: { ...item.definition, p1: v } }),
                          )}
                          {renderVec3Mm(
                            'P2 [mm]',
                            asVec3(item.definition.p2, [-0.1, 0.245, 0.24]),
                            (v) => updateAt(idx, { definition: { ...item.definition, p2: v } }),
                          )}
                          {renderVec3Mm(
                            'P3 [mm]',
                            asVec3(item.definition.p3, [0, 0.245, 0.34]),
                            (v) => updateAt(idx, { definition: { ...item.definition, p3: v } }),
                          )}
                        </div>
                      )}

                      {planeMode === 'equation' && (
                        <div className="grid grid-cols-4 gap-1.5 font-mono-tabular text-[9px]">
                          {(['a', 'b', 'c'] as const).map((coef) => (
                            <label key={coef} className="space-y-0.5">
                              <span className="text-[var(--text-muted)] block text-right">
                                {coef}
                              </span>
                              <input
                                type="number"
                                step={0.1}
                                value={Number(item.definition[coef] ?? (coef === 'b' ? 1 : 0))}
                                onChange={(e) => {
                                  const num = parseFloat(e.target.value);
                                  if (!Number.isNaN(num)) {
                                    updateAt(idx, {
                                      definition: { ...item.definition, [coef]: num },
                                    });
                                  }
                                }}
                                className="vd-input-line w-full text-right text-[10px]"
                              />
                            </label>
                          ))}
                          <label className="space-y-0.5">
                            <span className="text-[var(--text-muted)] block text-right">
                              d [mm]
                            </span>
                            <input
                              type="number"
                              step={1}
                              value={Number(fmtFixed(mToMm(Number(item.definition.d ?? -0.245)), 2))}
                              onChange={(e) => {
                                const num = parseFloat(e.target.value);
                                if (!Number.isNaN(num)) {
                                  updateAt(idx, {
                                    definition: { ...item.definition, d: mmToM(num) },
                                  });
                                }
                              }}
                              className="vd-input-line w-full text-right text-[10px]"
                            />
                          </label>
                        </div>
                      )}
                    </div>
                  )}

                  {item.type === 'line' && (
                    <div className="space-y-1">
                      {renderVec3Mm(
                        'Origen [mm]',
                        asVec3(item.definition.origin, [0, 0.245, 0.24]),
                        (v) => updateAt(idx, { definition: { ...item.definition, origin: v } }),
                      )}
                      {renderVec3Mm(
                        'Dir [-]',
                        asVec3(item.definition.direction, [1, 0, 0]),
                        (v) => updateAt(idx, { definition: { ...item.definition, direction: v } }),
                        true,
                      )}
                    </div>
                  )}

                  {item.type === 'cylinder' && (
                    <div className="space-y-1">
                      {renderVec3Mm(
                        'Eje org [mm]',
                        asVec3(item.definition.axis_origin, [0, 0.57, 0.2032]),
                        (v) =>
                          updateAt(idx, { definition: { ...item.definition, axis_origin: v } }),
                      )}
                      {renderVec3Mm(
                        'Eje dir [-]',
                        asVec3(item.definition.axis_dir, [0, 1, 0]),
                        (v) => updateAt(idx, { definition: { ...item.definition, axis_dir: v } }),
                        true,
                      )}
                      <div className="grid grid-cols-12 gap-1.5 items-center pt-0.5">
                        <span className="col-span-3 text-[9px] font-mono-tabular text-[var(--text-muted)]">
                          Radio [mm]
                        </span>
                        <input
                          type="number"
                          step={1}
                          min={1}
                          value={Number(
                            fmtFixed(mToMm(Number(item.definition.radius_m ?? 0.122)), 2),
                          )}
                          onChange={(e) => {
                            const num = parseFloat(e.target.value);
                            if (!Number.isNaN(num) && num > 0) {
                              updateAt(idx, {
                                definition: { ...item.definition, radius_m: mmToM(num) },
                              });
                            }
                          }}
                          className="vd-input-line col-span-4 text-right text-[10px]"
                        />
                        <button
                          type="button"
                          onClick={() =>
                            updateAt(idx, {
                              definition: {
                                axis_origin: [0, 0.57, 0.2032],
                                axis_dir: [0, 1, 0],
                                radius_m: 0.122,
                              },
                            })
                          }
                          className="vd-btn col-span-5 text-[9px] py-0.5"
                        >
                          Preset Llanta 10&quot;
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
};
