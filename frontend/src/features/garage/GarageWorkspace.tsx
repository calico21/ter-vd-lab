import React, { useEffect, useState } from 'react';
import { Copy, GitCompare, Plus, RotateCcw, Save, Trash2 } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import { apiClient } from '../../api/client.ts';
import type {
  Hardpoints3DSchema,
  RevisionDiffResponse,
  SetupEntry,
  VehicleStatus,
} from '../../types/api.ts';
import { fmtFixed, fmtSigned } from '../../lib/frames.ts';

export const GarageWorkspace: React.FC = () => {
  const {
    vehicles,
    vehicleAId,
    setVehicleA,
    refreshVehicles,
    revisionsA,
    setDraftHardpointsA,
    setWorkspace,
    setBannerNotice,
  } = useLabStore();

  const activeVehicle = vehicles.find((v) => v.vehicle_id === vehicleAId);

  const [newId, setNewId] = useState('');
  const [newName, setNewName] = useState('');
  const [sourceId, setSourceId] = useState('ter27_4wd');
  const [newStatus, setNewStatus] = useState<VehicleStatus>('draft');

  const [editName, setEditName] = useState('');
  const [editStatus, setEditStatus] = useState<VehicleStatus>('draft');
  const [editExport, setEditExport] = useState(true);
  const [editNotes, setEditNotes] = useState('');

  const [revA, setRevA] = useState('');
  const [revB, setRevB] = useState('');
  const [diffResult, setDiffResult] = useState<RevisionDiffResponse | null>(null);
  const [diffFilter, setDiffFilter] = useState('');

  const [setups, setSetups] = useState<SetupEntry[]>([]);
  const [setupAId, setSetupAId] = useState('');
  const [setupBId, setSetupBId] = useState('');
  const [newSetupId, setNewSetupId] = useState('');
  const [editingSetupId, setEditingSetupId] = useState<string | null>(null);
  const [editingSetupJson, setEditingSetupJson] = useState('');

  useEffect(() => {
    if (!activeVehicle) return;
    setEditName(activeVehicle.manifest.display_name);
    setEditStatus(activeVehicle.manifest.status);
    setEditExport(activeVehicle.manifest.godot_export_enabled ?? true);
    setEditNotes(activeVehicle.manifest.notes ?? '');
  }, [activeVehicle]);

  useEffect(() => {
    if (revisionsA.length >= 2) {
      setRevA(revisionsA[0].revision_id);
      setRevB(revisionsA[revisionsA.length - 1].revision_id);
    } else if (revisionsA.length === 1) {
      setRevA(revisionsA[0].revision_id);
      setRevB(revisionsA[0].revision_id);
    }
  }, [revisionsA]);

  const loadSetups = async () => {
    try {
      const list = await apiClient.listSetups(vehicleAId);
      setSetups(list);
      if (list.length > 0 && !list.some((s) => s.setup_id === setupAId)) {
        setSetupAId(list[0].setup_id);
      }
      if (list.length > 1 && !list.some((s) => s.setup_id === setupBId)) {
        setSetupBId(list[1].setup_id);
      } else if (list.length === 1) {
        setSetupBId(list[0].setup_id);
      }
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  useEffect(() => {
    void loadSetups();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vehicleAId]);

  const handleCreateVehicle = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newId.trim()) return;
    try {
      await apiClient.createVehicle({
        vehicle_id: newId.trim(),
        source_vehicle_id: sourceId,
        display_name: newName.trim() || newId.trim(),
        status: newStatus,
      });
      await refreshVehicles();
      await setVehicleA(newId.trim());
      setNewId('');
      setNewName('');
      setBannerNotice({ kind: 'info', text: `Vehículo '${newId.trim()}' creado desde '${sourceId}'.` });
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const handlePatchManifest = async () => {
    try {
      await apiClient.patchVehicle(vehicleAId, {
        display_name: editName,
        status: editStatus,
        godot_export_enabled: editExport,
        notes: editNotes,
      });
      await refreshVehicles();
      setBannerNotice({ kind: 'info', text: `Manifest de '${vehicleAId}' actualizado.` });
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const handleRunDiff = async () => {
    if (!revA || !revB) return;
    try {
      const d = await apiClient.diffRevisions(vehicleAId, revA, revB);
      setDiffResult(d);
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const handleRestoreRevisionAsDraft = (revId: string) => {
    const rec = revisionsA.find((r) => r.revision_id === revId);
    const hp = rec?.payload_files?.hardpoints_3d as Hardpoints3DSchema | undefined;
    if (!hp) {
      setBannerNotice({
        kind: 'warn',
        text: `La revisión ${revId} no incluye snapshot de hardpoints embebido para restaurar.`,
      });
      return;
    }
    setDraftHardpointsA(JSON.parse(JSON.stringify(hp)));
    setWorkspace('kinematics');
    setBannerNotice({
      kind: 'info',
      text: `Revisión ${revId} cargada como borrador en Cinemática 3D. Pulsa 'Guardar' para confirmar.`,
    });
  };

  const handleCreateSetup = async () => {
    if (!newSetupId.trim()) return;
    const baseData = setups.find((s) => s.setup_id === setupAId)?.data ?? {
      spring_front_n_mm: 52.5,
      spring_rear_n_mm: 61.3,
      ride_height_front_mm: 28.0,
      ride_height_rear_mm: 31.0,
      tire_pressure_front_bar: 0.78,
      tire_pressure_rear_bar: 0.8,
      brake_bias_front_pct: 59.0,
    };
    try {
      await apiClient.createSetup(vehicleAId, { setup_id: newSetupId.trim(), data: baseData });
      setNewSetupId('');
      await loadSetups();
      setBannerNotice({ kind: 'info', text: `Setup '${newSetupId.trim()}' creado.` });
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const handleSaveSetupEdit = async () => {
    if (!editingSetupId) return;
    try {
      const parsed = JSON.parse(editingSetupJson) as Record<string, unknown>;
      await apiClient.putSetup(vehicleAId, editingSetupId, parsed);
      setEditingSetupId(null);
      await loadSetups();
      setBannerNotice({ kind: 'info', text: `Setup '${editingSetupId}' guardado.` });
    } catch (err) {
      setBannerNotice({ kind: 'error', text: `JSON inválido o error API: ${(err as Error).message}` });
    }
  };

  const handleDeleteSetup = async (sid: string) => {
    try {
      await apiClient.deleteSetup(vehicleAId, sid);
      await loadSetups();
      setBannerNotice({ kind: 'info', text: `Setup '${sid}' eliminado.` });
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const setupA = setups.find((s) => s.setup_id === setupAId);
  const setupB = setups.find((s) => s.setup_id === setupBId);
  const allSetupKeys = Array.from(
    new Set([...Object.keys(setupA?.data ?? {}), ...Object.keys(setupB?.data ?? {})]),
  );

  const filteredDeltas = (diffResult?.hardpoint_deltas ?? []).filter(
    (d) =>
      !diffFilter.trim() ||
      d.hardpoint.toLowerCase().includes(diffFilter.toLowerCase()) ||
      d.axle.toLowerCase().includes(diffFilter.toLowerCase()),
  );

  return (
    <div className="h-full overflow-y-auto grid grid-cols-1 xl:grid-cols-12 divide-y xl:divide-y-0 xl:divide-x divide-[var(--line-hairline)] bg-[var(--bg-app)]">
      {/* LEFT 4 COLS: Multi-Vehicle Fleet & Manifest */}
      <section className="xl:col-span-4 flex flex-col divide-y divide-[var(--line-hairline)]">
        <div>
          <div className="px-3 py-2 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] vd-sec-hdr text-[var(--text-primary)]">
            Flota SSOT · Vehículos Registrados
          </div>
          <div className="divide-y divide-[var(--line-subtle)] max-h-[200px] overflow-y-auto">
            {vehicles.map((v) => {
              const active = v.vehicle_id === vehicleAId;
              return (
                <button
                  key={v.vehicle_id}
                  type="button"
                  onClick={() => void setVehicleA(v.vehicle_id)}
                  className={`w-full text-left px-3 py-2 cursor-pointer flex items-center justify-between border-l-2 transition-colors ${
                    active
                      ? 'border-l-[var(--accent-gold)] bg-[var(--bg-elevated)]'
                      : 'border-l-transparent hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="min-w-0">
                    <div
                      className={`font-mono-tabular text-[11px] font-semibold truncate ${
                        active ? 'text-[var(--accent-gold-bright)]' : 'text-[var(--text-primary)]'
                      }`}
                    >
                      {v.vehicle_id}
                    </div>
                    <div className="text-[10px] text-[var(--text-muted)] truncate">
                      {v.manifest.display_name} · {v.manifest.drivetrain_layout} ·{' '}
                      {v.manifest.tire_variant}
                    </div>
                  </div>
                  <div className="text-right shrink-0 ml-2 font-mono-tabular">
                    <div className="text-[9px] uppercase tracking-[0.06em] text-[var(--text-secondary)]">
                      {v.manifest.status}
                    </div>
                    <div className="text-[9px] text-[var(--text-muted)]">
                      {v.sha256.slice(0, 8)}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Clone / Create New Vehicle */}
          <form
            onSubmit={(e) => void handleCreateVehicle(e)}
            className="p-3 border-t border-[var(--line-hairline)] space-y-2"
          >
            <div className="vd-sec-hdr">Crear / Clonar Vehículo</div>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="text"
                placeholder="ID (ej. ter27_evo2)"
                value={newId}
                onChange={(e) => setNewId(e.target.value)}
                className="vd-input"
              />
              <input
                type="text"
                placeholder="Nombre visible"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                className="vd-input"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <select
                value={sourceId}
                onChange={(e) => setSourceId(e.target.value)}
                className="vd-select font-mono-tabular"
              >
                {vehicles.map((v) => (
                  <option key={v.vehicle_id} value={v.vehicle_id}>
                    Desde: {v.vehicle_id}
                  </option>
                ))}
              </select>
              <select
                value={newStatus}
                onChange={(e) => setNewStatus(e.target.value as VehicleStatus)}
                className="vd-select font-mono-tabular"
              >
                <option value="draft">draft</option>
                <option value="validated">validated</option>
              </select>
            </div>
            <button type="submit" className="vd-btn vd-btn-primary w-full text-[10px]">
              <Copy className="w-3 h-3" />
              Clonar / Crear Vehículo
            </button>
          </form>
        </div>

        {/* Edit Manifest of Active Vehicle */}
        <div className="flex-1 flex flex-col">
          <div className="flex items-center justify-between px-3 py-2 bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)]">
            <span className="vd-sec-hdr text-[var(--text-primary)]">
              manifest.json · {vehicleAId}
            </span>
            <span className="font-mono-tabular text-[9px] text-[var(--text-muted)]">
              SHA {activeVehicle?.sha256.slice(0, 12)}
            </span>
          </div>
          <div className="p-3 space-y-2.5">
            <label className="block space-y-1 text-[10px] text-[var(--text-muted)]">
              <span>display_name</span>
              <input
                type="text"
                value={editName}
                onChange={(e) => setEditName(e.target.value)}
                className="vd-input w-full"
              />
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="block space-y-1 text-[10px] text-[var(--text-muted)]">
                <span>status</span>
                <select
                  value={editStatus}
                  onChange={(e) => setEditStatus(e.target.value as VehicleStatus)}
                  className="vd-select w-full font-mono-tabular"
                >
                  <option value="draft">draft</option>
                  <option value="validated">validated</option>
                  <option value="frozen_release">frozen_release</option>
                </select>
              </label>
              <label className="flex items-center gap-1.5 pt-4 text-[11px] text-[var(--text-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={editExport}
                  onChange={(e) => setEditExport(e.target.checked)}
                />
                <span>godot_export_enabled</span>
              </label>
            </div>
            <label className="block space-y-1 text-[10px] text-[var(--text-muted)]">
              <span>notes</span>
              <textarea
                rows={3}
                value={editNotes}
                onChange={(e) => setEditNotes(e.target.value)}
                className="vd-input w-full"
              />
            </label>
            <button
              type="button"
              onClick={() => void handlePatchManifest()}
              className="vd-btn vd-btn-gold w-full text-[10px]"
            >
              <Save className="w-3 h-3" />
              Guardar manifest.json
            </button>
          </div>
        </div>
      </section>

      {/* MIDDLE 4 COLS: Immutable Revisions & Rev A vs Rev B Diff */}
      <section className="xl:col-span-4 flex flex-col">
        <div className="px-3 py-2 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)] vd-sec-hdr text-[var(--text-primary)]">
          Revisiones Inmutables ({revisionsA.length}) y Diff
        </div>

        <div className="divide-y divide-[var(--line-subtle)] max-h-[230px] overflow-y-auto border-b border-[var(--line-hairline)]">
          {revisionsA.map((rev) => (
            <div
              key={rev.revision_id}
              className="px-3 py-2 flex items-center justify-between gap-2 hover:bg-[var(--bg-hover)]"
            >
              <div className="min-w-0">
                <div className="flex items-center gap-2 font-mono-tabular text-[10px]">
                  <span className="text-[var(--accent-gold-bright)] font-semibold">
                    {rev.revision_id}
                  </span>
                  <span className="text-[var(--text-muted)]">{rev.sha256.slice(0, 8)}</span>
                  <span className="text-[9px] uppercase text-[var(--ok)]">{rev.status}</span>
                </div>
                <div className="text-[11px] text-[var(--text-primary)] truncate">{rev.label}</div>
                <div className="text-[9px] font-mono-tabular text-[var(--text-muted)]">
                  {rev.author} · {rev.created_at_iso.slice(0, 19).replace('T', ' ')}
                </div>
              </div>
              <button
                type="button"
                onClick={() => handleRestoreRevisionAsDraft(rev.revision_id)}
                className="vd-btn text-[10px] shrink-0"
                title="Cargar esta revisión como borrador en Cinemática 3D"
              >
                <RotateCcw className="w-3 h-3" />
                Restaurar
              </button>
            </div>
          ))}
        </div>

        {/* Rev A vs Rev B Diff Controls */}
        <div className="p-3 border-b border-[var(--line-hairline)] space-y-2">
          <div className="flex items-center gap-1.5">
            <select
              value={revA}
              onChange={(e) => setRevA(e.target.value)}
              className="vd-select font-mono-tabular flex-1 text-[10px]"
            >
              {revisionsA.map((r) => (
                <option key={r.revision_id} value={r.revision_id}>
                  Rev A: {r.revision_id}
                </option>
              ))}
            </select>
            <select
              value={revB}
              onChange={(e) => setRevB(e.target.value)}
              className="vd-select font-mono-tabular flex-1 text-[10px]"
            >
              {revisionsA.map((r) => (
                <option key={r.revision_id} value={r.revision_id}>
                  Rev B: {r.revision_id}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => void handleRunDiff()}
              className="vd-btn vd-btn-primary text-[10px]"
            >
              <GitCompare className="w-3 h-3" />
              Diff
            </button>
          </div>

          <input
            type="text"
            placeholder="Filtrar hardpoint o eje..."
            value={diffFilter}
            onChange={(e) => setDiffFilter(e.target.value)}
            className="vd-input w-full text-[10px]"
          />
        </div>

        <div className="flex-1 overflow-y-auto">
          {!diffResult ? (
            <div className="p-3 text-[10px] font-mono-tabular text-[var(--text-muted)]">
              Selecciona dos revisiones y pulsa Diff para inspeccionar deltas exactos en mm.
            </div>
          ) : filteredDeltas.length === 0 && Object.keys(diffResult.changed_fields).length === 0 ? (
            <div className="p-3 text-[10px] font-mono-tabular text-[var(--ok)]">
              Sin diferencias geométricas ni de manifest entre {diffResult.rev_a} y {diffResult.rev_b}.
            </div>
          ) : (
            <table className="w-full border-collapse font-mono-tabular text-[10px]">
              <thead>
                <tr className="border-b border-[var(--line-subtle)] bg-[var(--bg-elevated)] text-[9px] text-[var(--text-muted)]">
                  <th className="text-left pl-3 pr-1 py-1.5 font-medium">Hardpoint</th>
                  <th className="text-right px-1.5 py-1.5 font-medium">ΔX</th>
                  <th className="text-right px-1.5 py-1.5 font-medium">ΔY</th>
                  <th className="text-right px-1.5 py-1.5 font-medium">ΔZ</th>
                  <th className="text-right pl-1.5 pr-3 py-1.5 font-medium">‖Δ‖ mm</th>
                </tr>
              </thead>
              <tbody>
                {filteredDeltas.map((d) => (
                  <tr
                    key={`${d.axle}.${d.hardpoint}`}
                    className="border-b border-[var(--line-subtle)] hover:bg-[var(--bg-hover)]"
                  >
                    <td className="pl-3 pr-1 py-1 text-[var(--text-primary)]">
                      <span className="text-[var(--text-muted)]">
                        {d.axle === 'front_left' ? 'F.' : 'R.'}
                      </span>
                      {d.hardpoint}
                    </td>
                    <td className="px-1.5 py-1 text-right text-[var(--text-secondary)]">
                      {d.delta_mm ? fmtSigned(d.delta_mm[0], 2) : '—'}
                    </td>
                    <td className="px-1.5 py-1 text-right text-[var(--text-secondary)]">
                      {d.delta_mm ? fmtSigned(d.delta_mm[1], 2) : '—'}
                    </td>
                    <td className="px-1.5 py-1 text-right text-[var(--text-secondary)]">
                      {d.delta_mm ? fmtSigned(d.delta_mm[2], 2) : '—'}
                    </td>
                    <td className="pl-1.5 pr-3 py-1 text-right font-semibold text-[var(--accent-gold-bright)]">
                      {fmtFixed(d.norm_delta_mm, 2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      {/* RIGHT 4 COLS: Setups CRUD & Side-by-Side Comparison */}
      <section className="xl:col-span-4 flex flex-col">
        <div className="px-3 py-2 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)] vd-sec-hdr text-[var(--text-primary)]">
          Setups de Pista ({setups.length}) · Comparativa
        </div>

        <div className="p-3 border-b border-[var(--line-hairline)] space-y-2">
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              placeholder="Nuevo setup_id (ej. rain_fsg)"
              value={newSetupId}
              onChange={(e) => setNewSetupId(e.target.value)}
              className="vd-input flex-1 text-[10px]"
            />
            <button
              type="button"
              onClick={() => void handleCreateSetup()}
              className="vd-btn vd-btn-primary text-[10px]"
            >
              <Plus className="w-3 h-3" />
              Crear
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <select
              value={setupAId}
              onChange={(e) => setSetupAId(e.target.value)}
              className="vd-select font-mono-tabular text-[10px]"
            >
              {setups.map((s) => (
                <option key={s.setup_id} value={s.setup_id}>
                  A: {s.setup_id}
                </option>
              ))}
            </select>
            <select
              value={setupBId}
              onChange={(e) => setSetupBId(e.target.value)}
              className="vd-select font-mono-tabular text-[10px]"
            >
              {setups.map((s) => (
                <option key={s.setup_id} value={s.setup_id}>
                  B: {s.setup_id}
                </option>
              ))}
            </select>
          </div>

          {setupA && (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setEditingSetupId(setupA.setup_id);
                  setEditingSetupJson(JSON.stringify(setupA.data, null, 2));
                }}
                className="vd-btn flex-1 text-[10px]"
              >
                Editar JSON ({setupA.setup_id})
              </button>
              <button
                type="button"
                disabled={setups.length <= 1}
                onClick={() => void handleDeleteSetup(setupA.setup_id)}
                className="vd-btn vd-btn-danger"
                title="Eliminar setup"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          )}

          {editingSetupId && (
            <div className="pt-2 border-t border-[var(--line-subtle)] space-y-1.5">
              <div className="text-[10px] font-mono-tabular text-[var(--accent-gold-bright)]">
                Editando {editingSetupId}
              </div>
              <textarea
                rows={7}
                value={editingSetupJson}
                onChange={(e) => setEditingSetupJson(e.target.value)}
                className="vd-input w-full text-[10px]"
              />
              <div className="flex justify-end gap-1.5">
                <button type="button" onClick={() => setEditingSetupId(null)} className="vd-btn">
                  Cancelar
                </button>
                <button
                  type="button"
                  onClick={() => void handleSaveSetupEdit()}
                  className="vd-btn vd-btn-primary"
                >
                  Guardar Setup
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Side-by-Side Comparison Precision Table */}
        <div className="flex-1 overflow-y-auto">
          <table className="w-full border-collapse font-mono-tabular text-[10px]">
            <thead>
              <tr className="border-b border-[var(--line-subtle)] bg-[var(--bg-elevated)] text-[9px] text-[var(--text-muted)]">
                <th className="text-left pl-3 pr-2 py-1.5 font-medium">Parámetro</th>
                <th className="text-right px-2 py-1.5 font-medium text-[var(--accent-gold)]">
                  {setupAId || 'A'}
                </th>
                <th className="text-right pl-2 pr-3 py-1.5 font-medium text-[var(--series-b)]">
                  {setupBId || 'B'}
                </th>
              </tr>
            </thead>
            <tbody>
              {allSetupKeys.map((k) => {
                const va = setupA?.data[k];
                const vb = setupB?.data[k];
                const diff = JSON.stringify(va) !== JSON.stringify(vb);
                return (
                  <tr
                    key={k}
                    className={`border-b border-[var(--line-subtle)] ${
                      diff ? 'bg-[var(--accent-gold-dim)]/50' : ''
                    }`}
                  >
                    <td className="pl-3 pr-2 py-1.5 text-[var(--text-secondary)]">{k}</td>
                    <td
                      className={`px-2 py-1.5 text-right ${
                        diff
                          ? 'text-[var(--accent-gold-bright)] font-semibold'
                          : 'text-[var(--text-primary)]'
                      }`}
                    >
                      {String(va ?? '—')}
                    </td>
                    <td className="pl-2 pr-3 py-1.5 text-right text-[var(--series-b)]">
                      {String(vb ?? '—')}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
