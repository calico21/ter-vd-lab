import React, { useEffect, useState } from 'react';
import { CheckCircle2, FileCode2, ShieldAlert, UploadCloud } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import { apiClient, ApiError } from '../../api/client.ts';
import type { ExportPromoteResponse } from '../../types/api.ts';
import { NoticeBanner } from '../../components/NoticeBanner.tsx';

export const ExportWorkspace: React.FC = () => {
  const { vehicles, vehicleAId, setBannerNotice } = useLabStore();
  const activeVehicle = vehicles.find((v) => v.vehicle_id === vehicleAId);
  const isDraft = activeVehicle?.manifest.status === 'draft';

  const [allowDraft, setAllowDraft] = useState(false);
  const [preview, setPreview] = useState<ExportPromoteResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [busy, setBusy] = useState(false);

  const runDryRun = async (overrideAllowDraft?: boolean) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await apiClient.exportPromote({
        vehicle_id: vehicleAId,
        dry_run: true,
        allow_draft: overrideAllowDraft ?? allowDraft,
      });
      setPreview(res);
    } catch (err) {
      setPreview(null);
      setErrorMsg(err instanceof ApiError ? err.detail : (err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    setAllowDraft(false);
    setConfirmOpen(false);
    void runDryRun(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vehicleAId, activeVehicle?.manifest.status]);

  const handleApplyExport = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await apiClient.exportPromote({
        vehicle_id: vehicleAId,
        dry_run: false,
        allow_draft: allowDraft,
      });
      setPreview(res);
      setConfirmOpen(false);
      setBannerNotice({
        kind: 'info',
        text: `Exportación aplicada a ${res.target_dir} (${res.files.length} archivos).`,
      });
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.detail : (err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const fileHashes = (preview?.manifest?.file_sha256 ?? {}) as Record<string, string>;
  const statusColor =
    activeVehicle?.manifest.status === 'frozen_release'
      ? 'var(--accent-gold)'
      : activeVehicle?.manifest.status === 'validated'
        ? 'var(--ok)'
        : 'var(--warn)';

  return (
    <div className="h-full flex flex-col overflow-hidden bg-[var(--bg-app)]">
      {/* Top Action Strip */}
      <div className="shrink-0 px-4 py-2.5 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)] flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="vd-sec-hdr text-[var(--text-primary)]">
            Exportar SSOT a Godot (../vehicle-dynamics)
          </div>
          <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
            POST /api/v1/export/promote · dry_run: true por defecto · Verificación SHA-256
          </div>
        </div>
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5 font-mono-tabular text-[11px] text-[var(--text-primary)]">
            <span className="vd-dot" style={{ backgroundColor: statusColor }} />
            <span>{vehicleAId}</span>
            <span className="text-[var(--text-muted)]">({activeVehicle?.manifest.status ?? '—'})</span>
          </span>
          <button
            type="button"
            disabled={busy}
            onClick={() => void runDryRun()}
            className="vd-btn vd-btn-primary"
          >
            Recalcular Dry-Run
          </button>
        </div>
      </div>

      {/* Main Scrollable Content */}
      <div className="flex-1 min-h-0 overflow-y-auto">
        <div className="max-w-5xl mx-auto border-x border-[var(--line-hairline)] min-h-full flex flex-col divide-y divide-[var(--line-hairline)]">
          {/* Draft Lock Guard */}
          {isDraft && (
            <div className="border-l-2 border-l-[var(--warn)] bg-[var(--warn-dim)] px-4 py-3 space-y-1.5">
              <div className="flex items-center gap-2 text-[var(--warn)] text-[11px] font-semibold uppercase tracking-[0.05em]">
                <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                <span>Bloqueo de seguridad · Vehículo en estado draft</span>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)]">
                La promoción a Godot requiere estado <span className="font-mono-tabular text-[var(--text-primary)]">validated</span> o{' '}
                <span className="font-mono-tabular text-[var(--text-primary)]">frozen_release</span>. Para realizar pruebas en simulador con un borrador, autoriza explícitamente{' '}
                <span className="font-mono-tabular text-[var(--text-primary)]">allow_draft</span>.
              </p>
              <label className="inline-flex items-center gap-2 text-[11px] font-mono-tabular text-[var(--text-primary)] cursor-pointer pt-0.5">
                <input
                  type="checkbox"
                  checked={allowDraft}
                  onChange={(e) => {
                    setAllowDraft(e.target.checked);
                    void runDryRun(e.target.checked);
                  }}
                />
                <span>allow_draft = true (autorizar exportación de borrador)</span>
              </label>
            </div>
          )}

          {errorMsg && <NoticeBanner kind="error" title="Export bloqueado" text={errorMsg} />}

          {/* Dry-Run Preview Results */}
          {preview && (
            <>
              {/* 3-Column Metadata Strip */}
              <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-[var(--line-hairline)] font-mono-tabular text-[11px]">
                <div className="px-4 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.08em] text-[var(--text-muted)]">
                    Directorio destino
                  </div>
                  <div className="text-[var(--accent-gold-bright)] truncate mt-0.5" title={preview.target_dir}>
                    {preview.target_dir}
                  </div>
                </div>
                <div className="px-4 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.08em] text-[var(--text-muted)]">
                    Bundle SHA-256
                  </div>
                  <div className="text-[var(--text-primary)] truncate mt-0.5">
                    {String(preview.manifest?.bundle_sha256 ?? activeVehicle?.sha256 ?? '—')}
                  </div>
                </div>
                <div className="px-4 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.08em] text-[var(--text-muted)]">
                    Estado ejecución
                  </div>
                  <div className="mt-0.5 inline-flex items-center gap-1.5 font-semibold">
                    <span
                      className="vd-dot"
                      style={{ backgroundColor: preview.applied ? 'var(--ok)' : 'var(--warn)' }}
                    />
                    <span className={preview.applied ? 'text-[var(--ok)]' : 'text-[var(--warn)]'}>
                      {preview.applied ? 'APLICADO EN DISCO' : 'DRY-RUN (VISTA PREVIA)'}
                    </span>
                  </div>
                </div>
              </div>

              {/* Filtered Runtime Files Table */}
              <div className="flex-1">
                <div className="px-4 py-2 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] vd-sec-hdr">
                  Archivos Runtime Filtrados ({preview.files.length})
                </div>
                <table className="w-full border-collapse font-mono-tabular text-[11px]">
                  <thead>
                    <tr className="border-b border-[var(--line-hairline)] text-[10px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
                      <th className="text-left px-4 py-1.5 font-medium">Archivo</th>
                      <th className="text-left px-4 py-1.5 font-medium">SHA-256</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--line-subtle)]">
                    {preview.files.map((f) => (
                      <tr key={f} className="hover:bg-[var(--bg-hover)]">
                        <td className="px-4 py-1.5 text-[var(--text-primary)] flex items-center gap-2">
                          <FileCode2 className="w-3.5 h-3.5 text-[var(--accent-gold)] shrink-0" />
                          <span>{f}</span>
                        </td>
                        <td className="px-4 py-1.5 text-[var(--text-secondary)] text-[10px]">
                          {fileHashes[f] ?? activeVehicle?.sha256 ?? '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Confirmation Bar before writing */}
              {!confirmOpen ? (
                <div className="px-4 py-3 bg-[var(--bg-elevated)] flex items-center justify-between gap-3">
                  <span className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
                    Se sobrescribirán únicamente los manifiestos y tablas runtime aprobados.
                  </span>
                  <button
                    type="button"
                    disabled={busy || (isDraft && !allowDraft)}
                    onClick={() => setConfirmOpen(true)}
                    className="vd-btn vd-btn-gold px-4 py-1.5"
                  >
                    <UploadCloud className="w-3.5 h-3.5" />
                    Promover y Escribir en ../vehicle-dynamics
                  </button>
                </div>
              ) : (
                <div className="border-l-2 border-l-[var(--ok)] bg-[var(--ok-dim)] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2 text-xs text-[var(--text-primary)]">
                    <CheckCircle2 className="w-4 h-4 text-[var(--ok)] shrink-0" />
                    <span>
                      Confirmar escritura de <strong className="font-mono-tabular">{preview.files.length}</strong> archivos en{' '}
                      <code className="font-mono-tabular text-[var(--accent-gold-bright)]">{preview.target_dir}</code>
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button type="button" onClick={() => setConfirmOpen(false)} className="vd-btn">
                      Cancelar
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleApplyExport()}
                      className="vd-btn vd-btn-gold"
                    >
                      Confirmar Escritura (dry_run=false)
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
