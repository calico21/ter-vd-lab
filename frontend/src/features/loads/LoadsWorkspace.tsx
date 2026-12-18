import React, { useEffect, useRef, useState } from 'react';
import { Download, Play } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import { apiClient } from '../../api/client.ts';
import type {
  CornerForceResult,
  CornerId,
  MonteCarloResult,
  SensitivityResult,
  ToleranceClass,
} from '../../types/api.ts';
import { fmtFixed, fmtSigned } from '../../lib/frames.ts';

const LOAD_PRESETS = [
  { id: 'cornering_1p5g', label: '1.5g Cornering', fx: 0, fy: 1650, fz: 1180, mz: 42 },
  { id: 'braking_1p2g', label: '1.2g Braking', fx: -1580, fy: 0, fz: 1290, mz: 0 },
  { id: 'accel_aero', label: '1.0g Accel + Aero', fx: 1120, fy: 240, fz: 1380, mz: 12 },
];

const TOLERANCE_TABLE: Array<{ cls: ToleranceClass; label: string; sigmaMm: number }> = [
  { cls: 'cnc', label: 'CNC Mecanizado (upright/rocker)', sigmaMm: 0.1 },
  { cls: 'insert', label: 'Inserto carbono / monocasco', sigmaMm: 0.35 },
  { cls: 'welded', label: 'Chasis tubular soldado / soporte', sigmaMm: 0.6 },
];

const MC_KPI_META: Record<string, { label: string; unit: string; scale: number }> = {
  camber_gain_rad_per_m: { label: 'Camber Gain', unit: 'deg/m', scale: 180 / Math.PI },
  bump_steer_rad_per_m: { label: 'Bump Steer', unit: 'deg/m', scale: 180 / Math.PI },
  kpi_rad: { label: 'KPI', unit: 'deg', scale: 180 / Math.PI },
  caster_rad: { label: 'Caster', unit: 'deg', scale: 180 / Math.PI },
  scrub_radius_m: { label: 'Scrub Radius', unit: 'mm', scale: 1000 },
  mechanical_trail_m: { label: 'Mech. Trail', unit: 'mm', scale: 1000 },
  mr_spring: { label: 'MR Spring', unit: '—', scale: 1 },
  roll_center_height_m: { label: 'h_RC', unit: 'mm', scale: 1000 },
};

const MonteCarloQuantileCanvas: React.FC<{
  mean: number;
  std: number;
  p05: number;
  p50: number;
  p95: number;
  unit: string;
}> = ({ mean, std, p05, p50, p95, unit }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(240, Math.floor(rect.width));
    const H = Math.max(130, Math.floor(rect.height));
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0A0A0C';
    ctx.fillRect(0, 0, W, H);

    const padL = 16;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const effStd = Math.max(Math.abs(std), Math.abs(p95 - p05) / 3.29, 1e-6);
    const xMin = mean - 3.5 * effStd;
    const xMax = mean + 3.5 * effStd;
    const toX = (v: number) => padL + ((v - xMin) / (xMax - xMin)) * plotW;

    // Subtle P5-P95 shaded band (10% gold)
    const x05 = toX(p05);
    const x95 = toX(p95);
    ctx.fillStyle = 'rgba(201, 162, 75, 0.10)';
    ctx.fillRect(x05, padT, Math.max(1, x95 - x05), plotH);

    // Gaussian density bars
    const bins = 28;
    const barW = plotW / bins;
    for (let i = 0; i < bins; i++) {
      const cx = xMin + ((i + 0.5) / bins) * (xMax - xMin);
      const z = (cx - mean) / effStd;
      const dens = Math.exp(-0.5 * z * z);
      const bh = dens * (plotH - 8);
      const inBand = cx >= p05 && cx <= p95;
      ctx.fillStyle = inBand ? 'rgba(201, 162, 75, 0.45)' : 'rgba(99, 96, 89, 0.25)';
      ctx.fillRect(padL + i * barW + 1, padT + plotH - bh, Math.max(1, barW - 2), bh);
    }

    // Baseline
    ctx.strokeStyle = '#1E1E22';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    // P5, P50, P95 markers
    const markers: Array<{ val: number; label: string; color: string }> = [
      { val: p05, label: 'P5', color: '#D4943A' },
      { val: p50, label: 'P50', color: '#E0BC67' },
      { val: p95, label: 'P95', color: '#D4943A' },
    ];
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    for (const m of markers) {
      const mx = toX(m.val);
      ctx.strokeStyle = m.color;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(mx, padT);
      ctx.lineTo(mx, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = m.color;
      ctx.fillText(m.label, mx, padT - 4);
      ctx.fillStyle = '#ECEAE4';
      ctx.fillText(`${m.val.toFixed(2)}`, mx, H - 8);
    }

    ctx.fillStyle = '#636059';
    ctx.textAlign = 'right';
    ctx.fillText(`[${unit}]`, W - 8, padT - 4);
  }, [mean, std, p05, p50, p95, unit]);

  return <canvas ref={ref} className="w-full h-[145px] block border border-[var(--line-hairline)]" />;
};

export const LoadsWorkspace: React.FC = () => {
  const { vehicleAId, forcesA, setForcesA, setBannerNotice } = useLabStore();

  const [corner, setCorner] = useState<CornerId>('FL');
  const [fx, setFx] = useState(0);
  const [fy, setFy] = useState(1650);
  const [fz, setFz] = useState(1180);
  const [mz, setMz] = useState(42);
  const [forcesLoading, setForcesLoading] = useState(false);

  const [sensTarget, setSensTarget] = useState('bump_steer_rad_per_m');
  const [sensAxle, setSensAxle] = useState<'front' | 'rear'>('front');
  const [sensitivity, setSensitivity] = useState<SensitivityResult | null>(null);

  const [mcSamples, setMcSamples] = useState(300);
  const [mcSeed, setMcSeed] = useState(42);
  const [mcSigmaMm, setMcSigmaMm] = useState(0.35);
  const [mcAxle, setMcAxle] = useState<'front' | 'rear'>('front');
  const [mcResult, setMcResult] = useState<MonteCarloResult | null>(null);
  const [mcKpi, setMcKpi] = useState('bump_steer_rad_per_m');

  const runForces = async (vals?: { fx: number; fy: number; fz: number; mz: number }) => {
    const f = vals ?? { fx, fy, fz, mz };
    setForcesLoading(true);
    try {
      const res = await apiClient.forces({
        vehicle_id: vehicleAId,
        tire_forces_n: {
          FL: [f.fx, f.fy, f.fz],
          FR: [f.fx, f.fy, f.fz],
          RL: [f.fx, f.fy, f.fz],
          RR: [f.fx, f.fy, f.fz],
        },
        tire_moments_nm: {
          FL: [0, 0, f.mz],
          FR: [0, 0, f.mz],
          RL: [0, 0, f.mz],
          RR: [0, 0, f.mz],
        },
      });
      setForcesA(res.result);
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    } finally {
      setForcesLoading(false);
    }
  };

  const runSensitivity = async () => {
    try {
      const res = await apiClient.sensitivity({
        vehicle_id: vehicleAId,
        target_kpi: sensTarget,
        axle: sensAxle,
      });
      setSensitivity(res.result);
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const runMonteCarlo = async () => {
    try {
      const res = await apiClient.montecarlo({
        vehicle_id: vehicleAId,
        num_samples: mcSamples,
        sigma_hardpoint_m: mcSigmaMm / 1000,
        axle: mcAxle,
        seed: mcSeed,
      });
      setMcResult(res.result);
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  useEffect(() => {
    void runForces();
    void runSensitivity();
    void runMonteCarlo();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vehicleAId]);

  const activeCornerForce: CornerForceResult | undefined =
    forcesA?.find((c) => c.corner === corner) ?? forcesA?.[0];

  const downloadFeaJson = () => {
    if (!forcesA) return;
    const blob = new Blob(
      [
        JSON.stringify(
          {
            vehicle_id: vehicleAId,
            exported_at_utc: new Date().toISOString(),
            load_case_n_nm: { fx, fy, fz, mz },
            corners: forcesA,
          },
          null,
          2,
        ),
      ],
      { type: 'application/json' },
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${vehicleAId}_plucker_fea_loads.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const sensBars = sensitivity
    ? (sensitivity.ranked_hardpoints?.length
        ? sensitivity.ranked_hardpoints
        : Object.keys(sensitivity.jacobian_by_hardpoint)
      ).map((hp) => {
        const vec = sensitivity.jacobian_by_hardpoint[hp] ?? [0, 0, 0];
        const norm = Math.hypot(vec[0], vec[1], vec[2]);
        return { hp, vec, norm };
      })
    : [];
  const maxSensNorm = Math.max(1e-6, ...sensBars.map((b) => b.norm));

  const mcMeta = MC_KPI_META[mcKpi] ?? { label: mcKpi, unit: '', scale: 1 };
  const mcMean = (mcResult?.kpi_mean?.[mcKpi] ?? 0) * mcMeta.scale;
  const mcStd = (mcResult?.kpi_std?.[mcKpi] ?? 0) * mcMeta.scale;
  const mcP05 = (mcResult?.kpi_p05?.[mcKpi] ?? 0) * mcMeta.scale;
  const mcP50 = (mcResult?.kpi_p50?.[mcKpi] ?? 0) * mcMeta.scale;
  const mcP95 = (mcResult?.kpi_p95?.[mcKpi] ?? 0) * mcMeta.scale;

  return (
    <div className="h-full overflow-y-auto grid grid-cols-1 xl:grid-cols-12 divide-y xl:divide-y-0 xl:divide-x divide-[var(--line-hairline)] bg-[var(--bg-app)]">
      {/* LEFT 5 COLS: Plücker 6-Link Statics & ANSYS FEA Export */}
      <section className="xl:col-span-5 flex flex-col min-h-0">
        <div className="px-3 py-2 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] flex items-center justify-between gap-2">
          <div>
            <div className="vd-sec-hdr text-[var(--text-primary)]">
              Estática 3D Plücker · Cargas en Barras y Rocker
            </div>
            <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
              + Tracción · − Compresión
            </div>
          </div>
          <button type="button" onClick={downloadFeaJson} className="vd-btn text-[10px]">
            <Download className="w-3 h-3" />
            JSON FEA
          </button>
        </div>

        {/* Presets & Load Inputs */}
        <div className="px-3 py-2.5 border-b border-[var(--line-hairline)] space-y-2.5">
          <div className="flex flex-wrap gap-1.5">
            {LOAD_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setFx(p.fx);
                  setFy(p.fy);
                  setFz(p.fz);
                  setMz(p.mz);
                  void runForces(p);
                }}
                className="vd-btn text-[10px]"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-4 gap-2">
            {[
              { label: 'Fx [N]', val: fx, set: setFx },
              { label: 'Fy [N]', val: fy, set: setFy },
              { label: 'Fz [N]', val: fz, set: setFz },
              { label: 'Mz [Nm]', val: mz, set: setMz },
            ].map((item) => (
              <label key={item.label} className="flex flex-col gap-0.5 text-[9px] font-mono-tabular text-[var(--text-muted)]">
                <span className="text-right">{item.label}</span>
                <input
                  type="number"
                  value={item.val}
                  onChange={(e) => item.set(Number(e.target.value))}
                  className="vd-input-line text-right text-[11px]"
                />
              </label>
            ))}
          </div>

          <div className="flex items-center justify-between gap-2 pt-0.5">
            <div className="flex items-center gap-1">
              {(['FL', 'FR', 'RL', 'RR'] as CornerId[]).map((c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => setCorner(c)}
                  className={`px-2 py-0.5 text-[10px] font-mono-tabular cursor-pointer border-b-2 transition-colors ${
                    corner === c
                      ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)] font-semibold'
                      : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {c}
                </button>
              ))}
            </div>
            <button
              type="button"
              disabled={forcesLoading}
              onClick={() => void runForces()}
              className="vd-btn vd-btn-gold text-[10px]"
            >
              <Play className="w-3 h-3" />
              Resolver Plücker
            </button>
          </div>
        </div>

        {/* Flat 6-Link Axial Forces Precision Table */}
        {activeCornerForce && (
          <>
            <div className="border-b border-[var(--line-hairline)]">
              <table className="w-full border-collapse font-mono-tabular text-[11px]">
                <thead>
                  <tr className="border-b border-[var(--line-subtle)] bg-[var(--bg-elevated)] text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
                    <th className="text-left pl-3 pr-2 py-1.5 font-medium">Barra (Link)</th>
                    <th className="text-right px-2 py-1.5 font-medium">Fuerza Axial [N]</th>
                    <th className="text-right pl-2 pr-3 py-1.5 font-medium">Estado</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(activeCornerForce.axial_forces_n).map(([link, val]) => {
                    const tension = val >= 0;
                    return (
                      <tr
                        key={link}
                        className="border-b last:border-b-0 border-[var(--line-subtle)] hover:bg-[var(--bg-hover)]"
                      >
                        <td className="pl-3 pr-2 py-1.5 text-[var(--text-secondary)]">{link}</td>
                        <td
                          className={`px-2 py-1.5 text-right font-semibold ${
                            tension ? 'text-[var(--ok)]' : 'text-[var(--err)]'
                          }`}
                        >
                          {fmtSigned(val, 1)}
                        </td>
                        <td className="pl-2 pr-3 py-1.5 text-right text-[9px] tracking-[0.06em]">
                          <span
                            className={`inline-flex items-center gap-1.5 ${
                              tension ? 'text-[var(--ok)]' : 'text-[var(--err)]'
                            }`}
                          >
                            <span
                              className={`vd-dot ${
                                tension ? 'bg-[var(--ok)]' : 'bg-[var(--err)]'
                              }`}
                            />
                            {tension ? 'TRACCIÓN' : 'COMPRESIÓN'}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Rocker Bearing Reaction + Condition Number Strip */}
            <div className="grid grid-cols-3 divide-x divide-[var(--line-subtle)] border-b border-[var(--line-hairline)] font-mono-tabular text-[10px]">
              <div className="px-3 py-2">
                <div className="text-[9px] text-[var(--text-muted)]">Fuerza Muelle</div>
                <div className="text-[13px] text-[var(--accent-gold-bright)] font-semibold mt-0.5">
                  {fmtFixed(activeCornerForce.spring_force_n, 1)}{' '}
                  <span className="text-[9px] text-[var(--text-muted)] font-normal">N</span>
                </div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[9px] text-[var(--text-muted)]">Reacción Rocker |R|</div>
                <div className="text-[13px] text-[var(--warn)] font-semibold mt-0.5">
                  {fmtFixed(Math.hypot(...activeCornerForce.rocker_reaction_n), 1)}{' '}
                  <span className="text-[9px] text-[var(--text-muted)] font-normal">N</span>
                </div>
                <div className="text-[9px] text-[var(--text-muted)] truncate">
                  [{activeCornerForce.rocker_reaction_n.map((v) => v.toFixed(0)).join(', ')}]
                </div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[9px] text-[var(--text-muted)]">Condición κ(A)</div>
                <div
                  className={`text-[13px] font-semibold mt-0.5 ${
                    activeCornerForce.condition_number_kappa > 40
                      ? 'text-[var(--err)]'
                      : 'text-[var(--ok)]'
                  }`}
                >
                  {fmtFixed(activeCornerForce.condition_number_kappa, 2)}
                </div>
                <div className="text-[9px] text-[var(--text-muted)]">
                  res {activeCornerForce.equilibrium_residual.toExponential(1)}
                </div>
              </div>
            </div>
          </>
        )}
      </section>

      {/* RIGHT 7 COLS: IFT Sensitivity + Monte Carlo Tolerances */}
      <div className="xl:col-span-7 flex flex-col divide-y divide-[var(--line-hairline)]">
        {/* IFT Sensitivity Ranking */}
        <section>
          <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)]">
            <div>
              <div className="vd-sec-hdr text-[var(--text-primary)]">
                Sensibilidad IFT (∂KPI / ∂Hardpoint)
              </div>
              <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
                Ranking por norma euclídea del gradiente
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <select
                value={sensTarget}
                onChange={(e) => setSensTarget(e.target.value)}
                className="vd-select font-mono-tabular text-[10px]"
              >
                <option value="bump_steer_rad_per_m">bump_steer_rad_per_m</option>
                <option value="camber_gain_rad_per_m">camber_gain_rad_per_m</option>
                <option value="roll_center_height_m">roll_center_height_m</option>
                <option value="mr_spring">mr_spring</option>
              </select>
              <select
                value={sensAxle}
                onChange={(e) => setSensAxle(e.target.value as 'front' | 'rear')}
                className="vd-select font-mono-tabular text-[10px]"
              >
                <option value="front">front</option>
                <option value="rear">rear</option>
              </select>
              <button
                type="button"
                onClick={() => void runSensitivity()}
                className="vd-btn vd-btn-primary text-[10px]"
              >
                Calcular IFT
              </button>
            </div>
          </div>

          <div className="divide-y divide-[var(--line-subtle)]">
            {sensBars.map((item) => {
              const pct = Math.max(2, (item.norm / maxSensNorm) * 100);
              return (
                <div
                  key={item.hp}
                  className="grid grid-cols-12 items-center gap-2 px-3 py-1.5 font-mono-tabular text-[10px] hover:bg-[var(--bg-hover)]"
                >
                  <div className="col-span-3 text-[var(--text-primary)] truncate">{item.hp}</div>
                  <div className="col-span-5 bg-[var(--bg-elevated)] h-2.5 relative">
                    <div
                      className="h-full bg-[var(--accent-gold)]"
                      style={{ width: `${pct}%`, opacity: 0.78 }}
                    />
                  </div>
                  <div className="col-span-4 text-right text-[var(--text-secondary)] text-[9px]">
                    ‖∇‖={fmtFixed(item.norm, 2)} ({fmtSigned(item.vec[0], 1)},{' '}
                    {fmtSigned(item.vec[1], 1)}, {fmtSigned(item.vec[2], 1)})
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Tolerance Monte Carlo */}
        <section className="flex-1 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)]">
            <div>
              <div className="vd-sec-hdr text-[var(--text-primary)]">
                Monte Carlo de Tolerancias de Fabricación
              </div>
              <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
                Estadísticos P5 / P50 / P95 y tasa de convergencia
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono-tabular text-[10px]">
              <label className="flex items-center gap-1 text-[var(--text-muted)]">
                N
                <input
                  type="number"
                  min={50}
                  max={2000}
                  step={50}
                  value={mcSamples}
                  onChange={(e) => setMcSamples(Number(e.target.value))}
                  className="vd-input-line w-12 text-right"
                />
              </label>
              <label className="flex items-center gap-1 text-[var(--text-muted)]">
                σ[mm]
                <input
                  type="number"
                  min={0.05}
                  max={2.0}
                  step={0.05}
                  value={mcSigmaMm}
                  onChange={(e) => setMcSigmaMm(Number(e.target.value))}
                  className="vd-input-line w-12 text-right"
                />
              </label>
              <label className="flex items-center gap-1 text-[var(--text-muted)]">
                Seed
                <input
                  type="number"
                  value={mcSeed}
                  onChange={(e) => setMcSeed(Number(e.target.value))}
                  className="vd-input-line w-12 text-right"
                />
              </label>
              <select
                value={mcAxle}
                onChange={(e) => setMcAxle(e.target.value as 'front' | 'rear')}
                className="vd-select-inline border-b border-[var(--line-subtle)] text-[10px]"
              >
                <option value="front">front</option>
                <option value="rear">rear</option>
              </select>
              <button
                type="button"
                onClick={() => void runMonteCarlo()}
                className="vd-btn vd-btn-primary text-[10px]"
              >
                Ejecutar MC
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[var(--line-hairline)] flex-1">
            {/* Tolerance Class Flat Table */}
            <div className="lg:col-span-5 flex flex-col">
              <table className="w-full border-collapse font-mono-tabular text-[10px]">
                <thead>
                  <tr className="border-b border-[var(--line-subtle)] bg-[var(--bg-elevated)] text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
                    <th className="text-left pl-3 pr-2 py-1.5 font-medium">Clase</th>
                    <th className="text-right pl-2 pr-3 py-1.5 font-medium">σ_xyz [mm]</th>
                  </tr>
                </thead>
                <tbody>
                  {TOLERANCE_TABLE.map((t) => (
                    <tr
                      key={t.cls}
                      onClick={() => setMcSigmaMm(t.sigmaMm)}
                      className="border-b border-[var(--line-subtle)] hover:bg-[var(--bg-hover)] cursor-pointer"
                    >
                      <td className="pl-3 pr-2 py-1.5">
                        <span className="text-[var(--accent-gold)] uppercase mr-1.5">{t.cls}</span>
                        <span className="text-[var(--text-secondary)] font-sans">{t.label}</span>
                      </td>
                      <td className="pl-2 pr-3 py-1.5 text-right text-[var(--text-primary)]">
                        ±{t.sigmaMm.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {mcResult && (
                <div className="grid grid-cols-2 divide-x divide-[var(--line-subtle)] border-b border-[var(--line-hairline)] font-mono-tabular text-[10px]">
                  <div className="px-3 py-2">
                    <div className="text-[9px] text-[var(--text-muted)]">Muestras</div>
                    <div className="text-[var(--text-primary)] font-semibold mt-0.5">
                      {mcResult.num_samples}
                    </div>
                  </div>
                  <div className="px-3 py-2">
                    <div className="text-[9px] text-[var(--text-muted)]">Convergencia</div>
                    <div className="text-[var(--ok)] font-semibold mt-0.5">
                      {(mcResult.convergence_rate * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Histogram & Quantiles */}
            <div className="lg:col-span-7 p-3 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="vd-sec-hdr">Distribución KPI</span>
                <select
                  value={mcKpi}
                  onChange={(e) => setMcKpi(e.target.value)}
                  className="vd-select-inline font-mono-tabular text-[10px] border-b border-[var(--line-subtle)]"
                >
                  {Object.entries(MC_KPI_META).map(([k, m]) => (
                    <option key={k} value={k}>
                      {m.label} [{m.unit}]
                    </option>
                  ))}
                </select>
              </div>

              {mcResult && (
                <>
                  <MonteCarloQuantileCanvas
                    mean={mcMean}
                    std={mcStd}
                    p05={mcP05}
                    p50={mcP50}
                    p95={mcP95}
                    unit={mcMeta.unit}
                  />
                  <div className="grid grid-cols-5 divide-x divide-[var(--line-subtle)] border-t border-b border-[var(--line-subtle)] font-mono-tabular text-[10px] text-center">
                    {[
                      { k: 'Mean', v: mcMean },
                      { k: 'Std (σ)', v: mcStd },
                      { k: 'P5', v: mcP05 },
                      { k: 'P50', v: mcP50 },
                      { k: 'P95', v: mcP95 },
                    ].map((s) => (
                      <div key={s.k} className="py-1.5 px-1">
                        <div className="text-[9px] text-[var(--text-muted)]">{s.k}</div>
                        <div className="text-[var(--text-primary)] font-semibold mt-0.5">
                          {fmtFixed(s.v, 2)}
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
