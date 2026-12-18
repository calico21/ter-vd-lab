import React, { useEffect, useMemo, useState } from 'react';
import { Upload } from 'lucide-react';
import type uPlot from 'uplot';
import { useLabStore } from '../../store/useLabStore.ts';
import { apiClient } from '../../api/client.ts';
import { UPlotChart } from '../../components/UPlotChart.tsx';
import { HeatmapCanvas } from '../../components/HeatmapCanvas.tsx';
import { MotionScrubber } from '../kinematics/MotionScrubber.tsx';
import {
  fmtSigned,
  getSweepAxis1,
  getSweepAxis2,
  mToMm,
  parseTelemetryReplayText,
  radToDeg,
} from '../../lib/frames.ts';
import type { SweepResult } from '../../types/api.ts';

const SAMPLE_REPLAY_CSV = `FL,FR,RL,RR,steer_rad
0.000,0.000,0.000,0.000,0.00
0.004,0.008,0.003,0.007,0.12
0.009,0.016,0.007,0.014,0.24
0.012,0.020,0.010,0.018,0.32
0.006,0.011,0.005,0.009,0.18
-0.004,-0.006,-0.002,-0.004,-0.08
-0.012,-0.018,-0.009,-0.015,-0.25
-0.005,-0.008,-0.003,-0.005,-0.10
0.000,0.000,0.000,0.000,0.00`;

function numericChannel(sw: SweepResult | null, key: string, scale = 1): number[] {
  const arr = sw?.channels?.[key];
  if (!arr) return [];
  return arr.map((v) => (typeof v === 'number' ? v * scale : 0));
}

export const SweepsWorkspace: React.FC = () => {
  const {
    vehicleAId,
    vehicleBId,
    motionMode,
    sweepA,
    sweepB,
    sweepCursorIndex,
    setMotionPose,
    refreshSolvePoint,
    setWorkspace,
    setBannerNotice,
  } = useLabStore();

  const [heatmapKpi, setHeatmapKpi] = useState<string>('camber_fl_rad');
  const [replaySweep, setReplaySweep] = useState<SweepResult | null>(null);
  const [replayText, setReplayText] = useState(SAMPLE_REPLAY_CSV);
  const [replayError, setReplayError] = useState<string | null>(null);
  const [heatmap2D, setHeatmap2D] = useState<SweepResult | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .sweep({
        vehicle_id: vehicleAId,
        mode: motionMode === 'heave_x_roll' ? 'heave_x_roll' : 'heave_x_steer',
        model_level: 'rigid',
        axis1_min: -0.025,
        axis1_max: 0.025,
        axis1_points: 9,
        axis2_min: motionMode === 'heave_x_roll' ? -0.04 : -0.4,
        axis2_max: motionMode === 'heave_x_roll' ? 0.04 : 0.4,
        axis2_points: 9,
      })
      .then((res) => {
        if (active) setHeatmap2D(res.result);
      })
      .catch(() => {
        // handled globally
      });
    return () => {
      active = false;
    };
  }, [vehicleAId, motionMode]);

  const activeSweepA = motionMode === 'telemetry_replay' && replaySweep ? replaySweep : sweepA;
  const activeSweepB = motionMode === 'telemetry_replay' ? null : sweepB;

  const is2DMode = motionMode === 'heave_x_roll' || motionMode === 'heave_x_steer';

  const { xVals, xLabel } = useMemo(() => {
    const raw = getSweepAxis1(activeSweepA?.axes);
    if (motionMode === 'heave') return { xVals: raw.map(mToMm), xLabel: 'Heave [mm]' };
    if (motionMode === 'roll') return { xVals: raw.map(radToDeg), xLabel: 'Roll [deg]' };
    if (motionMode === 'pitch') return { xVals: raw.map(radToDeg), xLabel: 'Pitch [deg]' };
    if (motionMode === 'steer') return { xVals: raw.map(radToDeg), xLabel: 'Steer [deg]' };
    if (motionMode === 'telemetry_replay') return { xVals: raw, xLabel: 'Sample [#]' };
    return { xVals: raw.map(mToMm), xLabel: 'Axis 1' };
  }, [activeSweepA, motionMode]);

  const handleCursorIndex = (idx: number | null) => {
    const ax1 = getSweepAxis1(activeSweepA?.axes);
    if (idx === null || !ax1.length) return;
    const rawVal = ax1[idx];
    if (rawVal === undefined) return;
    if (motionMode === 'heave') setMotionPose({ heaveM: rawVal, sweepCursorIndex: idx });
    else if (motionMode === 'roll') setMotionPose({ rollRad: rawVal, sweepCursorIndex: idx });
    else if (motionMode === 'pitch') setMotionPose({ pitchRad: rawVal, sweepCursorIndex: idx });
    else if (motionMode === 'steer') setMotionPose({ steerWheelRad: rawVal, sweepCursorIndex: idx });
    else setMotionPose({ sweepCursorIndex: idx });
    void refreshSolvePoint();
  };

  const formatDelta = (
    arrA: number[],
    arrB: number[] | null,
    unit: string,
    digits = 2,
  ): string | null => {
    if (sweepCursorIndex === null) return null;
    const va = arrA[sweepCursorIndex];
    if (va === undefined) return null;
    if (arrB && arrB[sweepCursorIndex] !== undefined) {
      const d = va - arrB[sweepCursorIndex];
      return `A:${va.toFixed(digits)} | Δ(A-B):${fmtSigned(d, digits)} ${unit}`;
    }
    return `A:${va.toFixed(digits)} ${unit}`;
  };

  const buildPairData = (
    chKey: string,
    scale = 1,
  ): { data: uPlot.AlignedData; a: number[]; b: number[] | null } => {
    const a = numericChannel(activeSweepA, chKey, scale);
    const len = Math.min(xVals.length, a.length);
    const xs = xVals.slice(0, len);
    const as = a.slice(0, len);
    if (vehicleBId && activeSweepB) {
      const b = numericChannel(activeSweepB, chKey, scale).slice(0, len);
      if (b.length === len) {
        return { data: [xs, as, b], a: as, b };
      }
    }
    return { data: [xs, as], a: as, b: null };
  };

  const runTelemetryReplay = async () => {
    setReplayError(null);
    try {
      const parsed = parseTelemetryReplayText(replayText);
      const res = await apiClient.sweep({
        vehicle_id: vehicleAId,
        telemetry_source_id: 'ui_upload',
        model_level: 'rigid',
        heave_samples_m: parsed.heave_samples_m,
        steer_wheel_samples_rad: parsed.steer_wheel_samples_rad,
        max_samples: parsed.sampleCount,
      });
      setReplaySweep(res.result);
      setBannerNotice({
        kind: 'info',
        text: `Telemetry Replay ejecutado (${parsed.sampleCount} muestras).`,
      });
    } catch (err) {
      setReplayError((err as Error).message);
    }
  };

  const camberFl = buildPairData('camber_fl_rad', 180 / Math.PI);
  const toeFl = buildPairData('toe_fl_rad', 180 / Math.PI);
  const hRcF = buildPairData('h_rc_front_m', 1000);
  const hRcR = buildPairData('h_rc_rear_m', 1000);
  const mrFl = buildPairData('mr_spring_fl', 1);
  const ack = buildPairData('ackermann_pct', 1);
  const strokeFl = buildPairData('spring_stroke_fl_m', 1000);
  const camberRl = buildPairData('camber_rl_rad', 180 / Math.PI);

  // Series A: Motorsport Gold (#C9A24B), Series B: Dashed Titanium Silver (#8C95A3)
  const pairSeries = (labelA: string, labelB: string) =>
    vehicleBId && activeSweepB
      ? [
          { label: `${labelA} (${vehicleAId})`, stroke: '#C9A24B', width: 1.8 },
          { label: `${labelB} (${vehicleBId})`, stroke: '#8C95A3', dash: [5, 4], width: 1.4 },
        ]
      : [{ label: `${labelA} (${vehicleAId})`, stroke: '#C9A24B', width: 1.8 }];

  const heatMeta: Record<string, { label: string; unit: string; scale: number }> = {
    camber_fl_rad: { label: 'Camber FL', unit: 'deg', scale: 180 / Math.PI },
    toe_fl_rad: { label: 'Toe FL', unit: 'deg', scale: 180 / Math.PI },
    mr_spring_fl: { label: 'MR Spring FL', unit: '—', scale: 1 },
    h_rc_front_m: { label: 'h_RC Front', unit: 'mm', scale: 1000 },
    ackermann_pct: { label: 'Ackermann', unit: '%', scale: 1 },
  };
  const activeHeatMeta = heatMeta[heatmapKpi] ?? heatMeta.camber_fl_rad;

  return (
    <div className="flex flex-col h-full w-full overflow-hidden bg-[var(--bg-void)]">
      <div className="flex-1 overflow-y-auto divide-y divide-[var(--line-hairline)]">
        {/* Telemetry Replay Uploader Strip */}
        {motionMode === 'telemetry_replay' && (
          <div className="bg-[var(--bg-app)] p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="vd-sec-hdr text-[var(--text-primary)]">
                  Telemetry Replay · Desplazamientos [FL, FR, RL, RR] (m) + Steer (rad)
                </div>
                <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
                  POST /api/v1/kinematics/sweep
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                <label className="vd-btn cursor-pointer text-[10px]">
                  <Upload className="w-3 h-3" />
                  Cargar archivo
                  <input
                    type="file"
                    accept=".csv,.json,.txt"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      file.text().then((txt) => setReplayText(txt));
                    }}
                  />
                </label>
                <button
                  type="button"
                  onClick={() => void runTelemetryReplay()}
                  className="vd-btn vd-btn-gold text-[10px]"
                >
                  Ejecutar Replay
                </button>
              </div>
            </div>
            <textarea
              rows={4}
              value={replayText}
              onChange={(e) => setReplayText(e.target.value)}
              className="vd-input w-full font-mono-tabular text-[10px]"
            />
            {replayError && <div className="text-[11px] text-[var(--err)]">{replayError}</div>}
          </div>
        )}

        {/* 1D Synchronized uPlot Grid (tight 1px hairline tiling) */}
        {!is2DMode && xVals.length > 0 && (
          <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-4 gap-[1px] bg-[var(--line-hairline)]">
            <UPlotChart
              title="Camber FL"
              unit="deg"
              xLabel={xLabel}
              data={camberFl.data}
              series={pairSeries('Camber FL A', 'Camber FL B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(camberFl.a, camberFl.b, '°', 2)}
            />
            <UPlotChart
              title="Toe / Bump Steer FL"
              unit="deg"
              xLabel={xLabel}
              data={toeFl.data}
              series={pairSeries('Toe FL A', 'Toe FL B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(toeFl.a, toeFl.b, '°', 3)}
            />
            <UPlotChart
              title="Roll Center Height (Front)"
              unit="mm"
              xLabel={xLabel}
              data={hRcF.data}
              series={pairSeries('h_RC F A', 'h_RC F B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(hRcF.a, hRcF.b, 'mm', 1)}
            />
            <UPlotChart
              title="Roll Center Height (Rear)"
              unit="mm"
              xLabel={xLabel}
              data={hRcR.data}
              series={pairSeries('h_RC R A', 'h_RC R B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(hRcR.a, hRcR.b, 'mm', 1)}
            />
            <UPlotChart
              title="Motion Ratio Spring FL"
              unit="—"
              xLabel={xLabel}
              data={mrFl.data}
              series={pairSeries('MR FL A', 'MR FL B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(mrFl.a, mrFl.b, '', 3)}
            />
            <UPlotChart
              title="Ackermann %"
              unit="%"
              xLabel={xLabel}
              data={ack.data}
              series={pairSeries('Ackermann A', 'Ackermann B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(ack.a, ack.b, '%', 1)}
            />
            <UPlotChart
              title="Spring Stroke FL"
              unit="mm"
              xLabel={xLabel}
              data={strokeFl.data}
              series={pairSeries('Stroke FL A', 'Stroke FL B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(strokeFl.a, strokeFl.b, 'mm', 2)}
            />
            <UPlotChart
              title="Camber RL (Eje Trasero)"
              unit="deg"
              xLabel={xLabel}
              data={camberRl.data}
              series={pairSeries('Camber RL A', 'Camber RL B')}
              syncKey="sweeps-sync"
              cursorIdx={sweepCursorIndex}
              onCursorIndex={handleCursorIndex}
              deltaText={formatDelta(camberRl.a, camberRl.b, '°', 2)}
            />
          </div>
        )}

        {/* 2D Heatmap Section */}
        <div className="bg-[var(--bg-app)]">
          <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)]">
            <div className="vd-sec-hdr text-[var(--text-primary)]">
              Mapa 2D · {motionMode === 'heave_x_roll' ? 'Heave × Roll' : 'Heave × Steer'} (9×9)
            </div>
            <label className="flex items-center gap-2 text-[10px] text-[var(--text-secondary)]">
              <span className="uppercase tracking-[0.06em] text-[var(--text-muted)]">Canal KPI:</span>
              <select
                value={heatmapKpi}
                onChange={(e) => setHeatmapKpi(e.target.value)}
                className="vd-select-inline font-mono-tabular border-b border-[var(--line-subtle)]"
              >
                {Object.entries(heatMeta).map(([k, m]) => (
                  <option key={k} value={k}>
                    {m.label} [{m.unit}]
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className={is2DMode ? 'h-[430px]' : 'h-[260px]'}>
            {heatmap2D && getSweepAxis2(heatmap2D.axes) ? (
              <HeatmapCanvas
                axis1={getSweepAxis1(heatmap2D.axes)}
                axis2={getSweepAxis2(heatmap2D.axes)!}
                values={numericChannel(heatmap2D, heatmapKpi, activeHeatMeta.scale)}
                axis1Label="Heave [mm]"
                axis2Label={motionMode === 'heave_x_roll' ? 'Roll [deg]' : 'Steer [deg]'}
                valueLabel={activeHeatMeta.label}
                unit={activeHeatMeta.unit}
                axis1Scale={1000}
                axis2Scale={180 / Math.PI}
                onSelectCell={(_i1, _i2, v1, v2) => {
                  if (motionMode === 'heave_x_roll') {
                    setMotionPose({ heaveM: v1, rollRad: v2 });
                  } else {
                    setMotionPose({ heaveM: v1, steerWheelRad: v2 });
                  }
                  void refreshSolvePoint();
                  setWorkspace('kinematics');
                  setBannerNotice({
                    kind: 'info',
                    text: `Pose 3D fijada desde mapa 2D: Heave=${mToMm(v1).toFixed(1)}mm, ${
                      motionMode === 'heave_x_roll' ? 'Roll' : 'Steer'
                    }=${radToDeg(v2).toFixed(1)}°.`,
                  });
                }}
              />
            ) : (
              <div className="p-4 text-[11px] font-mono-tabular text-[var(--text-muted)]">
                Loading 2D sweep mesh...
              </div>
            )}
          </div>
        </div>
      </div>

      <MotionScrubber />
    </div>
  );
};
