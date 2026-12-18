import React, { useEffect, useMemo, useRef, useState } from 'react';
import { CircleDot, Flag, Pause, Play, Trash2 } from 'lucide-react';
import type uPlot from 'uplot';
import { useLabStore } from '../../store/useLabStore.ts';
import { apiClient } from '../../api/client.ts';
import { LiveTelemetrySocket } from '../../api/liveSocket.ts';
import { UPlotChart } from '../../components/UPlotChart.tsx';
import { Viewport3D } from '../../components/Viewport3D.tsx';
import { PreviewTag } from '../../components/NoticeBanner.tsx';
import type {
  LapCompareResponse,
  LapData,
  LapSummary,
  LiveTelemetryPacket,
  SolvePointResult,
} from '../../types/api.ts';
import { fmtFixed, fmtSigned } from '../../lib/frames.ts';

const GGDiagramCanvas: React.FC<{ buffer: LiveTelemetryPacket[]; latest: LiveTelemetryPacket | null }> = ({
  buffer,
  latest,
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const S = Math.max(170, Math.min(Math.floor(rect.width), Math.floor(rect.height)));
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    ctx.fillStyle = '#0A0A0C';
    ctx.fillRect(0, 0, W, H);

    const cx = W / 2;
    const cy = H / 2;
    const rMax = S * 0.42;
    const gMax = 2.0;

    // Concentric g-circles
    ctx.strokeStyle = '#19191E';
    ctx.lineWidth = 1;
    for (const g of [0.5, 1.0, 1.5, 2.0]) {
      ctx.beginPath();
      ctx.arc(cx, cy, (g / gMax) * rMax, 0, Math.PI * 2);
      ctx.stroke();
    }
    // Crosshairs
    ctx.beginPath();
    ctx.moveTo(cx - rMax, cy);
    ctx.lineTo(cx + rMax, cy);
    ctx.moveTo(cx, cy - rMax);
    ctx.lineTo(cx, cy + rMax);
    ctx.stroke();

    // Historical trail in warm motorsport gold
    for (let i = 0; i < buffer.length; i++) {
      const p = buffer[i];
      const ayG = (p.ay ?? 0) / 9.81;
      const axG = (p.ax ?? 0) / 9.81;
      const px = cx + (ayG / gMax) * rMax;
      const py = cy - (axG / gMax) * rMax;
      ctx.fillStyle = `rgba(201, 162, 75, ${0.14 + (i / Math.max(1, buffer.length)) * 0.65})`;
      ctx.fillRect(px - 1.5, py - 1.5, 3, 3);
    }

    // Current point
    if (latest) {
      const ayG = (latest.ay ?? 0) / 9.81;
      const axG = (latest.ax ?? 0) / 9.81;
      const px = cx + (ayG / gMax) * rMax;
      const py = cy - (axG / gMax) * rMax;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#E0BC67';
      ctx.fill();
      ctx.strokeStyle = '#ECEAE4';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.fillStyle = '#636059';
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText('+2g AX', cx, cy - rMax - 4);
    ctx.fillText('-2g', cx, cy + rMax + 10);
    ctx.textAlign = 'left';
    ctx.fillText('+2g AY', cx + rMax + 5, cy + 3);
  }, [buffer, latest]);

  return <canvas ref={ref} className="w-full h-[185px] block" />;
};

const FrictionCirclesCanvas: React.FC<{ latest: LiveTelemetryPacket | null }> = ({ latest }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    ctx.fillStyle = '#0A0A0C';
    ctx.fillRect(0, 0, W, H);

    const labels = ['FL', 'FR', 'RL', 'RR'];
    const centers = [
      [W * 0.27, H * 0.28],
      [W * 0.73, H * 0.28],
      [W * 0.27, H * 0.75],
      [W * 0.73, H * 0.75],
    ];
    const maxR = Math.min(W, H) * 0.19;
    const fzArr = latest?.fz_n ?? [700, 700, 700, 700];
    const fxArr = latest?.fx_n ?? [0, 0, 0, 0];
    const fyArr = latest?.fy_n ?? [0, 0, 0, 0];

    for (let i = 0; i < 4; i++) {
      const [cx, cy] = centers[i];
      const fz = Math.max(50, fzArr[i] ?? 700);
      const r = Math.min(maxR, Math.max(10, (fz / 1500) * maxR));
      const fx = fxArr[i] ?? 0;
      const fy = fyArr[i] ?? 0;
      const fCap = Math.max(100, fz * (latest?.mu_hat ?? 1.4));
      const util = Math.min(1.2, Math.hypot(fx, fy) / fCap);

      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = util > 0.9 ? '#D15B5B' : '#C9A24B';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.fillStyle = util > 0.9 ? 'rgba(209, 91, 91, 0.12)' : 'rgba(201, 162, 75, 0.08)';
      ctx.fill();

      // Force vector inside circle
      const vx = cx + (fy / fCap) * r;
      const vy = cy - (fx / fCap) * r;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(vx, vy);
      ctx.strokeStyle = util > 0.9 ? '#D15B5B' : '#E0BC67';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = '#9E9B93';
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${labels[i]} ${fz.toFixed(0)}N`, cx, cy - r - 5);
    }
  }, [latest]);

  return <canvas ref={ref} className="w-full h-[185px] block" />;
};

const TrackMapCanvas: React.FC<{
  lapData: LapData | null;
  latest: LiveTelemetryPacket | null;
  colorMode: 'speed' | 'pedals';
}> = ({ lapData, latest, colorMode }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    ctx.fillStyle = '#0A0A0C';
    ctx.fillRect(0, 0, W, H);

    const xs = lapData?.pos_x ?? [];
    const ys = lapData?.pos_y ?? [];
    if (xs.length < 2) return;

    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const pad = 18;
    const scale = Math.min(
      (W - pad * 2) / Math.max(1, maxX - minX),
      (H - pad * 2) / Math.max(1, maxY - minY),
    );
    const ox = (W - (maxX - minX) * scale) / 2;
    const oy = (H - (maxY - minY) * scale) / 2;
    const toX = (x: number) => ox + (x - minX) * scale;
    const toY = (y: number) => H - (oy + (y - minY) * scale);

    const vMax = Math.max(10, ...(lapData?.vx_ms ?? [25]));

    for (let i = 1; i < xs.length; i++) {
      const v = lapData?.vx_ms[i] ?? 15;
      const dv = (lapData?.vx_ms[i] ?? 15) - (lapData?.vx_ms[i - 1] ?? 15);
      ctx.beginPath();
      ctx.moveTo(toX(xs[i - 1]), toY(ys[i - 1]));
      ctx.lineTo(toX(xs[i]), toY(ys[i]));
      if (colorMode === 'speed') {
        const t = Math.max(0, Math.min(1, v / vMax));
        // Perceptual dark bronze -> motorsport gold -> warm champagne
        ctx.strokeStyle = t > 0.72 ? '#ECEAE4' : t > 0.42 ? '#C9A24B' : '#6A5328';
      } else {
        ctx.strokeStyle = dv < -0.15 ? '#D15B5B' : dv > 0.15 ? '#52B788' : '#8C95A3';
      }
      ctx.lineWidth = 2.6;
      ctx.stroke();
    }

    if (latest?.pos_ros && latest.pos_ros.length >= 2) {
      const px = toX(latest.pos_ros[0]);
      const py = toY(latest.pos_ros[1]);
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#ECEAE4';
      ctx.fill();
      ctx.strokeStyle = '#C9A24B';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }, [lapData, latest, colorMode]);

  return <canvas ref={ref} className="w-full h-[185px] block" />;
};

export const LiveTelemetryWorkspace: React.FC = () => {
  const { mockMode, liveStatus, setLiveStatus, setBannerNotice, layers } = useLabStore();

  const [windowSec, setWindowSec] = useState(20);
  const [buffer, setBuffer] = useState<LiveTelemetryPacket[]>([]);
  const [latest, setLatest] = useState<LiveTelemetryPacket | null>(null);
  const [laps, setLaps] = useState<LapSummary[]>([]);
  const [lapAData, setLapAData] = useState<LapData | null>(null);
  const [lapA, setLapA] = useState<number>(2);
  const [lapB, setLapB] = useState<number>(1);
  const [lapCompare, setLapCompare] = useState<LapCompareResponse | null>(null);
  const [trackColorMode, setTrackColorMode] = useState<'speed' | 'pedals'>('speed');
  const [livePose, setLivePose] = useState<SolvePointResult | null>(null);
  const [mockPlaying, setMockPlaying] = useState(false);

  const socketRef = useRef<LiveTelemetrySocket | null>(null);
  const lastPoseFetchRef = useRef(0);

  const hydrateLive = async () => {
    try {
      const [st, buf, lapList, poseRes] = await Promise.all([
        apiClient.getLiveStatus(),
        apiClient.getLiveBuffer(windowSec, 600),
        apiClient.listLiveLaps(),
        apiClient.resolveLiveKinematicsPose().catch(() => null),
      ]);
      setLiveStatus(st);
      setBuffer(buf);
      setLatest(buf[buf.length - 1] ?? null);
      setLaps(lapList);
      if (poseRes?.result) setLivePose(poseRes.result);

      if (lapList.length >= 2) {
        const aNum = lapList[lapList.length - 1].lap_number;
        const bNum = lapList[0].lap_number;
        setLapA(aNum);
        setLapB(bNum);
        const [cmp, fullA] = await Promise.all([
          apiClient.compareLiveLaps(aNum, bNum),
          apiClient.getLiveLap(aNum),
        ]);
        setLapCompare(cmp);
        setLapAData(fullA);
      } else if (lapList.length === 1) {
        const full = await apiClient.getLiveLap(lapList[0].lap_number);
        setLapAData(full);
      }
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  useEffect(() => {
    void hydrateLive();

    const sock = new LiveTelemetrySocket({
      onFrame: (pkt) => {
        setLatest(pkt);
        setBuffer((prev) => {
          const next = [...prev, pkt];
          return next.length > 360 ? next.slice(-360) : next;
        });
        const now = performance.now();
        if (now - lastPoseFetchRef.current > 220) {
          lastPoseFetchRef.current = now;
          void apiClient.resolveLiveKinematicsPose().then((r) => setLivePose(r.result)).catch(() => {});
        }
      },
      onLapCompleted: () => {
        void apiClient.listLiveLaps().then(setLaps).catch(() => {});
      },
      onStatusChange: (connected) => {
        setLiveStatus({
          ...(useLabStore.getState().liveStatus ?? {
            listening: true,
            bind_host: '127.0.0.1',
            bind_port: 9876,
            packets_received: 0,
            packets_dropped: 0,
            connected,
          }),
          connected,
        });
      },
    });
    socketRef.current = sock;
    sock.connect(false);

    return () => {
      sock.disconnect();
      socketRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mockMode]);

  const handleCompareLaps = async (a: number, b: number) => {
    setLapA(a);
    setLapB(b);
    try {
      const [cmp, fullA] = await Promise.all([
        apiClient.compareLiveLaps(a, b),
        apiClient.getLiveLap(a),
      ]);
      setLapCompare(cmp);
      setLapAData(fullA);
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  const toggleMockPlayback = () => {
    const next = !mockPlaying;
    setMockPlaying(next);
    socketRef.current?.setMockPlaying(next);
  };

  const toggleRecording = async () => {
    const next = !liveStatus?.recording_enabled;
    const st = await apiClient.setLiveRecording({ enabled: next, label: 'pitwall' });
    setLiveStatus(st);
  };

  const handleResetLap = async () => {
    await apiClient.resetLiveLap();
    const st = await apiClient.getLiveStatus();
    setLiveStatus(st);
  };

  const handleClearBuffer = async () => {
    const st = await apiClient.clearLiveBuffer();
    setLiveStatus(st);
    setBuffer([]);
  };

  const isSynthetic = Boolean(latest?.synthetic_preview || laps.some((l) => l.synthetic_preview));

  // Rolling uPlot AlignedData
  const rollingData = useMemo(() => {
    const ts = buffer.map((p, i) => p.t_sim_s ?? i * 0.1);
    const vx = buffer.map((p) => p.vx ?? 0);
    const ax = buffer.map((p) => p.ax ?? 0);
    const ay = buffer.map((p) => p.ay ?? 0);
    const thr = buffer.map((p) => (p.throttle ?? 0) * 100);
    const brk = buffer.map((p) => (p.brake ?? 0) * 100);
    const pDc = buffer.map((p) => p.p_dc_kw ?? 0);
    const mzReq = buffer.map((p) => p.mz_req_nm ?? 0);
    return {
      speed: [ts, vx] as uPlot.AlignedData,
      accel: [ts, ax, ay] as uPlot.AlignedData,
      pedals: [ts, thr, brk] as uPlot.AlignedData,
      power: [ts, pDc, mzReq] as uPlot.AlignedData,
    };
  }, [buffer]);

  const compareData = useMemo(() => {
    if (!lapCompare) return null;
    return {
      vx: [lapCompare.dist_m, lapCompare.vx_a_ms, lapCompare.vx_b_ms] as uPlot.AlignedData,
      ay: [lapCompare.dist_m, lapCompare.ay_a_g, lapCompare.ay_b_g] as uPlot.AlignedData,
      dt: [lapCompare.dist_m, lapCompare.delta_t_s] as uPlot.AlignedData,
    };
  }, [lapCompare]);

  return (
    <div className="h-full overflow-y-auto bg-[var(--bg-app)] divide-y divide-[var(--line-hairline)]">
      {/* Live Status & Controls Bar */}
      <div className="px-3 py-1.5 bg-[var(--bg-elevated)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-3 font-mono-tabular text-[10px]">
          <span className="inline-flex items-center gap-1.5 font-semibold tracking-[0.04em]">
            <span
              className="vd-dot"
              style={{ backgroundColor: liveStatus?.connected ? 'var(--ok)' : 'var(--err)' }}
            />
            <span className={liveStatus?.connected ? 'text-[var(--ok)]' : 'text-[var(--err)]'}>
              {liveStatus?.connected ? 'UDP/WS LIVE' : 'OFFLINE'}
            </span>
          </span>
          {isSynthetic && <PreviewTag kind="synthetic" />}
          <span className="text-[var(--text-muted)]">
            Hz <strong className="text-[var(--text-primary)]">{fmtFixed(liveStatus?.effective_hz, 0)}</strong>
          </span>
          <span className="text-[var(--text-muted)]">
            RX/Drop{' '}
            <strong className="text-[var(--text-primary)]">
              {liveStatus?.packets_received ?? 0}/{liveStatus?.packets_dropped ?? 0}
            </strong>
          </span>
          <span className="text-[var(--text-muted)]">
            Age{' '}
            <strong className="text-[var(--text-primary)]">
              {liveStatus?.last_packet_age_s !== null && liveStatus?.last_packet_age_s !== undefined
                ? `${(liveStatus.last_packet_age_s * 1000).toFixed(0)}ms`
                : '—'}
            </strong>
          </span>
          <span className="text-[var(--text-muted)]">
            Car <strong className="text-[var(--accent-gold-bright)]">{liveStatus?.active_vehicle_id ?? '—'}</strong>{' '}
            ({liveStatus?.active_setup_name ?? '—'})
          </span>
          <span className="text-[var(--text-muted)]">
            Track <strong className="text-[var(--text-primary)]">{liveStatus?.active_track ?? '—'}</strong>
          </span>
          {latest?.export_sha256 && (
            <span className="text-[var(--text-muted)]">SHA {latest.export_sha256.slice(0, 8)}</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {mockMode && (
            <button
              type="button"
              onClick={toggleMockPlayback}
              className={`vd-btn ${mockPlaying ? 'vd-btn-amber' : 'vd-btn-gold'}`}
            >
              {mockPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              {mockPlaying ? 'Pausa Replay' : 'Reproducir Sample'}
            </button>
          )}
          <select
            value={windowSec}
            onChange={(e) => setWindowSec(Number(e.target.value))}
            className="vd-select font-mono-tabular"
            aria-label="Ventana rolling"
          >
            <option value={10}>10 s</option>
            <option value={20}>20 s</option>
            <option value={60}>60 s</option>
          </select>
          <button
            type="button"
            onClick={() => void toggleRecording()}
            className={`vd-btn ${liveStatus?.recording_enabled ? 'vd-btn-danger' : ''}`}
          >
            <CircleDot className="w-3 h-3" />
            {liveStatus?.recording_enabled ? 'Stop Rec' : 'Start Rec'}
          </button>
          <button type="button" onClick={() => void handleResetLap()} className="vd-btn">
            <Flag className="w-3 h-3" />
            Reset Lap
          </button>
          <button type="button" onClick={() => void handleClearBuffer()} className="vd-btn">
            <Trash2 className="w-3 h-3" />
            Clear
          </button>
        </div>
      </div>

      {/* Live Flags + 4-Corner Thermal Readout Strip */}
      <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[var(--line-hairline)]">
        <div className="lg:col-span-5 px-3 py-2 flex flex-wrap items-center justify-between gap-3 font-mono-tabular text-[11px]">
          <div className="flex items-center gap-3 text-[10px]">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="vd-dot"
                style={{ backgroundColor: latest?.tc_active ? 'var(--warn)' : 'var(--line-strong)' }}
              />
              <span className={latest?.tc_active ? 'text-[var(--warn)] font-semibold' : 'text-[var(--text-muted)]'}>
                TC {latest?.tc_active ? 'ON' : 'OFF'}
              </span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="vd-dot"
                style={{ backgroundColor: latest?.abs_active ? 'var(--warn)' : 'var(--line-strong)' }}
              />
              <span className={latest?.abs_active ? 'text-[var(--warn)] font-semibold' : 'text-[var(--text-muted)]'}>
                ABS {latest?.abs_active ? 'ON' : 'OFF'}
              </span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="vd-dot"
                style={{ backgroundColor: latest?.front_stalled ? 'var(--err)' : 'var(--ok)' }}
              />
              <span className={latest?.front_stalled ? 'text-[var(--err)] font-semibold' : 'text-[var(--ok)]'}>
                {latest?.front_stalled ? 'DIFFUSER STALL' : 'AERO ATTACHED'}
              </span>
            </span>
          </div>

          <div className="flex items-center gap-3 text-[10px]">
            <span className="text-[var(--text-muted)]">
              Vx <strong className="text-[var(--accent-gold-bright)]">{fmtFixed(latest?.vx, 1)} m/s</strong>
            </span>
            <span className="text-[var(--text-muted)]">
              P_DC <strong className="text-[var(--text-primary)]">{fmtSigned(latest?.p_dc_kw, 1)} kW</strong>
            </span>
            <span className="text-[var(--text-muted)]">
              SoC <strong className="text-[var(--ok)]">{fmtFixed((latest?.soc ?? 0) * 100, 1)}%</strong>
            </span>
          </div>
        </div>

        <div className="lg:col-span-7 grid grid-cols-4 divide-x divide-[var(--line-hairline)] font-mono-tabular text-[10px]">
          {(['FL', 'FR', 'RL', 'RR'] as const).map((cid, i) => {
            const tTire = latest?.t_tire_c?.[i];
            const tDisc = latest?.t_disc_c?.[i];
            return (
              <div key={cid} className="px-3 py-1.5 flex justify-between items-center">
                <span className="font-semibold text-[var(--text-secondary)]">{cid}</span>
                <div className="text-right">
                  <div className="text-[var(--text-primary)]">Tire {fmtFixed(tTire, 1)}°C</div>
                  <div className={tDisc && tDisc > 300 ? 'text-[var(--err)]' : 'text-[var(--warn)]'}>
                    Disc {fmtFixed(tDisc, 0)}°C
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Rolling uPlot Telemetry Strips */}
      <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-[var(--line-hairline)]">
        <UPlotChart
          title="Velocidad vx"
          unit="m/s"
          xLabel="t [s]"
          height={140}
          syncKey="live-rolling"
          data={rollingData.speed}
          series={[{ label: 'vx', stroke: '#C9A24B', width: 1.6 }]}
        />
        <UPlotChart
          title="Aceleraciones ax / ay"
          unit="m/s²"
          xLabel="t [s]"
          height={140}
          syncKey="live-rolling"
          data={rollingData.accel}
          series={[
            { label: 'ax', stroke: '#C9A24B', width: 1.5 },
            { label: 'ay', stroke: '#8C95A3', width: 1.5 },
          ]}
        />
        <UPlotChart
          title="Pedales Throttle / Brake"
          unit="%"
          xLabel="t [s]"
          height={140}
          syncKey="live-rolling"
          data={rollingData.pedals}
          series={[
            { label: 'Throttle', stroke: '#52B788', width: 1.5 },
            { label: 'Brake', stroke: '#D15B5B', width: 1.5 },
          ]}
        />
        <UPlotChart
          title="P_DC [kW] & Mz_TV [Nm]"
          unit="kW / Nm"
          xLabel="t [s]"
          height={140}
          syncKey="live-rolling"
          data={rollingData.power}
          series={[
            { label: 'p_dc_kw', stroke: '#C9A24B', width: 1.5 },
            { label: 'mz_req', stroke: '#8C95A3', dash: [4, 3], width: 1.3 },
          ]}
        />
      </div>

      {/* Middle Row: G-G Diagram, 4 Friction/Fz Circles, 2D Track Map, Live 3D Rig */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-[var(--line-hairline)]">
        <div>
          <div className="px-3 py-1.5 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] vd-sec-hdr">
            Diagrama G-G (ax vs ay)
          </div>
          <GGDiagramCanvas buffer={buffer} latest={latest} />
        </div>

        <div>
          <div className="px-3 py-1.5 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] vd-sec-hdr">
            4 Círculos Fricción / Carga Fz
          </div>
          <FrictionCirclesCanvas latest={latest} />
        </div>

        <div>
          <div className="px-3 py-1 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] flex items-center justify-between">
            <span className="vd-sec-hdr">Mapa 2D (pos_ros)</span>
            <select
              value={trackColorMode}
              onChange={(e) => setTrackColorMode(e.target.value as 'speed' | 'pedals')}
              className="vd-select-inline text-[10px]"
            >
              <option value="speed">Velocidad</option>
              <option value="pedals">Freno/Gas</option>
            </select>
          </div>
          <TrackMapCanvas lapData={lapAData} latest={latest} colorMode={trackColorMode} />
        </div>

        <div className="flex flex-col">
          <div className="px-3 py-1.5 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] vd-sec-hdr">
            Rig 3D en Vivo (/live/kinematics-pose)
          </div>
          <div className="h-[185px]">
            <Viewport3D
              solvePointA={livePose}
              layers={{ ...layers, ghostB: false, plucker: false, packaging: false }}
              compactHud
            />
          </div>
        </div>
      </div>

      {/* Bottom Row: Distance-Based Lap Comparator */}
      <div className="divide-y divide-[var(--line-hairline)]">
        <div className="px-3 py-2 bg-[var(--bg-elevated)] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span className="vd-sec-hdr text-[var(--text-primary)]">
              Comparador de Vueltas por Distancia (dist_m)
            </span>
            {isSynthetic && <PreviewTag kind="synthetic" />}
          </div>
          <div className="flex items-center gap-3 font-mono-tabular text-[11px]">
            <label className="inline-flex items-center gap-1.5 text-[10px] text-[var(--accent-gold)]">
              <span>A</span>
              <select
                value={lapA}
                onChange={(e) => void handleCompareLaps(Number(e.target.value), lapB)}
                className="vd-select-inline text-[var(--text-primary)]"
              >
                {laps.map((l) => (
                  <option key={l.lap_number} value={l.lap_number}>
                    L{l.lap_number} ({l.lap_time_s.toFixed(2)}s)
                  </option>
                ))}
              </select>
            </label>
            <label className="inline-flex items-center gap-1.5 text-[10px] text-[var(--series-b)]">
              <span>B</span>
              <select
                value={lapB}
                onChange={(e) => void handleCompareLaps(lapA, Number(e.target.value))}
                className="vd-select-inline text-[var(--text-primary)]"
              >
                {laps.map((l) => (
                  <option key={l.lap_number} value={l.lap_number}>
                    L{l.lap_number} ({l.lap_time_s.toFixed(2)}s)
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        {/* Flat LapSummary Table */}
        <div className="overflow-x-auto">
          <table className="w-full border-collapse font-mono-tabular text-[10px]">
            <thead>
              <tr className="border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] text-[var(--text-muted)] uppercase tracking-[0.05em]">
                <th className="text-left px-3 py-1.5 font-medium">Lap</th>
                <th className="text-right px-3 py-1.5 font-medium">Tiempo [s]</th>
                <th className="text-right px-3 py-1.5 font-medium">Dist [m]</th>
                <th className="text-right px-3 py-1.5 font-medium">Vmax [m/s]</th>
                <th className="text-right px-3 py-1.5 font-medium">Peak ay [g]</th>
                <th className="text-right px-3 py-1.5 font-medium">Peak Brake [g]</th>
                <th className="text-right px-3 py-1.5 font-medium">Energía [kWh]</th>
                <th className="text-right px-3 py-1.5 font-medium">Stall %</th>
                <th className="text-right px-3 py-1.5 font-medium">Conos</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--line-subtle)]">
              {laps.map((l) => (
                <tr key={l.lap_number} className="hover:bg-[var(--bg-hover)]">
                  <td className="px-3 py-1.5 text-[var(--text-primary)] font-semibold">
                    <span>L{l.lap_number}</span>
                    {l.best_lap && (
                      <span className="ml-2 inline-flex items-center gap-1 text-[9px] text-[var(--accent-gold-bright)] font-medium">
                        <span className="vd-dot" style={{ backgroundColor: 'var(--accent-gold)' }} />
                        BEST
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-1.5 text-right text-[var(--accent-gold-bright)] font-semibold">
                    {l.lap_time_s.toFixed(3)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-[var(--text-primary)]">{l.distance_m.toFixed(1)}</td>
                  <td className="px-3 py-1.5 text-right text-[var(--text-primary)]">{l.v_max_ms.toFixed(1)}</td>
                  <td className="px-3 py-1.5 text-right text-[var(--text-primary)]">{l.peak_ay_g.toFixed(2)}</td>
                  <td className="px-3 py-1.5 text-right text-[var(--text-primary)]">{l.peak_brake_g.toFixed(2)}</td>
                  <td className="px-3 py-1.5 text-right text-[var(--text-primary)]">{l.energy_kwh.toFixed(3)}</td>
                  <td className="px-3 py-1.5 text-right text-[var(--warn)]">{l.diffuser_stall_pct.toFixed(1)}%</td>
                  <td className="px-3 py-1.5 text-right text-[var(--text-primary)]">{l.cones_hit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Synchronized Lap Compare uPlot Charts */}
        {compareData && (
          <div className="grid grid-cols-1 lg:grid-cols-3 divide-y lg:divide-y-0 lg:divide-x divide-[var(--line-hairline)]">
            <UPlotChart
              title="Velocidad vx (Lap A vs Lap B)"
              unit="m/s"
              xLabel="dist_m"
              height={155}
              syncKey="lap-compare"
              data={compareData.vx}
              series={[
                { label: `L${lapA}`, stroke: '#C9A24B', width: 1.7 },
                { label: `L${lapB}`, stroke: '#8C95A3', dash: [5, 4], width: 1.5 },
              ]}
            />
            <UPlotChart
              title="Aceleración Lateral ay (Lap A vs Lap B)"
              unit="g"
              xLabel="dist_m"
              height={155}
              syncKey="lap-compare"
              data={compareData.ay}
              series={[
                { label: `L${lapA}`, stroke: '#C9A24B', width: 1.7 },
                { label: `L${lapB}`, stroke: '#8C95A3', dash: [5, 4], width: 1.5 },
              ]}
            />
            <UPlotChart
              title="Delta Tiempo (Δt = A − B)"
              unit="s"
              xLabel="dist_m"
              height={155}
              syncKey="lap-compare"
              data={compareData.dt}
              series={[{ label: 'delta_t_s', stroke: '#52B788', width: 1.7 }]}
            />
          </div>
        )}
      </div>
    </div>
  );
};
