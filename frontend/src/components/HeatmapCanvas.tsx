import React, { useEffect, useRef, useState } from 'react';
import { fmtFixed } from '../lib/frames.ts';

export interface HeatmapCanvasProps {
  axis1: number[]; // rows (e.g. Heave in m)
  axis2: number[]; // cols (e.g. Steer in rad or Roll in rad)
  values: number[]; // flattened row-major length = axis1.length * axis2.length
  axis1Label: string;
  axis2Label: string;
  valueLabel: string;
  unit: string;
  axis1Scale?: number;
  axis2Scale?: number;
  onSelectCell?: (i1: number, i2: number, v1: number, v2: number) => void;
}

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function heatColor(t: number): string {
  // Perceptual motorsport ramp: Carbon Black (#111115) -> Dark Bronze (#5B451B) -> Gold (#C9A24B) -> Champagne Cream (#F2E5C6)
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.35) {
    const u = c / 0.35;
    return `rgb(${lerp(17, 91, u)},${lerp(17, 69, u)},${lerp(21, 27, u)})`;
  }
  if (c < 0.72) {
    const u = (c - 0.35) / 0.37;
    return `rgb(${lerp(91, 201, u)},${lerp(69, 162, u)},${lerp(27, 75, u)})`;
  }
  const u = (c - 0.72) / 0.28;
  return `rgb(${lerp(201, 242, u)},${lerp(162, 229, u)},${lerp(75, 198, u)})`;
}

export const HeatmapCanvas: React.FC<HeatmapCanvasProps> = ({
  axis1,
  axis2,
  values,
  axis1Label,
  axis2Label,
  valueLabel,
  unit,
  axis1Scale = 1,
  axis2Scale = 1,
  onSelectCell,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ i1: number; i2: number; val: number } | null>(null);

  const n1 = axis1.length;
  const n2 = axis2.length;

  const finiteVals = values.filter((v) => Number.isFinite(v));
  const vMin = finiteVals.length ? Math.min(...finiteVals) : 0;
  const vMax = finiteVals.length ? Math.max(...finiteVals) : 1;
  const span = Math.max(1e-9, vMax - vMin);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || n1 === 0 || n2 === 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(240, Math.floor(rect.width));
    const H = Math.max(200, Math.floor(rect.height));
    canvas.width = W * dpr;
    canvas.height = H * dpr;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0A0A0C';
    ctx.fillRect(0, 0, W, H);

    const padL = 56;
    const padR = 64;
    const padT = 18;
    const padB = 34;
    const plotW = Math.max(80, W - padL - padR);
    const plotH = Math.max(80, H - padT - padB);

    const cellW = plotW / n2;
    const cellH = plotH / n1;

    for (let i1 = 0; i1 < n1; i1++) {
      for (let i2 = 0; i2 < n2; i2++) {
        const val = values[i1 * n2 + i2];
        const x = padL + i2 * cellW;
        const y = padT + (n1 - 1 - i1) * cellH;
        const t = Number.isFinite(val) ? (val - vMin) / span : 0.5;
        ctx.fillStyle = heatColor(t);
        ctx.fillRect(x + 0.5, y + 0.5, Math.max(1, cellW - 1), Math.max(1, cellH - 1));

        if (hoverInfo && hoverInfo.i1 === i1 && hoverInfo.i2 === i2) {
          ctx.strokeStyle = '#ECEAE4';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x + 1, y + 1, cellW - 2, cellH - 2);
        }
      }
    }

    // Axis ticks
    ctx.fillStyle = '#636059';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const yTicks = [0, Math.floor(n1 / 2), n1 - 1];
    for (const idx of yTicks) {
      const y = padT + (n1 - 1 - idx + 0.5) * cellH;
      ctx.fillText(fmtFixed(axis1[idx] * axis1Scale, 1), padL - 6, y);
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = [0, Math.floor(n2 / 2), n2 - 1];
    for (const idx of xTicks) {
      const x = padL + (idx + 0.5) * cellW;
      ctx.fillText(fmtFixed(axis2[idx] * axis2Scale, 1), x, padT + plotH + 5);
    }

    // Labels
    ctx.fillStyle = '#9E9B93';
    ctx.fillText(axis2Label, padL + plotW / 2, H - 14);

    ctx.save();
    ctx.translate(12, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(axis1Label, 0, 0);
    ctx.restore();

    // Colorbar
    const barX = padL + plotW + 12;
    const barW = 10;
    for (let py = 0; py < plotH; py++) {
      const t = 1 - py / plotH;
      ctx.fillStyle = heatColor(t);
      ctx.fillRect(barX, padT + py, barW, 1.5);
    }
    ctx.strokeStyle = '#1E1E22';
    ctx.strokeRect(barX, padT, barW, plotH);

    ctx.fillStyle = '#9E9B93';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtFixed(vMax, 2), barX + 14, padT + 4);
    ctx.fillText(fmtFixed((vMin + vMax) * 0.5, 2), barX + 14, padT + plotH / 2);
    ctx.fillText(fmtFixed(vMin, 2), barX + 14, padT + plotH - 4);
  }, [axis1, axis2, values, n1, n2, vMin, vMax, span, axis1Label, axis2Label, axis1Scale, axis2Scale, hoverInfo]);

  const hitTest = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || n1 === 0 || n2 === 0) return null;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const padL = 56;
    const padR = 64;
    const padT = 18;
    const padB = 34;
    const plotW = Math.max(80, rect.width - padL - padR);
    const plotH = Math.max(80, rect.height - padT - padB);
    if (x < padL || x > padL + plotW || y < padT || y > padT + plotH) return null;
    const i2 = Math.min(n2 - 1, Math.max(0, Math.floor(((x - padL) / plotW) * n2)));
    const rowFromTop = Math.min(n1 - 1, Math.max(0, Math.floor(((y - padT) / plotH) * n1)));
    const i1 = n1 - 1 - rowFromTop;
    const val = values[i1 * n2 + i2];
    return { i1, i2, val };
  };

  return (
    <div className="flex flex-col h-full bg-[var(--bg-app)] border border-[var(--line-hairline)]">
      <div className="flex items-center justify-between px-2.5 py-1 border-b border-[var(--line-subtle)] bg-[var(--bg-elevated)] text-[10px]">
        <span className="font-semibold uppercase tracking-[0.06em] text-[var(--text-primary)]">
          Mapa 2D · {valueLabel} <span className="font-mono-tabular text-[var(--text-muted)]">[{unit}]</span>
        </span>
        <span className="font-mono-tabular text-[10px] text-[var(--accent-gold-bright)]">
          {hoverInfo
            ? `(${fmtFixed(axis1[hoverInfo.i1] * axis1Scale, 1)}, ${fmtFixed(axis2[hoverInfo.i2] * axis2Scale, 1)}) = ${fmtFixed(hoverInfo.val, 3)} ${unit} — Clic para 3D`
            : 'Clic en celda para fijar pose 3D'}
        </span>
      </div>
      <div className="flex-1 min-h-[210px] relative">
        <canvas
          ref={canvasRef}
          className="w-full h-full cursor-crosshair block"
          onMouseMove={(e) => setHoverInfo(hitTest(e))}
          onMouseLeave={() => setHoverInfo(null)}
          onClick={(e) => {
            const hit = hitTest(e);
            if (hit && onSelectCell) {
              onSelectCell(hit.i1, hit.i2, axis1[hit.i1], axis2[hit.i2]);
            }
          }}
        />
      </div>
    </div>
  );
};
