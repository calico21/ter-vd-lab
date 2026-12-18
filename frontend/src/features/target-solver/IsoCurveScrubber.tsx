import React from 'react';
import { ChevronLeft, ChevronRight, Spline } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import { fmtFixed, mToMm } from '../../lib/frames.ts';

export const IsoCurveScrubber: React.FC = () => {
  const { targetResult, targetIsoIndex, setTargetIsoIndex } = useLabStore();

  const pts = targetResult?.iso_curve_points ?? [];
  if (pts.length === 0) return null;

  const clampedIdx = Math.max(0, Math.min(pts.length - 1, targetIsoIndex));
  const currentPoint = pts[clampedIdx] ?? {};
  const entries = Object.entries(currentPoint);
  const kpiEntries = Object.entries(targetResult?.updated_kpis?.after ?? {});

  return (
    <div className="shrink-0 bg-[var(--bg-elevated)] border-t border-[var(--accent-gold)]/45 px-3 py-1.5 flex items-center gap-3 flex-wrap font-mono-tabular text-[10px]">
      <div className="flex items-center gap-1.5 text-[var(--accent-gold-bright)] font-semibold shrink-0">
        <Spline className="w-3.5 h-3.5" />
        <span className="tracking-[0.06em]">ISO-CURVA</span>
        <span className="text-[var(--text-muted)] font-normal">
          #{clampedIdx + 1}/{pts.length}
        </span>
      </div>

      <div className="flex items-center gap-1.5 flex-1 min-w-[160px]">
        <button
          type="button"
          disabled={clampedIdx <= 0}
          onClick={() => void setTargetIsoIndex(clampedIdx - 1)}
          className="vd-btn vd-btn-ghost px-1 py-0.5"
          aria-label="Punto anterior de iso-curva"
        >
          <ChevronLeft className="w-3 h-3" />
        </button>

        <input
          type="range"
          min={0}
          max={pts.length - 1}
          step={1}
          value={clampedIdx}
          onChange={(e) => void setTargetIsoIndex(Number(e.target.value))}
          aria-label="Recorrer puntos de iso-curva"
          className="vd-slider flex-1"
        />

        <button
          type="button"
          disabled={clampedIdx >= pts.length - 1}
          onClick={() => void setTargetIsoIndex(clampedIdx + 1)}
          className="vd-btn vd-btn-ghost px-1 py-0.5"
          aria-label="Punto siguiente de iso-curva"
        >
          <ChevronRight className="w-3 h-3" />
        </button>
      </div>

      {/* Coordinates readout in mm (unboxed flat inline text) */}
      <div className="flex items-center gap-3 text-[var(--text-primary)]">
        {entries.map(([hpKey, coords]) => (
          <span key={hpKey} className="whitespace-nowrap">
            <span className="text-[var(--accent-gold)] mr-1">{hpKey}:</span>
            <span>
              X={fmtFixed(mToMm(coords[0]), 2)} Y={fmtFixed(mToMm(coords[1]), 2)} Z=
              {fmtFixed(mToMm(coords[2]), 2)}
            </span>
            <span className="text-[var(--text-muted)] ml-0.5">mm</span>
          </span>
        ))}
      </div>

      {/* Constant iso-curve KPI readout */}
      {kpiEntries.length > 0 && (
        <div className="flex items-center gap-2.5 pl-2.5 border-l border-[var(--line-hairline)] text-[var(--ok)]">
          {kpiEntries.slice(0, 2).map(([k, v]) => (
            <span key={k} className="whitespace-nowrap">
              {k}={fmtFixed(v, 2)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
};
