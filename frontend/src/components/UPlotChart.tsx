import React, { useEffect, useRef } from 'react';
import uPlot from 'uplot';

export interface UPlotSeriesConfig {
  label: string;
  stroke: string;
  dash?: number[];
  width?: number;
  fill?: string;
}

export interface UPlotChartProps {
  title: string;
  unit?: string;
  xLabel?: string;
  data: uPlot.AlignedData;
  series: UPlotSeriesConfig[];
  height?: number;
  syncKey?: string;
  cursorIdx?: number | null;
  onCursorIndex?: (idx: number | null) => void;
  deltaText?: string | null;
}

const syncGroups = new Map<string, uPlot.SyncPubSub>();

function getSyncGroup(key: string): uPlot.SyncPubSub {
  let g = syncGroups.get(key);
  if (!g) {
    g = uPlot.sync(key);
    syncGroups.set(key, g);
  }
  return g;
}

export const UPlotChart: React.FC<UPlotChartProps> = ({
  title,
  unit,
  xLabel,
  data,
  series,
  height = 170,
  syncKey,
  cursorIdx,
  onCursorIndex,
  deltaText,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);
  const onCursorRef = useRef(onCursorIndex);
  onCursorRef.current = onCursorIndex;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const width = Math.max(220, el.clientWidth);
    const sync = syncKey ? getSyncGroup(syncKey) : null;

    const opts: uPlot.Options = {
      width,
      height,
      padding: [8, 10, 0, 4],
      cursor: {
        drag: { x: false, y: false },
        sync: sync
          ? {
              key: sync.key,
              setSeries: true,
            }
          : undefined,
      },
      legend: {
        show: true,
        live: true,
      },
      scales: {
        x: { time: false },
      },
      axes: [
        {
          stroke: '#636059',
          font: '10px "JetBrains Mono", monospace',
          grid: { stroke: '#19191E', width: 1 },
          ticks: { stroke: '#1E1E22', width: 1, size: 4 },
          size: 28,
          label: xLabel,
          labelFont: '10px "JetBrains Mono", monospace',
          labelSize: xLabel ? 12 : 0,
        },
        {
          stroke: '#636059',
          font: '10px "JetBrains Mono", monospace',
          grid: { stroke: '#19191E', width: 1 },
          ticks: { stroke: '#1E1E22', width: 1, size: 4 },
          size: 46,
        },
      ],
      series: [
        { label: xLabel || 'x' },
        ...series.map((s) => ({
          label: s.label,
          stroke: s.stroke,
          width: s.width ?? 1.5,
          dash: s.dash,
          fill: s.fill,
          points: { show: false },
        })),
      ],
      hooks: {
        setCursor: [
          (u) => {
            const idx = u.cursor.idx;
            if (onCursorRef.current) {
              onCursorRef.current(typeof idx === 'number' ? idx : null);
            }
          },
        ],
      },
    };

    const plot = new uPlot(opts, data, el);
    plotRef.current = plot;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(180, Math.floor(entry.contentRect.width));
        if (plotRef.current) {
          plotRef.current.setSize({ width: w, height });
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      plot.destroy();
      plotRef.current = null;
    };
    // Recreate chart only when structural series/sync/height change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [height, syncKey, xLabel, series.map((s) => `${s.label}:${s.stroke}`).join('|')]);

  // Fast data update without destroying uPlot instance
  useEffect(() => {
    if (plotRef.current) {
      plotRef.current.setData(data);
    }
  }, [data]);

  // Sync external scrubber index into uPlot cursor position
  useEffect(() => {
    const plot = plotRef.current;
    if (!plot || cursorIdx === null || cursorIdx === undefined) return;
    const xArr = data[0];
    if (!xArr || cursorIdx < 0 || cursorIdx >= xArr.length) return;
    const left = plot.valToPos(xArr[cursorIdx], 'x');
    if (Number.isFinite(left)) {
      plot.setCursor({ left, top: -1 }, false);
    }
  }, [cursorIdx, data]);

  return (
    <div className="bg-[var(--bg-app)] border border-[var(--line-hairline)] flex flex-col min-w-0">
      <div className="flex items-center justify-between px-2.5 py-1 border-b border-[var(--line-subtle)] bg-[var(--bg-elevated)]">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[var(--text-primary)] truncate">
            {title}
          </span>
          {unit && (
            <span className="text-[9px] font-mono-tabular text-[var(--text-muted)]">[{unit}]</span>
          )}
        </div>
        {deltaText && (
          <span className="text-[10px] font-mono-tabular text-[var(--accent-gold-bright)] shrink-0">
            {deltaText}
          </span>
        )}
      </div>
      <div ref={containerRef} className="w-full overflow-hidden bg-[var(--bg-app)]" />
    </div>
  );
};
