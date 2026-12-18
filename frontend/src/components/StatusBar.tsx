import React from 'react';
import { useLabStore } from '../store/useLabStore.ts';

export const StatusBar: React.FC = () => {
  const { mockMode, liveStatus, solverTelemetry } = useLabStore();

  const udpListening = Boolean(liveStatus?.listening);
  const udpConnected = Boolean(liveStatus?.connected);
  const udpHz = liveStatus?.effective_hz ?? 0;

  return (
    <footer className="h-[22px] shrink-0 bg-[var(--bg-panel)] border-t border-[var(--border)] px-3 flex items-center justify-between text-[10px] font-mono-tabular text-[var(--text-muted)] select-none">
      <div className="flex items-center gap-3 min-w-0 overflow-x-auto">
        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
          <span
            className={`vd-dot ${
              mockMode ? 'bg-[var(--warn)]' : 'bg-[var(--ok)]'
            }`}
          />
          <span className={mockMode ? 'text-[var(--warn)]' : 'text-[var(--text-secondary)]'}>
            {mockMode ? 'API Mock' : 'API Live'}
          </span>
        </span>

        <span className="h-2.5 w-[1px] bg-[var(--border)]" />

        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
          <span
            className={`vd-dot ${
              udpConnected
                ? 'bg-[var(--ok)]'
                : udpListening
                  ? 'bg-[var(--gold)]'
                  : 'bg-[var(--text-faint)]'
            }`}
          />
          <span>
            {udpConnected
              ? `UDP ${udpHz.toFixed(0)} Hz`
              : udpListening
                ? 'UDP 9876'
                : 'UDP Off'}
          </span>
        </span>

        <span className="h-2.5 w-[1px] bg-[var(--border)]" />

        <span className="whitespace-nowrap">
          {solverTelemetry.solve_time_ms !== null
            ? `${solverTelemetry.solve_time_ms.toFixed(1)} ms`
            : '— ms'}
        </span>

        <span className="h-2.5 w-[1px] bg-[var(--border)]" />

        <span className="whitespace-nowrap">
          res{' '}
          {solverTelemetry.max_residual_m !== null
            ? `${solverTelemetry.max_residual_m.toExponential(2)} m`
            : '—'}
        </span>

        <span className="h-2.5 w-[1px] bg-[var(--border)]" />

        <span className="whitespace-nowrap">
          {solverTelemetry.cache_hit === null
            ? 'CACHE —'
            : solverTelemetry.cache_hit
              ? 'CACHE HIT'
              : 'CACHE MISS'}
        </span>
      </div>

      <div className="flex items-center gap-3 shrink-0 text-[var(--text-faint)]">
        <span className="hidden sm:inline">B: Left · I: Inspector · J: Scrubber</span>
        <span className="text-[var(--text-secondary)] tracking-[0.06em]">ISO 8855</span>
      </div>
    </footer>
  );
};
