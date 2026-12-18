import React from 'react';
import { AlertTriangle, Info, ShieldAlert, X } from 'lucide-react';

interface NoticeBannerProps {
  kind: 'info' | 'warn' | 'error' | '501';
  title?: string;
  text: string;
  onDismiss?: () => void;
  compact?: boolean;
}

export const NoticeBanner: React.FC<NoticeBannerProps> = ({
  kind,
  title,
  text,
  onDismiss,
  compact = false,
}) => {
  const styles = {
    info: 'border-l-[var(--accent-gold)] text-[var(--text-primary)]',
    warn: 'border-l-[var(--warn)] text-[var(--warn)]',
    error: 'border-l-[var(--err)] text-[var(--err)]',
    '501': 'border-l-[var(--series-b)] text-[var(--series-b)]',
  }[kind];

  const Icon = kind === 'info' ? Info : kind === '501' ? ShieldAlert : AlertTriangle;

  return (
    <div
      className={`flex items-center justify-between gap-2 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)] border-l-2 ${styles} ${
        compact ? 'px-3 py-1 text-[11px]' : 'px-3 py-1.5 text-xs'
      }`}
      role="status"
    >
      <div className="flex items-center gap-2 min-w-0">
        <Icon className="w-3.5 h-3.5 shrink-0 opacity-90" />
        <div className="truncate font-mono-tabular text-[10px]">
          {title && (
            <span className="font-semibold mr-1.5 uppercase tracking-[0.06em]">{title}:</span>
          )}
          <span className="text-[var(--text-primary)] font-sans text-[11px]">{text}</span>
        </div>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-[var(--text-muted)] hover:text-[var(--text-primary)] p-0.5 cursor-pointer shrink-0"
          aria-label="Cerrar aviso"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  );
};

export const PreviewTag: React.FC<{ kind: 'mock' | 'synthetic' }> = ({ kind }) => {
  if (kind === 'mock') {
    return (
      <span
        className="inline-flex items-center gap-1.5 text-[9px] font-mono-tabular tracking-[0.08em] uppercase text-[var(--warn)]"
        title="Modo offline leyendo mock_snapshot_bundle.json (datos Python precalculados)"
      >
        <span className="vd-dot bg-[var(--warn)]" />
        MOCK
      </span>
    );
  }
  return (
    <span
      className="inline-flex items-center gap-1.5 text-[9px] font-mono-tabular tracking-[0.08em] uppercase text-[var(--warn)]"
      title="Datos sintéticos de vista previa (synthetic_preview: true)"
    >
      <span className="vd-dot bg-[var(--warn)]" />
      SYNTHETIC
    </span>
  );
};
