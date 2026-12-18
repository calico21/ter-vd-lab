import React from 'react';
import {
  Activity,
  Box,
  Download,
  GitBranch,
  LineChart,
  Radio,
  Sliders,
} from 'lucide-react';
import { useLabStore } from '../store/useLabStore.ts';
import type { WorkspaceId } from '../types/api.ts';

const RAIL_ITEMS: Array<{
  id: WorkspaceId;
  keyHint: string;
  label: string;
  Icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'kinematics', keyHint: '1', label: 'Kinematics', Icon: Box },
  { id: 'sweeps', keyHint: '2', label: 'Sweeps', Icon: LineChart },
  { id: 'loads', keyHint: '3', label: 'Loads & MC', Icon: Activity },
  { id: 'garage', keyHint: '4', label: 'Garage & Diff', Icon: GitBranch },
  { id: 'optimizer', keyHint: '5', label: 'Packaging & Opt', Icon: Sliders },
  { id: 'export', keyHint: '6', label: 'Export', Icon: Download },
  { id: 'live', keyHint: '7', label: 'Live Sim', Icon: Radio },
];

export const ActivityRail: React.FC = () => {
  const { workspace, setWorkspace } = useLabStore();

  return (
    <nav
      aria-label="Workspaces"
      className="w-[42px] shrink-0 bg-[var(--bg-panel)] border-r border-[var(--border)] flex flex-col items-center py-1.5 gap-1 select-none"
    >
      {RAIL_ITEMS.map(({ id, keyHint, label, Icon }) => {
        const active = workspace === id;
        return (
          <button
            key={id}
            type="button"
            onClick={() => setWorkspace(id)}
            title={`${label} [${keyHint}]`}
            aria-label={`${label} (${keyHint})`}
            aria-current={active ? 'page' : undefined}
            className={`relative w-full h-[36px] flex items-center justify-center cursor-pointer transition-colors ${
              active
                ? 'text-[var(--gold)] bg-[var(--bg-surface)] border-l-2 border-l-[var(--gold)]'
                : 'text-[var(--text-faint)] hover:text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] border-l-2 border-l-transparent'
            }`}
          >
            <Icon className="w-[16px] h-[16px] stroke-[1.75]" />
          </button>
        );
      })}
    </nav>
  );
};
