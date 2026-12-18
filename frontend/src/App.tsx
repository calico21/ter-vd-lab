/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect } from 'react';
import { useLabStore } from './store/useLabStore.ts';
import { TopBar } from './components/TopBar.tsx';
import { ActivityRail } from './components/ActivityRail.tsx';
import { StatusBar } from './components/StatusBar.tsx';
import { NoticeBanner } from './components/NoticeBanner.tsx';
import { KinematicsWorkspace } from './features/kinematics/KinematicsWorkspace.tsx';
import { SweepsWorkspace } from './features/sweeps/SweepsWorkspace.tsx';
import { LoadsWorkspace } from './features/loads/LoadsWorkspace.tsx';
import { GarageWorkspace } from './features/garage/GarageWorkspace.tsx';
import { OptimizerWorkspace } from './features/optimizer/OptimizerWorkspace.tsx';
import { ExportWorkspace } from './features/export/ExportWorkspace.tsx';
import { LiveTelemetryWorkspace } from './features/live/LiveTelemetryWorkspace.tsx';
import type { WorkspaceId } from './types/api.ts';

class WorkbenchErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: Error | null }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="h-screen w-screen bg-[var(--bg-void)] text-[var(--err)] p-6 font-mono-tabular text-xs">
          <div className="border border-[var(--line-hairline)] border-l-2 border-l-[var(--err)] bg-[var(--bg-app)] p-4 max-w-xl">
            <div className="font-semibold uppercase tracking-[0.08em] mb-2 text-[var(--text-primary)]">
              TeR-KINEMATICS Runtime Fault
            </div>
            <p className="mb-3 text-[var(--text-secondary)]">{this.state.error.message}</p>
            <button
              type="button"
              onClick={() => this.setState({ error: null })}
              className="vd-btn vd-btn-danger"
            >
              Retry
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const KEY_TO_WORKSPACE: Record<string, WorkspaceId> = {
  '1': 'kinematics',
  '2': 'sweeps',
  '3': 'loads',
  '4': 'garage',
  '5': 'optimizer',
  '6': 'export',
  '7': 'live',
};

export default function App() {
  const { workspace, setWorkspace, bootstrap, bannerNotice, setBannerNotice, solverTelemetry } =
    useLabStore();

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  // Keyboard shortcuts 1..7 for fast pit-wall workspace switching
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (!e.metaKey && !e.ctrlKey && !e.altKey && KEY_TO_WORKSPACE[e.key]) {
        setWorkspace(KEY_TO_WORKSPACE[e.key]);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [setWorkspace]);

  return (
    <WorkbenchErrorBoundary>
      <div className="flex flex-col h-screen w-screen bg-[var(--bg-void)] text-[var(--text-primary)] overflow-hidden">
        <TopBar />

        {bannerNotice && (
          <NoticeBanner
            kind={bannerNotice.kind}
            text={bannerNotice.text}
            compact
            onDismiss={() => setBannerNotice(null)}
          />
        )}

        {solverTelemetry.error && (
          <NoticeBanner
            kind="error"
            title="Solver"
            text={solverTelemetry.error}
            compact
          />
        )}

        <div className="flex flex-1 min-h-0 overflow-hidden">
          <ActivityRail />
          <main className="flex-1 min-w-0 min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
            {workspace === 'kinematics' && <KinematicsWorkspace />}
            {workspace === 'sweeps' && <SweepsWorkspace />}
            {workspace === 'loads' && <LoadsWorkspace />}
            {workspace === 'garage' && <GarageWorkspace />}
            {workspace === 'optimizer' && <OptimizerWorkspace />}
            {workspace === 'export' && <ExportWorkspace />}
            {workspace === 'live' && <LiveTelemetryWorkspace />}
          </main>
        </div>

        <StatusBar />
      </div>
    </WorkbenchErrorBoundary>
  );
}
