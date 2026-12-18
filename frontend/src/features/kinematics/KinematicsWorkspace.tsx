import React from 'react';
import { Crosshair, SlidersHorizontal } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import { Viewport3D } from '../../components/Viewport3D.tsx';
import { HardpointEditor } from './HardpointEditor.tsx';
import { LiveMetrics } from './LiveMetrics.tsx';
import { MotionScrubber } from './MotionScrubber.tsx';
import { TargetSolverPanel } from '../target-solver/TargetSolverPanel.tsx';
import { IsoCurveScrubber } from '../target-solver/IsoCurveScrubber.tsx';

export const KinematicsWorkspace: React.FC = () => {
  const {
    solvePointA,
    solvePointB,
    forcesA,
    constraintsA,
    layers,
    toggleLayer,
    cameraPreset,
    cameraPresetSeq,
    setCameraPreset,
    draftHardpointsA,
    kinematicsLeftMode,
    setKinematicsLeftMode,
    targetReferenceGeometries,
    targetResult,
    targetIsoIndex,
  } = useLabStore();

  return (
    <div className="flex flex-col h-full w-full overflow-hidden bg-[var(--bg-void)]">
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Docked Sidebar: Hardpoints | Target Solver (edge-to-edge hairline divider) */}
        <aside
          className={`flex flex-col h-full bg-[var(--bg-app)] border-r border-[var(--line-hairline)] shrink-0 overflow-hidden transition-[width] duration-150 ${
            kinematicsLeftMode === 'target_solver' ? 'w-[444px]' : 'w-[360px]'
          }`}
        >
          <div className="grid grid-cols-2 h-8 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] shrink-0">
            <button
              type="button"
              onClick={() => setKinematicsLeftMode('hardpoints')}
              className={`flex items-center justify-center gap-1.5 h-full text-[10px] uppercase tracking-[0.08em] font-semibold cursor-pointer border-r border-[var(--line-hairline)] border-b-2 transition-colors ${
                kinematicsLeftMode === 'hardpoints'
                  ? 'border-b-[var(--accent-gold)] text-[var(--text-primary)] bg-[var(--bg-app)]'
                  : 'border-b-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <SlidersHorizontal className="w-3 h-3" />
              <span>Hardpoints</span>
            </button>
            <button
              type="button"
              onClick={() => setKinematicsLeftMode('target_solver')}
              className={`flex items-center justify-center gap-1.5 h-full text-[10px] uppercase tracking-[0.08em] font-semibold cursor-pointer border-b-2 transition-colors ${
                kinematicsLeftMode === 'target_solver'
                  ? 'border-b-[var(--accent-gold)] text-[var(--accent-gold-bright)] bg-[var(--bg-app)]'
                  : 'border-b-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Crosshair className="w-3 h-3" />
              <span>Target Solver</span>
            </button>
          </div>

          {kinematicsLeftMode === 'hardpoints' ? (
            <HardpointEditor />
          ) : (
            <TargetSolverPanel layout="sidebar" />
          )}
        </aside>

        {/* Center 3D Viewport + Optional Iso-Curve Scrubber directly beneath */}
        <main className="flex-1 min-w-0 h-full flex flex-col overflow-hidden bg-[var(--bg-void)]">
          <div className="flex-1 min-h-0 relative">
            <Viewport3D
              solvePointA={solvePointA}
              solvePointB={solvePointB}
              forcesA={forcesA}
              constraintsA={constraintsA}
              referenceGeometries={targetReferenceGeometries}
              targetResult={targetResult}
              targetIsoIndex={targetIsoIndex}
              layers={layers}
              cameraPreset={cameraPreset}
              cameraPresetSeq={cameraPresetSeq}
              onSelectPreset={setCameraPreset}
              onToggleLayer={toggleLayer}
              wheelRadiusM={draftHardpointsA?.nominal_wheel_radius_m ?? 0.2032}
            />
          </div>
          <IsoCurveScrubber />
        </main>

        <LiveMetrics />
      </div>
      <MotionScrubber />
    </div>
  );
};
