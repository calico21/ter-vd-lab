import React, { useEffect, useState } from 'react';
import {
  Crosshair,
  PanelBottomClose,
  PanelBottomOpen,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  SlidersHorizontal,
} from 'lucide-react';
import { Group, Panel, Separator, usePanelRef } from 'react-resizable-panels';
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

  const leftRef = usePanelRef();
  const rightRef = usePanelRef();
  const bottomRef = usePanelRef();

  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [rightCollapsed, setRightCollapsed] = useState(false);
  const [bottomCollapsed, setBottomCollapsed] = useState(false);

  const togglePanel = (
    ref: ReturnType<typeof usePanelRef>,
    collapsed: boolean,
  ) => {
    const p = ref.current;
    if (!p) return;
    if (collapsed) p.expand();
    else p.collapse();
  };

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
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === 'b') {
        const p = leftRef.current;
        if (p) (p.isCollapsed() ? p.expand() : p.collapse());
      } else if (k === 'i') {
        const p = rightRef.current;
        if (p) (p.isCollapsed() ? p.expand() : p.collapse());
      } else if (k === 'j') {
        const p = bottomRef.current;
        if (p) (p.isCollapsed() ? p.expand() : p.collapse());
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [leftRef, rightRef, bottomRef]);

  return (
    <div className="h-full w-full overflow-hidden bg-[var(--bg-canvas)]">
      <Group orientation="vertical" className="h-full w-full">
        <Panel minSize={260} className="min-h-0 overflow-hidden">
          <Group orientation="horizontal" className="h-full w-full">
            {/* Left Resizable/Collapsible Panel: Hardpoints | Target Solver */}
            <Panel
              panelRef={leftRef}
              collapsible
              collapsedSize={0}
              defaultSize={275}
              minSize={240}
              maxSize={480}
              onResize={(size) => setLeftCollapsed(size.asPercentage === 0)}
              className="min-w-0 overflow-hidden bg-[var(--bg-panel)] flex flex-col"
            >
              <div className="grid grid-cols-2 h-[30px] border-b border-[var(--border)] bg-[var(--bg-surface)] shrink-0">
                <button
                  type="button"
                  onClick={() => setKinematicsLeftMode('hardpoints')}
                  className={`flex items-center justify-center gap-1.5 h-full text-[10px] uppercase tracking-[0.07em] font-semibold cursor-pointer border-r border-[var(--border)] border-b-2 transition-colors ${
                    kinematicsLeftMode === 'hardpoints'
                      ? 'border-b-[var(--gold)] text-[var(--text)] bg-[var(--bg-panel)]'
                      : 'border-b-transparent text-[var(--text-secondary)] hover:text-[var(--text)]'
                  }`}
                >
                  <SlidersHorizontal className="w-3 h-3" />
                  <span>Hardpoints</span>
                </button>
                <button
                  type="button"
                  onClick={() => setKinematicsLeftMode('target_solver')}
                  className={`flex items-center justify-center gap-1.5 h-full text-[10px] uppercase tracking-[0.07em] font-semibold cursor-pointer border-b-2 transition-colors ${
                    kinematicsLeftMode === 'target_solver'
                      ? 'border-b-[var(--gold)] text-[var(--gold)] bg-[var(--bg-panel)]'
                      : 'border-b-transparent text-[var(--text-secondary)] hover:text-[var(--text)]'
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
            </Panel>

            <Separator className="w-[3px] cursor-col-resize" />

            {/* Center 3D CAD Viewport */}
            <Panel minSize={320} className="min-w-0 h-full flex flex-col overflow-hidden bg-[var(--bg-canvas)]">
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

                {/* Subtle Pane Collapse/Expand Controls (top-left) */}
                <div className="absolute top-2 left-2 flex items-center gap-1 z-10">
                  <button
                    type="button"
                    onClick={() => togglePanel(leftRef, leftCollapsed)}
                    title="Toggle Left Panel [B]"
                    className="h-6 w-6 flex items-center justify-center border border-[var(--border)] bg-[var(--bg-panel)]/85 text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
                  >
                    {leftCollapsed ? (
                      <PanelLeftOpen className="w-3.5 h-3.5" />
                    ) : (
                      <PanelLeftClose className="w-3.5 h-3.5" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => togglePanel(bottomRef, bottomCollapsed)}
                    title="Toggle Motion Scrubber [J]"
                    className="h-6 w-6 flex items-center justify-center border border-[var(--border)] bg-[var(--bg-panel)]/85 text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
                  >
                    {bottomCollapsed ? (
                      <PanelBottomOpen className="w-3.5 h-3.5" />
                    ) : (
                      <PanelBottomClose className="w-3.5 h-3.5" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => togglePanel(rightRef, rightCollapsed)}
                    title="Toggle Inspector [I]"
                    className="h-6 w-6 flex items-center justify-center border border-[var(--border)] bg-[var(--bg-panel)]/85 text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
                  >
                    {rightCollapsed ? (
                      <PanelRightOpen className="w-3.5 h-3.5" />
                    ) : (
                      <PanelRightClose className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>
              </div>
              <IsoCurveScrubber />
            </Panel>

            <Separator className="w-[3px] cursor-col-resize" />

            {/* Right Resizable/Collapsible Inspector: Live Metrics */}
            <Panel
              panelRef={rightRef}
              collapsible
              collapsedSize={0}
              defaultSize={240}
              minSize={210}
              maxSize={380}
              onResize={(size) => setRightCollapsed(size.asPercentage === 0)}
              className="min-w-0 overflow-hidden bg-[var(--bg-panel)]"
            >
              <LiveMetrics />
            </Panel>
          </Group>
        </Panel>

        <Separator className="h-[3px] cursor-row-resize" />

        {/* Bottom Collapsible Motion Scrubber */}
        <Panel
          panelRef={bottomRef}
          collapsible
          collapsedSize={0}
          defaultSize={72}
          minSize={56}
          maxSize={200}
          onResize={(size) => setBottomCollapsed(size.asPercentage === 0)}
          className="min-h-0 overflow-hidden bg-[var(--bg-panel)]"
        >
          <MotionScrubber />
        </Panel>
      </Group>
    </div>
  );
};
