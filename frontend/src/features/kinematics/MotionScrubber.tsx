import React, { useEffect, useRef } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import type { SweepMode } from '../../types/api.ts';
import { degToRad, fmtSigned, getSweepAxis1, mmToM, mToMm, radToDeg } from '../../lib/frames.ts';

const MODES: Array<{ id: SweepMode; label: string }> = [
  { id: 'heave', label: 'Heave' },
  { id: 'roll', label: 'Roll' },
  { id: 'pitch', label: 'Pitch' },
  { id: 'steer', label: 'Steer' },
  { id: 'heave_x_roll', label: 'Heave × Roll' },
  { id: 'heave_x_steer', label: 'Heave × Steer' },
  { id: 'telemetry_replay', label: 'Telemetry Replay' },
];

export const MotionScrubber: React.FC = () => {
  const {
    motionMode,
    setMotionMode,
    heaveM,
    rollRad,
    pitchRad,
    steerWheelRad,
    scrubberPlaying,
    setScrubberPlaying,
    setMotionPose,
    refreshSolvePoint,
    sweepA,
  } = useLabStore();

  const timerRef = useRef<number | null>(null);
  const phaseRef = useRef(0);

  useEffect(() => {
    if (!scrubberPlaying) {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      return;
    }

    timerRef.current = window.setInterval(() => {
      phaseRef.current += 0.14;
      const s = Math.sin(phaseRef.current);
      if (motionMode === 'heave' || motionMode === 'telemetry_replay') {
        setMotionPose({ heaveM: s * 0.025 });
      } else if (motionMode === 'roll') {
        setMotionPose({ rollRad: s * 0.035 });
      } else if (motionMode === 'pitch') {
        setMotionPose({ pitchRad: s * 0.022 });
      } else if (motionMode === 'steer') {
        setMotionPose({ steerWheelRad: s * 0.45 });
      } else if (motionMode === 'heave_x_roll') {
        setMotionPose({ heaveM: s * 0.02, rollRad: Math.cos(phaseRef.current) * 0.03 });
      } else if (motionMode === 'heave_x_steer') {
        setMotionPose({ heaveM: s * 0.02, steerWheelRad: Math.cos(phaseRef.current) * 0.35 });
      }
      void refreshSolvePoint();
    }, 75);

    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [scrubberPlaying, motionMode, setMotionPose, refreshSolvePoint]);

  const syncIndexFromAxis = (val: number) => {
    const ax = getSweepAxis1(sweepA?.axes);
    if (!ax.length) return null;
    let best = 0;
    let bestD = Math.abs(ax[0] - val);
    for (let i = 1; i < ax.length; i++) {
      const d = Math.abs(ax[i] - val);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  };

  const resetPose = () => {
    setScrubberPlaying(false);
    setMotionPose({ heaveM: 0, rollRad: 0, pitchRad: 0, steerWheelRad: 0, sweepCursorIndex: null });
    void refreshSolvePoint();
  };

  return (
    <div className="shrink-0 h-9 bg-[var(--bg-elevated)] border-t border-[var(--line-hairline)] px-3 flex items-center gap-3 overflow-x-auto select-none">
      {/* Text segmented mode selector with gold underline */}
      <div className="flex items-center h-full gap-1 shrink-0">
        {MODES.map((m) => {
          const active = motionMode === m.id;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => setMotionMode(m.id)}
              className={`px-2 h-full text-[10px] font-mono-tabular border-b-2 cursor-pointer transition-colors whitespace-nowrap ${
                active
                  ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)] font-semibold'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              {m.label}
            </button>
          );
        })}
      </div>

      <span className="h-4 w-[1px] bg-[var(--line-hairline)] shrink-0" />

      {/* Play/Pause & Reset */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={() => setScrubberPlaying(!scrubberPlaying)}
          className={`vd-btn text-[10px] py-0.5 ${scrubberPlaying ? 'vd-btn-amber' : 'vd-btn-primary'}`}
        >
          {scrubberPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
          {scrubberPlaying ? 'Pausa' : 'Play'}
        </button>
        <button
          type="button"
          onClick={resetPose}
          className="vd-btn vd-btn-ghost text-[10px] py-0.5 px-1.5"
          title="Pose estática (0)"
        >
          <RotateCcw className="w-3 h-3" />
          0
        </button>
      </div>

      {/* Thin-track Gold Sliders */}
      <div className="flex-1 min-w-[220px] flex items-center gap-4">
        {(motionMode === 'heave' ||
          motionMode === 'heave_x_roll' ||
          motionMode === 'heave_x_steer' ||
          motionMode === 'telemetry_replay') && (
          <label className="flex items-center gap-2.5 flex-1 text-[10px] font-mono-tabular">
            <span className="text-[var(--text-muted)] tracking-[0.06em] w-11">HEAVE</span>
            <input
              type="range"
              min={-25}
              max={25}
              step={0.5}
              value={mToMm(heaveM)}
              onChange={(e) => {
                const vM = mmToM(parseFloat(e.target.value));
                setMotionPose({ heaveM: vM, sweepCursorIndex: syncIndexFromAxis(vM) });
                void refreshSolvePoint();
              }}
              className="vd-slider flex-1"
            />
            <span className="w-16 text-right text-[var(--accent-gold-bright)] font-semibold">
              {fmtSigned(mToMm(heaveM), 1)} mm
            </span>
          </label>
        )}

        {(motionMode === 'roll' || motionMode === 'heave_x_roll') && (
          <label className="flex items-center gap-2.5 flex-1 text-[10px] font-mono-tabular">
            <span className="text-[var(--text-muted)] tracking-[0.06em] w-10">ROLL</span>
            <input
              type="range"
              min={-2.5}
              max={2.5}
              step={0.05}
              value={radToDeg(rollRad)}
              onChange={(e) => {
                const vRad = degToRad(parseFloat(e.target.value));
                setMotionPose({ rollRad: vRad, sweepCursorIndex: syncIndexFromAxis(vRad) });
                void refreshSolvePoint();
              }}
              className="vd-slider flex-1"
            />
            <span className="w-16 text-right text-[var(--accent-gold-bright)] font-semibold">
              {fmtSigned(radToDeg(rollRad), 2)}°
            </span>
          </label>
        )}

        {motionMode === 'pitch' && (
          <label className="flex items-center gap-2.5 flex-1 text-[10px] font-mono-tabular">
            <span className="text-[var(--text-muted)] tracking-[0.06em] w-11">PITCH</span>
            <input
              type="range"
              min={-1.8}
              max={1.8}
              step={0.05}
              value={radToDeg(pitchRad)}
              onChange={(e) => {
                const vRad = degToRad(parseFloat(e.target.value));
                setMotionPose({ pitchRad: vRad, sweepCursorIndex: syncIndexFromAxis(vRad) });
                void refreshSolvePoint();
              }}
              className="vd-slider flex-1"
            />
            <span className="w-16 text-right text-[var(--accent-gold-bright)] font-semibold">
              {fmtSigned(radToDeg(pitchRad), 2)}°
            </span>
          </label>
        )}

        {(motionMode === 'steer' || motionMode === 'heave_x_steer') && (
          <label className="flex items-center gap-2.5 flex-1 text-[10px] font-mono-tabular">
            <span className="text-[var(--text-muted)] tracking-[0.06em] w-11">STEER</span>
            <input
              type="range"
              min={-30}
              max={30}
              step={0.5}
              value={radToDeg(steerWheelRad)}
              onChange={(e) => {
                const vRad = degToRad(parseFloat(e.target.value));
                setMotionPose({ steerWheelRad: vRad, sweepCursorIndex: syncIndexFromAxis(vRad) });
                void refreshSolvePoint();
              }}
              className="vd-slider flex-1"
            />
            <span className="w-16 text-right text-[var(--accent-gold-bright)] font-semibold">
              {fmtSigned(radToDeg(steerWheelRad), 1)}°
            </span>
          </label>
        )}
      </div>
    </div>
  );
};
