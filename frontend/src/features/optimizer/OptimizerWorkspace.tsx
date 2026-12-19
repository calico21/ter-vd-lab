import React, { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Box, Cpu, Crosshair, Play, Plus, Save, Trash2, XCircle } from 'lucide-react';
import { useLabStore } from '../../store/useLabStore.ts';
import { apiClient, NotImplemented501Error } from '../../api/client.ts';
import { NoticeBanner, PreviewTag } from '../../components/NoticeBanner.tsx';
import { TargetSolverPanel } from '../target-solver/TargetSolverPanel.tsx';
import type {
  DesignVariableSpec,
  ObjectiveSpec,
  OptimizationCandidate,
  OptimizationJobRecord,
  OptimizationSolverMode,
  PackagingConstraintsSchema,
} from '../../types/api.ts';
import { fmtFixed, mmToM, mToMm } from '../../lib/frames.ts';

const ParetoScatterCanvas: React.FC<{
  candidates: OptimizationCandidate[];
  selectedId: string | null;
  onSelect: (c: OptimizationCandidate) => void;
}> = ({ candidates, selectedId, onSelect }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const ptsRef = useRef<Array<{ x: number; y: number; cand: OptimizationCandidate }>>([]);

  const objKeys = candidates[0] ? Object.keys(candidates[0].objectives) : ['obj1', 'obj2'];
  const xKey = objKeys[0] ?? 'obj1';
  const yKey = objKeys[1] ?? objKeys[0] ?? 'obj2';

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(260, Math.floor(rect.width));
    const H = Math.max(200, Math.floor(rect.height));
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0A0A0C';
    ctx.fillRect(0, 0, W, H);

    const padL = 52;
    const padR = 20;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    // Fine obsidian grid
    ctx.strokeStyle = '#19191E';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (i / 4) * plotW;
      const gy = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + plotH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
    }

    if (candidates.length === 0) {
      ctx.fillStyle = '#636059';
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Sin candidatos de Pareto disponibles', W / 2, H / 2);
      ptsRef.current = [];
      return;
    }

    const xs = candidates.map((c) => c.objectives[xKey] ?? 0);
    const ys = candidates.map((c) => c.objectives[yKey] ?? 0);
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const yMin = Math.min(...ys);
    const yMax = Math.max(...ys);
    const dx = Math.max(1e-4, (xMax - xMin) * 1.4 || 0.04);
    const dy = Math.max(1e-4, (yMax - yMin) * 1.4 || 4);
    const cx = (xMin + xMax) / 2;
    const cy = (yMin + yMax) / 2;

    const toX = (v: number) => padL + ((v - (cx - dx / 2)) / dx) * plotW;
    const toY = (v: number) => padT + plotH - ((v - (cy - dy / 2)) / dy) * plotH;

    // Pareto front connector in gold dashed
    const sorted = [...candidates].sort((a, b) => (a.objectives[xKey] ?? 0) - (b.objectives[xKey] ?? 0));
    ctx.strokeStyle = 'rgba(201, 162, 75, 0.55)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    sorted.forEach((c, idx) => {
      const px = toX(c.objectives[xKey] ?? 0);
      const py = toY(c.objectives[yKey] ?? 0);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    const mapped: Array<{ x: number; y: number; cand: OptimizationCandidate }> = [];
    for (const c of candidates) {
      const px = toX(c.objectives[xKey] ?? 0);
      const py = toY(c.objectives[yKey] ?? 0);
      mapped.push({ x: px, y: py, cand: c });

      const isSel = c.candidate_id === selectedId;
      ctx.beginPath();
      ctx.arc(px, py, isSel ? 6.5 : 4.5, 0, Math.PI * 2);
      ctx.fillStyle = c.feasible ? (isSel ? '#E0BC67' : '#52B788') : '#D15B5B';
      ctx.fill();
      ctx.strokeStyle = isSel ? '#ECEAE4' : '#0A0A0C';
      ctx.lineWidth = isSel ? 1.5 : 1;
      ctx.stroke();

      ctx.fillStyle = isSel ? '#E0BC67' : '#ECEAE4';
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillText(c.candidate_id, px + 9, py + 3);
    }
    ptsRef.current = mapped;

    // Axis ticks & labels
    ctx.fillStyle = '#636059';
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText(fmtFixed(cx - dx / 2, 3), padL, H - 18);
    ctx.textAlign = 'right';
    ctx.fillText(fmtFixed(cx + dx / 2, 3), padL + plotW, H - 18);
    ctx.fillText(fmtFixed(cy + dy / 2, 1), padL - 4, padT + 6);
    ctx.fillText(fmtFixed(cy - dy / 2, 1), padL - 4, padT + plotH);

    ctx.fillStyle = '#9E9B93';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(xKey, padL + plotW / 2, H - 5);
    ctx.save();
    ctx.translate(11, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yKey, 0, 0);
    ctx.restore();
  }, [candidates, selectedId, xKey, yKey]);

  return (
    <canvas
      ref={ref}
      className="w-full h-[215px] block border-y border-[var(--line-hairline)] cursor-pointer"
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        for (const p of ptsRef.current) {
          if (Math.hypot(mx - p.x, my - p.y) <= 14) {
            onSelect(p.cand);
            return;
          }
        }
      }}
    />
  );
};

export const OptimizerWorkspace: React.FC = () => {
  const {
    vehicleAId,
    constraintsA,
    setConstraintsA,
    toggleLayer,
    layers,
    setWorkspace,
    openTargetSolverInKinematics,
    setVehicleA,
    setBannerNotice,
  } = useLabStore();

  const [optSubMode, setOptSubMode] = useState<'pareto' | 'target_solver'>('pareto');
  const [localConstraints, setLocalConstraints] = useState<PackagingConstraintsSchema | null>(
    constraintsA,
  );
  const [jobs, setJobs] = useState<OptimizationJobRecord[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedCandId, setSelectedCandId] = useState<string | null>(null);
  const [notice501, setNotice501] = useState<string | null>(null);

  // Optimization Job Builder State
  const [jobLabel, setJobLabel] = useState('Front Bump Steer + Camber Gain');
  const [solverMode, setSolverMode] = useState<OptimizationSolverMode>('hybrid_pareto_then_ipopt');
  const [seed, setSeed] = useState(42);
  const [kSigma, setKSigma] = useState(2.0);
  const [sigmaMinBound, setSigmaMinBound] = useState(0.05);
  const [designVars, setDesignVars] = useState<DesignVariableSpec[]>([
    {
      axle: 'front_left',
      hardpoint: 'tie_inner',
      axis: 'z',
      lower_bound_m: 0.13,
      upper_bound_m: 0.165,
      symmetry_mirror_y: true,
    },
    {
      axle: 'front_left',
      hardpoint: 'uca_front',
      axis: 'z',
      lower_bound_m: 0.25,
      upper_bound_m: 0.285,
      symmetry_mirror_y: true,
    },
  ]);
  const [objectives, setObjectives] = useState<ObjectiveSpec[]>([
    { metric: 'bump_steer_rms_deg', direction: 'minimize', weight: 1.0, target: null },
    { metric: 'camber_gain_deg_per_m', direction: 'maximize', weight: 0.8, target: null },
  ]);

  useEffect(() => {
    setLocalConstraints(constraintsA);
  }, [constraintsA]);

  const loadJobs = async () => {
    try {
      const list = await apiClient.listOptimizations();
      setJobs(list);
      if (list.length > 0 && !list.some((j) => j.job_id === selectedJobId)) {
        setSelectedJobId(list[0].job_id);
        setSelectedCandId(list[0].candidates[0]?.candidate_id ?? null);
      }
    } catch (err) {
      if (err instanceof NotImplemented501Error) {
        setNotice501(err.detail);
      } else {
        setBannerNotice({ kind: 'error', text: (err as Error).message });
      }
    }
  };

  useEffect(() => {
    void loadJobs();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vehicleAId]);

  const activeJob = jobs.find((j) => j.job_id === selectedJobId) ?? jobs[0] ?? null;
  const activeCand =
    activeJob?.candidates.find((c) => c.candidate_id === selectedCandId) ??
    activeJob?.candidates[0] ??
    null;

  const addPresetPackagingZones = () => {
    if (!localConstraints) return;
    const next: PackagingConstraintsSchema = {
      ...localConstraints,
      defined: true,
      cylinder_envelopes: [
        ...localConstraints.cylinder_envelopes,
        {
          id: `rim_10in_fl_${localConstraints.cylinder_envelopes.length + 1}`,
          target: 'fl_upright_rim',
          axis_origin_m: [0, 0.57, 0.2032],
          axis_dir: [0, 1, 0],
          radius_min_m: 0.0,
          radius_max_m: 0.122,
          axial_min_m: -0.07,
          axial_max_m: 0.07,
          keep_inside: true,
          provenance: 'cad_nominal',
        },
      ],
      ball_joint_cones: [
        ...localConstraints.ball_joint_cones,
        {
          id: `lbj_cone_${localConstraints.ball_joint_cones.length + 1}`,
          joint_hardpoint: 'lbj',
          clevis_nominal_dir: [0, -1, 0],
          max_angle_deg: 24,
          provenance: 'cad_nominal',
        },
      ],
      sphere_keepouts: [
        ...localConstraints.sphere_keepouts,
        {
          id: `inwheel_motor_fl_${localConstraints.sphere_keepouts.length + 1}`,
          target: 'fl_motor_housing',
          center_m: [0, 0.56, 0.2032],
          radius_m: 0.068,
          provenance: 'cad_nominal',
        },
      ],
    };
    setLocalConstraints(next);
    void setConstraintsA(next, false);
  };

  const handleSaveConstraints = async () => {
    if (!localConstraints) return;
    await setConstraintsA(localConstraints, true);
  };

  const handleSubmitJob = async () => {
    setNotice501(null);
    try {
      const created = await apiClient.createOptimization({
        vehicle_id: vehicleAId,
        label: jobLabel,
        tags: [solverMode],
        design_variables: designVars,
        objectives,
        constraints: [
          { name: 'sigma_min_jacobian', kind: 'jacobian_sigma_min', lower: sigmaMinBound, upper: null },
          { name: 'min_rim_clearance_m', kind: 'packaging', lower: 0.004, upper: null },
        ],
        solver_config: {
          mode: solverMode,
          poses_grid: { heave_pts: 9, steer_pts: 9 },
          seed,
          robustness_k_sigma: kSigma,
          max_iters: 100,
          use_telemetry_occupancy_weights: false,
        },
      });
      await loadJobs();
      setSelectedJobId(created.job_id);
      if (created.status === 'not_implemented') {
        setNotice501(
          created.message || 'Job registered with status not_implemented (Phase 3 solver pending).',
        );
      } else {
        setBannerNotice({ kind: 'info', text: `Job ${created.job_id} submitted (${created.status}).` });
      }
    } catch (err) {
      if (err instanceof NotImplemented501Error) {
        setNotice501(err.detail);
      } else {
        setBannerNotice({ kind: 'error', text: (err as Error).message });
      }
    }
  };

  const handlePromote = async (createRevision: boolean) => {
    if (!activeJob || !activeCand) return;
    try {
      const res = await apiClient.promoteCandidate(activeJob.job_id, {
        candidate_id: activeCand.candidate_id,
        create_revision: createRevision,
      });
      await setVehicleA(activeJob.vehicle_id);
      setBannerNotice({
        kind: 'info',
        text: `Candidate ${activeCand.candidate_id} promoted to ${activeJob.vehicle_id}${
          res.revision_id ? ` (${String(res.revision_id)})` : ' (draft)'
        }.`,
      });
    } catch (err) {
      setBannerNotice({ kind: 'error', text: (err as Error).message });
    }
  };

  return (
    <div className="h-full flex flex-col overflow-hidden bg-[var(--bg-app)]">
      {/* Sub-mode Bar: Packaging & Pareto | Target Solver */}
      <div className="shrink-0 px-3 h-8 bg-[var(--bg-elevated)] border-b border-[var(--line-hairline)] flex items-center justify-between gap-2">
        <div className="flex items-center h-full">
          <button
            type="button"
            onClick={() => setOptSubMode('pareto')}
            className={`flex items-center gap-1.5 px-3 h-full text-[11px] font-medium border-b-2 cursor-pointer transition-colors ${
              optSubMode === 'pareto'
                ? 'border-[var(--accent-gold)] text-[var(--text-primary)]'
                : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            <Cpu className="w-3.5 h-3.5" />
            <span>Packaging & Multi-Objective Optimizer</span>
          </button>
          <button
            type="button"
            onClick={() => setOptSubMode('target_solver')}
            className={`flex items-center gap-1.5 px-3 h-full text-[11px] font-medium border-b-2 cursor-pointer transition-colors ${
              optSubMode === 'target_solver'
                ? 'border-[var(--accent-gold)] text-[var(--accent-gold-bright)]'
                : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            <span>Target Solver (Inverse Kinematics)</span>
          </button>
        </div>

        <button
          type="button"
          onClick={() => openTargetSolverInKinematics()}
          className="vd-btn vd-btn-primary text-[10px]"
        >
          <Box className="w-3 h-3" />
          Open Target Solver in 3D
        </button>
      </div>

      {optSubMode === 'target_solver' ? (
        <div className="flex-1 min-h-0 overflow-hidden">
          <TargetSolverPanel layout="wide" onJumpTo3D={openTargetSolverInKinematics} />
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          {notice501 && (
            <div className="shrink-0">
              <NoticeBanner
                kind="501"
                title="Backend Phase 3 / HTTP 501"
                text={notice501}
                onDismiss={() => setNotice501(null)}
              />
            </div>
          )}

          <div className="flex-1 min-h-0 grid grid-cols-1 xl:grid-cols-12 divide-y xl:divide-y-0 xl:divide-x divide-[var(--line-hairline)] overflow-y-auto xl:overflow-hidden">
            {/* LEFT 4 COLS: Packaging Constraints Editor */}
            <section className="xl:col-span-4 flex flex-col min-h-0 xl:overflow-hidden bg-[var(--bg-app)]">
              <div className="shrink-0 px-3 py-2 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="vd-sec-hdr text-[var(--text-primary)] truncate">
                    Restricciones de Packaging · {vehicleAId}
                  </div>
                  <div className="text-[10px] font-mono-tabular text-[var(--text-muted)] truncate">
                    packaging_constraints.json · Sincronizado con 3D
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    if (!layers.packaging) toggleLayer('packaging');
                    setWorkspace('kinematics');
                  }}
                  className="vd-btn text-[10px] shrink-0"
                >
                  <Box className="w-3 h-3" />
                  View in 3D
                </button>
              </div>

              {localConstraints && (
                <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
                  <div className="shrink-0 px-3 py-2 border-b border-[var(--line-hairline)] flex items-center justify-between gap-2">
                    <label className="flex items-center gap-2 text-[11px] text-[var(--text-primary)] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={localConstraints.defined}
                        onChange={(e) => {
                          const next = { ...localConstraints, defined: e.target.checked };
                          setLocalConstraints(next);
                          void setConstraintsA(next, false);
                        }}
                      />
                      <span className="font-mono-tabular">
                        defined ={' '}
                        <span className={localConstraints.defined ? 'text-[var(--accent-gold-bright)]' : 'text-[var(--text-muted)]'}>
                          {String(localConstraints.defined)}
                        </span>
                      </span>
                    </label>
                    <button type="button" onClick={addPresetPackagingZones} className="vd-btn vd-btn-ghost text-[10px]">
                      <Plus className="w-3 h-3" />
                      10&quot; Wheel / Motor / Ball-Joint Zones
                    </button>
                  </div>

                  {/* Flat 3x2 Summary Strip */}
                  <div className="shrink-0 grid grid-cols-3 border-b border-[var(--line-hairline)] font-mono-tabular text-[10px]">
                    {[
                      { k: 'Cylinders', v: localConstraints.cylinder_envelopes.length },
                      { k: 'Spheres', v: localConstraints.sphere_keepouts.length },
                      { k: 'Ball Cones', v: localConstraints.ball_joint_cones.length },
                      { k: 'Polytopes', v: localConstraints.halfspace_polytopes.length },
                      { k: 'Clearances', v: localConstraints.segment_clearances.length },
                      { k: 'Tolerances', v: localConstraints.manufacturing_tolerances.length },
                    ].map((c, idx) => (
                      <div
                        key={c.k}
                        className={`px-3 py-1.5 flex items-center justify-between ${
                          idx % 3 !== 2 ? 'border-r border-[var(--line-subtle)]' : ''
                        } ${idx < 3 ? 'border-b border-[var(--line-subtle)]' : ''}`}
                      >
                        <span className="text-[var(--text-muted)]">{c.k}</span>
                        <span className={c.v > 0 ? 'text-[var(--accent-gold-bright)] font-semibold' : 'text-[var(--text-secondary)]'}>
                          {c.v}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Active Envelopes Flat List */}
                  <div className="flex-1 min-h-[160px] overflow-y-auto divide-y divide-[var(--line-subtle)]">
                    {localConstraints.cylinder_envelopes.map((cyl, idx) => (
                      <div
                        key={cyl.id}
                        className="px-3 py-1.5 flex items-center justify-between text-[10px] font-mono-tabular hover:bg-[var(--bg-hover)]"
                      >
                        <div className="min-w-0">
                          <div className="text-[var(--text-primary)] truncate">
                            <span className="text-[var(--accent-gold)] mr-1.5">CYL</span>
                            {cyl.id}
                          </div>
                          <div className="text-[var(--text-muted)]">
                            R={mToMm(cyl.radius_max_m).toFixed(0)} mm · {cyl.keep_inside ? 'keep_inside' : 'keep_out'}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = {
                              ...localConstraints,
                              cylinder_envelopes: localConstraints.cylinder_envelopes.filter((_, i) => i !== idx),
                            };
                            setLocalConstraints(next);
                            void setConstraintsA(next, false);
                          }}
                          className="text-[var(--text-muted)] hover:text-[var(--err)] p-1 cursor-pointer"
                          title="Delete envelope"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    ))}

                    {localConstraints.ball_joint_cones.map((cone, idx) => (
                      <div
                        key={cone.id}
                        className="px-3 py-1.5 flex items-center justify-between text-[10px] font-mono-tabular hover:bg-[var(--bg-hover)]"
                      >
                        <div className="min-w-0">
                          <div className="text-[var(--text-primary)] truncate">
                            <span className="text-[var(--ok)] mr-1.5">CONE</span>
                            {cone.id}
                          </div>
                          <div className="text-[var(--text-muted)]">
                            {cone.joint_hardpoint} · max {cone.max_angle_deg}°
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = {
                              ...localConstraints,
                              ball_joint_cones: localConstraints.ball_joint_cones.filter((_, i) => i !== idx),
                            };
                            setLocalConstraints(next);
                            void setConstraintsA(next, false);
                          }}
                          className="text-[var(--text-muted)] hover:text-[var(--err)] p-1 cursor-pointer"
                          title="Delete cone"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    ))}

                    {localConstraints.sphere_keepouts.map((sph, idx) => (
                      <div
                        key={sph.id}
                        className="px-3 py-1.5 flex items-center justify-between text-[10px] font-mono-tabular hover:bg-[var(--bg-hover)]"
                      >
                        <div className="min-w-0">
                          <div className="text-[var(--text-primary)] truncate">
                            <span className="text-[var(--warn)] mr-1.5">SPH</span>
                            {sph.id}
                          </div>
                          <div className="text-[var(--text-muted)]">
                            R={mToMm(sph.radius_m).toFixed(0)} mm · {sph.target}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = {
                              ...localConstraints,
                              sphere_keepouts: localConstraints.sphere_keepouts.filter((_, i) => i !== idx),
                            };
                            setLocalConstraints(next);
                            void setConstraintsA(next, false);
                          }}
                          className="text-[var(--text-muted)] hover:text-[var(--err)] p-1 cursor-pointer"
                          title="Delete sphere"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    ))}

                    {localConstraints.cylinder_envelopes.length === 0 &&
                      localConstraints.sphere_keepouts.length === 0 &&
                      localConstraints.ball_joint_cones.length === 0 && (
                        <div className="px-3 py-4 text-[10px] text-[var(--text-muted)] leading-relaxed">
                          No geometric envelopes defined yet (<span className="font-mono-tabular">defined=false</span>). Use &quot;+ 10&quot; Wheel / Motor / Ball-Joint Zones&quot; para añadir envolventes de ejemplo y previsualizarlas en 3D.
                        </div>
                      )}
                  </div>

                  <div className="shrink-0 px-3 py-2 border-t border-[var(--line-hairline)] bg-[var(--bg-elevated)]">
                    <button type="button" onClick={() => void handleSaveConstraints()} className="vd-btn vd-btn-primary w-full">
                      <Save className="w-3 h-3" />
                      PUT /constraints (Save to SSOT)
                    </button>
                  </div>
                </div>
              )}
            </section>

            {/* MIDDLE 4 COLS: Constrained Optimization Builder */}
            <section className="xl:col-span-4 flex flex-col min-h-0 xl:overflow-hidden bg-[var(--bg-app)]">
              <div className="shrink-0 px-3 py-2 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)]">
                <div className="vd-sec-hdr text-[var(--text-primary)]">
                  Constrained Optimization Builder
                </div>
                <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
                  Free variables · Objectives · Robustness k·σ
                </div>
              </div>

              <div className="flex-1 min-h-0 overflow-y-auto divide-y divide-[var(--line-hairline)]">
                {/* Core Job Parameters */}
                <div className="px-3 py-2.5 space-y-2">
                  <label className="block space-y-1 text-[10px] text-[var(--text-secondary)]">
                    <span className="uppercase tracking-[0.06em]">Etiqueta del trabajo</span>
                    <input
                      type="text"
                      value={jobLabel}
                      onChange={(e) => setJobLabel(e.target.value)}
                      className="vd-input w-full"
                    />
                  </label>

                  <div className="grid grid-cols-3 gap-2">
                    <label className="col-span-2 block space-y-1 text-[10px] text-[var(--text-secondary)]">
                      <span className="uppercase tracking-[0.06em]">Solver mode</span>
                      <select
                        value={solverMode}
                        onChange={(e) => setSolverMode(e.target.value as OptimizationSolverMode)}
                        className="vd-select w-full font-mono-tabular"
                      >
                        <option value="pareto_nsga2">pareto_nsga2</option>
                        <option value="nlp_ift_ipopt">nlp_ift_ipopt</option>
                        <option value="hybrid_pareto_then_ipopt">hybrid_pareto_then_ipopt</option>
                        <option value="shim_advisor">shim_advisor</option>
                      </select>
                    </label>
                    <label className="block space-y-1 text-[10px] text-[var(--text-secondary)]">
                      <span className="uppercase tracking-[0.06em]">Seed</span>
                      <input
                        type="number"
                        value={seed}
                        onChange={(e) => setSeed(Number(e.target.value))}
                        className="vd-input w-full text-right"
                      />
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <label className="block space-y-1 text-[10px] text-[var(--text-secondary)]">
                      <span className="uppercase tracking-[0.06em]">Robustez k·σ</span>
                      <input
                        type="number"
                        step={0.5}
                        value={kSigma}
                        onChange={(e) => setKSigma(Number(e.target.value))}
                        className="vd-input w-full text-right"
                      />
                    </label>
                    <label className="block space-y-1 text-[10px] text-[var(--text-secondary)]">
                      <span className="uppercase tracking-[0.06em]">Cota inf. σ_min(J)</span>
                      <input
                        type="number"
                        step={0.01}
                        value={sigmaMinBound}
                        onChange={(e) => setSigmaMinBound(Number(e.target.value))}
                        className="vd-input w-full text-right"
                      />
                    </label>
                  </div>
                </div>

                {/* Free Design Variables Table */}
                <div className="px-3 py-2.5 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="vd-sec-hdr">Variables Libres [mm]</span>
                    <button
                      type="button"
                      onClick={() =>
                        setDesignVars([
                          ...designVars,
                          {
                            axle: 'front_left',
                            hardpoint: 'lca_front',
                            axis: 'z',
                            lower_bound_m: 0.095,
                            upper_bound_m: 0.125,
                            symmetry_mirror_y: true,
                          },
                        ])
                      }
                      className="text-[10px] font-mono-tabular text-[var(--accent-gold)] hover:text-[var(--accent-gold-bright)] cursor-pointer"
                    >
                      + Variable
                    </button>
                  </div>

                  <div className="grid grid-cols-12 gap-1 text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)] pb-1 border-b border-[var(--line-subtle)] font-mono-tabular">
                    <span className="col-span-4">Hardpoint</span>
                    <span className="col-span-2">Axle</span>
                    <span className="col-span-3 text-right">Min</span>
                    <span className="col-span-3 text-right">Max</span>
                  </div>

                  <div className="divide-y divide-[var(--line-subtle)]">
                    {designVars.map((dv, idx) => (
                      <div key={idx} className="grid grid-cols-12 gap-1 py-1 items-center font-mono-tabular text-[10px]">
                        <input
                          type="text"
                          value={dv.hardpoint}
                          onChange={(e) => {
                            const next = [...designVars];
                            next[idx] = { ...dv, hardpoint: e.target.value };
                            setDesignVars(next);
                          }}
                          className="vd-input-line col-span-4"
                        />
                        <select
                          value={dv.axis}
                          onChange={(e) => {
                            const next = [...designVars];
                            next[idx] = { ...dv, axis: e.target.value as 'x' | 'y' | 'z' };
                            setDesignVars(next);
                          }}
                          className="vd-select-inline col-span-2"
                        >
                          <option value="x">X</option>
                          <option value="y">Y</option>
                          <option value="z">Z</option>
                        </select>
                        <input
                          type="number"
                          value={Number(mToMm(dv.lower_bound_m).toFixed(1))}
                          onChange={(e) => {
                            const next = [...designVars];
                            next[idx] = { ...dv, lower_bound_m: mmToM(Number(e.target.value)) };
                            setDesignVars(next);
                          }}
                          className="vd-input-line col-span-3 text-right"
                          title="Lower bound [mm]"
                        />
                        <input
                          type="number"
                          value={Number(mToMm(dv.upper_bound_m).toFixed(1))}
                          onChange={(e) => {
                            const next = [...designVars];
                            next[idx] = { ...dv, upper_bound_m: mmToM(Number(e.target.value)) };
                            setDesignVars(next);
                          }}
                          className="vd-input-line col-span-3 text-right"
                          title="Upper bound [mm]"
                        />
                      </div>
                    ))}
                  </div>
                </div>

                {/* Multi-Objectives Table */}
                <div className="px-3 py-2.5 space-y-1.5">
                  <div className="vd-sec-hdr">Multi-Objective Targets</div>

                  <div className="grid grid-cols-12 gap-1 text-[9px] uppercase tracking-[0.06em] text-[var(--text-muted)] pb-1 border-b border-[var(--line-subtle)] font-mono-tabular">
                    <span className="col-span-6">Metric</span>
                    <span className="col-span-4">Direction</span>
                    <span className="col-span-2 text-right">Weight</span>
                  </div>

                  <div className="divide-y divide-[var(--line-subtle)]">
                    {objectives.map((obj, idx) => (
                      <div key={idx} className="grid grid-cols-12 gap-1 py-1 items-center font-mono-tabular text-[10px]">
                        <input
                          type="text"
                          value={obj.metric}
                          onChange={(e) => {
                            const next = [...objectives];
                            next[idx] = { ...obj, metric: e.target.value };
                            setObjectives(next);
                          }}
                          className="vd-input-line col-span-6"
                        />
                        <select
                          value={obj.direction}
                          onChange={(e) => {
                            const next = [...objectives];
                            next[idx] = { ...obj, direction: e.target.value as ObjectiveSpec['direction'] };
                            setObjectives(next);
                          }}
                          className="vd-select-inline col-span-4"
                        >
                          <option value="minimize">minimize</option>
                          <option value="maximize">maximize</option>
                          <option value="target">target</option>
                        </select>
                        <input
                          type="number"
                          step={0.1}
                          value={obj.weight ?? 1}
                          onChange={(e) => {
                            const next = [...objectives];
                            next[idx] = { ...obj, weight: Number(e.target.value) };
                            setObjectives(next);
                          }}
                          className="vd-input-line col-span-2 text-right"
                        />
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Single solid gold primary CTA for Optimizer view */}
              <div className="shrink-0 px-3 py-2 border-t border-[var(--line-hairline)] bg-[var(--bg-elevated)]">
                <button type="button" onClick={() => void handleSubmitJob()} className="vd-btn vd-btn-gold w-full">
                  <Play className="w-3 h-3" />
                  Launch Optimization · POST /optimizations
                </button>
              </div>
            </section>

            {/* RIGHT 4 COLS: Job Monitor, Pareto Front & Active Constraints Inspector */}
            <section className="xl:col-span-4 flex flex-col min-h-0 xl:overflow-hidden bg-[var(--bg-app)]">
              <div className="shrink-0 px-3 py-2 border-b border-[var(--line-hairline)] bg-[var(--bg-elevated)] flex items-center justify-between gap-2">
                <div>
                  <div className="vd-sec-hdr text-[var(--text-primary)]">
                    Monitor de Trabajos y Frente de Pareto
                  </div>
                  <div className="text-[10px] font-mono-tabular text-[var(--text-muted)]">
                    {jobs.length} jobs · Interactive 2D selection
                  </div>
                </div>
                {activeCand?.synthetic_preview && <PreviewTag kind="synthetic" />}
              </div>

              <div className="flex-1 min-h-0 overflow-y-auto">
                {/* Flat Job List */}
                <div className="divide-y divide-[var(--line-subtle)] max-h-[132px] overflow-y-auto">
                  {jobs.map((j) => {
                    const isSel = activeJob?.job_id === j.job_id;
                    const dotColor =
                      j.status === 'completed'
                        ? 'var(--ok)'
                        : j.status === 'not_implemented'
                          ? 'var(--text-muted)'
                          : 'var(--warn)';
                    return (
                      <div
                        key={j.job_id}
                        onClick={() => {
                          setSelectedJobId(j.job_id);
                          setSelectedCandId(j.candidates[0]?.candidate_id ?? null);
                        }}
                        className={`px-3 py-1.5 cursor-pointer flex items-center justify-between text-[10px] border-l-2 transition-colors ${
                          isSel
                            ? 'border-l-[var(--accent-gold)] bg-[var(--bg-elevated)]'
                            : 'border-l-transparent hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <div className="min-w-0 pr-2">
                          <div className="font-mono-tabular font-semibold text-[var(--text-primary)] truncate">
                            {j.job_id} · {j.label}
                          </div>
                          <div className="text-[9px] font-mono-tabular text-[var(--text-muted)]">
                            {j.vehicle_id} · {j.candidates.length} candidatos · {j.progress_pct ?? 0}%
                          </div>
                        </div>
                        <div className="flex items-center gap-2 shrink-0 font-mono-tabular text-[9px] uppercase">
                          <span className="inline-flex items-center gap-1 text-[var(--text-secondary)]">
                            <span className="vd-dot" style={{ backgroundColor: dotColor }} />
                            {j.status}
                          </span>
                          {(j.status === 'queued' || j.status === 'running') && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                void apiClient.cancelOptimization(j.job_id).then(loadJobs);
                              }}
                              className="text-[var(--err)] hover:opacity-80 cursor-pointer"
                              title="Cancel job"
                            >
                              <XCircle className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Interactive 2D Pareto Front */}
                <ParetoScatterCanvas
                  candidates={activeJob?.candidates ?? []}
                  selectedId={activeCand?.candidate_id ?? null}
                  onSelect={(c) => setSelectedCandId(c.candidate_id)}
                />

                {/* Selected Candidate + Active Constraints (lambda_j > 0) */}
                {activeCand && (
                  <div className="divide-y divide-[var(--line-hairline)] text-[10px] font-mono-tabular">
                    <div className="px-3 py-2 flex items-center justify-between bg-[var(--bg-elevated)]">
                      <span className="font-semibold text-[var(--accent-gold-bright)]">
                        {activeCand.candidate_id} · Rank #{activeCand.pareto_rank ?? 1}
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="vd-dot"
                          style={{ backgroundColor: activeCand.feasible ? 'var(--ok)' : 'var(--err)' }}
                        />
                        <span className={activeCand.feasible ? 'text-[var(--ok)]' : 'text-[var(--err)]'}>
                          {activeCand.feasible ? 'FEASIBLE' : 'INFEASIBLE'}
                        </span>
                      </span>
                    </div>

                    {/* Variables Readout Table */}
                    <div className="divide-y divide-[var(--line-subtle)]">
                      {Object.entries(activeCand.variables).map(([k, v]) => (
                        <div key={k} className="px-3 py-1 flex items-center justify-between">
                          <span className="text-[var(--text-secondary)] truncate pr-2">{k}</span>
                          <span className="text-[var(--text-primary)]">{mToMm(v).toFixed(2)} mm</span>
                        </div>
                      ))}
                    </div>

                    {/* Active Constraints Inspector */}
                    <div>
                      <div className="px-3 py-1.5 vd-sec-hdr bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)] flex items-center justify-between">
                        <span>Active Constraints (λ_j &gt; 0)</span>
                        {activeJob?.synthetic_preview && <PreviewTag kind="synthetic" />}
                      </div>
                      {(activeJob?.undefined_packaging_constraints?.length ?? 0) > 0 && (
                        <div className="px-3 py-1 text-[9px] text-[var(--warn)] bg-[var(--bg-elevated)] border-b border-[var(--line-subtle)]">
                          Undefined packaging skipped: {activeJob!.undefined_packaging_constraints!.join(', ')}
                        </div>
                      )}
                      <div className="divide-y divide-[var(--line-subtle)]">
                        {(activeCand.active_constraints ?? []).map((ac) => {
                          const isActive = ac.is_active || (ac.lambda_value ?? 0) > 0;
                          return (
                            <div
                              key={ac.name}
                              className={`px-3 py-1.5 flex items-center justify-between gap-2 border-l-2 ${
                                isActive
                                  ? 'border-l-[var(--warn)] text-[var(--text-primary)]'
                                  : 'border-l-transparent text-[var(--text-muted)]'
                              }`}
                            >
                              <span className="truncate">{ac.name}</span>
                              <span className="shrink-0">
                                {fmtFixed(ac.value, 4)} / {fmtFixed(ac.limit, 4)} ·{' '}
                                <span className={isActive ? 'text-[var(--warn)] font-semibold' : ''}>
                                  λ={fmtFixed(ac.lambda_value, 2)}
                                </span>
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div className="px-3 py-2 flex gap-2 bg-[var(--bg-elevated)]">
                      <button
                        type="button"
                        onClick={() => void handlePromote(false)}
                        className="vd-btn vd-btn-primary flex-1"
                      >
                        <ArrowUpRight className="w-3 h-3" />
                        Promote → Draft
                      </button>
                      <button
                        type="button"
                        onClick={() => void handlePromote(true)}
                        className="vd-btn vd-btn-ok flex-1"
                      >
                        <ArrowUpRight className="w-3 h-3" />
                        Promote → Revision
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
};
