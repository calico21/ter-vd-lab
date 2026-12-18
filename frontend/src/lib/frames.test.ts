import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  applyQualifiedHardpointsMap,
  buildPlaneDefinitionM,
  buildTargetSolveRequest,
  computeHardpointDeltas,
  degToRad,
  extractPlaneVisualFrameM,
  fmtSci,
  getCornerHardpointCoordsM,
  isoToThree,
  mmToM,
  mToMm,
  parseTelemetryReplayText,
  radToDeg,
  threeToIso,
  updateHardpointCoordsM,
} from './frames.ts';
import { MockBackendStore } from '../api/mockStore.ts';
import type { MockSnapshotBundle, ReferenceGeometryUiItem, Vec3 } from '../types/api.ts';

function loadBundle(): MockSnapshotBundle {
  const p = path.resolve(process.cwd(), 'public/assets/aistudio/mock_snapshot_bundle_82dc1e53.json');
  return JSON.parse(fs.readFileSync(p, 'utf8')) as MockSnapshotBundle;
}

describe('src/lib/frames.ts — unit conversions & ISO 8855 <-> Three.js bijection', () => {
  it('converts meters <-> millimeters and radians <-> degrees accurately', () => {
    assert.equal(mToMm(0.2032), 203.2);
    assert.ok(Math.abs(mmToM(1540) - 1.54) < 1e-12);
    assert.ok(Math.abs(radToDeg(Math.PI) - 180) < 1e-12);
    assert.ok(Math.abs(degToRad(90) - Math.PI / 2) < 1e-12);
  });

  it('maps ISO 8855 (+X fwd, +Y left, +Z up) to right-handed Three.js Y-up and inverts cleanly', () => {
    const vIso: Vec3 = [1.54, 0.615, 0.2032];
    const vThree = isoToThree(vIso);
    assert.deepEqual(vThree, [1.54, 0.2032, -0.615]);
    const roundTrip = threeToIso(vThree);
    assert.deepEqual(roundTrip, vIso);

    // Check right-handedness: eX x eY = eZ in ISO must preserve orientation after transform
    const ex = isoToThree([1, 0, 0]);
    const ey = isoToThree([0, 1, 0]);
    const ez = isoToThree([0, 0, 1]);
    // Cross product ex x ey
    const cx = ex[1] * ey[2] - ex[2] * ey[1];
    const cy = ex[2] * ey[0] - ex[0] * ey[2];
    const cz = ex[0] * ey[1] - ex[1] * ey[0];
    assert.deepEqual([cx + 0, cy + 0, cz + 0], ez);
  });

  it('mirrors hardpoints symmetrically L<->R when symmetryLR is enabled and preserves asymmetry when disabled', () => {
    const bundle = loadBundle();
    const hp = bundle.vehicles.ter27_4wd.hardpoints_3d;

    // Symmetric edit on FR updates FL with inverted Y
    const editedSym = updateHardpointCoordsM(hp, 'FR', 'tie_inner', [0.055, -0.15, 0.148], true);
    const flAfterSym = getCornerHardpointCoordsM(editedSym, 'FL', 'tie_inner').coords_m;
    const frAfterSym = getCornerHardpointCoordsM(editedSym, 'FR', 'tie_inner').coords_m;
    assert.deepEqual(flAfterSym, [0.055, 0.15, 0.148]);
    assert.deepEqual(frAfterSym, [0.055, -0.15, 0.148]);

    // Asymmetric edit on FR leaves FL untouched
    const editedAsym = updateHardpointCoordsM(hp, 'FR', 'tie_inner', [0.06, -0.14, 0.155], false);
    const flOrig = getCornerHardpointCoordsM(hp, 'FL', 'tie_inner').coords_m;
    const flAfterAsym = getCornerHardpointCoordsM(editedAsym, 'FL', 'tie_inner').coords_m;
    const frAfterAsym = getCornerHardpointCoordsM(editedAsym, 'FR', 'tie_inner').coords_m;
    assert.deepEqual(flAfterAsym, flOrig);
    assert.deepEqual(frAfterAsym, [0.06, -0.14, 0.155]);

    const deltas = computeHardpointDeltas(hp, editedSym);
    assert.equal(deltas.length, 1);
    assert.equal(deltas[0].hardpoint, 'tie_inner');
  });

  it('parses CSV and JSON telemetry replay payloads', () => {
    const csv = 'FL,FR,RL,RR,steer_rad\n0.01,0.012,-0.005,-0.004,0.12\n-0.01,-0.008,0.004,0.003,-0.10';
    const parsedCsv = parseTelemetryReplayText(csv);
    assert.equal(parsedCsv.sampleCount, 2);
    assert.deepEqual(parsedCsv.heave_samples_m.FL, [0.01, -0.01]);
    assert.deepEqual(parsedCsv.steer_wheel_samples_rad, [0.12, -0.1]);

    const json = JSON.stringify({
      heave_samples_m: { FL: [0.01, 0], FR: [0.01, 0], RL: [0, 0], RR: [0, 0] },
      steer_wheel_samples_rad: [0.1, 0.2],
    });
    const parsedJson = parseTelemetryReplayText(json);
    assert.equal(parsedJson.sampleCount, 2);
    assert.deepEqual(parsedJson.steer_wheel_samples_rad, [0.1, 0.2]);
  });
});

describe('src/api/mockStore.ts — CRUD, revisions diff, draft export lock, candidate promotion', () => {
  it('supports vehicle clone, revision creation + diff, and export draft lock', () => {
    const store = new MockBackendStore(loadBundle());
    const cloned = store.createVehicle({
      vehicle_id: 'ter27_evo_test',
      source_vehicle_id: 'ter27_4wd',
      display_name: 'TeR27 Evo Test',
      status: 'draft',
    });
    assert.equal(cloned.status, 'draft');

    // Draft export without allow_draft must fail with HTTP 409
    assert.throws(
      () => store.exportPromote({ vehicle_id: 'ter27_evo_test', dry_run: true, allow_draft: false }),
      (err: unknown) => (err as { status?: number }).status === 409,
    );

    // With allow_draft=true, dry_run succeeds cleanly
    const exp = store.exportPromote({ vehicle_id: 'ter27_evo_test', dry_run: true, allow_draft: true });
    assert.equal(exp.dry_run, true);
    assert.equal(exp.applied, false);
    assert.ok(exp.files.includes('hardpoints_3d.json'));

    // Edit hardpoint, create rev_0002, verify diff
    const hp = store.getHardpoints('ter27_evo_test');
    const hpEdited = updateHardpointCoordsM(hp, 'FL', 'uca_front', [0.125, 0.24508, 0.272003], true);
    store.putHardpoints('ter27_evo_test', hpEdited);
    const rev2 = store.createRevision('ter27_evo_test', { label: 'Raise UCA front +5mm' });
    assert.equal(rev2.revision_id, 'rev_0002');

    const diff = store.diffRevisions('ter27_evo_test', 'rev_0001', 'rev_0002');
    assert.equal(diff.hardpoint_deltas.length, 1);
    assert.equal(diff.hardpoint_deltas[0].hardpoint, 'uca_front');
    assert.ok(Math.abs((diff.hardpoint_deltas[0].delta_mm?.[2] ?? 0) - 5.0) < 0.05);
  });

  it('promotes synthetic preview Pareto candidate into hardpoints + revision', () => {
    const store = new MockBackendStore(loadBundle());
    const jobs = store.listOptimizations('ter27_4wd');
    assert.ok(jobs.length >= 1);
    const res = store.promoteCandidate(jobs[0].job_id, {
      candidate_id: 'cand_02',
      create_revision: true,
    });
    assert.equal(res.promoted, true);
    assert.equal(res.revision_id, 'rev_0002');
  });

  it('solves static/scrubbed poses and all sweep modes without undefined axis errors', () => {
    const store = new MockBackendStore(loadBundle());
    const sp = store.solvePoint({ vehicle_id: 'ter27_4wd', heave_m: 0.01, roll_rad: 0.015 });
    assert.equal(sp.result.converged, true);
    assert.ok(sp.result.state.corners.FL.wheel_center_m.length === 3);

    const swH = store.sweep({ vehicle_id: 'ter27_4wd', mode: 'heave', min_val: -0.025, max_val: 0.025 });
    assert.ok(swH.result.axes.heave.length > 5);

    const sw2d = store.sweep({
      vehicle_id: 'ter27_4wd',
      mode: 'heave_x_steer',
      axis1_min: -0.025,
      axis1_max: 0.025,
      axis2_min: -0.4,
      axis2_max: 0.4,
    });
    assert.equal(sw2d.result.axes.axis1.length, 9);
    assert.equal(sw2d.result.axes.axis2.length, 9);
  });
});

describe('Target Solver — serialization, catalog, real Python presets, and hardpoint patching', () => {
  it('serializes plane definitions from mm to ISO 8855 m and extracts visual frame', () => {
    const defPn = buildPlaneDefinitionM('point_normal', {
      pointMm: [0, 245, 240],
      normal: [0, 1, 0],
    });
    assert.deepEqual(defPn, { point: [0, 0.245, 0.24], normal: [0, 1, 0] });
    const framePn = extractPlaneVisualFrameM(defPn);
    assert.ok(framePn);
    assert.deepEqual(framePn.normal, [0, 1, 0]);

    const defEq = buildPlaneDefinitionM('equation', { abcdMm: [0, 1, 0, -245] });
    assert.deepEqual(defEq, { a: 0, b: 1, c: 0, d: -0.245 });
    const frameEq = extractPlaneVisualFrameM(defEq);
    assert.ok(frameEq);
    assert.ok(Math.abs(frameEq.pointM[1] - 0.245) < 1e-9);

    assert.equal(fmtSci(3.466e-11, 2), '3.47e-11');
  });

  it('strips UI-only fields in buildTargetSolveRequest and serves all 33 metrics + both real presets in mockStore', () => {
    const store = new MockBackendStore(loadBundle());
    const catalog = store.listTargetMetrics();
    assert.equal(catalog.length, 33);
    assert.equal(catalog.filter((m) => m.kind === 'kpi').length, 21);
    assert.equal(catalog.filter((m) => m.kind === 'plucker').length, 2);
    assert.equal(catalog.filter((m) => m.kind === 'geometry').length, 10);

    const refGeom: ReferenceGeometryUiItem[] = [
      {
        id: 'chassis_y245',
        label: 'Plano Y=245',
        type: 'plane',
        definition: { point: [0, 0.245, 0.24], normal: [0, 1, 0] },
        provenance: 'cad_nominal',
        enabled: true,
        visible: true,
        planeMode: 'point_normal',
      },
    ];

    // Preset 1: anti_dive_on_plane
    const reqPlane = buildTargetSolveRequest({
      vehicle_id: 'ter26_rwd',
      free_variables: [
        { corner: 'front_axle', hardpoint: 'uca_front', axes: ['x', 'y', 'z'], symmetry_mirror_y: true },
        { corner: 'front_axle', hardpoint: 'uca_rear', axes: ['x', 'y', 'z'], symmetry_mirror_y: true },
      ],
      conditions: [
        { id: 'ad_45', kind: 'kpi', metric: 'anti_dive_pct', corner: 'FL', operator: '==', target: 45 },
        { id: 'pl_f', kind: 'geometry', metric: 'on_plane', corner: 'FL', hardpoints_involved: ['front_left.uca_front'], reference_id: 'chassis_y245', operator: '==', target: 0 },
        { id: 'pl_r', kind: 'geometry', metric: 'on_plane', corner: 'FL', hardpoints_involved: ['front_left.uca_rear'], reference_id: 'chassis_y245', operator: '==', target: 0 },
      ],
      reference_geometries: refGeom,
      mode: 'min_perturbation',
      multi_start: 1,
      max_iters: 200,
      tol: 1e-8,
      trace_iso_curve: false,
      iso_curve_points: 25,
      compute_sensitivity: false,
    });
    // Ensure UI-only fields stripped from reference_geometries
    assert.equal('visible' in (reqPlane.reference_geometries?.[0] ?? {}), false);
    assert.equal('enabled' in (reqPlane.reference_geometries?.[0] ?? {}), false);

    const resPlane = store.solveTargets(reqPlane);
    assert.equal(resPlane.result.feasible, true);
    assert.equal(resPlane.result.solver_backend, 'scipy_slsqp');
    assert.equal(resPlane.result.dof_free, 6);
    assert.equal(resPlane.result.condition_results.length, 3);

    // Preset 2: anti_dive_iso_curve
    const reqIso = buildTargetSolveRequest({
      vehicle_id: 'ter26_rwd',
      free_variables: [
        { corner: 'front_axle', hardpoint: 'uca_front', axes: ['x', 'z'], symmetry_mirror_y: true, fixed_manifold: 'plane', manifold_ref_id: 'chassis_y245' },
      ],
      conditions: [
        { id: 'ad_45', kind: 'kpi', metric: 'anti_dive_pct', corner: 'FL', operator: '==', target: 45 },
      ],
      reference_geometries: refGeom,
      mode: 'min_perturbation',
      multi_start: 1,
      max_iters: 200,
      tol: 1e-8,
      trace_iso_curve: true,
      iso_curve_points: 25,
      compute_sensitivity: false,
    });
    const resIso = store.traceIsoCurve(reqIso);
    assert.equal(resIso.result.feasible, true);
    assert.equal(resIso.result.iso_curve_points.length, 25);

    // Apply solved hardpoints immutably and verify delta
    const baseHp = store.getHardpoints('ter26_rwd');
    const patched = applyQualifiedHardpointsMap(baseHp, resPlane.result.solved_hardpoints_m, true);
    const flAfter = getCornerHardpointCoordsM(patched, 'FL', 'uca_front').coords_m;
    const frAfter = getCornerHardpointCoordsM(patched, 'FR', 'uca_front').coords_m;
    assert.ok(flAfter && frAfter);
    assert.ok(Math.abs(flAfter[2] - resPlane.result.solved_hardpoints_m['front_left.uca_front'][2]) < 1e-9);
    assert.ok(Math.abs(frAfter[1] + flAfter[1]) < 1e-9);

    // Arbitrary combination in mock mode must return explicit HTTP 501 limitation notice
    assert.throws(
      () =>
        store.solveTargets({
          vehicle_id: 'ter27_4wd',
          free_variables: [{ corner: 'front_axle', hardpoint: 'lca_front', axes: ['z'] }],
          conditions: [{ id: 'c1', kind: 'kpi', metric: 'h_rc_m', corner: 'FL', operator: '==', target: 0.03 }],
        }),
      (err: unknown) => (err as { status?: number }).status === 501,
    );

    // Empty conditions must return HTTP 422
    assert.throws(
      () =>
        store.solveTargets({
          vehicle_id: 'ter26_rwd',
          free_variables: [{ corner: 'front_axle', hardpoint: 'uca_front', axes: ['z'] }],
          conditions: [],
        }),
      (err: unknown) => (err as { status?: number }).status === 422,
    );
  });
});
