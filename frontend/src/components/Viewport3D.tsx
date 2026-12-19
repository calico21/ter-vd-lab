import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  Activity,
  Box,
  Compass,
  Crosshair,
  GitCommitHorizontal,
  Layers,
  MoveDiagonal2,
  Spline,
  Target,
} from 'lucide-react';
import type {
  CornerForceResult,
  CornerId,
  CornerKinematicsState,
  PackagingConstraintsSchema,
  ReferenceGeometryUiItem,
  SolvePointResult,
  TargetSolveResponse,
  Vec3,
} from '../types/api.ts';
import type { Viewport3DLayers } from '../store/useLabStore.ts';
import { extractPlaneVisualFrameM, isoToThree } from '../lib/frames.ts';

export type CameraPresetId = 'ISO' | 'Front' | 'Side' | 'Top' | 'FL' | 'RL';

export interface Viewport3DProps {
  solvePointA: SolvePointResult | null;
  solvePointB?: SolvePointResult | null;
  forcesA?: CornerForceResult[] | null;
  constraintsA?: PackagingConstraintsSchema | null;
  referenceGeometries?: ReferenceGeometryUiItem[];
  targetResult?: TargetSolveResponse | null;
  targetIsoIndex?: number;
  layers: Viewport3DLayers;
  cameraPreset?: CameraPresetId;
  cameraPresetSeq?: number;
  onSelectPreset?: (preset: CameraPresetId) => void;
  onToggleLayer?: (layer: keyof Viewport3DLayers) => void;
  compactHud?: boolean;
  wheelRadiusM?: number;
}

const CORNERS: CornerId[] = ['FL', 'FR', 'RL', 'RR'];

const LAYER_LABELS: Array<{
  key: keyof Viewport3DLayers;
  label: string;
  Icon: React.ComponentType<{ className?: string }>;
}> = [
  { key: 'kingpin', label: 'Kingpin', Icon: Crosshair },
  { key: 'rollCenter', label: 'IC/RC', Icon: Target },
  { key: 'svsa', label: 'SVSA', Icon: GitCommitHorizontal },
  { key: 'ghostB', label: 'Ghost B', Icon: Layers },
  { key: 'plucker', label: 'Plücker', Icon: Activity },
  { key: 'packaging', label: 'Packaging', Icon: Box },
  { key: 'refGeometries', label: 'Ref Geom', Icon: Compass },
  { key: 'hardpointDeltas', label: 'Δ Vectors', Icon: MoveDiagonal2 },
  { key: 'isoCurve', label: 'Iso-Curve', Icon: Spline },
];

const CAMERA_PRESETS: Array<{ id: CameraPresetId; label: string; title: string }> = [
  { id: 'ISO', label: 'ISO', title: 'Isometric 3D View' },
  { id: 'Front', label: 'F', title: 'Front View' },
  { id: 'Side', label: 'S', title: 'Side View' },
  { id: 'Top', label: 'T', title: 'Top View' },
  { id: 'FL', label: 'FL', title: 'Front-Left Corner' },
  { id: 'RL', label: 'RL', title: 'Rear-Left Corner' },
];

function v3FromIso(p: Vec3): THREE.Vector3 {
  const [x, y, z] = isoToThree(p);
  return new THREE.Vector3(x, y, z);
}

function makeRod(
  p1: Vec3,
  p2: Vec3,
  radius: number,
  geo: THREE.CylinderGeometry,
  mat: THREE.Material,
): THREE.Mesh | null {
  const a = v3FromIso(p1);
  const b = v3FromIso(p2);
  const diff = new THREE.Vector3().subVectors(b, a);
  const len = diff.length();
  if (len < 1e-5) return null;
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(a).addScaledVector(diff, 0.5);
  mesh.scale.set(radius, len, radius);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), diff.normalize());
  return mesh;
}

function makeJoint(
  p: Vec3,
  radius: number,
  geo: THREE.SphereGeometry,
  mat: THREE.Material,
): THREE.Mesh {
  const mesh = new THREE.Mesh(geo, mat);
  const [x, y, z] = isoToThree(p);
  mesh.position.set(x, y, z);
  mesh.scale.setScalar(radius);
  return mesh;
}

function makeLine(pointsIso: Vec3[], mat: THREE.LineBasicMaterial): THREE.Line {
  const pts = pointsIso.map((p) => v3FromIso(p));
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  return new THREE.Line(geo, mat);
}

function buildTireLatheGeo(): THREE.LatheGeometry {
  // Normalized profile around Y axis: radius 1.0, width 1.0 (-0.5..+0.5), inner bead 0.62
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(0.62, -0.44),
    new THREE.Vector2(0.84, -0.48),
    new THREE.Vector2(0.97, -0.46),
    new THREE.Vector2(1.0, -0.34),
    new THREE.Vector2(1.0, 0.34),
    new THREE.Vector2(0.97, 0.46),
    new THREE.Vector2(0.84, 0.48),
    new THREE.Vector2(0.62, 0.44),
    new THREE.Vector2(0.62, -0.44),
  ];
  return new THREE.LatheGeometry(pts, 36);
}

function makeRockerPlate(
  pPivot: Vec3,
  pPush: Vec3,
  pDamp: Vec3,
  mat: THREE.Material,
): THREE.Mesh | null {
  const a = v3FromIso(pPivot);
  const b = v3FromIso(pPush);
  const c = v3FromIso(pDamp);
  const ab = new THREE.Vector3().subVectors(b, a);
  const ac = new THREE.Vector3().subVectors(c, a);
  const normal = new THREE.Vector3().crossVectors(ab, ac);
  if (normal.length() < 1e-6 || ab.length() < 1e-5) return null;
  normal.normalize();
  const u = ab.clone().normalize();
  const v = new THREE.Vector3().crossVectors(normal, u).normalize();

  const bx = ab.dot(u);
  const by = ab.dot(v);
  const cx = ac.dot(u);
  const cy = ac.dot(v);

  const shape = new THREE.Shape();
  shape.moveTo(0, 0);
  shape.lineTo(bx, by);
  shape.lineTo(cx, cy);
  shape.closePath();

  const thickness = 0.008;
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize: 0.0012,
    bevelThickness: 0.0012,
  });
  geo.translate(0, 0, -thickness * 0.5);

  const basis = new THREE.Matrix4().makeBasis(u, v, normal);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(a);
  mesh.quaternion.setFromRotationMatrix(basis);
  return mesh;
}

function makeHelicalSpring(
  p1: Vec3,
  p2: Vec3,
  coilRadius: number,
  wireRadius: number,
  turns: number,
  mat: THREE.Material,
): THREE.Mesh | null {
  const a = v3FromIso(p1);
  const b = v3FromIso(p2);
  const diff = new THREE.Vector3().subVectors(b, a);
  const len = diff.length();
  if (len < 0.02) return null;
  const axis = diff.clone().normalize();
  const ref = Math.abs(axis.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const u = new THREE.Vector3().crossVectors(axis, ref).normalize();
  const v = new THREE.Vector3().crossVectors(axis, u).normalize();

  const startOffset = 0.16;
  const endOffset = 0.84;
  const pts: THREE.Vector3[] = [];
  const steps = turns * 12;
  pts.push(a.clone());
  for (let i = 0; i <= steps; i++) {
    const f = i / steps;
    const t = startOffset + f * (endOffset - startOffset);
    const angle = f * turns * Math.PI * 2;
    const r = coilRadius * Math.sin(Math.min(1, f * 6) * Math.PI * 0.5) * Math.sin(Math.min(1, (1 - f) * 6) * Math.PI * 0.5);
    const pt = a
      .clone()
      .addScaledVector(axis, t * len)
      .addScaledVector(u, Math.cos(angle) * r)
      .addScaledVector(v, Math.sin(angle) * r);
    pts.push(pt);
  }
  pts.push(b.clone());

  const curve = new THREE.CatmullRomCurve3(pts);
  const geo = new THREE.TubeGeometry(curve, Math.max(48, steps), wireRadius, 7, false);
  return new THREE.Mesh(geo, mat);
}

function disposeGroup(
  group: THREE.Group,
  sharedGeos: Set<THREE.BufferGeometry>,
  sharedMats: Set<THREE.Material>,
): void {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.geometry && !sharedGeos.has(m.geometry)) {
        m.geometry.dispose();
      }
      if (m.material) {
        const mats = Array.isArray(m.material) ? m.material : [m.material];
        for (const mat of mats) {
          if (!sharedMats.has(mat)) mat.dispose();
        }
      }
    });
  }
}

function getCameraPoseForPreset(
  preset: CameraPresetId,
  solvePoint: SolvePointResult | null,
): { pos: THREE.Vector3; target: THREE.Vector3 } {
  const wb = solvePoint?.state.auxiliary_geometry.wheelbase_m ?? 1.54;
  const cx = -wb * 0.5;
  const cz = 0;

  if (preset === 'Front') {
    return { pos: new THREE.Vector3(1.65, 0.36, 0.0), target: new THREE.Vector3(0.0, 0.25, 0.0) };
  }
  if (preset === 'Side') {
    return { pos: new THREE.Vector3(cx, 0.38, -2.55), target: new THREE.Vector3(cx, 0.26, 0.0) };
  }
  if (preset === 'Top') {
    return { pos: new THREE.Vector3(cx, 3.1, -0.01), target: new THREE.Vector3(cx, 0.15, 0.0) };
  }
  if (preset === 'FL') {
    const flWc = solvePoint?.state.corners.FL?.wheel_center_m ?? [0, 0.615, 0.2032];
    const t = v3FromIso([flWc[0], flWc[1] * 0.65, flWc[2] + 0.05]);
    return { pos: new THREE.Vector3(t.x + 0.72, t.y + 0.42, t.z - 0.78), target: t };
  }
  if (preset === 'RL') {
    const rlWc = solvePoint?.state.corners.RL?.wheel_center_m ?? [-1.54, 0.615, 0.2032];
    const t = v3FromIso([rlWc[0], rlWc[1] * 0.65, rlWc[2] + 0.05]);
    return { pos: new THREE.Vector3(t.x - 0.72, t.y + 0.42, t.z - 0.78), target: t };
  }
  return {
    pos: new THREE.Vector3(cx + 2.05, 1.18, -1.98),
    target: new THREE.Vector3(cx, 0.24, cz),
  };
}

export const Viewport3D: React.FC<Viewport3DProps> = ({
  solvePointA,
  solvePointB = null,
  forcesA = null,
  constraintsA = null,
  referenceGeometries = [],
  targetResult = null,
  targetIsoIndex = 0,
  layers,
  cameraPreset = 'ISO',
  cameraPresetSeq = 0,
  onSelectPreset,
  onToggleLayer,
  compactHud = false,
  wheelRadiusM = 0.2032,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneCtrlRef = useRef<{
    rebuild: () => void;
    applyPreset: (p: CameraPresetId) => void;
  } | null>(null);

  const latestPropsRef = useRef({
    solvePointA,
    solvePointB,
    forcesA,
    constraintsA,
    referenceGeometries,
    targetResult,
    targetIsoIndex,
    layers,
    wheelRadiusM,
  });
  latestPropsRef.current = {
    solvePointA,
    solvePointB,
    forcesA,
    constraintsA,
    referenceGeometries,
    targetResult,
    targetIsoIndex,
    layers,
    wheelRadiusM,
  };

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const width = Math.max(mount.clientWidth, 320);
    const height = Math.max(mount.clientHeight, 240);

    const probeCanvas = document.createElement('canvas');
    const probeGl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    let isSoftwareGl = false;
    if (probeGl) {
      const dbg = probeGl.getExtension('WEBGL_debug_renderer_info');
      const rStr = dbg ? String(probeGl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : '';
      isSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(rStr);
    }

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      alpha: true,
    });
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height, false);
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = false;
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = null;
    scene.fog = new THREE.FogExp2('#131519', 0.13);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.02, 50);
    const initPose = getCameraPoseForPreset('ISO', latestPropsRef.current.solvePointA);
    camera.position.copy(initPose.pos);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.minDistance = 0.35;
    controls.maxDistance = 12;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.target.copy(initPose.target);
    controls.update();

    // Warm motorsport studio lighting (soft warm key + neutral titanium rim)
    const hemi = new THREE.HemisphereLight('#EAE6DC', '#141312', 0.8);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight('#FFF5E4', 1.45);
    keyLight.position.set(2.6, 4.6, -2.4);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight('#B8BEC8', 0.55);
    rimLight.position.set(-3.0, 2.2, 3.0);
    scene.add(rimLight);

    // Radial studio graphite floor with soft alpha fade (no hard horizon)
    const floorCanvas = document.createElement('canvas');
    floorCanvas.width = 256;
    floorCanvas.height = 256;
    const fctx = floorCanvas.getContext('2d');
    if (fctx) {
      const grad = fctx.createRadialGradient(128, 128, 16, 128, 128, 128);
      grad.addColorStop(0, 'rgba(34, 37, 44, 0.85)');
      grad.addColorStop(0.55, 'rgba(20, 22, 26, 0.45)');
      grad.addColorStop(1, 'rgba(16, 17, 20, 0.0)');
      fctx.fillStyle = grad;
      fctx.fillRect(0, 0, 256, 256);
    }
    const floorTex = new THREE.CanvasTexture(floorCanvas);
    const groundGeo = new THREE.CircleGeometry(7.5, 48);
    const groundMat = new THREE.MeshBasicMaterial({
      map: floorTex,
      transparent: true,
      depthWrite: false,
    });
    const groundMesh = new THREE.Mesh(groundGeo, groundMat);
    groundMesh.rotation.x = -Math.PI / 2;
    groundMesh.position.set(-0.77, -0.002, 0);
    scene.add(groundMesh);

    const gridHelper = new THREE.GridHelper(5.6, 28, '#2C303A', '#1E2128');
    gridHelper.position.set(-0.77, 0.001, 0);
    if (!Array.isArray(gridHelper.material)) {
      gridHelper.material.transparent = true;
      gridHelper.material.opacity = 0.55;
    }
    scene.add(gridHelper);

    // Subtle ISO 8855 origin triad at front axle centerline ground
    const originTriad = new THREE.Group();
    const axisLen = 0.24;
    const xMat = new THREE.LineBasicMaterial({ color: '#D15B5B' });
    const yMat = new THREE.LineBasicMaterial({ color: '#52B788' });
    const zMat = new THREE.LineBasicMaterial({ color: '#C9A24B' });
    originTriad.add(makeLine([[0, 0, 0], [axisLen, 0, 0]], xMat));
    originTriad.add(makeLine([[0, 0, 0], [0, axisLen, 0]], yMat));
    originTriad.add(makeLine([[0, 0, 0], [0, 0, axisLen]], zMat));
    scene.add(originTriad);

    // Shared reusable geometries
    const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 14, 1);
    const unitSphere = new THREE.SphereGeometry(1, 14, 12);
    const unitCone = new THREE.ConeGeometry(1, 1, 16, 1, true);
    const tireLatheGeo = buildTireLatheGeo();
    const tireEdgesGeo = new THREE.EdgesGeometry(tireLatheGeo, 24);
    const rimCylGeo = new THREE.CylinderGeometry(1, 1, 1, 24, 1);
    const contactShadowGeo = new THREE.CircleGeometry(1, 24);
    const sharedGeos = new Set<THREE.BufferGeometry>([
      unitCyl,
      unitSphere,
      unitCone,
      tireLatheGeo,
      tireEdgesGeo,
      rimCylGeo,
      contactShadowGeo,
    ]);

    // Satin titanium / machined aluminum / anodized motorsport gold materials
    const matWishbone = new THREE.MeshStandardMaterial({
      color: '#C8C5BD',
      metalness: 0.72,
      roughness: 0.28,
    });
    const matUpright = new THREE.MeshStandardMaterial({
      color: '#78756E',
      metalness: 0.65,
      roughness: 0.36,
    });
    const matTieRod = new THREE.MeshStandardMaterial({
      color: '#ACA79C',
      metalness: 0.68,
      roughness: 0.3,
    });
    const matPushrod = new THREE.MeshStandardMaterial({
      color: '#DCD8CF',
      metalness: 0.76,
      roughness: 0.24,
    });
    const matRocker = new THREE.MeshStandardMaterial({
      color: '#C9A24B',
      metalness: 0.7,
      roughness: 0.28,
    });
    const matDamper = new THREE.MeshStandardMaterial({
      color: '#A88639',
      metalness: 0.6,
      roughness: 0.32,
    });
    const matArb = new THREE.MeshStandardMaterial({
      color: '#8E929B',
      metalness: 0.7,
      roughness: 0.3,
    });
    const matJoint = new THREE.MeshStandardMaterial({
      color: '#E5E1D8',
      metalness: 0.82,
      roughness: 0.22,
    });
    const matContactPatch = new THREE.MeshStandardMaterial({
      color: '#C9A24B',
      metalness: 0.4,
      roughness: 0.35,
    });
    const matChassis = new THREE.MeshStandardMaterial({
      color: '#222227',
      metalness: 0.35,
      roughness: 0.72,
    });
    const matTire = new THREE.MeshStandardMaterial({
      color: '#22242A',
      roughness: 0.86,
      metalness: 0.08,
      transparent: true,
      opacity: 0.82,
    });
    const matTireEdge = new THREE.LineBasicMaterial({
      color: '#4B505E',
      transparent: true,
      opacity: 0.28,
    });
    const matRim = new THREE.MeshStandardMaterial({
      color: '#5B606E',
      metalness: 0.82,
      roughness: 0.26,
    });
    const matContactShadow = new THREE.MeshBasicMaterial({
      color: '#07080A',
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    // Ghost Design B in cool titanium silver
    const matGhost = new THREE.MeshBasicMaterial({
      color: '#7D8590',
      transparent: true,
      opacity: 0.48,
    });
    const matGhostTire = new THREE.MeshBasicMaterial({
      color: '#7D8590',
      wireframe: true,
      transparent: true,
      opacity: 0.28,
    });
    // Desaturated semantic Plücker forces
    const matTension = new THREE.MeshStandardMaterial({
      color: '#52B788',
      roughness: 0.35,
      metalness: 0.2,
    });
    const matComp = new THREE.MeshStandardMaterial({
      color: '#D15B5B',
      roughness: 0.35,
      metalness: 0.2,
    });
    const matReaction = new THREE.MeshStandardMaterial({
      color: '#D4943A',
      roughness: 0.35,
      metalness: 0.2,
    });
    // Analytical overlays (Kingpin, RC, SVSA)
    const matKingpin = new THREE.LineBasicMaterial({ color: '#C9A24B' });
    const matRc = new THREE.LineBasicMaterial({ color: '#ECEAE4' });
    const matRcNode = new THREE.MeshStandardMaterial({
      color: '#E0BC67',
      roughness: 0.28,
      metalness: 0.35,
    });
    const matSvsa = new THREE.LineBasicMaterial({ color: '#9BA3B0' });
    // Packaging envelopes
    const matPkgOk = new THREE.MeshBasicMaterial({
      color: '#C9A24B',
      transparent: true,
      opacity: 0.12,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const matPkgWarn = new THREE.MeshBasicMaterial({
      color: '#D15B5B',
      transparent: true,
      opacity: 0.2,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    // Reference geometries
    const matRefPlane = new THREE.MeshBasicMaterial({
      color: '#9BA3B0',
      transparent: true,
      opacity: 0.11,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const matRefEdge = new THREE.LineBasicMaterial({ color: '#C9A24B' });
    const matRefLine = new THREE.LineBasicMaterial({ color: '#D4943A' });
    const matRefCyl = new THREE.MeshBasicMaterial({
      color: '#9BA3B0',
      transparent: true,
      opacity: 0.13,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    // Target Solver Δ vectors & Iso-Curve in bright motorsport gold (#E0BC67)
    const matDeltaArrow = new THREE.MeshStandardMaterial({
      color: '#E0BC67',
      emissive: '#3D2E0E',
      roughness: 0.28,
      metalness: 0.3,
    });
    const matDeltaOrigin = new THREE.MeshBasicMaterial({ color: '#9BA3B0' });
    const matDeltaTarget = new THREE.MeshBasicMaterial({ color: '#52B788' });
    const matIsoLine = new THREE.LineBasicMaterial({ color: '#E0BC67' });
    const matIsoTube = new THREE.MeshBasicMaterial({ color: '#E0BC67' });
    const matIsoActive = new THREE.MeshBasicMaterial({ color: '#ECEAE4' });

    const sharedMats = new Set<THREE.Material>([
      matWishbone,
      matUpright,
      matTieRod,
      matPushrod,
      matRocker,
      matDamper,
      matArb,
      matJoint,
      matContactPatch,
      matChassis,
      matTire,
      matRim,
      matGhost,
      matGhostTire,
      matTension,
      matComp,
      matReaction,
      matKingpin,
      matRc,
      matRcNode,
      matSvsa,
      matPkgOk,
      matPkgWarn,
      matRefPlane,
      matRefEdge,
      matRefLine,
      matRefCyl,
      matDeltaArrow,
      matDeltaOrigin,
      matDeltaTarget,
      matIsoLine,
      matIsoTube,
      matIsoActive,
    ]);

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    let rafId: number | null = null;
    let fenceTimer: number | null = null;
    let dirty = false;
    let disposed = false;

    const afterDraw = (next: () => void) => {
      if (!isSoftwareGl) {
        rafId = window.requestAnimationFrame(next);
        return;
      }
      const gl = renderer.getContext();
      if (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext) {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (sync) {
          gl.flush();
          const poll = () => {
            if (disposed) {
              gl.deleteSync(sync);
              return;
            }
            const status = gl.clientWaitSync(sync, 0, 0);
            if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
              gl.deleteSync(sync);
              next();
            } else {
              fenceTimer = window.setTimeout(poll, 8);
            }
          };
          fenceTimer = window.setTimeout(poll, 4);
          return;
        }
      }
      rafId = window.requestAnimationFrame(next);
    };

    const renderNow = () => {
      rafId = null;
      if (disposed) return;
      dirty = false;
      if (controls.enableDamping) {
        controls.update();
      }
      renderer.render(scene, camera);
      if (dirty) {
        afterDraw(renderNow);
      }
    };

    const requestRender = () => {
      if (disposed) return;
      if (rafId !== null || fenceTimer !== null) {
        dirty = true;
        return;
      }
      rafId = window.requestAnimationFrame(renderNow);
    };

    const onControlChange = () => requestRender();
    controls.addEventListener('change', onControlChange);

    const addCornerGeometry = (
      parent: THREE.Group,
      c: CornerKinematicsState,
      isGhost: boolean,
      wheelR: number,
    ) => {
      const mWish = isGhost ? matGhost : matWishbone;
      const mUp = isGhost ? matGhost : matUpright;
      const mTie = isGhost ? matGhost : matTieRod;
      const mPush = isGhost ? matGhost : matPushrod;
      const mRock = isGhost ? matGhost : matRocker;
      const mDamp = isGhost ? matGhost : matDamper;
      const mArb = isGhost ? matGhost : matArb;
      const mJnt = isGhost ? matGhost : matJoint;

      const addLink = (
        p1: Vec3 | null | undefined,
        p2: Vec3 | null | undefined,
        r: number,
        mat: THREE.Material,
      ) => {
        if (!p1 || !p2) return;
        const rod = makeRod(p1, p2, r, unitCyl, mat);
        if (rod) parent.add(rod);
      };

      addLink(c.lca_front_m, c.lbj_m, 0.0085, mWish);
      addLink(c.lca_rear_m, c.lbj_m, 0.0085, mWish);
      addLink(c.uca_front_m, c.ubj_m, 0.0075, mWish);
      addLink(c.uca_rear_m, c.ubj_m, 0.0075, mWish);

      addLink(c.lbj_m, c.ubj_m, 0.011, mUp);
      addLink(c.lbj_m, c.wheel_center_m, 0.009, mUp);
      addLink(c.ubj_m, c.wheel_center_m, 0.009, mUp);
      addLink(c.wheel_center_m, c.tie_outer_m, 0.007, mUp);

      addLink(c.tie_inner_m, c.tie_outer_m, 0.006, mTie);
      addLink(c.pushrod_wishbone_m, c.pushrod_rocker_m, 0.0065, mPush);

      if (!isGhost && c.rocker_pivot_m && c.pushrod_rocker_m && c.damper_rocker_m) {
        const rockerPlate = makeRockerPlate(
          c.rocker_pivot_m,
          c.pushrod_rocker_m,
          c.damper_rocker_m,
          mRock,
        );
        if (rockerPlate) parent.add(rockerPlate);
      } else {
        addLink(c.rocker_pivot_m, c.pushrod_rocker_m, 0.008, mRock);
        addLink(c.rocker_pivot_m, c.damper_rocker_m, 0.008, mRock);
        addLink(c.pushrod_rocker_m, c.damper_rocker_m, 0.007, mRock);
      }
      addLink(c.rocker_pivot_m, c.arb_link_rocker_m, 0.0065, mRock);
      addLink(c.rocker_pivot_m, c.rocker_axis_p1_m, 0.0055, mJnt);

      if (!isGhost && c.damper_rocker_m && c.damper_chassis_m) {
        // Inner damper cylinder + helical coil spring
        addLink(c.damper_rocker_m, c.damper_chassis_m, 0.0085, mUp);
        const springMesh = makeHelicalSpring(
          c.damper_rocker_m,
          c.damper_chassis_m,
          0.022,
          0.0038,
          6,
          mDamp,
        );
        if (springMesh) parent.add(springMesh);
      } else {
        addLink(c.damper_rocker_m, c.damper_chassis_m, 0.014, mDamp);
      }
      addLink(c.heave_rocker_pnt_m, c.heave_chassis_pnt_m, 0.012, mDamp);
      addLink(c.roll_rocker_pnt_m, c.roll_chassis_pnt_m, 0.011, mArb);

      addLink(c.arb_link_rocker_m, c.arb_arm_tip_m, 0.005, mArb);
      addLink(c.arb_arm_tip_m, c.arb_chassis_piv_m, 0.007, mArb);

      if (!isGhost) {
        for (const pt of [
          c.lca_front_m,
          c.lca_rear_m,
          c.uca_front_m,
          c.uca_rear_m,
          c.lbj_m,
          c.ubj_m,
          c.tie_inner_m,
          c.tie_outer_m,
          c.pushrod_wishbone_m,
          c.pushrod_rocker_m,
          c.rocker_pivot_m,
          c.damper_rocker_m,
          c.damper_chassis_m,
        ]) {
          if (pt) parent.add(makeJoint(pt, 0.011, unitSphere, mJnt));
        }
      }

      const axisThree = v3FromIso(c.wheel_axis_dir).normalize();
      const wcThree = v3FromIso(c.wheel_center_m);
      const qTire = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axisThree);

      const tireWidth = 0.19;
      const tireMesh = new THREE.Mesh(tireLatheGeo, isGhost ? matGhostTire : matTire);
      tireMesh.position.copy(wcThree);
      tireMesh.quaternion.copy(qTire);
      tireMesh.scale.set(wheelR, tireWidth, wheelR);
      parent.add(tireMesh);

      if (!isGhost) {
        const tireEdges = new THREE.LineSegments(tireEdgesGeo, matTireEdge);
        tireEdges.position.copy(wcThree);
        tireEdges.quaternion.copy(qTire);
        tireEdges.scale.set(wheelR, tireWidth, wheelR);
        parent.add(tireEdges);

        const rimMesh = new THREE.Mesh(rimCylGeo, matRim);
        rimMesh.position.copy(wcThree);
        rimMesh.quaternion.copy(qTire);
        rimMesh.scale.set(wheelR * 0.61, tireWidth * 0.84, wheelR * 0.61);
        parent.add(rimMesh);

        const cpThree = v3FromIso(c.contact_patch_m);
        // Soft ground contact shadow under tire at z = 0
        const shadowDisc = new THREE.Mesh(contactShadowGeo, matContactShadow);
        shadowDisc.rotation.x = -Math.PI / 2;
        shadowDisc.position.set(cpThree.x, 0.001, cpThree.z);
        shadowDisc.scale.set(wheelR * 0.88, tireWidth * 0.95, 1);
        parent.add(shadowDisc);

        const cpMarker = makeJoint(
          [c.contact_patch_m[0], c.contact_patch_m[1], Math.max(0.003, c.contact_patch_m[2])],
          0.011,
          unitSphere,
          matContactPatch,
        );
        cpMarker.position.y = Math.max(0.004, cpThree.y);
        parent.add(cpMarker);
      }
    };

    const addForceArrow = (
      parent: THREE.Group,
      originIso: Vec3,
      dirIso: Vec3,
      magnitudeN: number,
      mat: THREE.Material,
    ) => {
      const absF = Math.abs(magnitudeN);
      if (absF < 1) return;
      const len = Math.min(0.42, Math.max(0.06, absF / 3500));
      const rad = Math.min(0.014, Math.max(0.004, (absF / 4000) * 0.012));
      const sign = magnitudeN >= 0 ? 1 : -1;
      const dir = v3FromIso(dirIso).normalize().multiplyScalar(sign);
      const start = v3FromIso(originIso);
      const end = start.clone().addScaledVector(dir, len);

      const shaftLen = Math.max(0.02, len - 0.035);
      const shaft = new THREE.Mesh(unitCyl, mat);
      shaft.position.copy(start).addScaledVector(dir, shaftLen * 0.5);
      shaft.scale.set(rad, shaftLen, rad);
      shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      parent.add(shaft);

      const head = new THREE.Mesh(unitCone, mat);
      head.position.copy(end).addScaledVector(dir, -0.018);
      head.scale.set(rad * 2.3, 0.04, rad * 2.3);
      head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      parent.add(head);
    };

    const rebuild = () => {
      disposeGroup(dynamicGroup, sharedGeos, sharedMats);
      const {
        solvePointA: spA,
        solvePointB: spB,
        forcesA: fA,
        constraintsA: pcA,
        referenceGeometries: refGeoms,
        targetResult: tgtRes,
        targetIsoIndex: isoIdx,
        layers: curLayers,
        wheelRadiusM: wR,
      } = latestPropsRef.current;

      if (!spA) {
        requestRender();
        return;
      }

      const cornersA = spA.state.corners;

      for (const cid of CORNERS) {
        const c = cornersA[cid];
        if (c) addCornerGeometry(dynamicGroup, c, false, wR);
      }

      const pairLink = (
        a: Vec3 | null | undefined,
        b: Vec3 | null | undefined,
        r: number,
        mat: THREE.Material,
      ) => {
        if (!a || !b) return;
        const rod = makeRod(a, b, r, unitCyl, mat);
        if (rod) dynamicGroup.add(rod);
      };
      const fl = cornersA.FL;
      const fr = cornersA.FR;
      const rl = cornersA.RL;
      const rr = cornersA.RR;
      if (fl && fr) {
        pairLink(fl.tie_inner_m, fr.tie_inner_m, 0.0085, matTieRod);
        pairLink(fl.arb_chassis_piv_m, fr.arb_chassis_piv_m, 0.008, matArb);
        pairLink(fl.lca_front_m, fr.lca_front_m, 0.009, matChassis);
        pairLink(fl.lca_rear_m, fr.lca_rear_m, 0.009, matChassis);
        pairLink(fl.uca_front_m, fr.uca_front_m, 0.008, matChassis);
        pairLink(fl.uca_rear_m, fr.uca_rear_m, 0.008, matChassis);
      }
      if (rl && rr) {
        pairLink(rl.arb_chassis_piv_m, rr.arb_chassis_piv_m, 0.008, matArb);
        pairLink(rl.lca_front_m, rr.lca_front_m, 0.009, matChassis);
        pairLink(rl.lca_rear_m, rr.lca_rear_m, 0.009, matChassis);
        pairLink(rl.uca_front_m, rr.uca_front_m, 0.008, matChassis);
        pairLink(rl.uca_rear_m, rr.uca_rear_m, 0.008, matChassis);
      }
      if (fl && rl) {
        pairLink(fl.lca_rear_m, rl.lca_front_m, 0.011, matChassis);
        pairLink(fl.uca_rear_m, rl.uca_front_m, 0.01, matChassis);
      }
      if (fr && rr) {
        pairLink(fr.lca_rear_m, rr.lca_front_m, 0.011, matChassis);
        pairLink(fr.uca_rear_m, rr.uca_front_m, 0.01, matChassis);
      }

      if (curLayers.kingpin) {
        for (const cid of CORNERS) {
          const c = cornersA[cid];
          if (!c) continue;
          const d = c.kingpin_axis_dir;
          const pBot: Vec3 = [
            c.lbj_m[0] - d[0] * 0.16,
            c.lbj_m[1] - d[1] * 0.16,
            Math.max(0, c.lbj_m[2] - d[2] * 0.16),
          ];
          const pTop: Vec3 = [
            c.ubj_m[0] + d[0] * 0.14,
            c.ubj_m[1] + d[1] * 0.14,
            c.ubj_m[2] + d[2] * 0.14,
          ];
          dynamicGroup.add(makeLine([pBot, pTop], matKingpin));
        }
      }

      if (curLayers.rollCenter) {
        const aux = spA.state.auxiliary_geometry;
        const hRcF = typeof aux.h_rc_front_m === 'number' ? aux.h_rc_front_m : 0.02;
        const hRcR = typeof aux.h_rc_rear_m === 'number' ? aux.h_rc_rear_m : 0.04;
        const rcFront: Vec3 = aux.rc_front_m ?? aux.roll_center_front_m ?? [
          fl?.wheel_center_m[0] ?? 0,
          aux.y_rc_front_m ?? 0,
          hRcF,
        ];
        const rcRear: Vec3 = aux.rc_rear_m ?? aux.roll_center_rear_m ?? [
          rl?.wheel_center_m[0] ?? -aux.wheelbase_m,
          aux.y_rc_rear_m ?? 0,
          hRcR,
        ];

        dynamicGroup.add(makeJoint(rcFront, 0.02, unitSphere, matRcNode));
        dynamicGroup.add(makeJoint(rcRear, 0.02, unitSphere, matRcNode));
        dynamicGroup.add(makeLine([rcFront, rcRear], matRc));

        if (fl) dynamicGroup.add(makeLine([fl.contact_patch_m, rcFront], matRc));
        if (fr) dynamicGroup.add(makeLine([fr.contact_patch_m, rcFront], matRc));
        if (rl) dynamicGroup.add(makeLine([rl.contact_patch_m, rcRear], matRc));
        if (rr) dynamicGroup.add(makeLine([rr.contact_patch_m, rcRear], matRc));
      }

      if (curLayers.svsa) {
        const aux = spA.state.auxiliary_geometry;
        for (const cid of CORNERS) {
          const c = cornersA[cid];
          if (!c) continue;
          const isFront = cid === 'FL' || cid === 'FR';
          const signX = isFront ? -1 : 1;
          const svsaMeta = isFront
            ? (aux?.svsa_front as { ref_point?: string } | undefined)
            : (aux?.svsa_rear as { ref_point?: string } | undefined);
          const refPt: Vec3 =
            svsaMeta?.ref_point === 'wheel_center' ? c.wheel_center_m : c.contact_patch_m;
          const svsaTarget: Vec3 = c.svsa_ic_m ?? [
            refPt[0] + signX * 1.15,
            refPt[1],
            refPt[2] + 0.08,
          ];
          dynamicGroup.add(makeLine([refPt, svsaTarget], matSvsa));
        }
      }

      if (curLayers.ghostB && spB) {
        for (const cid of CORNERS) {
          const cB = spB.state.corners[cid];
          if (cB) addCornerGeometry(dynamicGroup, cB, true, wR);
        }
      }

      if (curLayers.plucker && fA) {
        for (const cf of fA) {
          const c = cornersA[cf.corner];
          if (!c) continue;
          const anchorByLink: Record<string, Vec3 | null | undefined> = {
            lca_front: c.lbj_m,
            lca_rear: c.lbj_m,
            uca_front: c.ubj_m,
            uca_rear: c.ubj_m,
            tie_rod: c.tie_outer_m,
            pushrod: c.pushrod_wishbone_m,
          };
          for (const [linkKey, forceN] of Object.entries(cf.axial_forces_n)) {
            const origin = anchorByLink[linkKey];
            const uVec = cf.unit_vectors[linkKey];
            if (!origin || !uVec) continue;
            addForceArrow(dynamicGroup, origin, uVec, forceN, forceN >= 0 ? matTension : matComp);
          }
          if (c.rocker_pivot_m && cf.rocker_reaction_n) {
            const [rx, ry, rz] = cf.rocker_reaction_n;
            const mag = Math.hypot(rx, ry, rz);
            if (mag > 1) {
              addForceArrow(
                dynamicGroup,
                c.rocker_pivot_m,
                [rx / mag, ry / mag, rz / mag],
                mag,
                matReaction,
              );
            }
          }
        }
      }

      if (curLayers.packaging && pcA) {
        for (const cyl of pcA.cylinder_envelopes ?? []) {
          const dir = v3FromIso(cyl.axis_dir).normalize();
          const origin = v3FromIso(cyl.axis_origin_m);
          const len = Math.max(0.02, cyl.axial_max_m - cyl.axial_min_m);
          const midOffset = (cyl.axial_max_m + cyl.axial_min_m) * 0.5;
          const mesh = new THREE.Mesh(
            new THREE.CylinderGeometry(
              cyl.radius_end_m ?? cyl.radius_max_m,
              cyl.radius_max_m,
              len,
              20,
              1,
              true,
            ),
            cyl.keep_inside ? matPkgOk : matPkgWarn,
          );
          mesh.position.copy(origin).addScaledVector(dir, midOffset);
          mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
          dynamicGroup.add(mesh);
        }

        for (const sph of pcA.sphere_keepouts ?? []) {
          const mesh = new THREE.Mesh(unitSphere, matPkgWarn);
          const [x, y, z] = isoToThree(sph.center_m);
          mesh.position.set(x, y, z);
          mesh.scale.setScalar(sph.radius_m);
          dynamicGroup.add(mesh);
        }

        for (const cone of pcA.ball_joint_cones ?? []) {
          const cFl = cornersA.FL;
          const ptMap: Record<string, Vec3 | null | undefined> = {
            lbj: cFl?.lbj_m,
            ubj: cFl?.ubj_m,
            tie_outer: cFl?.tie_outer_m,
            pushrod_wishbone: cFl?.pushrod_wishbone_m,
          };
          const apex = ptMap[cone.joint_hardpoint] ?? cFl?.lbj_m;
          if (!apex) continue;
          const h = 0.09;
          const r = h * Math.tan((cone.max_angle_deg * Math.PI) / 180);
          const dir = v3FromIso(cone.clevis_nominal_dir).normalize();
          const mesh = new THREE.Mesh(unitCone, matPkgOk);
          mesh.position.copy(v3FromIso(apex)).addScaledVector(dir, h * 0.5);
          mesh.scale.set(r, h, r);
          mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
          dynamicGroup.add(mesh);
        }

        for (const poly of pcA.halfspace_polytopes ?? []) {
          const box = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.14, 0.14), matPkgOk);
          const cFl = cornersA.FL;
          const targetPt =
            poly.hardpoint === 'uca_front'
              ? cFl?.uca_front_m
              : poly.hardpoint === 'tie_inner'
                ? cFl?.tie_inner_m
                : cFl?.lca_front_m;
          if (targetPt) {
            box.position.copy(v3FromIso(targetPt));
            dynamicGroup.add(box);
          }
        }
      }

      if (curLayers.refGeometries && refGeoms && refGeoms.length > 0) {
        for (const geom of refGeoms) {
          if (!geom.enabled || !geom.visible) continue;

          if (geom.type === 'plane') {
            const frame = extractPlaneVisualFrameM(geom.definition);
            if (!frame) continue;
            const centerThree = v3FromIso(frame.pointM);
            const normalThree = v3FromIso(frame.normal).normalize();
            const qPlane = new THREE.Quaternion().setFromUnitVectors(
              new THREE.Vector3(0, 0, 1),
              normalThree,
            );
            const planeGeo = new THREE.PlaneGeometry(0.46, 0.34, 4, 3);
            const planeMesh = new THREE.Mesh(planeGeo, matRefPlane);
            planeMesh.position.copy(centerThree);
            planeMesh.quaternion.copy(qPlane);
            dynamicGroup.add(planeMesh);

            const border = new THREE.LineSegments(new THREE.EdgesGeometry(planeGeo), matRefEdge);
            border.position.copy(centerThree);
            border.quaternion.copy(qPlane);
            dynamicGroup.add(border);

            const nLen = 0.085;
            const nEnd = centerThree.clone().addScaledVector(normalThree, nLen);
            const nShaft = new THREE.Mesh(unitCyl, matDeltaArrow);
            nShaft.position.copy(centerThree).addScaledVector(normalThree, nLen * 0.42);
            nShaft.scale.set(0.0022, nLen * 0.84, 0.0022);
            nShaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normalThree);
            dynamicGroup.add(nShaft);

            const nHead = new THREE.Mesh(unitCone, matDeltaArrow);
            nHead.position.copy(nEnd).addScaledVector(normalThree, -0.01);
            nHead.scale.set(0.0075, 0.02, 0.0075);
            nHead.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normalThree);
            dynamicGroup.add(nHead);
          } else if (geom.type === 'line') {
            const rawOrigin = geom.definition.origin as Vec3 | undefined;
            const rawDir = geom.definition.direction as Vec3 | undefined;
            if (!Array.isArray(rawOrigin) || !Array.isArray(rawDir)) continue;
            const dLen = Math.hypot(rawDir[0], rawDir[1], rawDir[2]);
            if (dLen < 1e-9) continue;
            const u: Vec3 = [rawDir[0] / dLen, rawDir[1] / dLen, rawDir[2] / dLen];
            const pA: Vec3 = [
              rawOrigin[0] - u[0] * 0.35,
              rawOrigin[1] - u[1] * 0.35,
              rawOrigin[2] - u[2] * 0.35,
            ];
            const pB: Vec3 = [
              rawOrigin[0] + u[0] * 0.35,
              rawOrigin[1] + u[1] * 0.35,
              rawOrigin[2] + u[2] * 0.35,
            ];
            dynamicGroup.add(makeLine([pA, pB], matRefLine));
            dynamicGroup.add(makeJoint(rawOrigin, 0.009, unitSphere, matDeltaOrigin));
          } else if (geom.type === 'cylinder') {
            const rawOrigin = geom.definition.axis_origin as Vec3 | undefined;
            const rawDir = geom.definition.axis_dir as Vec3 | undefined;
            const radiusM = Number(geom.definition.radius_m ?? 0.12);
            if (!Array.isArray(rawOrigin) || !Array.isArray(rawDir) || !(radiusM > 0)) continue;
            const dir = v3FromIso(rawDir).normalize();
            const origin = v3FromIso(rawOrigin);
            const cylGeo = new THREE.CylinderGeometry(radiusM, radiusM, 0.2, 28, 1, true);
            const cylMesh = new THREE.Mesh(cylGeo, matRefCyl);
            cylMesh.position.copy(origin);
            cylMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
            dynamicGroup.add(cylMesh);

            const cylEdges = new THREE.LineSegments(
              new THREE.EdgesGeometry(cylGeo, 25),
              matRefEdge,
            );
            cylEdges.position.copy(origin);
            cylEdges.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
            dynamicGroup.add(cylEdges);
          }
        }
      }

      if (curLayers.hardpointDeltas && tgtRes) {
        for (const [hpKey, origIso] of Object.entries(tgtRes.original_hardpoints_m ?? {})) {
          const solvedIso = tgtRes.solved_hardpoints_m?.[hpKey];
          if (!origIso || !solvedIso) continue;
          const start = v3FromIso(origIso);
          const end = v3FromIso(solvedIso);
          const diff = new THREE.Vector3().subVectors(end, start);
          const dist = diff.length();

          dynamicGroup.add(makeJoint(origIso, 0.009, unitSphere, matDeltaOrigin));
          dynamicGroup.add(makeJoint(solvedIso, 0.011, unitSphere, matDeltaTarget));

          if (dist > 1e-4) {
            const dir = diff.clone().normalize();
            const headLen = Math.min(0.022, dist * 0.45);
            const shaftLen = Math.max(0.002, dist - headLen * 0.7);
            const shaft = new THREE.Mesh(unitCyl, matDeltaArrow);
            shaft.position.copy(start).addScaledVector(dir, shaftLen * 0.5);
            shaft.scale.set(0.0036, shaftLen, 0.0036);
            shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
            dynamicGroup.add(shaft);

            const head = new THREE.Mesh(unitCone, matDeltaArrow);
            head.position.copy(end).addScaledVector(dir, -headLen * 0.5);
            head.scale.set(0.009, headLen, 0.009);
            head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
            dynamicGroup.add(head);
          }
        }
      }

      if (
        curLayers.isoCurve &&
        tgtRes &&
        tgtRes.iso_curve_points &&
        tgtRes.iso_curve_points.length > 0
      ) {
        const ptsList = tgtRes.iso_curve_points;
        const keys = Object.keys(ptsList[0] ?? {});
        for (const hpKey of keys) {
          const curveIso: Vec3[] = [];
          for (const sample of ptsList) {
            const pt = sample[hpKey];
            if (pt && pt.length === 3) curveIso.push(pt);
          }
          if (curveIso.length >= 2) {
            dynamicGroup.add(makeLine(curveIso, matIsoLine));
            const curveThree = curveIso.map((p) => v3FromIso(p));
            const path = new THREE.CatmullRomCurve3(curveThree);
            const tubeGeo = new THREE.TubeGeometry(
              path,
              Math.min(64, curveIso.length * 3),
              0.0025,
              8,
              false,
            );
            dynamicGroup.add(new THREE.Mesh(tubeGeo, matIsoTube));
          }
          for (let i = 0; i < curveIso.length; i += Math.max(1, Math.floor(curveIso.length / 8))) {
            dynamicGroup.add(makeJoint(curveIso[i], 0.005, unitSphere, matIsoTube));
          }
          const clampedIdx = Math.max(0, Math.min(ptsList.length - 1, isoIdx));
          const activePt = ptsList[clampedIdx]?.[hpKey];
          if (activePt) {
            dynamicGroup.add(makeJoint(activePt, 0.014, unitSphere, matIsoActive));
          }
        }
      }

      requestRender();
    };

    const applyPreset = (preset: CameraPresetId) => {
      const pose = getCameraPoseForPreset(preset, latestPropsRef.current.solvePointA);
      camera.position.copy(pose.pos);
      controls.target.copy(pose.target);
      controls.update();
      requestRender();
    };

    sceneCtrlRef.current = { rebuild, applyPreset };
    rebuild();

    const ro = new ResizeObserver((entries) => {
      if (disposed) return;
      for (const entry of entries) {
        const w = Math.max(Math.floor(entry.contentRect.width), 100);
        const h = Math.max(Math.floor(entry.contentRect.height), 100);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h, false);
        requestRender();
      }
    });
    ro.observe(mount);

    return () => {
      disposed = true;
      sceneCtrlRef.current = null;
      ro.disconnect();
      controls.removeEventListener('change', onControlChange);
      controls.dispose();
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      if (fenceTimer !== null) window.clearTimeout(fenceTimer);
      disposeGroup(dynamicGroup, sharedGeos, sharedMats);
      for (const g of sharedGeos) g.dispose();
      for (const m of sharedMats) m.dispose();
      groundGeo.dispose();
      groundMat.dispose();
      xMat.dispose();
      yMat.dispose();
      zMat.dispose();
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
    };
  }, []);

  useEffect(() => {
    sceneCtrlRef.current?.rebuild();
  }, [
    solvePointA,
    solvePointB,
    forcesA,
    constraintsA,
    referenceGeometries,
    targetResult,
    targetIsoIndex,
    layers,
    wheelRadiusM,
  ]);

  useEffect(() => {
    if (cameraPresetSeq > 0) {
      sceneCtrlRef.current?.applyPreset(cameraPreset);
    }
  }, [cameraPreset, cameraPresetSeq]);

  return (
    <div
      className="relative w-full h-full overflow-hidden select-none"
      style={{ background: 'linear-gradient(180deg, #1A1C21 0%, #101114 100%)' }}
    >
      {/* Isolated WebGL mount container */}
      <div ref={mountRef} className="w-full h-full" />

      {/* Top-right compact View Axis / Camera Gizmo */}
      {!compactHud && onSelectPreset && (
        <div className="absolute top-2 right-2 flex items-center border border-[var(--border)] bg-[var(--bg-panel)]/90 pointer-events-auto">
          {CAMERA_PRESETS.map((p) => {
            const active = cameraPreset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                title={p.title}
                onClick={() => onSelectPreset(p.id)}
                className={`h-6 px-2 text-[10px] font-mono-tabular cursor-pointer border-r last:border-r-0 border-[var(--border)] transition-colors ${
                  active
                    ? 'bg-[var(--bg-surface)] text-[var(--gold)] font-semibold'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text)] hover:bg-[var(--bg-hover)]'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>
      )}

      {/* Bottom-right discrete Icon Layer Toggle Bar */}
      {!compactHud && onToggleLayer && (
        <div className="absolute bottom-2 right-2 flex items-center border border-[var(--border)] bg-[var(--bg-panel)]/90 pointer-events-auto">
          {LAYER_LABELS.map((item) => {
            const active = layers[item.key];
            const isGhostB = item.key === 'ghostB';
            const ghostMissing = isGhostB && !solvePointB;
            const Icon = item.Icon;
            return (
              <button
                key={item.key}
                type="button"
                aria-pressed={active}
                title={
                  ghostMissing
                    ? 'Ghost B (select Vehicle B in top bar to compare)'
                    : `${item.label}: ${active ? 'ON' : 'OFF'}`
                }
                onClick={() => onToggleLayer(item.key)}
                className={`h-6 px-2 flex items-center gap-1 text-[10px] font-mono-tabular cursor-pointer border-r last:border-r-0 border-[var(--border)] transition-colors whitespace-nowrap ${
                  active
                    ? isGhostB
                      ? 'bg-[var(--bg-surface)] text-[var(--series-b)]'
                      : 'bg-[var(--bg-surface)] text-[var(--gold)]'
                    : 'text-[var(--text-faint)] hover:text-[var(--text-secondary)]'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span className="hidden xl:inline">{item.label}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Bottom-left ISO 8855 Triad Legend */}
      <div className="absolute bottom-2 left-2 px-2 py-0.5 border border-[var(--border)] bg-[var(--bg-panel)]/85 text-[9px] font-mono-tabular text-[var(--text-muted)] flex items-center gap-2 pointer-events-none">
        <span className="text-[var(--err)]">+X</span>
        <span className="text-[var(--ok)]">+Y</span>
        <span className="text-[var(--gold)]">+Z</span>
      </div>
    </div>
  );
};
