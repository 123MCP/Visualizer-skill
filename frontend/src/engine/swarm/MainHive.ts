import * as THREE from 'three';
import {
  HIVE_CENTER,
  HIVE_DOT_COUNT,
  HIVE_RADIUS,
  PALETTE,
  POINT_CLOUD_SEEDS,
  hexToRgb01,
  mulberry32,
} from '../constants.ts';
import { createHivePointMaterial } from '../shaders/PointCloudShaders.ts';
import type { SharedPointCloudUniforms } from '../types.ts';

const TWO_PI = Math.PI * 2;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const GOLDEN_RATIO_CONJUGATE = 0.6180339887498949;
const PHI = (1 + Math.sqrt(5)) * 0.5;

const CORE_DOT_COUNT = 950;
const RING_DOT_COUNT = 850;
const RING_RADII = [1.35, 1.82, HIVE_RADIUS] as const;

interface PointBuffers {
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  phases: Float32Array;
  zones: Float32Array;
  accentWeights: Float32Array;
}

interface RingConfig {
  radius: number;
  order: THREE.EulerOrder;
  spinAxis: 'x' | 'y' | 'z';
  baseTiltX: number;
  baseTiltY: number;
  baseTiltZ: number;
  spinSpeed: number;
  precessionFreq: number;
  precessionAmp: number;
  precessionPhase: number;
}

const RING_CONFIGS: readonly RingConfig[] = [
  {
    radius: RING_RADII[0],
    order: 'ZXY',
    spinAxis: 'y',
    baseTiltX: 0.56,
    baseTiltY: 0.0,
    baseTiltZ: -0.34,
    spinSpeed: 0.44,
    precessionFreq: 0.37,
    precessionAmp: 0.04,
    precessionPhase: 0.0,
  },
  {
    radius: RING_RADII[1],
    order: 'XYZ',
    spinAxis: 'z',
    baseTiltX: -0.52,
    baseTiltY: 0.64,
    baseTiltZ: 0.0,
    spinSpeed: -0.31,
    precessionFreq: 0.29,
    precessionAmp: 0.04,
    precessionPhase: 1.5,
  },
  {
    radius: RING_RADII[2],
    order: 'YZX',
    spinAxis: 'x',
    baseTiltX: 0.0,
    baseTiltY: -0.48,
    baseTiltZ: 0.28,
    spinSpeed: 0.21,
    precessionFreq: 0.23,
    precessionAmp: 0.035,
    precessionPhase: 3.1,
  },
] as const;

function allocatePointBuffers(count: number): PointBuffers {
  return {
    positions: new Float32Array(count * 3),
    colors: new Float32Array(count * 3),
    sizes: new Float32Array(count),
    phases: new Float32Array(count),
    zones: new Float32Array(count),
    accentWeights: new Float32Array(count),
  };
}

function createHiveGeometry(buffers: PointBuffers): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(buffers.positions, 3));
  geometry.setAttribute('aColor', new THREE.BufferAttribute(buffers.colors, 3));
  geometry.setAttribute('aSize', new THREE.BufferAttribute(buffers.sizes, 1));
  geometry.setAttribute('aPhase', new THREE.BufferAttribute(buffers.phases, 1));
  geometry.setAttribute('aZone', new THREE.BufferAttribute(buffers.zones, 1));
  geometry.setAttribute('aAccentWeight', new THREE.BufferAttribute(buffers.accentWeights, 1));
  geometry.computeBoundingSphere();
  return geometry;
}

function writePoint(
  buffers: PointBuffers,
  index: number,
  x: number,
  y: number,
  z: number,
  r: number,
  g: number,
  b: number,
  size: number,
  phase: number,
  zone: number,
  accentWeight: number,
): void {
  const i3 = index * 3;
  buffers.positions[i3] = x;
  buffers.positions[i3 + 1] = y;
  buffers.positions[i3 + 2] = z;
  buffers.colors[i3] = r;
  buffers.colors[i3 + 1] = g;
  buffers.colors[i3 + 2] = b;
  buffers.sizes[index] = size;
  buffers.phases[index] = phase;
  buffers.zones[index] = zone;
  buffers.accentWeights[index] = accentWeight;
}

function lerp3(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
  t: number,
): [number, number, number] {
  const k = t < 0 ? 0 : t > 1 ? 1 : t;
  return [
    a[0] + (b[0] - a[0]) * k,
    a[1] + (b[1] - a[1]) * k,
    a[2] + (b[2] - a[2]) * k,
  ];
}

function buildIcosahedronVertices(): readonly [number, number, number][] {
  const raw: [number, number, number][] = [
    [-1, PHI, 0],
    [1, PHI, 0],
    [-1, -PHI, 0],
    [1, -PHI, 0],
    [0, -1, PHI],
    [0, 1, PHI],
    [0, -1, -PHI],
    [0, 1, -PHI],
    [PHI, 0, -1],
    [PHI, 0, 1],
    [-PHI, 0, -1],
    [-PHI, 0, 1],
  ];
  const invLen = 1 / Math.sqrt(1 + PHI * PHI);
  return raw.map(([x, y, z]) => [x * invLen, y * invLen, z * invLen]);
}

function buildIcosahedronEdges(
  verts: readonly [number, number, number][],
): readonly [number, number][] {
  const edges: [number, number][] = [];
  for (let i = 0; i < verts.length; i++) {
    const a = verts[i];
    for (let j = i + 1; j < verts.length; j++) {
      const b = verts[j];
      const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      if (dot > 0.3) {
        edges.push([i, j]);
      }
    }
  }
  return edges;
}

function buildCoreGeometry(rand: () => number): THREE.BufferGeometry {
  const buffers = allocatePointBuffers(CORE_DOT_COUNT);
  const cWhite = hexToRgb01(PALETTE.coreWhite);
  const cHiveSilver = hexToRgb01(PALETTE.hiveCoreSilver);
  const cSilver = hexToRgb01(PALETTE.coreSilver);
  const cSlate = hexToRgb01(PALETTE.hiveRingSlate);
  const cDim = hexToRgb01(PALETTE.coreDim);

  const verts = buildIcosahedronVertices();
  const edges = buildIcosahedronEdges(verts);

  let cursor = 0;

  // 1. Dense inner singularity nucleus (230 dots, radius 0.03..0.42)
  const nucleusCount = 230;
  for (let i = 0; i < nucleusCount && cursor < CORE_DOT_COUNT; i++) {
    const u = rand() * 2 - 1;
    const phi = rand() * TWO_PI;
    const sinTheta = Math.sqrt(Math.max(0, 1 - u * u));
    const r = 0.03 + Math.pow(rand(), 0.72) * 0.39;
    const x = r * sinTheta * Math.cos(phi);
    const y = r * u;
    const z = r * sinTheta * Math.sin(phi);

    const radialT = r / 0.42;
    const [cr, cg, cb] = lerp3(cWhite, cHiveSilver, radialT * 0.85);
    const size = 2.0 + (1 - radialT) * 1.45 + rand() * 0.45;
    writePoint(buffers, cursor++, x, y, z, cr, cg, cb, size, rand() * TWO_PI, 0.0, 0.03);
  }

  // 2. Outer icosahedral lattice edges & vertices (300 dots = 30 edges * 10 dots)
  const outerDotsPerEdge = 10;
  const outerRadius = 0.90;
  for (let e = 0; e < edges.length && cursor < CORE_DOT_COUNT; e++) {
    const [ia, ib] = edges[e];
    const va = verts[ia];
    const vb = verts[ib];
    for (let s = 0; s < outerDotsPerEdge && cursor < CORE_DOT_COUNT; s++) {
      const t = (s + 0.15 + rand() * 0.7) / outerDotsPerEdge;
      const jitter = 0.016;
      const x = (va[0] + (vb[0] - va[0]) * t) * outerRadius + (rand() - 0.5) * jitter;
      const y = (va[1] + (vb[1] - va[1]) * t) * outerRadius + (rand() - 0.5) * jitter;
      const z = (va[2] + (vb[2] - va[2]) * t) * outerRadius + (rand() - 0.5) * jitter;

      const vertexProximity = Math.abs(t - 0.5) * 2.0; // 1 near vertices, 0 at edge center
      const [cr, cg, cb] = lerp3(cSilver, cHiveSilver, 0.35 + vertexProximity * 0.65);
      const size = 1.65 + vertexProximity * 1.2 + rand() * 0.35;
      writePoint(
        buffers,
        cursor++,
        x,
        y,
        z,
        cr,
        cg,
        cb,
        size,
        rand() * TWO_PI,
        0.0,
        0.08 + (1 - vertexProximity) * 0.06,
      );
    }
  }

  // 3. Inner nested icosahedral cage (120 dots = 30 edges * 4 dots)
  const innerDotsPerEdge = 4;
  const innerRadius = 0.56;
  for (let e = 0; e < edges.length && cursor < CORE_DOT_COUNT; e++) {
    const [ia, ib] = edges[e];
    const va = verts[ia];
    const vb = verts[ib];
    for (let s = 0; s < innerDotsPerEdge && cursor < CORE_DOT_COUNT; s++) {
      const t = (s + 0.25 + rand() * 0.5) / innerDotsPerEdge;
      // Rotate inner cage slightly around Y for counter-faceted depth
      const rx = (va[0] + (vb[0] - va[0]) * t) * innerRadius;
      const ry = (va[1] + (vb[1] - va[1]) * t) * innerRadius;
      const rz = (va[2] + (vb[2] - va[2]) * t) * innerRadius;
      const rot = 0.52;
      const cosR = Math.cos(rot);
      const sinR = Math.sin(rot);
      const x = rx * cosR + rz * sinR;
      const z = -rx * sinR + rz * cosR;

      const [cr, cg, cb] = lerp3(cWhite, cHiveSilver, 0.45 + rand() * 0.3);
      const size = 1.9 + rand() * 0.7;
      writePoint(buffers, cursor++, x, ry, z, cr, cg, cb, size, rand() * TWO_PI, 0.0, 0.05);
    }
  }

  // 4. Faceted spherical/geodesic rim shell (remaining dots to hit exact 950)
  const shellRemaining = CORE_DOT_COUNT - cursor;
  for (let i = 0; i < shellRemaining; i++) {
    const u = 1 - ((i + 0.5) / shellRemaining) * 2;
    const phi = i * GOLDEN_ANGLE + (rand() - 0.5) * 0.28;
    const sinTheta = Math.sqrt(Math.max(0, 1 - u * u));
    const nx = sinTheta * Math.cos(phi);
    const ny = u;
    const nz = sinTheta * Math.sin(phi);

    // Subtle icosahedral facet bias based on max vertex alignment
    let maxDot = 0;
    for (let v = 0; v < verts.length; v++) {
      const vt = verts[v];
      const d = nx * vt[0] + ny * vt[1] + nz * vt[2];
      if (d > maxDot) {
        maxDot = d;
      }
    }
    const radialBlend = 0.42 + rand() * 0.53; // 0.42..0.95
    const r = Math.min(0.95, radialBlend * (0.94 + maxDot * 0.08));
    const x = nx * r;
    const y = ny * r;
    const z = nz * r;

    const rimT = Math.max(0, Math.min(1, (r - 0.42) / 0.53));
    const [cr, cg, cb] =
      rimT < 0.55
        ? lerp3(cHiveSilver, cSilver, rimT / 0.55)
        : lerp3(cSlate, cDim, (rimT - 0.55) / 0.45);
    const size = 1.35 + (1 - rimT) * 0.95 + rand() * 0.35;
    writePoint(buffers, cursor++, x, y, z, cr, cg, cb, size, rand() * TWO_PI, 0.0, 0.06 + rimT * 0.12);
  }

  return createHiveGeometry(buffers);
}

function writeRingLocalPosition(
  spinAxis: 'x' | 'y' | 'z',
  radialLen: number,
  theta: number,
  normalOffset: number,
): [number, number, number] {
  const u = Math.cos(theta) * radialLen;
  const v = Math.sin(theta) * radialLen;
  if (spinAxis === 'y') {
    // Built in XZ plane, normal = Y
    return [u, normalOffset, v];
  }
  if (spinAxis === 'z') {
    // Built in XY plane, normal = Z
    return [u, v, normalOffset];
  }
  // Built in YZ plane, normal = X
  return [normalOffset, u, v];
}

function buildRingGeometry(
  config: RingConfig,
  ringIdx: number,
  rand: () => number,
): THREE.BufferGeometry {
  const buffers = allocatePointBuffers(RING_DOT_COUNT);
  const cWhite = hexToRgb01(PALETTE.coreWhite);
  const cHiveSilver = hexToRgb01(PALETTE.hiveCoreSilver);
  const cSilver = hexToRgb01(PALETTE.coreSilver);
  const cSlate = hexToRgb01(PALETTE.hiveRingSlate);
  const cDim = hexToRgb01(PALETTE.coreDim);

  const hexSector = Math.PI / 3;
  const hexHalfSector = Math.PI / 6;
  const cos30 = Math.cos(hexHalfSector);

  const vertexClusterCount = 180; // 6 corners * 30 dots
  const filamentCount = RING_DOT_COUNT - vertexClusterCount; // 670 dots
  const tubeBaseRadius = 0.052 + ringIdx * 0.016;

  let cursor = 0;

  // 1. Hexagonal-toroidal point-cloud filament (670 dots)
  for (let i = 0; i < filamentCount; i++) {
    const theta = ((i + rand()) / filamentCount) * TWO_PI;
    const modSector = ((theta % hexSector) + hexSector) % hexSector - hexHalfSector;
    const hexRatio = cos30 / Math.cos(modSector); // [0.866..1.0]
    const hexRadius = config.radius * (0.56 + 0.44 * hexRatio);

    const tubeAngle = rand() * TWO_PI;
    const tubeR = tubeBaseRadius * (0.3 + 0.7 * Math.sqrt(rand()));
    const dr = Math.cos(tubeAngle) * tubeR;
    const dn = Math.sin(tubeAngle) * tubeR * 1.35;

    const [x, y, z] = writeRingLocalPosition(config.spinAxis, hexRadius + dr, theta, dn);

    // Inner-facing rim and corner proximity glow brighter; outer fringe fades to slate/dim
    const cornerFocus = Math.max(0, 1 - Math.abs(modSector) / hexHalfSector);
    const innerEdge = 0.5 - 0.5 * Math.cos(tubeAngle); // 1 on inner tube face, 0 on outer
    const brightnessT = Math.min(1, innerEdge * 0.65 + cornerFocus * 0.35);
    const [cr, cg, cb] =
      brightnessT > 0.5
        ? lerp3(cSilver, cHiveSilver, (brightnessT - 0.5) * 2.0)
        : lerp3(cDim, cSlate, brightnessT * 2.0);

    const size = 1.35 + brightnessT * 1.15 + rand() * 0.35;
    writePoint(
      buffers,
      cursor++,
      x,
      y,
      z,
      cr,
      cg,
      cb,
      size,
      rand() * TWO_PI,
      0.0,
      0.06 + (1 - brightnessT) * 0.12,
    );
  }

  // 2. Six hexagonal corner node markers (30 dots per corner = 180 dots)
  const dotsPerCorner = 30;
  for (let corner = 0; corner < 6 && cursor < RING_DOT_COUNT; corner++) {
    const cornerTheta = corner * hexSector;
    const [cx, cy, cz] = writeRingLocalPosition(config.spinAxis, config.radius, cornerTheta, 0);
    for (let k = 0; k < dotsPerCorner && cursor < RING_DOT_COUNT; k++) {
      const u = rand() * 2 - 1;
      const phi = rand() * TWO_PI;
      const sinT = Math.sqrt(Math.max(0, 1 - u * u));
      const spread = Math.pow(rand(), 0.75) * (0.048 + ringIdx * 0.012);
      const x = cx + spread * sinT * Math.cos(phi);
      const y = cy + spread * u;
      const z = cz + spread * sinT * Math.sin(phi);

      const coreFrac = spread / (0.048 + ringIdx * 0.012);
      const [cr, cg, cb] = lerp3(cWhite, cHiveSilver, coreFrac * 0.85);
      const size = 1.75 + (1 - coreFrac) * 1.35 + rand() * 0.35;
      writePoint(buffers, cursor++, x, y, z, cr, cg, cb, size, rand() * TWO_PI, 0.0, 0.04);
    }
  }

  return createHiveGeometry(buffers);
}

/**
 * Separate 3D monochrome point-cloud Main Hive positioned at HIVE_CENTER (11.8, 4.4, -2.0).
 * Houses an inner pulsing icosahedral core (950 dots) and 3 counter-rotating hexagonal/toroidal rings
 * (850 dots each) totaling HIVE_DOT_COUNT (3,500) points.
 */
export class MainHive {
  public readonly group: THREE.Group;

  private readonly material: THREE.ShaderMaterial;
  private readonly corePoints: THREE.Points;
  private readonly rings: readonly THREE.Points[];
  private readonly geometries: readonly THREE.BufferGeometry[];
  private disposed = false;

  constructor(
    sharedUniforms: SharedPointCloudUniforms,
    seed: number = POINT_CLOUD_SEEDS.mainHive,
  ) {
    const rand = mulberry32(seed);
    this.group = new THREE.Group();
    this.group.name = 'MainHive';
    this.group.position.set(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z);

    this.material = createHivePointMaterial(sharedUniforms);

    const coreGeometry = buildCoreGeometry(rand);
    this.corePoints = new THREE.Points(coreGeometry, this.material);
    this.corePoints.name = 'MainHiveCore';
    this.corePoints.frustumCulled = false;
    this.group.add(this.corePoints);

    const ringGeometries: THREE.BufferGeometry[] = [];
    const ringMeshes: THREE.Points[] = [];

    for (let i = 0; i < RING_CONFIGS.length; i++) {
      const cfg = RING_CONFIGS[i];
      const ringGeo = buildRingGeometry(cfg, i, rand);
      const ringPoints = new THREE.Points(ringGeo, this.material);
      ringPoints.name = `MainHiveRing_${i}`;
      ringPoints.frustumCulled = false;
      ringPoints.rotation.order = cfg.order;
      ringPoints.rotation.set(cfg.baseTiltX, cfg.baseTiltY, cfg.baseTiltZ);
      this.group.add(ringPoints);
      ringGeometries.push(ringGeo);
      ringMeshes.push(ringPoints);
    }

    this.geometries = [coreGeometry, ...ringGeometries];
    this.rings = ringMeshes;
  }

  public getCenter(out?: THREE.Vector3): THREE.Vector3 {
    const target = out ?? new THREE.Vector3();
    return target.set(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z);
  }

  public getDockingSlot(
    agentIndex: number,
    elapsedTime: number,
    out?: THREE.Vector3,
  ): THREE.Vector3 {
    const target = out ?? new THREE.Vector3();
    const idx = Number.isFinite(agentIndex) && agentIndex > 0 ? Math.floor(agentIndex) : 0;
    const t = Number.isFinite(elapsedTime) ? elapsedTime : 0;

    // Distinct radial shell [0.66..1.50] + Lissajous modulation keeping total offset inside [0.55..1.65]
    const shellFrac = (idx * GOLDEN_RATIO_CONJUGATE) % 1;
    const baseR = 0.66 + shellFrac * 0.84;

    const dir = (idx & 1) === 0 ? 1 : -1;
    const speed = dir * (0.42 + (1 - shellFrac) * 0.38);
    const phase = idx * 1.618033988749895;
    const theta = t * speed + phase;

    const lissajousRadial = 0.06 * Math.sin(t * (1.15 + shellFrac * 0.45) + phase * 1.7);
    const lissajousNormal = 0.09 * Math.sin(t * 0.92 + phase * 2.3);
    const r = baseR + lissajousRadial;

    const lx = r * Math.cos(theta);
    const ly = lissajousNormal;
    const lz = r * Math.sin(theta);

    // Distinct inclined orbital plane per agent index
    const tiltAlpha = ((idx * 1.1731) % Math.PI) - Math.PI * 0.5;
    const yawBeta = idx * GOLDEN_ANGLE;

    const cosA = Math.cos(tiltAlpha);
    const sinA = Math.sin(tiltAlpha);
    const y1 = ly * cosA - lz * sinA;
    const z1 = ly * sinA + lz * cosA;

    const cosB = Math.cos(yawBeta);
    const sinB = Math.sin(yawBeta);
    const x2 = lx * cosB + z1 * sinB;
    const z2 = -lx * sinB + z1 * cosB;

    return target.set(HIVE_CENTER.x + x2, HIVE_CENTER.y + y1, HIVE_CENTER.z + z2);
  }

  public getLaunchPoint(agentIndex: number, out?: THREE.Vector3): THREE.Vector3 {
    const target = out ?? new THREE.Vector3();
    const idx = Number.isFinite(agentIndex) && agentIndex > 0 ? Math.floor(agentIndex) : 0;

    const launchRadius = HIVE_RADIUS * 0.95;
    const radialFrac = (idx * GOLDEN_RATIO_CONJUGATE + 0.25) % 1;
    // Cone angle [0.18..1.16] rad on the spine-facing (-X) hemisphere
    const coneAngle = 0.18 + Math.sqrt(radialFrac) * 0.98;
    const azimuth = idx * GOLDEN_ANGLE;
    const sinCone = Math.sin(coneAngle);

    const dx = -Math.cos(coneAngle) * launchRadius;
    const dy = Math.sin(azimuth) * sinCone * launchRadius;
    const dz = Math.cos(azimuth) * sinCone * launchRadius;

    return target.set(HIVE_CENTER.x + dx, HIVE_CENTER.y + dy, HIVE_CENTER.z + dz);
  }

  public update(dt: number, elapsedTime: number): void {
    if (this.disposed) {
      return;
    }

    const clampedDt = Number.isFinite(dt) ? (dt < 0 ? 0 : dt > 0.1 ? 0.1 : dt) : 0;
    const t = Number.isFinite(elapsedTime) ? elapsedTime : 0;

    // Organic core scale breathing (~1.0 ± 0.045) and slow axial drift
    this.corePoints.rotation.y += 0.12 * clampedDt;
    this.corePoints.rotation.x = Math.sin(t * 0.42) * 0.08;
    this.corePoints.scale.setScalar(1.0 + 0.045 * Math.sin(t * 1.4));

    // Counter-rotating concentric hexagonal rings on distinct axes via Object3D.rotation
    for (let i = 0; i < this.rings.length; i++) {
      const cfg = RING_CONFIGS[i];
      const ring = this.rings[i];
      const wobble = Math.sin(t * cfg.precessionFreq + cfg.precessionPhase) * cfg.precessionAmp;

      if (cfg.spinAxis === 'y') {
        ring.rotation.y += cfg.spinSpeed * clampedDt;
        ring.rotation.x = cfg.baseTiltX + wobble;
      } else if (cfg.spinAxis === 'z') {
        ring.rotation.z += cfg.spinSpeed * clampedDt;
        ring.rotation.y = cfg.baseTiltY + wobble;
      } else {
        ring.rotation.x += cfg.spinSpeed * clampedDt;
        ring.rotation.z = cfg.baseTiltZ + wobble;
      }
    }
  }

  public getTotalPointCount(): number {
    return HIVE_DOT_COUNT;
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    for (let i = 0; i < this.geometries.length; i++) {
      this.geometries[i].dispose();
    }
    this.material.dispose();
  }
}
