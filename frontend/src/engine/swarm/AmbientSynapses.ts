import * as THREE from 'three';
import {
  CLAVICLE_BOUNDS,
  ORBITAL_RING_CONFIG,
  PALETTE,
  POINT_CLOUD_SEEDS,
  SPINE_BOUNDS,
  SYNAPSE_CONFIG,
  hexToRgb01,
  mulberry32,
} from '../constants.ts';
import { createDynamicPointMaterial } from '../shaders/PointCloudShaders.ts';
import type { SharedPointCloudUniforms } from '../types.ts';

const PATHWAY_SPINE = 0;
const PATHWAY_THORACIC_RIB = 1;
const PATHWAY_BRACHIAL = 2;

const IMPULSE_BURST_DOTS = 14;
const IMPULSE_STAGGER_SEC = 0.022;
const MAX_DT_SEC = 0.1;
const TWO_PI = Math.PI * 2;

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function wrap01(v: number): number {
  const r = v % 1;
  return r < 0 ? r + 1 : r;
}

/**
 * Physiological sagittal S-curve along the central spinal cord axis.
 * Produces gentle cervical lordosis (+Z), thoracic kyphosis (-Z),
 * lumbar lordosis (+Z), and sacral taper (-Z).
 */
function spineSagittalZ(y: number): number {
  const s = y / 7.2;
  return -0.26 * Math.cos(s * Math.PI * 2.15) - 0.06 * s;
}

/**
 * AmbientSynapses
 *
 * Manages 1,456 pre-allocated GPU point vertices rendered via the shared
 * dynamic point-cloud shader:
 * - [0 .. 1199]     1,200 ambient synaptic dot packets flowing across:
 *                   1) central spinal cord axis (~660 dots)
 *                   2) bilateral thoracic rib arcs (~300 dots)
 *                   3) bilateral brachial / clavicle & arm nerve tracts (~240 dots)
 * - [1200 .. 1455]  256-slot circular impulse burst pool for crisp event-driven
 *                   synaptic arcs launched via triggerImpulse().
 *
 * Zero per-frame heap allocations in update() and triggerImpulse().
 */
export class AmbientSynapses {
  public readonly points: THREE.Points;

  private readonly sharedUniforms: SharedPointCloudUniforms;
  private readonly rng: () => number;

  private readonly ambientCount: number;
  private readonly impulseCount: number;
  private readonly totalCount: number;

  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;

  private readonly positions: Float32Array;
  private readonly colors: Float32Array;
  private readonly sizes: Float32Array;
  private readonly phases: Float32Array;
  private readonly alphas: Float32Array;

  private readonly positionAttr: THREE.BufferAttribute;
  private readonly colorAttr: THREE.BufferAttribute;
  private readonly sizeAttr: THREE.BufferAttribute;
  private readonly phaseAttr: THREE.BufferAttribute;
  private readonly alphaAttr: THREE.BufferAttribute;

  // Ambient pathway Struct-of-Arrays (length = ambientCount)
  private readonly ambPathway: Uint8Array;
  private readonly ambBaseU: Float32Array;
  private readonly ambSpeed: Float32Array;
  private readonly ambDirection: Int8Array;
  private readonly ambSide: Int8Array;
  private readonly ambParamA: Float32Array;
  private readonly ambParamB: Float32Array;
  private readonly ambParamC: Float32Array;
  private readonly ambParamD: Float32Array;
  private readonly ambBaseAlpha: Float32Array;

  // Impulse pool Struct-of-Arrays (length = impulseCount)
  private readonly impActive: Uint8Array;
  private readonly impAge: Float32Array;
  private readonly impDuration: Float32Array;
  private readonly impFromX: Float32Array;
  private readonly impFromY: Float32Array;
  private readonly impFromZ: Float32Array;
  private readonly impCtrlX: Float32Array;
  private readonly impCtrlY: Float32Array;
  private readonly impCtrlZ: Float32Array;
  private readonly impToX: Float32Array;
  private readonly impToY: Float32Array;
  private readonly impToZ: Float32Array;
  private readonly impJitterX: Float32Array;
  private readonly impJitterY: Float32Array;
  private readonly impJitterZ: Float32Array;
  private readonly impHeadWeight: Float32Array;
  private readonly impBaseSize: Float32Array;

  private impulseCursor: number;
  private activeImpulseCount: number;
  private simTime: number;
  private paused: boolean;
  private disposed: boolean;

  private readonly spineMinY: number;
  private readonly spineMaxY: number;

  constructor(
    sharedUniforms: SharedPointCloudUniforms,
    seed: number = POINT_CLOUD_SEEDS.ambientSynapses,
  ) {
    this.sharedUniforms = sharedUniforms;
    this.rng = mulberry32(seed);

    this.ambientCount = SYNAPSE_CONFIG.ambientDotCount;
    this.impulseCount = SYNAPSE_CONFIG.impulsePoolCount;
    this.totalCount = this.ambientCount + this.impulseCount;

    this.spineMinY = SPINE_BOUNDS.minY + 0.3; // -7.2
    this.spineMaxY = SPINE_BOUNDS.maxY - 0.5; // +7.0

    this.impulseCursor = 0;
    this.activeImpulseCount = 0;
    this.simTime = 0;
    this.paused = false;
    this.disposed = false;

    // Pre-allocate GPU attribute typed arrays (1,456 vertices)
    this.positions = new Float32Array(this.totalCount * 3);
    this.colors = new Float32Array(this.totalCount * 3);
    this.sizes = new Float32Array(this.totalCount);
    this.phases = new Float32Array(this.totalCount);
    this.alphas = new Float32Array(this.totalCount);

    // Pre-allocate Ambient SoA buffers
    this.ambPathway = new Uint8Array(this.ambientCount);
    this.ambBaseU = new Float32Array(this.ambientCount);
    this.ambSpeed = new Float32Array(this.ambientCount);
    this.ambDirection = new Int8Array(this.ambientCount);
    this.ambSide = new Int8Array(this.ambientCount);
    this.ambParamA = new Float32Array(this.ambientCount);
    this.ambParamB = new Float32Array(this.ambientCount);
    this.ambParamC = new Float32Array(this.ambientCount);
    this.ambParamD = new Float32Array(this.ambientCount);
    this.ambBaseAlpha = new Float32Array(this.ambientCount);

    // Pre-allocate Impulse Pool SoA buffers
    this.impActive = new Uint8Array(this.impulseCount);
    this.impAge = new Float32Array(this.impulseCount);
    this.impDuration = new Float32Array(this.impulseCount);
    this.impFromX = new Float32Array(this.impulseCount);
    this.impFromY = new Float32Array(this.impulseCount);
    this.impFromZ = new Float32Array(this.impulseCount);
    this.impCtrlX = new Float32Array(this.impulseCount);
    this.impCtrlY = new Float32Array(this.impulseCount);
    this.impCtrlZ = new Float32Array(this.impulseCount);
    this.impToX = new Float32Array(this.impulseCount);
    this.impToY = new Float32Array(this.impulseCount);
    this.impToZ = new Float32Array(this.impulseCount);
    this.impJitterX = new Float32Array(this.impulseCount);
    this.impJitterY = new Float32Array(this.impulseCount);
    this.impJitterZ = new Float32Array(this.impulseCount);
    this.impHeadWeight = new Float32Array(this.impulseCount);
    this.impBaseSize = new Float32Array(this.impulseCount);

    this.initAmbientPathways();
    this.initImpulsePool();

    // Populate initial frame-0 coordinates so geometry is valid immediately
    this.updateAmbientDots(0);

    this.positionAttr = new THREE.BufferAttribute(this.positions, 3);
    this.colorAttr = new THREE.BufferAttribute(this.colors, 3);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1);
    this.phaseAttr = new THREE.BufferAttribute(this.phases, 1);
    this.alphaAttr = new THREE.BufferAttribute(this.alphas, 1);

    this.positionAttr.setUsage(THREE.DynamicDrawUsage);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr.setUsage(THREE.DynamicDrawUsage);
    this.phaseAttr.setUsage(THREE.DynamicDrawUsage);
    this.alphaAttr.setUsage(THREE.DynamicDrawUsage);

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', this.positionAttr);
    this.geometry.setAttribute('aColor', this.colorAttr);
    this.geometry.setAttribute('aSize', this.sizeAttr);
    this.geometry.setAttribute('aPhase', this.phaseAttr);
    this.geometry.setAttribute('aAlpha', this.alphaAttr);

    this.material = createDynamicPointMaterial(this.sharedUniforms, {
      mouseScale: 0.7,
      baseAlpha: 0.95,
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.name = 'AmbientSynapses';
    this.points.frustumCulled = false;
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
  }

  public isPaused(): boolean {
    return this.paused;
  }

  public getTotalPointCount(): number {
    return this.totalCount;
  }

  /**
   * Launches a crisp staggered burst of synaptic dots from `from` to `to`
   * along a smooth elevated quadratic Bezier arc using the 256-slot circular pool.
   * Zero heap allocations.
   */
  public triggerImpulse(
    from: THREE.Vector3,
    to: THREE.Vector3,
    colorHex?: number,
  ): void {
    if (this.disposed) {
      return;
    }

    const fx = Number.isFinite(from.x) ? from.x : 0;
    const fy = Number.isFinite(from.y) ? from.y : 0;
    const fz = Number.isFinite(from.z) ? from.z : 0;
    const tx = Number.isFinite(to.x) ? to.x : 0;
    const ty = Number.isFinite(to.y) ? to.y : 0;
    const tz = Number.isFinite(to.z) ? to.z : 0;

    const dx = tx - fx;
    const dy = ty - fy;
    const dz = tz - fz;
    const dist = Math.hypot(dx, dy, dz);
    const safeDist = dist > 1e-4 ? dist : 1e-4;

    const dirX = dx / safeDist;
    const dirY = dy / safeDist;
    const dirZ = dz / safeDist;

    // Pick a stable non-collinear reference axis for perpendicular arc basis
    let refX = 0;
    let refY = 1;
    let refZ = 0;
    if (Math.abs(dirY) > 0.92) {
      refX = 1;
      refY = 0;
      refZ = 0;
    }

    // perp1 = normalize(dir x ref)
    let p1x = dirY * refZ - dirZ * refY;
    let p1y = dirZ * refX - dirX * refZ;
    let p1z = dirX * refY - dirY * refX;
    const p1Len = Math.hypot(p1x, p1y, p1z);
    const invP1 = p1Len > 1e-4 ? 1 / p1Len : 1;
    p1x *= invP1;
    p1y *= invP1;
    p1z *= invP1;

    // perp2 = dir x perp1 (already unit length)
    const p2x = dirY * p1z - dirZ * p1y;
    const p2y = dirZ * p1x - dirX * p1z;
    const p2z = dirX * p1y - dirY * p1x;

    const arcAngle = (this.rng() - 0.5) * 1.4;
    const cosA = Math.cos(arcAngle);
    const sinA = Math.sin(arcAngle);
    const arcLift = Math.min(2.6, Math.max(0.42, dist * 0.22));

    const midX = (fx + tx) * 0.5;
    const midY = (fy + ty) * 0.5;
    const midZ = (fz + tz) * 0.5;

    const ctrlX = midX + (p1x * cosA + p2x * sinA) * arcLift;
    const ctrlY = midY + (p1y * cosA + p2y * sinA) * arcLift + Math.min(0.65, arcLift * 0.35);
    const ctrlZ = midZ + (p1z * cosA + p2z * sinA) * arcLift;

    const resolvedHex = colorHex !== undefined ? colorHex : PALETTE.coreWhite;
    const baseR = ((resolvedHex >> 16) & 0xff) / 255;
    const baseG = ((resolvedHex >> 8) & 0xff) / 255;
    const baseB = (resolvedHex & 0xff) / 255;

    const baseDuration = Math.min(0.95, Math.max(0.44, 0.42 + dist * 0.032));
    const burstCount = IMPULSE_BURST_DOTS;
    const invTailDenom = burstCount > 1 ? 1 / (burstCount - 1) : 1;

    for (let k = 0; k < burstCount; k++) {
      const slot = this.impulseCursor;
      this.impulseCursor = (slot + 1) % this.impulseCount;

      if (this.impActive[slot] === 0) {
        this.impActive[slot] = 1;
        this.activeImpulseCount++;
      }

      const frac = k * invTailDenom;
      const headWeight = 1.0 - frac * 0.68;

      this.impAge[slot] = -k * IMPULSE_STAGGER_SEC;
      this.impDuration[slot] = baseDuration + k * 0.008;

      this.impFromX[slot] = fx;
      this.impFromY[slot] = fy;
      this.impFromZ[slot] = fz;

      this.impCtrlX[slot] = ctrlX;
      this.impCtrlY[slot] = ctrlY;
      this.impCtrlZ[slot] = ctrlZ;

      this.impToX[slot] = tx;
      this.impToY[slot] = ty;
      this.impToZ[slot] = tz;

      // Razor-sharp head, subtle transverse dispersion along the trailing wake
      const jitterMag = frac * 0.095;
      const jAngle = this.rng() * TWO_PI;
      const jCos = Math.cos(jAngle) * jitterMag;
      const jSin = Math.sin(jAngle) * jitterMag;
      this.impJitterX[slot] = p1x * jCos + p2x * jSin;
      this.impJitterY[slot] = p1y * jCos + p2y * jSin;
      this.impJitterZ[slot] = p1z * jCos + p2z * jSin;

      this.impHeadWeight[slot] = headWeight;
      const dotSize = 1.85 + headWeight * 2.15;
      this.impBaseSize[slot] = dotSize;

      const vertexIndex = this.ambientCount + slot;
      const v3 = vertexIndex * 3;

      this.positions[v3] = fx;
      this.positions[v3 + 1] = fy;
      this.positions[v3 + 2] = fz;

      // Subtle white-hot lift at leading head dots so the impulse core reads crisply
      const whiteLift = k < 3 ? (3 - k) * 0.14 : 0;
      this.colors[v3] = baseR + (1 - baseR) * whiteLift;
      this.colors[v3 + 1] = baseG + (1 - baseG) * whiteLift;
      this.colors[v3 + 2] = baseB + (1 - baseB) * whiteLift;

      this.sizes[vertexIndex] = dotSize;
      this.phases[vertexIndex] = this.rng() * TWO_PI;
      this.alphas[vertexIndex] = 0.0;
    }

    this.positionAttr.needsUpdate = true;
    this.colorAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.phaseAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
  }

  /**
   * Advances shared GPU breath/orbit uniforms, ambient synaptic dot packets,
   * and active impulse bursts. Returns early without side effects when paused.
   * Zero heap allocations.
   */
  public update(dt: number, elapsedTime: number): void {
    void elapsedTime;
    if (this.disposed || this.paused) {
      return;
    }

    const clampedDt = Number.isFinite(dt)
      ? dt <= 0
        ? 0
        : dt > MAX_DT_SEC
          ? MAX_DT_SEC
          : dt
      : 0;

    if (clampedDt > 0) {
      this.sharedUniforms.uBreathPhase.value += clampedDt * SYNAPSE_CONFIG.breathFrequency;
      this.sharedUniforms.uOrbitAngle.value += clampedDt * ORBITAL_RING_CONFIG.angularSpeed;
      this.simTime += clampedDt;
    }

    this.updateAmbientDots(this.simTime);

    let sizeMutated = false;
    if (this.activeImpulseCount > 0) {
      sizeMutated = this.updateImpulses(clampedDt);
    }

    this.positionAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
    if (sizeMutated) {
      this.sizeAttr.needsUpdate = true;
    }
  }

  /**
   * Idempotent React 19 StrictMode safe disposal.
   */
  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.activeImpulseCount = 0;
    this.impActive.fill(0);
    this.alphas.fill(0);
    this.geometry.dispose();
    this.material.dispose();
  }

  private initAmbientPathways(): void {
    const spineCount = Math.round(this.ambientCount * 0.55); // 660
    const ribCount = Math.round(this.ambientCount * 0.25); // 300
    const brachialCount = this.ambientCount - spineCount - ribCount; // 240

    const rgbWhite = hexToRgb01(PALETTE.coreWhite);
    const rgbSilver = hexToRgb01(PALETTE.coreSilver);
    const rgbDim = hexToRgb01(PALETTE.coreDim);
    const rgbMedulla = hexToRgb01(PALETTE.medullaPurpleMid);
    const rgbClavicle = hexToRgb01(PALETTE.clavicleAccent);
    const rgbThoracic = hexToRgb01(PALETTE.thoracicGreenMid);
    const rgbCauda = hexToRgb01(PALETTE.caudaCrimsonMid);

    let idx = 0;

    // ------------------------------------------------------------------
    // 1. Central Spinal Cord Axis (~660 dots, 55 packets x 12 dots)
    // ------------------------------------------------------------------
    const spinePacketSize = 12;
    const spineEnd = idx + spineCount;
    while (idx < spineEnd) {
      const remaining = spineEnd - idx;
      const countInPacket = remaining < spinePacketSize ? remaining : spinePacketSize;
      const packetStartU = this.rng();
      const direction: -1 | 1 = this.rng() < 0.5 ? 1 : -1;
      const speed = 0.055 + this.rng() * 0.075;
      const helixHandedness: -1 | 1 = this.rng() < 0.5 ? 1 : -1;
      const baseRadius = 0.09 + this.rng() * 0.26;
      const baseAngle = this.rng() * TWO_PI;
      const helixTurns = 2.2 + this.rng() * 2.8;
      const radialJitterSeed = this.rng() * TWO_PI;

      // Subtle zone-accented monochrome palette choice per packet
      const tintRoll = this.rng();
      const accentRgb =
        tintRoll < 0.24
          ? rgbMedulla
          : tintRoll < 0.54
            ? rgbThoracic
            : tintRoll < 0.78
              ? rgbCauda
              : rgbSilver;

      for (let k = 0; k < countInPacket; k++) {
        const frac = countInPacket > 1 ? k / (countInPacket - 1) : 0;
        const headFactor = 1.0 - frac * 0.72;
        const uOffset = -direction * frac * 0.052;

        this.ambPathway[idx] = PATHWAY_SPINE;
        this.ambBaseU[idx] = wrap01(packetStartU + uOffset);
        this.ambSpeed[idx] = speed;
        this.ambDirection[idx] = direction;
        this.ambSide[idx] = helixHandedness;
        this.ambParamA[idx] = baseRadius * (0.85 + 0.35 * frac);
        this.ambParamB[idx] = baseAngle + k * 0.24 * helixHandedness;
        this.ambParamC[idx] = helixTurns;
        this.ambParamD[idx] = radialJitterSeed + k * 0.45;
        this.ambBaseAlpha[idx] = 0.28 + headFactor * 0.62;

        const baseRgb = k === 0 ? rgbWhite : k < 4 ? rgbSilver : rgbDim;
        const accentMix = k === 0 ? 0.08 : 0.24;
        this.writeColor(idx, baseRgb, accentRgb, accentMix);
        this.sizes[idx] = 1.55 + headFactor * 1.95;
        this.phases[idx] = this.rng() * TWO_PI;
        idx++;
      }
    }

    // ------------------------------------------------------------------
    // 2. Bilateral Thoracic Rib Arcs (~300 dots, 30 packets x 10 dots)
    // ------------------------------------------------------------------
    const ribPacketSize = 10;
    const ribEnd = idx + ribCount;
    let ribPacketIdx = 0;
    while (idx < ribEnd) {
      const remaining = ribEnd - idx;
      const countInPacket = remaining < ribPacketSize ? remaining : ribPacketSize;
      const side: -1 | 1 = ribPacketIdx % 2 === 0 ? -1 : 1;
      ribPacketIdx++;

      // Distribute cleanly across 10 anatomical rib tiers (Y: -1.8 .. +2.8)
      const tier = ((ribPacketIdx - 1) % 10) / 9;
      const ribLevel = clamp01(tier + (this.rng() - 0.5) * 0.05);
      const packetStartU = this.rng();
      const direction: -1 | 1 = this.rng() < 0.72 ? 1 : -1;
      const speed = 0.09 + this.rng() * 0.09;
      const zTilt = (this.rng() - 0.5) * 0.24;
      const ySlope = 0.32 + this.rng() * 0.28;
      const radialNoise = (this.rng() - 0.5) * 0.14;

      for (let k = 0; k < countInPacket; k++) {
        const frac = countInPacket > 1 ? k / (countInPacket - 1) : 0;
        const headFactor = 1.0 - frac * 0.74;
        const uOffset = -direction * frac * 0.075;

        this.ambPathway[idx] = PATHWAY_THORACIC_RIB;
        this.ambBaseU[idx] = wrap01(packetStartU + uOffset);
        this.ambSpeed[idx] = speed;
        this.ambDirection[idx] = direction;
        this.ambSide[idx] = side;
        this.ambParamA[idx] = ribLevel;
        this.ambParamB[idx] = zTilt;
        this.ambParamC[idx] = ySlope;
        this.ambParamD[idx] = radialNoise + (this.rng() - 0.5) * 0.05;
        this.ambBaseAlpha[idx] = 0.24 + headFactor * 0.56;

        const baseRgb = k === 0 ? rgbWhite : k < 3 ? rgbSilver : rgbDim;
        const accentMix = k === 0 ? 0.12 : 0.32;
        this.writeColor(idx, baseRgb, rgbThoracic, accentMix);
        this.sizes[idx] = 1.45 + headFactor * 1.65;
        this.phases[idx] = this.rng() * TWO_PI;
        idx++;
      }
    }

    // ------------------------------------------------------------------
    // 3. Bilateral Brachial / Clavicle & Arm Nerve Tracts (~240 dots)
    // ------------------------------------------------------------------
    const brachialPacketSize = 10;
    const brachialEnd = idx + brachialCount;
    let brachialPacketIdx = 0;
    while (idx < brachialEnd) {
      const remaining = brachialEnd - idx;
      const countInPacket = remaining < brachialPacketSize ? remaining : brachialPacketSize;
      const side: -1 | 1 = brachialPacketIdx % 2 === 0 ? -1 : 1;
      brachialPacketIdx++;

      const packetStartU = this.rng();
      const direction: -1 | 1 = this.rng() < 0.7 ? 1 : -1;
      const speed = 0.07 + this.rng() * 0.075;
      // Cervical origin Y within [2.65, 3.95], matching CLAVICLE_BOUNDS
      const cervicalY =
        Math.max(2.65, CLAVICLE_BOUNDS.minY + 0.25) +
        this.rng() * (Math.min(3.95, CLAVICLE_BOUNDS.maxY - 0.45) - 2.65);
      // Shoulder X within [4.95, 5.85] so deltoid arc sweeps out to ~6.35 (< CLAVICLE_BOUNDS.maxX = 6.8)
      const shoulderX = 4.95 + this.rng() * 0.9;
      const shoulderY = 3.0 + this.rng() * 0.85;
      const tractAngle = this.rng() * TWO_PI;

      const accentRgb = this.rng() < 0.65 ? rgbClavicle : rgbMedulla;

      for (let k = 0; k < countInPacket; k++) {
        const frac = countInPacket > 1 ? k / (countInPacket - 1) : 0;
        const headFactor = 1.0 - frac * 0.72;
        const uOffset = -direction * frac * 0.064;

        this.ambPathway[idx] = PATHWAY_BRACHIAL;
        this.ambBaseU[idx] = wrap01(packetStartU + uOffset);
        this.ambSpeed[idx] = speed;
        this.ambDirection[idx] = direction;
        this.ambSide[idx] = side;
        this.ambParamA[idx] = cervicalY;
        this.ambParamB[idx] = shoulderX;
        this.ambParamC[idx] = shoulderY;
        this.ambParamD[idx] = tractAngle + k * 0.32;
        this.ambBaseAlpha[idx] = 0.24 + headFactor * 0.58;

        const baseRgb = k === 0 ? rgbWhite : k < 3 ? rgbSilver : rgbDim;
        const accentMix = k === 0 ? 0.1 : 0.28;
        this.writeColor(idx, baseRgb, accentRgb, accentMix);
        this.sizes[idx] = 1.45 + headFactor * 1.75;
        this.phases[idx] = this.rng() * TWO_PI;
        idx++;
      }
    }
  }

  private initImpulsePool(): void {
    const rgbWhite = hexToRgb01(PALETTE.coreWhite);
    for (let slot = 0; slot < this.impulseCount; slot++) {
      const vertexIndex = this.ambientCount + slot;
      const v3 = vertexIndex * 3;
      this.impActive[slot] = 0;
      this.impAge[slot] = 0;
      this.impDuration[slot] = 0.6;
      this.positions[v3] = 0;
      this.positions[v3 + 1] = 0;
      this.positions[v3 + 2] = 0;
      this.colors[v3] = rgbWhite[0];
      this.colors[v3 + 1] = rgbWhite[1];
      this.colors[v3 + 2] = rgbWhite[2];
      this.sizes[vertexIndex] = 2.0;
      this.phases[vertexIndex] = this.rng() * TWO_PI;
      this.alphas[vertexIndex] = 0.0;
    }
  }

  private writeColor(
    vertexIndex: number,
    baseRgb: [number, number, number],
    accentRgb: [number, number, number],
    accentMix: number,
  ): void {
    const v3 = vertexIndex * 3;
    const inv = 1 - accentMix;
    this.colors[v3] = baseRgb[0] * inv + accentRgb[0] * accentMix;
    this.colors[v3 + 1] = baseRgb[1] * inv + accentRgb[1] * accentMix;
    this.colors[v3 + 2] = baseRgb[2] * inv + accentRgb[2] * accentMix;
  }

  private updateAmbientDots(time: number): void {
    const count = this.ambientCount;
    const spineMinY = this.spineMinY;
    const spineSpanY = this.spineMaxY - spineMinY;
    const armBottomY = Math.max(-6.8, CLAVICLE_BOUNDS.armBottomY + 0.4);
    const maxClavX = CLAVICLE_BOUNDS.maxX - 0.5; // 6.3 (+ 0.085 jitter <= 6.4)

    for (let i = 0; i < count; i++) {
      const pathway = this.ambPathway[i];
      const u = wrap01(this.ambBaseU[i] + time * this.ambSpeed[i] * this.ambDirection[i]);
      const v3 = i * 3;

      if (pathway === PATHWAY_SPINE) {
        const y = spineMinY + u * spineSpanY;
        const zCenter = spineSagittalZ(y);

        // Gently flare nerve root radius in cauda equina (y < -2.2) and medulla (y > 4.8)
        let zoneFlare = 1.0;
        if (y < -2.2) {
          zoneFlare = 1.0 + ((-2.2 - y) / 5.0) * 1.15;
        } else if (y > 4.8) {
          zoneFlare = 1.0 + ((y - 4.8) / 2.2) * 0.55;
        }

        const baseRadius = this.ambParamA[i] * zoneFlare;
        const angle =
          this.ambParamB[i] +
          u * this.ambParamC[i] * TWO_PI * this.ambSide[i] +
          time * 0.55 * this.ambSide[i];
        const jitter = 0.04 * Math.sin(this.ambParamD[i] + time * 2.1 + u * 14.0);
        const r = baseRadius + jitter;

        this.positions[v3] = Math.cos(angle) * r;
        this.positions[v3 + 1] = y;
        this.positions[v3 + 2] = zCenter + Math.sin(angle) * r * 0.85;

        const endFade = smoothstep(0.0, 0.06, u) * smoothstep(1.0, 0.94, u);
        const shimmer = 0.82 + 0.18 * Math.sin(time * 3.4 + this.phases[i]);
        this.alphas[i] = this.ambBaseAlpha[i] * endFade * shimmer;
      } else if (pathway === PATHWAY_THORACIC_RIB) {
        const ribLevel = this.ambParamA[i];
        const yBase = -1.8 + ribLevel * 4.6; // [-1.8 .. +2.8]
        const widthProfile = 0.68 + 0.32 * Math.sin(ribLevel * Math.PI * 0.92 + 0.14);
        const radiusX = Math.min(3.1, 3.05 * widthProfile + this.ambParamD[i]);
        const radiusZ = 1.92 * widthProfile;

        const theta = u * Math.PI * 0.88;
        const side = this.ambSide[i];
        const zSpine = spineSagittalZ(yBase);

        const x = side * (0.3 + (radiusX - 0.3) * Math.sin(theta));
        const y = yBase - this.ambParamC[i] * Math.sin(theta * 0.68);
        const z =
          zSpine -
          0.18 +
          radiusZ * 0.88 * (0.5 * (1 - Math.cos(theta))) -
          0.28 * Math.sin(theta * 2.0) * (1 - u) +
          this.ambParamB[i] * Math.sin(theta);

        this.positions[v3] = x;
        this.positions[v3 + 1] = y;
        this.positions[v3 + 2] = z;

        const endFade = smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.84, u);
        const shimmer = 0.84 + 0.16 * Math.sin(time * 3.1 + this.phases[i]);
        this.alphas[i] = this.ambBaseAlpha[i] * endFade * shimmer;
      } else {
        // PATHWAY_BRACHIAL: cervical spine -> broadened clavicle -> descending arm tract
        const side = this.ambSide[i];
        const cervicalY = this.ambParamA[i];
        const shoulderX = this.ambParamB[i];
        const shoulderY = this.ambParamC[i];
        const tractAngle = this.ambParamD[i];

        const zRoot = spineSagittalZ(cervicalY);
        const splitU = 0.36;

        let px: number;
        let py: number;
        let pz: number;

        if (u <= splitU) {
          // Segment A: Quadratic Bezier across clavicle (X: ±0.4..±shoulderX, Y: 2.6..4.2)
          const s = u / splitU;
          const inv = 1 - s;
          const w0 = inv * inv;
          const w1 = 2 * inv * s;
          const w2 = s * s;

          const x0 = side * 0.42;
          const y0 = cervicalY;
          const z0 = zRoot + 0.05;

          const x1 = side * (shoulderX * 0.58);
          const y1 = Math.min(4.2, Math.max(cervicalY + 0.38, shoulderY + 0.45));
          const z1 = zRoot + 0.42;

          const x2 = side * shoulderX;
          const y2 = shoulderY;
          const z2 = -0.1;

          px = w0 * x0 + w1 * x1 + w2 * x2;
          py = w0 * y0 + w1 * y1 + w2 * y2;
          pz = w0 * z0 + w1 * z1 + w2 * z2;
        } else {
          // Segment B: Cubic Bezier over deltoid & down bilateral brachial arm tract (Y: 3.4..-6.8)
          const s = (u - splitU) / (1 - splitU);
          const inv = 1 - s;
          const inv2 = inv * inv;
          const s2 = s * s;
          const w0 = inv2 * inv;
          const w1 = 3 * inv2 * s;
          const w2 = 3 * inv * s2;
          const w3 = s2 * s;

          const deltoidX = Math.min(maxClavX, shoulderX + 0.55);

          const x0 = side * shoulderX;
          const y0 = shoulderY;
          const z0 = -0.1;

          const x1 = side * deltoidX;
          const y1 = shoulderY - 0.95;
          const z1 = -0.18;

          const x2 = side * Math.min(maxClavX, shoulderX + 0.22);
          const y2 = -2.1;
          const z2 = 0.08;

          const x3 = side * (shoulderX - 0.18);
          const y3 = armBottomY;
          const z3 = 0.24;

          px = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
          py = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
          pz = w0 * z0 + w1 * z1 + w2 * z2 + w3 * z3;
        }

        // Delicate nerve-bundle helical micro-jitter
        const bundleR = 0.085;
        const jAngle = tractAngle + u * 10.0 + time * 0.9;
        px += Math.cos(jAngle) * bundleR;
        pz += Math.sin(jAngle) * bundleR;

        this.positions[v3] = px;
        this.positions[v3 + 1] = py;
        this.positions[v3 + 2] = pz;

        const endFade = smoothstep(0.0, 0.09, u) * smoothstep(1.0, 0.89, u);
        const shimmer = 0.84 + 0.16 * Math.sin(time * 2.9 + this.phases[i]);
        this.alphas[i] = this.ambBaseAlpha[i] * endFade * shimmer;
      }
    }
  }

  private updateImpulses(clampedDt: number): boolean {
    let activeRemaining = 0;
    let sizeMutated = false;

    for (let slot = 0; slot < this.impulseCount; slot++) {
      if (this.impActive[slot] === 0) {
        continue;
      }

      const vertexIndex = this.ambientCount + slot;
      const age = this.impAge[slot] + clampedDt;
      this.impAge[slot] = age;

      if (age < 0) {
        // Still waiting on staggered packet launch delay
        this.alphas[vertexIndex] = 0.0;
        activeRemaining++;
        continue;
      }

      const duration = this.impDuration[slot];
      if (age >= duration) {
        this.impActive[slot] = 0;
        this.alphas[vertexIndex] = 0.0;
        continue;
      }

      activeRemaining++;
      const t = age / duration;
      // Smooth synaptic S-curve acceleration and crisp arrival
      const u = t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t);
      const inv = 1 - u;
      const w0 = inv * inv;
      const w1 = 2 * inv * u;
      const w2 = u * u;

      const archEnvelope = Math.sin(u * Math.PI);
      const v3 = vertexIndex * 3;
      this.positions[v3] =
        w0 * this.impFromX[slot] +
        w1 * this.impCtrlX[slot] +
        w2 * this.impToX[slot] +
        this.impJitterX[slot] * archEnvelope;
      this.positions[v3 + 1] =
        w0 * this.impFromY[slot] +
        w1 * this.impCtrlY[slot] +
        w2 * this.impToY[slot] +
        this.impJitterY[slot] * archEnvelope;
      this.positions[v3 + 2] =
        w0 * this.impFromZ[slot] +
        w1 * this.impCtrlZ[slot] +
        w2 * this.impToZ[slot] +
        this.impJitterZ[slot] * archEnvelope;

      // Brighten cleanly at launch/head and fade out smoothly at arrival
      const fadeIn = smoothstep(0.0, 0.1, t);
      const fadeOut = 1.0 - smoothstep(0.66, 1.0, t);
      this.alphas[vertexIndex] = clamp01(fadeIn * fadeOut * this.impHeadWeight[slot]);

      // Subtle crisp swell mid-arc
      this.sizes[vertexIndex] = this.impBaseSize[slot] * (0.85 + 0.3 * archEnvelope);
      sizeMutated = true;
    }

    this.activeImpulseCount = activeRemaining;
    return sizeMutated;
  }
}
