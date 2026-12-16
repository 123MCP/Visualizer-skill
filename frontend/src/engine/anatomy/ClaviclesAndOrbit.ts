import * as THREE from 'three';
import {
  CLAVICLE_BOUNDS,
  ORBITAL_RING_CONFIG,
  PALETTE,
  POINT_CLOUD_SEEDS,
  ZONE_INDEX,
  hexToRgb01,
  mulberry32,
} from '../constants.ts';
import type { PointCloudChunk } from '../types.ts';

const TWO_PI = Math.PI * 2;

const MIN_DOT_SIZE = 1.3;
const MAX_DOT_SIZE = 4.2;

const ARM_TOP_Y = 2.8;
const ARM_MIN_ABS_X = 3.0;
const ARM_MAX_ABS_X = 5.9;
const ARM_MIN_Z = -1.2;
const ARM_MAX_Z = 1.2;
const CLAVICLE_MIN_Z = -1.1;
const CLAVICLE_MAX_Z = 1.1;

const FILAMENTS_PER_ARM = 12;
const SATELLITE_COUNT = 14;
const OUTER_SATELLITE_COUNT = 9;

const RGB_WHITE = hexToRgb01(PALETTE.coreWhite);
const RGB_SILVER = hexToRgb01(PALETTE.coreSilver);
const RGB_DIM = hexToRgb01(PALETTE.coreDim);
const RGB_CLAVICLE_ACCENT = hexToRgb01(PALETTE.clavicleAccent);

interface SatelliteSpec {
  readonly theta: number;
  readonly isOuter: boolean;
  readonly radialOffset: number;
  readonly verticalOffset: number;
  readonly radius: number;
  readonly coreBrightness: number;
}

interface DigitSpec {
  readonly dx: number;
  readonly dz: number;
  readonly endY: number;
  readonly curlZ: number;
  readonly spread: number;
}

const HAND_DIGITS: readonly DigitSpec[] = [
  // Thumb (medial radial fan, slightly anterior)
  { dx: -0.92, dz: 0.42, endY: -2.24, curlZ: 0.16, spread: 0.09 },
  // Index tendril
  { dx: -0.44, dz: 0.24, endY: -2.32, curlZ: 0.12, spread: 0.08 },
  // Middle tendril reaches the distal wrist marker.
  { dx: 0.04, dz: 0.04, endY: CLAVICLE_BOUNDS.armBottomY, curlZ: 0.08, spread: 0.08 },
  // Ring tendril
  { dx: 0.46, dz: -0.18, endY: -2.34, curlZ: 0.06, spread: 0.08 },
  // Pinky / ulnar lateral tendril
  { dx: 0.82, dz: -0.38, endY: -2.28, curlZ: 0.04, spread: 0.07 },
];

function clamp(value: number, min: number, max: number): number {
  if (value < min) {
    return min;
  }
  if (value > max) {
    return max;
  }
  return value;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const denom = edge1 - edge0;
  if (denom === 0) {
    return x < edge0 ? 0 : 1;
  }
  const t = clamp((x - edge0) / denom, 0, 1);
  return t * t * (3 - 2 * t);
}

/** Deterministic Box-Muller normal sample clamped to [-3.5, 3.5] with zero-log guard. */
function gaussianRand(rand: () => number): number {
  const u1 = Math.max(rand(), 1e-7);
  const u2 = rand();
  const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TWO_PI * u2);
  return clamp(z0, -3.5, 3.5);
}

function createEmptyChunk(): PointCloudChunk {
  return {
    count: 0,
    positions: new Float32Array(0),
    colors: new Float32Array(0),
    sizes: new Float32Array(0),
    phases: new Float32Array(0),
    zones: new Float32Array(0),
    accentWeights: new Float32Array(0),
  };
}

function allocateChunk(count: number): PointCloudChunk {
  return {
    count,
    positions: new Float32Array(count * 3),
    colors: new Float32Array(count * 3),
    sizes: new Float32Array(count),
    phases: new Float32Array(count),
    zones: new Float32Array(count),
    accentWeights: new Float32Array(count),
  };
}

/**
 * Generates procedural point-cloud anatomy for:
 * 1. Broadened arched S-curve clavicles & shoulders (zone 1, ~32%)
 * 2. Bilateral braided brachial arm nerve-filament bundles & hand tendrils (zone 1, ~28%)
 * 3. Tilted 3D elliptical orbital rings, 14 satellite clusters, tethers & dust (zone 4, ~40%)
 */
export function generateClaviclesAndOrbit(
  targetCount: number,
  seed?: number,
): PointCloudChunk {
  const totalCount = Number.isFinite(targetCount) ? Math.max(0, Math.floor(targetCount)) : 0;
  if (totalCount <= 0) {
    return createEmptyChunk();
  }

  const rand = mulberry32(seed ?? POINT_CLOUD_SEEDS.claviclesAndOrbit);
  const chunk = allocateChunk(totalCount);
  const { positions, colors, sizes, phases, zones, accentWeights } = chunk;

  const clavicleCount = Math.floor(totalCount * 0.32);
  const armCount = Math.floor(totalCount * 0.28);
  const orbitalCount = totalCount - clavicleCount - armCount;

  let writeIdx = 0;

  const emitPoint = (
    x: number,
    y: number,
    z: number,
    r: number,
    g: number,
    b: number,
    size: number,
    zone: number,
    accentWeight: number,
  ): void => {
    const i = writeIdx;
    writeIdx += 1;
    const i3 = i * 3;
    positions[i3] = x;
    positions[i3 + 1] = y;
    positions[i3 + 2] = z;
    colors[i3] = clamp(r, 0, 1);
    colors[i3 + 1] = clamp(g, 0, 1);
    colors[i3 + 2] = clamp(b, 0, 1);
    sizes[i] = clamp(size, MIN_DOT_SIZE, MAX_DOT_SIZE);
    phases[i] = rand() * TWO_PI;
    zones[i] = zone;
    accentWeights[i] = clamp(accentWeight, 0, 1);
  };

  // =========================================================================
  // 1. BROADENED CLAVICLES & SHOULDERS (zone = 1, ~32%)
  //    X strictly in [-6.8, +6.8], Y strictly in [+2.4, +4.4], Z in [-1.1, +1.1]
  // =========================================================================
  if (clavicleCount > 0) {
    const strutCount = Math.floor(clavicleCount * 0.5);
    const trapeziusCount = Math.floor(clavicleCount * 0.22);
    const deltoidCapCount = Math.floor(clavicleCount * 0.18);
    const subclavicularCount = clavicleCount - strutCount - trapeziusCount - deltoidCapCount;

    // 1A. Primary bilateral clavicular S-curve striated struts
    for (let i = 0; i < strutCount; i++) {
      const side = i % 2 === 0 ? 1 : -1;
      // Gently enrich lateral acromion tip while keeping full medial-to-lateral continuity [0, 1]
      const rawU = rand();
      const u = rawU < 0.06 ? 0.94 + (rawU / 0.06) * 0.06 : (rawU - 0.06) / 0.94;
      const bandIdx = i % 6;
      const bandNorm = (bandIdx / 5) * 2 - 1; // [-1, 1]

      const absX = 0.22 + u * 6.56 + gaussianRand(rand) * 0.035;
      const x = clamp(side * absX, CLAVICLE_BOUNDS.minX, CLAVICLE_BOUNDS.maxX);

      // Broad anatomical arch peaking mid-clavicle and sweeping smoothly into deltoid cap
      const yArch =
        3.24 +
        0.78 * Math.sin(u * Math.PI * 0.96) +
        0.14 * Math.sin(u * Math.PI * 2.0) * (1 - u);
      const yThickness = lerp(0.18, 0.34, smoothstep(0.55, 0.95, u));
      const y = clamp(
        yArch + bandNorm * yThickness + gaussianRand(rand) * 0.06,
        CLAVICLE_BOUNDS.minY,
        CLAVICLE_BOUNDS.maxY,
      );

      // Classic clavicular S-curve: anterior medial convexity -> posterior lateral acromial sweep
      const zCurve = 0.52 * Math.sin(u * Math.PI * 1.62) - 0.12 * u;
      const zAngle = (bandIdx / 6) * TWO_PI + u * 1.4;
      const zThickness = lerp(0.16, 0.38, smoothstep(0.5, 1.0, u));
      const z = clamp(
        zCurve + Math.cos(zAngle) * zThickness + gaussianRand(rand) * 0.08,
        CLAVICLE_MIN_Z,
        CLAVICLE_MAX_Z,
      );

      const crestFactor = 1 - Math.abs(bandNorm) * 0.55;
      const accentMix = clamp(0.16 + (1 - crestFactor) * 0.32 + rand() * 0.14, 0, 1);
      const whiteMix = clamp(0.4 + crestFactor * 0.48, 0, 1);
      const baseR = lerp(RGB_SILVER[0], RGB_WHITE[0], whiteMix);
      const baseG = lerp(RGB_SILVER[1], RGB_WHITE[1], whiteMix);
      const baseB = lerp(RGB_SILVER[2], RGB_WHITE[2], whiteMix);
      const r = lerp(baseR, RGB_CLAVICLE_ACCENT[0], accentMix);
      const g = lerp(baseG, RGB_CLAVICLE_ACCENT[1], accentMix);
      const b = lerp(baseB, RGB_CLAVICLE_ACCENT[2], accentMix);

      const dotSize = lerp(1.55, 3.65, crestFactor * 0.65 + rand() * 0.35);
      const accentWeight = clamp(0.3 + (1 - crestFactor) * 0.25 + rand() * 0.2, 0.25, 0.75);

      emitPoint(x, y, z, r, g, b, dotSize, ZONE_INDEX.cervical_clavicle, accentWeight);
    }

    // 1B. Trapezius / cervical-shoulder striated fan
    for (let i = 0; i < trapeziusCount; i++) {
      const side = i % 2 === 0 ? 1 : -1;
      const strand = i % 8;
      const strandT = strand / 7;
      const v = rand();

      const maxSpanX = 2.9 + strandT * 3.25;
      const absX = 0.2 + v * maxSpanX + gaussianRand(rand) * 0.06;
      const x = clamp(side * absX, CLAVICLE_BOUNDS.minX, CLAVICLE_BOUNDS.maxX);

      const startY = lerp(4.36, 3.78, strandT);
      const endY = lerp(3.86, 3.36, strandT);
      const y = clamp(
        lerp(startY, endY, Math.pow(v, 0.85)) +
          0.14 * Math.sin(v * Math.PI) +
          gaussianRand(rand) * 0.055,
        CLAVICLE_BOUNDS.minY,
        CLAVICLE_BOUNDS.maxY,
      );

      const z = clamp(
        -0.16 - 0.38 * Math.sin(v * Math.PI * 0.88) + (strandT - 0.5) * 0.28 + gaussianRand(rand) * 0.1,
        CLAVICLE_MIN_Z,
        CLAVICLE_MAX_Z,
      );

      const accentMix = clamp(0.24 + v * 0.22 + rand() * 0.14, 0, 1);
      const whiteMix = clamp(0.32 + (1 - v) * 0.42, 0, 1);
      const baseR = lerp(RGB_SILVER[0], RGB_WHITE[0], whiteMix);
      const baseG = lerp(RGB_SILVER[1], RGB_WHITE[1], whiteMix);
      const baseB = lerp(RGB_SILVER[2], RGB_WHITE[2], whiteMix);
      const r = lerp(baseR, RGB_CLAVICLE_ACCENT[0], accentMix);
      const g = lerp(baseG, RGB_CLAVICLE_ACCENT[1], accentMix);
      const b = lerp(baseB, RGB_CLAVICLE_ACCENT[2], accentMix);

      const dotSize = lerp(1.4, 3.05, (1 - v * 0.35) * 0.55 + rand() * 0.45);
      const accentWeight = clamp(0.34 + rand() * 0.36, 0.25, 0.75);

      emitPoint(x, y, z, r, g, b, dotSize, ZONE_INDEX.cervical_clavicle, accentWeight);
    }

    // 1C. Broadened deltoid shoulder domes reaching exact outer clavicle perimeter (+/-6.8)
    for (let i = 0; i < deltoidCapCount; i++) {
      const side = i % 2 === 0 ? 1 : -1;
      // Polar shell over lateral shoulder cap curving downward toward arm origin
      const phi = lerp(-0.36 * Math.PI, 0.52 * Math.PI, rand());
      const theta = lerp(-0.52 * Math.PI, 0.52 * Math.PI, rand());
      const shell = 0.84 + 0.16 * Math.pow(rand(), 0.45);

      const localX = Math.cos(phi) * Math.cos(theta) * 2.26 * shell;
      const localY = Math.sin(phi) * 0.96 * shell;
      const localZ = Math.cos(phi) * Math.sin(theta) * 0.88 * shell;

      const absX = 4.54 + Math.max(-0.55, localX) + gaussianRand(rand) * 0.03;
      const x = clamp(side * absX, CLAVICLE_BOUNDS.minX, CLAVICLE_BOUNDS.maxX);
      const y = clamp(
        3.22 + localY + gaussianRand(rand) * 0.045,
        CLAVICLE_BOUNDS.minY,
        CLAVICLE_BOUNDS.maxY,
      );
      const z = clamp(
        -0.1 + localZ + gaussianRand(rand) * 0.06,
        CLAVICLE_MIN_Z,
        CLAVICLE_MAX_Z,
      );

      const rimBoost = smoothstep(5.4, 6.8, Math.abs(x));
      const accentMix = clamp(0.18 + (1 - rimBoost) * 0.26 + rand() * 0.12, 0, 1);
      const whiteMix = clamp(0.38 + rimBoost * 0.52, 0, 1);
      const baseR = lerp(RGB_SILVER[0], RGB_WHITE[0], whiteMix);
      const baseG = lerp(RGB_SILVER[1], RGB_WHITE[1], whiteMix);
      const baseB = lerp(RGB_SILVER[2], RGB_WHITE[2], whiteMix);
      const r = lerp(baseR, RGB_CLAVICLE_ACCENT[0], accentMix);
      const g = lerp(baseG, RGB_CLAVICLE_ACCENT[1], accentMix);
      const b = lerp(baseB, RGB_CLAVICLE_ACCENT[2], accentMix);

      const dotSize = lerp(1.45, 3.45, rimBoost * 0.5 + rand() * 0.5);
      const accentWeight = clamp(0.28 + rimBoost * 0.28 + rand() * 0.19, 0.25, 0.75);

      emitPoint(x, y, z, r, g, b, dotSize, ZONE_INDEX.cervical_clavicle, accentWeight);
    }

    // 1D. Subclavicular / coracoid brachial plexus arch bridging into the arm nerve roots
    for (let i = 0; i < subclavicularCount; i++) {
      const side = i % 2 === 0 ? 1 : -1;
      const u = rand();
      const cord = i % 5;
      const cordOffset = (cord / 4 - 0.5) * 0.36;

      const absX = 0.35 + u * 4.95 + gaussianRand(rand) * 0.05;
      const x = clamp(side * absX, CLAVICLE_BOUNDS.minX, CLAVICLE_BOUNDS.maxX);

      const y = clamp(
        2.62 +
          0.42 * Math.sin(u * Math.PI * 0.85) +
          cordOffset * (0.45 + u * 0.55) +
          gaussianRand(rand) * 0.045,
        CLAVICLE_BOUNDS.minY,
        CLAVICLE_BOUNDS.maxY,
      );

      const z = clamp(
        0.12 * Math.sin(u * Math.PI) +
          Math.sin(cord * 1.3 + u * 2.2) * 0.34 +
          gaussianRand(rand) * 0.07,
        CLAVICLE_MIN_Z,
        CLAVICLE_MAX_Z,
      );

      const accentMix = clamp(0.22 + rand() * 0.28, 0, 1);
      const whiteMix = clamp(0.35 + rand() * 0.45, 0, 1);
      const baseR = lerp(RGB_SILVER[0], RGB_WHITE[0], whiteMix);
      const baseG = lerp(RGB_SILVER[1], RGB_WHITE[1], whiteMix);
      const baseB = lerp(RGB_SILVER[2], RGB_WHITE[2], whiteMix);
      const r = lerp(baseR, RGB_CLAVICLE_ACCENT[0], accentMix);
      const g = lerp(baseG, RGB_CLAVICLE_ACCENT[1], accentMix);
      const b = lerp(baseB, RGB_CLAVICLE_ACCENT[2], accentMix);

      const dotSize = lerp(1.38, 3.1, rand());
      const accentWeight = clamp(0.3 + rand() * 0.42, 0.25, 0.75);

      emitPoint(x, y, z, r, g, b, dotSize, ZONE_INDEX.cervical_clavicle, accentWeight);
    }
  }

  // =========================================================================
  // 2. BILATERAL BRACHIAL ARM NERVE-FILAMENT BUNDLES (zone = 1, ~28%)
  //    y: 2.8 -> -7.2 (CLAVICLE_BOUNDS.armBottomY), |x|: 3.0..5.9, z: -1.2..1.2
  //    12 braided filaments per arm fanning into articulated wrist/hand tendrils
  // =========================================================================
  if (armCount > 0) {
    const leftCount = Math.floor(armCount / 2);
    const rightCount = armCount - leftCount;
    const sideCounts: readonly [number, number] = [rightCount, leftCount];
    const sides: readonly [number, number] = [1, -1];

    for (let sIdx = 0; sIdx < 2; sIdx++) {
      const side = sides[sIdx];
      const sideTotal = sideCounts[sIdx];
      const basePerFilament = Math.floor(sideTotal / FILAMENTS_PER_ARM);
      const remFilaments = sideTotal - basePerFilament * FILAMENTS_PER_ARM;

      for (let f = 0; f < FILAMENTS_PER_ARM; f++) {
        const fCount = basePerFilament + (f < remFilaments ? 1 : 0);
        const fNorm = f / FILAMENTS_PER_ARM;
        const baseAngle = fNorm * TWO_PI;
        const twistDir = f % 2 === 0 ? 1 : -1;
        const twistRate = 2.4 + (f % 3) * 0.55;
        const radialScale = 0.72 + (f % 4) * 0.14;
        const digitIdx = Math.min(
          HAND_DIGITS.length - 1,
          Math.floor((f * HAND_DIGITS.length) / FILAMENTS_PER_ARM),
        );
        const digit = HAND_DIGITS[digitIdx];
        const subFilamentOffset = ((f % 3) - 1) * 0.045;

        for (let k = 0; k < fCount; k++) {
          // Slightly enriched sampling along wrist/hand tendrils while keeping full [0, 1] arm continuity
          const uRaw = rand();
          const t = uRaw < 0.14 ? 0.82 + (uRaw / 0.14) * 0.18 : (uRaw - 0.14) / 0.86;

          // Anatomical arm centerline from shoulder axilla (y=2.8) down to wrist/hand (-7.2)
          const rawY = lerp(ARM_TOP_Y, CLAVICLE_BOUNDS.armBottomY, t);

          // Upper-arm -> elbow -> forearm lateral contour
          const centerAbsX =
            4.35 +
            0.52 * Math.sin(t * Math.PI * 0.82) +
            0.22 * smoothstep(0.45, 0.88, t) -
            0.08 * smoothstep(0.86, 1.0, t);

          // Subtle physiological elbow posterior bend & forearm pronation curve in Z
          const centerZ =
            -0.24 * Math.sin(t * Math.PI * 1.15) +
            0.26 * smoothstep(0.42, 0.86, t) -
            0.06;

          // Braided nerve-bundle cross-section: wide at shoulder root, compact at wrist tunnel
          const shoulderFlare = 0.72 * Math.pow(1 - t, 2.3);
          const forearmTube = lerp(0.42, 0.16, smoothstep(0.05, 0.84, t));
          const braidRadius = (shoulderFlare + forearmTube) * radialScale;
          const braidAngle = baseAngle + twistDir * twistRate * t * Math.PI;

          const braidAbsX = centerAbsX + Math.cos(braidAngle) * braidRadius;
          const braidZ = centerZ + Math.sin(braidAngle) * braidRadius * 0.88;

          // Hand & wrist articulated tendril fan near bottom edge (y ~ -5.8 .. -7.2)
          const handBlend = smoothstep(0.82, 0.89, t);
          const handT = clamp((t - 0.84) / 0.16, 0, 1);

          let finalAbsX = braidAbsX;
          let finalY = rawY;
          let finalZ = braidZ;

          if (handBlend > 0) {
            // Converge slightly at wrist tunnel then fan smoothly along the 5 digital tendrils
            const tendrilAbsX =
              centerAbsX +
              digit.dx * Math.pow(handT, 0.82) +
              subFilamentOffset * (1 + handT * 0.8);
            const tendrilZ =
              centerZ +
              digit.dz * Math.pow(handT, 0.85) +
              digit.curlZ * Math.sin(handT * Math.PI);
            const wristY = lerp(ARM_TOP_Y, CLAVICLE_BOUNDS.armBottomY, 0.84);
            const tendrilY = lerp(wristY, digit.endY, handT);

            finalAbsX = lerp(braidAbsX, tendrilAbsX, handBlend);
            finalY = lerp(rawY, tendrilY, handBlend);
            finalZ = lerp(braidZ, tendrilZ, handBlend);
          }

          // Fine micro-sheath jitter around each luminous filament
          const jitterScale = lerp(0.055, digit.spread * 0.65, handBlend);
          const absX = clamp(
            finalAbsX + gaussianRand(rand) * jitterScale,
            ARM_MIN_ABS_X,
            ARM_MAX_ABS_X,
          );
          const x = side * absX;
          const y = clamp(
            finalY + gaussianRand(rand) * 0.035,
            CLAVICLE_BOUNDS.armBottomY,
            ARM_TOP_Y,
          );
          const z = clamp(
            finalZ + gaussianRand(rand) * jitterScale,
            ARM_MIN_Z,
            ARM_MAX_Z,
          );

          // Synaptic pulse wave along filament for organic bio-luminous striping
          const pulse = 0.5 + 0.5 * Math.sin(t * 24.0 + f * 1.15);
          const coreShade = clamp(0.45 + pulse * 0.42 - handT * 0.12, 0, 1);
          const dimMix = clamp((1 - coreShade) * 0.45 + rand() * 0.12, 0, 1);
          const accentMix = clamp(0.14 + (1 - pulse) * 0.2 + (f % 3 === 0 ? 0.08 : 0), 0, 1);

          let r = lerp(RGB_SILVER[0], RGB_WHITE[0], coreShade);
          let g = lerp(RGB_SILVER[1], RGB_WHITE[1], coreShade);
          let b = lerp(RGB_SILVER[2], RGB_WHITE[2], coreShade);
          r = lerp(r, RGB_DIM[0], dimMix);
          g = lerp(g, RGB_DIM[1], dimMix);
          b = lerp(b, RGB_DIM[2], dimMix);
          r = lerp(r, RGB_CLAVICLE_ACCENT[0], accentMix);
          g = lerp(g, RGB_CLAVICLE_ACCENT[1], accentMix);
          b = lerp(b, RGB_CLAVICLE_ACCENT[2], accentMix);

          const dotSize = lerp(1.35, 3.35, pulse * 0.55 + (1 - handT * 0.25) * 0.25 + rand() * 0.2);
          const accentWeight = clamp(0.22 + accentMix * 0.85 + rand() * 0.12, 0.2, 0.65);

          emitPoint(x, y, z, r, g, b, dotSize, ZONE_INDEX.cervical_clavicle, accentWeight);
        }
      }
    }
  }

  // =========================================================================
  // 3. TILTED 3D ELLIPTICAL ORBITAL RINGS & SATELLITE CLUSTERS (zone = 4, ~40%)
  //    Exact 3D tilt rotation Rx(tiltX) -> Rz(tiltZ) around center [0, 2.1, 0]
  //    EVERY dot strictly carries zone = ZONE_INDEX.orbital_ring (4)
  // =========================================================================
  if (orbitalCount > 0) {
    const [cx, cy, cz] = ORBITAL_RING_CONFIG.center;
    const { outerRadiusX, outerRadiusZ, innerRadiusX, innerRadiusZ, tiltX, tiltZ } =
      ORBITAL_RING_CONFIG;

    const cosX = Math.cos(tiltX);
    const sinX = Math.sin(tiltX);
    const cosZ = Math.cos(tiltZ);
    const sinZ = Math.sin(tiltZ);

    const emitOrbitalLocal = (
      lx: number,
      ly: number,
      lz: number,
      r: number,
      g: number,
      b: number,
      size: number,
      accentWeight: number,
    ): void => {
      // Exact Rx(tiltX) followed by Rz(tiltZ) around center [0, 2.1, 0]
      const y1 = ly * cosX - lz * sinX;
      const z1 = ly * sinX + lz * cosX;
      const x2 = lx * cosZ - y1 * sinZ;
      const y2 = lx * sinZ + y1 * cosZ;

      emitPoint(
        cx + x2,
        cy + y2,
        cz + z1,
        r,
        g,
        b,
        size,
        ZONE_INDEX.orbital_ring,
        clamp(accentWeight, 0.05, 0.35),
      );
    };

    const outerTrackCount = Math.floor(orbitalCount * 0.44);
    const innerTrackCount = Math.floor(orbitalCount * 0.22);
    const satelliteTotalCount = Math.floor(orbitalCount * 0.22);
    const tetherCount = Math.floor(orbitalCount * 0.07);
    const dustCount =
      orbitalCount - outerTrackCount - innerTrackCount - satelliteTotalCount - tetherCount;

    // 3A. Primary wide outer tilted 3D elliptical dotted track (9.4 x 4.3)
    for (let i = 0; i < outerTrackCount; i++) {
      const theta = rand() * TWO_PI;
      const isCompanionRail = i % 10 >= 7;
      let rx = outerRadiusX;
      let rz = outerRadiusZ;
      let radialJitter = 0.048;
      let vertJitter = 0.032;

      if (isCompanionRail) {
        const railSign = i % 2 === 0 ? 1 : -1;
        rx += railSign * 0.17;
        rz += railSign * 0.11;
        radialJitter = 0.035;
        vertJitter = 0.025;
      }

      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const dr = gaussianRand(rand) * radialJitter;
      const lx = (rx + dr) * cosT;
      const lz = (rz + dr * 0.55) * sinT;
      const ly = gaussianRand(rand) * vertJitter;

      const shimmer = 0.5 + 0.5 * Math.cos(theta * 14.0);
      const bright = isCompanionRail ? 0.25 + rand() * 0.35 : 0.62 + shimmer * 0.38;
      const r = isCompanionRail
        ? lerp(RGB_DIM[0], RGB_SILVER[0], bright)
        : lerp(RGB_SILVER[0], RGB_WHITE[0], bright);
      const g = isCompanionRail
        ? lerp(RGB_DIM[1], RGB_SILVER[1], bright)
        : lerp(RGB_SILVER[1], RGB_WHITE[1], bright);
      const b = isCompanionRail
        ? lerp(RGB_DIM[2], RGB_SILVER[2], bright)
        : lerp(RGB_SILVER[2], RGB_WHITE[2], bright);

      const dotSize = isCompanionRail
        ? lerp(1.3, 2.05, rand())
        : lerp(1.55, 3.25, shimmer * 0.45 + rand() * 0.55);
      const accentWeight = lerp(0.06, 0.28, rand());

      emitOrbitalLocal(lx, ly, lz, r, g, b, dotSize, accentWeight);
    }

    // 3B. Delicate inner tilted 3D elliptical dotted track (6.9 x 3.0)
    for (let i = 0; i < innerTrackCount; i++) {
      const theta = rand() * TWO_PI;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const dr = gaussianRand(rand) * 0.042;
      const lx = (innerRadiusX + dr) * cosT;
      const lz = (innerRadiusZ + dr * 0.5) * sinT;
      const ly = gaussianRand(rand) * 0.028;

      const shimmer = 0.5 + 0.5 * Math.sin(theta * 10.0 + 0.7);
      const mix = clamp(0.4 + shimmer * 0.55, 0, 1);
      const r = lerp(RGB_SILVER[0], RGB_WHITE[0], mix);
      const g = lerp(RGB_SILVER[1], RGB_WHITE[1], mix);
      const b = lerp(RGB_SILVER[2], RGB_WHITE[2], mix);

      const dotSize = lerp(1.35, 2.75, shimmer * 0.4 + rand() * 0.6);
      const accentWeight = lerp(0.08, 0.32, rand());

      emitOrbitalLocal(lx, ly, lz, r, g, b, dotSize, accentWeight);
    }

    // 3C. 14 dense spherical glowing dot-cloud satellite clusters along both ellipses
    const satellites: SatelliteSpec[] = [];
    for (let s = 0; s < SATELLITE_COUNT; s++) {
      const isOuter = s < OUTER_SATELLITE_COUNT;
      const idxInRing = isOuter ? s : s - OUTER_SATELLITE_COUNT;
      const ringTotal = isOuter ? OUTER_SATELLITE_COUNT : SATELLITE_COUNT - OUTER_SATELLITE_COUNT;
      const baseTheta = (idxInRing / ringTotal) * TWO_PI + (isOuter ? 0.24 : 0.68);
      const jitterTheta = (rand() - 0.5) * (TWO_PI / ringTotal) * 0.36;
      satellites.push({
        theta: baseTheta + jitterTheta,
        isOuter,
        radialOffset: (rand() - 0.5) * (isOuter ? 0.32 : 0.22),
        verticalOffset: (rand() - 0.5) * 0.16,
        radius: isOuter ? lerp(0.2, 0.36, rand()) : lerp(0.15, 0.27, rand()),
        coreBrightness: lerp(0.75, 1.0, rand()),
      });
    }

    const basePerSat = Math.floor(satelliteTotalCount / SATELLITE_COUNT);
    const satRem = satelliteTotalCount - basePerSat * SATELLITE_COUNT;

    for (let s = 0; s < SATELLITE_COUNT; s++) {
      const sat = satellites[s];
      const sCount = basePerSat + (s < satRem ? 1 : 0);
      const baseRx = sat.isOuter ? outerRadiusX : innerRadiusX;
      const baseRz = sat.isOuter ? outerRadiusZ : innerRadiusZ;
      const satCx = (baseRx + sat.radialOffset) * Math.cos(sat.theta);
      const satCz = (baseRz + sat.radialOffset * 0.5) * Math.sin(sat.theta);
      const satCy = sat.verticalOffset;

      for (let k = 0; k < sCount; k++) {
        // Uniform spherical direction with dense core radial concentration
        const u = rand() * 2 - 1;
        const phi = rand() * TWO_PI;
        const sinTheta = Math.sqrt(Math.max(0, 1 - u * u));
        const radialNorm = Math.pow(rand(), 0.62);
        const rad = sat.radius * radialNorm;

        const lx = satCx + rad * sinTheta * Math.cos(phi);
        const ly = satCy + rad * u;
        const lz = satCz + rad * sinTheta * Math.sin(phi);

        const coreFactor = 1 - radialNorm;
        const whiteMix = clamp(coreFactor * sat.coreBrightness + 0.25, 0, 1);
        const r = lerp(RGB_SILVER[0], RGB_WHITE[0], whiteMix);
        const g = lerp(RGB_SILVER[1], RGB_WHITE[1], whiteMix);
        const b = lerp(RGB_SILVER[2], RGB_WHITE[2], whiteMix);

        const dotSize = lerp(1.4, 4.15, coreFactor * 0.72 + rand() * 0.28);
        const accentWeight = lerp(0.05, 0.25, 1 - coreFactor);

        emitOrbitalLocal(lx, ly, lz, r, g, b, dotSize, accentWeight);
      }
    }

    // 3D. Delicate dotted orbital tethers bridging inner & outer tracks / satellites
    const tetherLinks = 10;
    const basePerTether = Math.floor(tetherCount / tetherLinks);
    const tetherRem = tetherCount - basePerTether * tetherLinks;

    for (let l = 0; l < tetherLinks; l++) {
      const lCount = basePerTether + (l < tetherRem ? 1 : 0);
      const outerSat = satellites[l % OUTER_SATELLITE_COUNT];
      const innerSat =
        satellites[OUTER_SATELLITE_COUNT + (l % (SATELLITE_COUNT - OUTER_SATELLITE_COUNT))];

      const useRadialSpoke = l % 2 === 0;
      const thetaA = useRadialSpoke ? (l / tetherLinks) * TWO_PI + 0.18 : innerSat.theta;
      const thetaB = useRadialSpoke ? thetaA + 0.08 : outerSat.theta;

      const ax = innerRadiusX * Math.cos(thetaA);
      const az = innerRadiusZ * Math.sin(thetaA);
      const ay = useRadialSpoke ? 0 : innerSat.verticalOffset;

      const bx = outerRadiusX * Math.cos(thetaB);
      const bz = outerRadiusZ * Math.sin(thetaB);
      const by = useRadialSpoke ? 0 : outerSat.verticalOffset;

      for (let k = 0; k < lCount; k++) {
        const u = (k + 0.5) / Math.max(1, lCount);
        const arch = Math.sin(u * Math.PI) * (l % 2 === 0 ? 0.09 : -0.09);
        const lx = lerp(ax, bx, u) + gaussianRand(rand) * 0.025;
        const ly = lerp(ay, by, u) + arch + gaussianRand(rand) * 0.02;
        const lz = lerp(az, bz, u) + gaussianRand(rand) * 0.025;

        const endpointGlow = 1 - Math.abs(u - 0.5) * 1.4;
        const r = lerp(RGB_DIM[0], RGB_SILVER[0], clamp(0.35 + endpointGlow * 0.55, 0, 1));
        const g = lerp(RGB_DIM[1], RGB_SILVER[1], clamp(0.35 + endpointGlow * 0.55, 0, 1));
        const b = lerp(RGB_DIM[2], RGB_SILVER[2], clamp(0.35 + endpointGlow * 0.55, 0, 1));

        const dotSize = lerp(1.3, 2.1, rand());
        const accentWeight = lerp(0.1, 0.34, rand());

        emitOrbitalLocal(lx, ly, lz, r, g, b, dotSize, accentWeight);
      }
    }

    // 3E. Sparse ambient monochrome orbital dust halo
    for (let i = 0; i < dustCount; i++) {
      const theta = rand() * TWO_PI;
      const bandT = rand();
      const rx = lerp(innerRadiusX * 0.88, outerRadiusX * 1.08, bandT);
      const rz = lerp(innerRadiusZ * 0.88, outerRadiusZ * 1.08, bandT);
      const lx = rx * Math.cos(theta) + gaussianRand(rand) * 0.14;
      const lz = rz * Math.sin(theta) + gaussianRand(rand) * 0.1;
      const ly = gaussianRand(rand) * 0.24;

      const bright = rand();
      const r = lerp(RGB_DIM[0], RGB_SILVER[0], bright);
      const g = lerp(RGB_DIM[1], RGB_SILVER[1], bright);
      const b = lerp(RGB_DIM[2], RGB_SILVER[2], bright);

      const dotSize = lerp(1.3, 2.05, rand());
      const accentWeight = lerp(0.08, 0.35, rand());

      emitOrbitalLocal(lx, ly, lz, r, g, b, dotSize, accentWeight);
    }
  }

  return chunk;
}

/**
 * Merges 0..N procedural PointCloudChunks into a single contiguous PointCloudChunk.
 */
export function mergePointCloudChunks(chunks: readonly PointCloudChunk[]): PointCloudChunk {
  if (chunks.length === 0) {
    return createEmptyChunk();
  }

  let totalCount = 0;
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    if (c.count > 0) {
      const safeCount = Math.min(
        c.count,
        Math.floor(c.positions.length / 3),
        Math.floor(c.colors.length / 3),
        c.sizes.length,
        c.phases.length,
        c.zones.length,
        c.accentWeights.length,
      );
      totalCount += safeCount;
    }
  }

  if (totalCount <= 0) {
    return createEmptyChunk();
  }

  const merged = allocateChunk(totalCount);
  let offset = 0;

  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    if (c.count <= 0) {
      continue;
    }
    const safeCount = Math.min(
      c.count,
      Math.floor(c.positions.length / 3),
      Math.floor(c.colors.length / 3),
      c.sizes.length,
      c.phases.length,
      c.zones.length,
      c.accentWeights.length,
    );
    if (safeCount <= 0) {
      continue;
    }

    const vecLen = safeCount * 3;
    const offset3 = offset * 3;

    merged.positions.set(
      c.positions.length === vecLen ? c.positions : c.positions.subarray(0, vecLen),
      offset3,
    );
    merged.colors.set(
      c.colors.length === vecLen ? c.colors : c.colors.subarray(0, vecLen),
      offset3,
    );
    merged.sizes.set(c.sizes.length === safeCount ? c.sizes : c.sizes.subarray(0, safeCount), offset);
    merged.phases.set(
      c.phases.length === safeCount ? c.phases : c.phases.subarray(0, safeCount),
      offset,
    );
    merged.zones.set(c.zones.length === safeCount ? c.zones : c.zones.subarray(0, safeCount), offset);
    merged.accentWeights.set(
      c.accentWeights.length === safeCount
        ? c.accentWeights
        : c.accentWeights.subarray(0, safeCount),
      offset,
    );

    offset += safeCount;
  }

  return merged;
}

/**
 * Builds the unified Three.js BufferGeometry for the merged anatomy point cloud.
 * Binds exact GPU vertex attributes matching the anatomy vertex shader 1-to-1:
 * position (3f), aColor (3f), aSize (1f), aPhase (1f), aZone (1f), aAccentWeight (1f).
 */
export function createAnatomyGeometry(chunk: PointCloudChunk): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(chunk.positions, 3));
  geometry.setAttribute('aColor', new THREE.BufferAttribute(chunk.colors, 3));
  geometry.setAttribute('aSize', new THREE.BufferAttribute(chunk.sizes, 1));
  geometry.setAttribute('aPhase', new THREE.BufferAttribute(chunk.phases, 1));
  geometry.setAttribute('aZone', new THREE.BufferAttribute(chunk.zones, 1));
  geometry.setAttribute('aAccentWeight', new THREE.BufferAttribute(chunk.accentWeights, 1));
  geometry.computeBoundingSphere();
  return geometry;
}
