import {
  PALETTE,
  POINT_CLOUD_SEEDS,
  SPINE_BOUNDS,
  ZONE_INDEX,
  hexToRgb01,
  mulberry32,
} from '../constants.ts';
import type { PointCloudChunk, ZoneIndex } from '../types.ts';

const TWO_PI = Math.PI * 2;

type RgbTuple = readonly [number, number, number];

interface StalkDescriptor {
  readonly x0: number;
  readonly y0: number;
  readonly z0: number;
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly x1: number;
  readonly y1: number;
  readonly z1: number;
  readonly sporeRadius: number;
}

interface RootDescriptor {
  readonly x0: number;
  readonly y0: number;
  readonly z0: number;
  readonly x1: number;
  readonly y1: number;
  readonly z1: number;
  readonly waveFreq: number;
  readonly waveAmpX: number;
  readonly waveAmpZ: number;
  readonly wavePhase: number;
  readonly clusterRadius: number;
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, value: number): number {
  const t = clamp((value - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function gaussian(rand: () => number): number {
  const u1 = Math.max(rand(), 1e-7);
  const u2 = rand();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TWO_PI * u2);
  return clamp(z, -3.5, 3.5);
}

/**
 * Physiological sagittal S-curve along Z:
 * slight cervical lordosis (+Z), thoracic kyphosis (-Z), lumbar lordosis (+Z).
 */
function spineCenterZ(y: number): number {
  const cervical = 0.22 * Math.exp(-((y - 3.4) * (y - 3.4)) / 1.8);
  const thoracic = -0.24 * Math.exp(-((y - 0.2) * (y - 0.2)) / 3.2);
  const lumbar = 0.20 * Math.exp(-((y + 2.4) * (y + 2.4)) / 1.6);
  return cervical + thoracic + lumbar;
}

interface WriteContext {
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  phases: Float32Array;
  zones: Float32Array;
  accentWeights: Float32Array;
  cursor: number;
}

function writePoint(
  ctx: WriteContext,
  x: number,
  y: number,
  z: number,
  coreColor: RgbTuple,
  accentColorA: RgbTuple,
  accentColorB: RgbTuple,
  accentBlend: number,
  shadeMix: number,
  size: number,
  phase: number,
  zone: ZoneIndex,
  accentWeight: number,
): void {
  const idx = ctx.cursor;
  ctx.cursor = idx + 1;

  const p3 = idx * 3;
  ctx.positions[p3] = x;
  ctx.positions[p3 + 1] = clamp(y, SPINE_BOUNDS.minY, SPINE_BOUNDS.maxY);
  ctx.positions[p3 + 2] = z;

  const ar = lerp(accentColorA[0], accentColorB[0], shadeMix);
  const ag = lerp(accentColorA[1], accentColorB[1], shadeMix);
  const ab = lerp(accentColorA[2], accentColorB[2], shadeMix);

  const mix = clamp(accentBlend, 0, 1);
  ctx.colors[p3] = clamp(lerp(coreColor[0], ar, mix), 0, 1);
  ctx.colors[p3 + 1] = clamp(lerp(coreColor[1], ag, mix), 0, 1);
  ctx.colors[p3 + 2] = clamp(lerp(coreColor[2], ab, mix), 0, 1);

  ctx.sizes[idx] = clamp(size, 1.4, 4.2);
  ctx.phases[idx] = ((phase % TWO_PI) + TWO_PI) % TWO_PI;
  ctx.zones[idx] = zone;
  ctx.accentWeights[idx] = clamp(accentWeight, 0, 1);
}

/**
 * Generates the discrete luminous dot-cloud silhouette for the central spine:
 * 1) Medulla / Crown Spore Burst (zone 0, ~23%)
 * 2) Central Spinal Column (zone 2, ~27%)
 * 3) Thoracic Ribcage Filaments (zone 2, ~26%)
 * 4) Lumbar & Cauda Equina Roots (zone 3, ~24%)
 */
export function generateSpineCore(targetCount: number, seed?: number): PointCloudChunk {
  const count = Number.isFinite(targetCount) ? Math.floor(targetCount) : 0;
  if (count <= 0) {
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

  const rand = mulberry32(seed ?? POINT_CLOUD_SEEDS.spineCore);

  const medullaCount = Math.floor(count * 0.23);
  const columnCount = Math.floor(count * 0.27);
  const ribsCount = Math.floor(count * 0.26);
  const caudaCount = count - medullaCount - columnCount - ribsCount;

  const ctx: WriteContext = {
    positions: new Float32Array(count * 3),
    colors: new Float32Array(count * 3),
    sizes: new Float32Array(count),
    phases: new Float32Array(count),
    zones: new Float32Array(count),
    accentWeights: new Float32Array(count),
    cursor: 0,
  };

  const cWhite = hexToRgb01(PALETTE.coreWhite);
  const cSilver = hexToRgb01(PALETTE.coreSilver);
  const cDim = hexToRgb01(PALETTE.coreDim);

  const cMedullaDark = hexToRgb01(PALETTE.medullaPurpleDark);
  const cMedullaMid = hexToRgb01(PALETTE.medullaPurpleMid);

  const cThoracicDark = hexToRgb01(PALETTE.thoracicGreenDark);
  const cThoracicMid = hexToRgb01(PALETTE.thoracicGreenMid);

  const cCaudaDark = hexToRgb01(PALETTE.caudaCrimsonDark);
  const cCaudaMid = hexToRgb01(PALETTE.caudaCrimsonMid);

  const pickCoreColor = (): RgbTuple => {
    const r = rand();
    if (r < 0.45) {
      return cWhite;
    }
    if (r < 0.88) {
      return cSilver;
    }
    return cDim;
  };

  // ---------------------------------------------------------------------------
  // 1. Medulla / Crown Spore Burst (zone = 0, ~23%)
  // ---------------------------------------------------------------------------
  const stalkCount = 22;
  const stalks: StalkDescriptor[] = [];
  for (let i = 0; i < stalkCount; i++) {
    const goldenAngle = i * 2.399963229728653 + (rand() - 0.5) * 0.22;
    const tier = (i + 0.5) / stalkCount; // 0..1 from inner crown to outer crown
    const radialReach = lerp(0.55, 2.95, Math.pow(tier, 0.72));

    const y0 = 4.95 + rand() * 0.45;
    const baseAngle = goldenAngle + (rand() - 0.5) * 0.25;
    const baseR = 0.14 + rand() * 0.34;
    const x0 = Math.cos(baseAngle) * baseR;
    const z0 = spineCenterZ(y0) + Math.sin(baseAngle) * baseR * 0.72;

    const x1 = clamp(Math.cos(goldenAngle) * radialReach, -3.0, 3.0);
    const z1 = clamp(spineCenterZ(6.2) + Math.sin(goldenAngle) * radialReach * 0.52, -1.55, 1.55);
    // Higher center crown stalks reach toward 7.35, outer lateral stalks arch to 5.6..6.7
    const crownDrop = (radialReach / 2.95) * 1.15;
    const y1 = clamp(8.9 - crownDrop + (rand() - 0.5) * 0.55, 6.05, 9.35);

    const cx = lerp(x0, x1, 0.42) * 0.82;
    const cy = lerp(y0, y1, 0.62) + 0.18;
    const cz = lerp(z0, z1, 0.42) * 0.85;

    stalks.push({
      x0,
      y0,
      z0,
      cx,
      cy,
      cz,
      x1,
      y1,
      z1,
      sporeRadius: 0.16 + rand() * 0.20,
    });
  }

  const medullaCoreCount = Math.floor(medullaCount * 0.34);
  const medullaStalkCount = Math.floor(medullaCount * 0.36);
  const medullaSporeCount = medullaCount - medullaCoreCount - medullaStalkCount;

  // 1a. Dense upper brainstem core (y: 4.1..5.4)
  for (let i = 0; i < medullaCoreCount; i++) {
    const t = rand();
    const y = lerp(4.1, 5.4, t);
    const cz = spineCenterZ(y);
    // Bulbar flare peaking around y ~ 4.95..5.25
    const bulbProfile = 0.36 + 0.34 * Math.sin(Math.pow(t, 0.85) * Math.PI * 0.85);
    const radialBias = Math.pow(rand(), 0.45);
    const angle = rand() * TWO_PI;

    let x = Math.cos(angle) * bulbProfile * radialBias;
    let z = cz + Math.sin(angle) * bulbProfile * 0.76 * radialBias;

    // Subtle bilateral pons / olive flare in upper brainstem
    if (t > 0.48 && rand() < 0.35) {
      const side = rand() < 0.5 ? -1 : 1;
      x += side * (0.18 + rand() * 0.28);
      z += (rand() - 0.5) * 0.18;
    }

    const coreBias = 1.0 - radialBias;
    const accentBlend = lerp(0.18, 0.58, 1.0 - coreBias * 0.7);
    const accentWeight = lerp(0.35, 0.68, radialBias);
    const size = lerp(1.45, 2.38, rand() * 0.75 + radialBias * 0.25);

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cMedullaDark,
      cMedullaMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.medulla,
      accentWeight,
    );
  }

  // 1b. Folded cortical hemispheres: gyral ridges wrap two separated ellipsoids.
  for (let i = 0; i < medullaStalkCount; i++) {
    const side = rand() < 0.5 ? -1 : 1;
    const theta = rand() * TWO_PI;
    const v = (rand() - 0.5) * Math.PI * 0.92;
    const fold = 1 + 0.075 * Math.sin(theta * 11 + v * 5) + 0.045 * Math.sin(theta * 19 - v * 8);
    const rx = 1.58 * Math.cos(v) * fold;
    const x = side * (0.14 + rx * Math.max(0.08, Math.cos(theta)));
    const y = 7.75 + 1.65 * Math.sin(v) * fold + 0.13 * Math.sin(theta * 7 + v * 3);
    const z = 1.68 * Math.cos(v) * Math.sin(theta) * fold;
    const accentBlend = 0.42 + 0.28 * (0.5 + 0.5 * Math.sin(theta * 11 + v * 5));
    const accentWeight = 0.54 + 0.30 * rand();
    const size = lerp(1.55, 2.55, rand());

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cMedullaDark,
      cMedullaMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.medulla,
      accentWeight,
    );
  }

  // 1c. Secondary cortical surface points, posterior cerebellar folia and bridge.
  for (let i = 0; i < medullaSporeCount; i++) {
    let x: number; let y: number; let z: number; let accentBlend: number; let accentWeight: number; let size: number;
    if (rand() < 0.79) {
      const side = rand() < 0.5 ? -1 : 1;
      const theta = rand() * TWO_PI;
      const v = (rand() - 0.5) * Math.PI * 0.94;
      const fold = 1 + 0.07 * Math.sin(theta * 12 + v * 6) + 0.035 * Math.sin(theta * 21 - v * 9);
      x = side * (0.145 + 1.56 * Math.cos(v) * Math.max(0.04, Math.cos(theta)) * fold);
      y = 7.72 + 1.62 * Math.sin(v) * fold;
      z = 1.66 * Math.cos(v) * Math.sin(theta) * fold;
      accentBlend = 0.28 + 0.34 * rand(); accentWeight = 0.58 + 0.35 * rand(); size = lerp(2.0, 3.5, rand());
    } else {
      const side = rand() < 0.5 ? -1 : 1;
      const theta = rand() * TWO_PI;
      const row = rand();
      x = side * (0.25 + rand() * 0.82);
      y = 6.35 + (rand() - 0.5) * 0.75;
      z = -0.45 - row * 0.84;
      y += 0.08 * Math.sin(theta * 15);
      accentBlend = 0.34 + 0.3 * rand(); accentWeight = 0.55 + 0.32 * rand(); size = lerp(1.7, 3.0, rand());
    }

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cMedullaDark,
      cMedullaMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.medulla,
      accentWeight,
    );
  }

  // ---------------------------------------------------------------------------
  // 2. Central Spinal Column (zone = 2, ~27%)
  // ---------------------------------------------------------------------------
  const vertebraCount = 18;
  const colYMin = -2.55;
  const colYMax = 4.25;

  const canalCount = Math.floor(columnCount * 0.35);
  const discCount = Math.floor(columnCount * 0.42);
  const processCount = columnCount - canalCount - discCount;

  const vertebraRadiusAtY = (y: number): number => {
    // Taper from wider lumbar/lower thoracic toward cervical
    const u = clamp((colYMax - y) / (colYMax - colYMin), 0, 1);
    return lerp(0.36, 0.62, Math.pow(u, 0.8));
  };

  // 2a. Dense central spinal canal
  for (let i = 0; i < canalCount; i++) {
    const y = lerp(-2.6, 4.3, rand());
    const cz = spineCenterZ(y);
    // Tapering canal radius from cervical/thoracic down into lumbar cone
    const canalR = y < -1.6 ? lerp(0.22, 0.14, clamp((-1.6 - y) / 1.0, 0, 1)) : 0.22 + 0.04 * Math.sin(y * 0.6);
    const angle = rand() * TWO_PI;
    const radial = rand() < 0.65 ? 0.55 + 0.45 * rand() : Math.sqrt(rand()) * 0.6;

    const x = Math.cos(angle) * canalR * radial;
    const z = cz + Math.sin(angle) * canalR * 0.85 * radial;

    const accentBlend = lerp(0.12, 0.42, radial);
    const accentWeight = lerp(0.25, 0.56, radial);
    const size = lerp(1.4, 2.25, rand());

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cThoracicDark,
      cThoracicMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.thoracic,
      accentWeight,
    );
  }

  // 2b. 18 distinct vertebral body rings / discs
  for (let i = 0; i < discCount; i++) {
    const vIdx = i % vertebraCount;
    const vt = vIdx / (vertebraCount - 1);
    const vy = lerp(colYMin + 0.14, colYMax - 0.14, vt);
    const cz = spineCenterZ(vy);
    const vr = vertebraRadiusAtY(vy);

    const discThickness = 0.105;
    const dy = (rand() - 0.5) * 2.0 * discThickness;
    const angle = rand() * TWO_PI;
    // Concentrate dots along outer cortical ring + top/bottom endplate rims
    const isRim = rand() < 0.72;
    const radial = isRim ? lerp(0.76, 1.02, rand()) : lerp(0.28, 0.82, Math.sqrt(rand()));

    const x = Math.cos(angle) * vr * radial;
    // Anterior vertebral body protrudes slightly forward in +Z
    const z = cz + 0.10 + Math.sin(angle) * vr * 0.78 * radial;
    const y = vy + dy;

    const accentBlend = lerp(0.24, 0.68, radial);
    const accentWeight = lerp(0.32, 0.76, radial);
    const size = lerp(1.48, 2.52, rand() * 0.7 + (isRim ? 0.3 : 0));

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cThoracicDark,
      cThoracicMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.thoracic,
      accentWeight,
    );
  }

  // 2c. Spinous & transverse process flares
  for (let i = 0; i < processCount; i++) {
    const vIdx = i % vertebraCount;
    const vt = vIdx / (vertebraCount - 1);
    const vy = lerp(colYMin + 0.14, colYMax - 0.14, vt);
    const cz = spineCenterZ(vy);
    const vr = vertebraRadiusAtY(vy);

    const kind = rand();
    let x = 0;
    let y = vy;
    let z = cz;
    let reachT = 0;

    if (kind < 0.64) {
      // Bilateral transverse processes
      const side = rand() < 0.5 ? -1 : 1;
      reachT = rand();
      const span = vr * 0.75 + reachT * lerp(0.42, 0.62, 1.0 - Math.abs(vt - 0.5));
      x = side * span + gaussian(rand) * 0.03;
      y = vy - reachT * 0.07 + gaussian(rand) * 0.032;
      z = cz - 0.18 - reachT * 0.20 + gaussian(rand) * 0.035;
    } else {
      // Posterior spinous process
      reachT = rand();
      x = gaussian(rand) * lerp(0.06, 0.025, reachT);
      y = vy - reachT * 0.22 + gaussian(rand) * 0.03;
      z = cz - vr * 0.7 - reachT * 0.56 + gaussian(rand) * 0.03;
    }

    const accentBlend = lerp(0.32, 0.78, reachT);
    const accentWeight = lerp(0.42, 0.85, reachT);
    const size = lerp(1.65, 2.85, reachT * 0.65 + rand() * 0.35);

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cThoracicDark,
      cThoracicMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.thoracic,
      accentWeight,
    );
  }

  // ---------------------------------------------------------------------------
  // 3. Thoracic Ribcage Filaments (zone = 2, ~26%)
  // ---------------------------------------------------------------------------
  const ribPairCount = 11;
  const primaryRibCount = Math.floor(ribsCount * 0.82);
  const intercostalCount = ribsCount - primaryRibCount;

  const evalRibPoint = (
    pairIdx: number,
    side: number,
    arcT: number,
  ): [number, number, number] => {
    const pairNorm = pairIdx / (ribPairCount - 1); // 0 = top rib (T1), 1 = bottom rib (T11)
    const yOrigin = lerp(2.95, -1.65, pairNorm);
    const cz = spineCenterZ(yOrigin);

    // Barrel-chest profile peaking around ribs 4..8
    const cageBell = Math.sin(lerp(0.32, Math.PI - 0.42, pairNorm));
    const rx = lerp(1.48, 2.98, cageBell);
    const rz = lerp(0.92, 1.56, cageBell);

    // Cubic Bezier rib arc:
    // P0 emerges cleanly from vertebral transverse process (x=0.28, z=cz-0.18)
    const x0 = 0.28;
    const z0 = cz - 0.18;

    // P1 bows posteriorly-laterally into the paravertebral gutter
    const x1 = rx * 0.85;
    const z1 = cz - rz * 1.15;

    // P2 sweeps wide laterally and curves anteriorly
    const x2 = rx * 1.62;
    const z2 = cz + rz * 0.78;

    // P3 terminates anteriorly near sternum (upper/mid) or open costal arch (lower ribs 9-11)
    let x3 = lerp(0.34, 0.56, pairNorm);
    let z3 = cz + rz * 1.06;
    if (pairIdx >= 8) {
      const openFrac = (pairIdx - 7) / 3;
      x3 = lerp(0.76, 1.68, openFrac);
      z3 = cz + lerp(rz * 0.92, rz * 0.36, openFrac);
    }

    const omt = 1.0 - arcT;
    const omt2 = omt * omt;
    const t2 = arcT * arcT;
    const b0 = omt2 * omt;
    const b1 = 3.0 * omt2 * arcT;
    const b2 = 3.0 * omt * t2;
    const b3 = t2 * arcT;

    const x = side * clamp(b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3, 0, 3.02);
    const z = clamp(b0 * z0 + b1 * z1 + b2 * z2 + b3 * z3, -1.78, 1.78);

    // Ribs slope downward from posterior spine toward anterior costal margin
    const ySlope = -arcT * lerp(0.32, 0.68, pairNorm) - Math.sin(arcT * Math.PI) * 0.12;
    const y = yOrigin + ySlope;

    return [x, y, z];
  };

  // 3a. 11 bilateral pairs of curved 3D rib-arc dot strands
  for (let i = 0; i < primaryRibCount; i++) {
    const pairIdx = i % ribPairCount;
    const side = (Math.floor(i / ribPairCount) & 1) === 0 ? -1 : 1;
    const arcT = rand();
    const [bx, by, bz] = evalRibPoint(pairIdx, side, arcT);

    // Tight multi-strand bundle thickness tapering cleanly at anterior tip
    const thickness = lerp(0.055, 0.025, arcT);
    const x = clamp(bx + gaussian(rand) * thickness, -3.05, 3.05);
    const y = clamp(by + gaussian(rand) * thickness * 0.9, -2.5, 3.3);
    const z = clamp(bz + gaussian(rand) * thickness, -1.8, 1.8);

    const accentBlend = lerp(0.28, 0.78, 0.35 + 0.65 * Math.sin(arcT * Math.PI * 0.85));
    const accentWeight = lerp(0.35, 0.85, arcT * 0.75 + rand() * 0.25);
    const size = lerp(1.48, 2.75, arcT * 0.45 + rand() * 0.55);

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cThoracicDark,
      cThoracicMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.thoracic,
      accentWeight,
    );
  }

  // 3b. Subtle intercostal filament dots bridging adjacent ribs
  for (let i = 0; i < intercostalCount; i++) {
    const pairIdx = i % (ribPairCount - 1);
    const side = rand() < 0.5 ? -1 : 1;
    const arcA = lerp(0.18, 0.84, rand());
    const arcB = clamp(arcA + (rand() - 0.5) * 0.14, 0.12, 0.92);
    const blend = rand();

    const [ax, ay, az] = evalRibPoint(pairIdx, side, arcA);
    const [bx, by, bz] = evalRibPoint(pairIdx + 1, side, arcB);

    const x = clamp(lerp(ax, bx, blend) + gaussian(rand) * 0.04, -3.05, 3.05);
    const y = clamp(lerp(ay, by, blend) + gaussian(rand) * 0.03, -2.5, 3.3);
    const z = clamp(lerp(az, bz, blend) + gaussian(rand) * 0.04, -1.8, 1.8);

    const accentBlend = lerp(0.4, 0.82, rand());
    const accentWeight = lerp(0.45, 0.85, rand());
    const size = lerp(1.4, 2.25, rand());

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cThoracicDark,
      cThoracicMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.thoracic,
      accentWeight,
    );
  }

  // ---------------------------------------------------------------------------
  // 4. Lumbar & Cauda Equina Roots (zone = 3, ~24%)
  // ---------------------------------------------------------------------------
  const rootCount = 30;
  const roots: RootDescriptor[] = [];
  for (let i = 0; i < rootCount; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const rank = Math.floor(i / 2) / (rootCount / 2 - 1); // 0..1 inner to outer
    const depthAngle = (rand() - 0.5) * Math.PI * 0.82; // front-back angular spread

    const y0 = lerp(-2.35, -3.15, rand());
    const r0 = 0.05 + rand() * 0.16;
    const x0 = side * r0 * (0.6 + 0.4 * Math.cos(depthAngle));
    const z0 = spineCenterZ(y0) + Math.sin(depthAngle) * r0 * 0.8;

    const lateralFan = lerp(1.68, 2.8, Math.pow(rank, 0.82)) + (rand() - 0.5) * 0.12;
    const x1 = clamp(side * lateralFan, -3.22, 3.22);
    const z1 = clamp(spineCenterZ(-3.2) + Math.sin(depthAngle) * lerp(0.45, 1.72, rank * 0.7 + 0.3), -1.78, 1.78);
    // Sciatic tract fans into the separated thigh and calf silhouettes.
    const y1 = clamp(lerp(-14.85, -8.5, rank * 0.78 + rand() * 0.22), -14.95, -4.8);

    roots.push({
      x0,
      y0,
      z0,
      x1,
      y1,
      z1,
      waveFreq: 1.4 + rand() * 1.8,
      waveAmpX: 0.10 + rand() * 0.24,
      waveAmpZ: 0.08 + rand() * 0.20,
      wavePhase: rand() * TWO_PI,
      clusterRadius: 0.12 + rand() * 0.16,
    });
  }

  const coneCount = Math.floor(caudaCount * 0.22);
  const filamentCount = Math.floor(caudaCount * 0.60);
  const rootClusterCount = caudaCount - coneCount - filamentCount;

  // 4a. Tapered lower spinal cone (y: -1.8..-3.2)
  for (let i = 0; i < coneCount; i++) {
    const t = rand();
    const y = lerp(-1.8, -3.2, t);
    const cz = spineCenterZ(y);
    const coneR = lerp(0.36, 0.11, Math.pow(t, 0.85));
    const angle = rand() * TWO_PI;
    const radial = Math.pow(rand(), 0.48);

    const x = Math.cos(angle) * coneR * radial;
    const z = cz + Math.sin(angle) * coneR * 0.84 * radial;

    const accentBlend = lerp(0.20, 0.62, t * 0.6 + radial * 0.4);
    const accentWeight = lerp(0.35, 0.72, t * 0.5 + radial * 0.5);
    const size = lerp(1.45, 2.38, rand());

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cCaudaDark,
      cCaudaMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.cauda_equina,
      accentWeight,
    );
  }

  // 4b. Bilateral nerve tracts plus long contour bands for thighs, knees and calves.
  for (let i = 0; i < filamentCount; i++) {
    const root = roots[i % rootCount];
    const t = Math.pow(rand(), 0.92);
    if ((i & 1) === 1) {
      const side = (i % 4) < 2 ? -1 : 1;
      const y = lerp(-3.15, -14.75, t);
      const legT = clamp((-y - 3.0) / 11.8, 0, 1);
      const kneeBlend = smoothstep(0.38, 0.62, legT);
      const thighT = smoothstep(0.02, 0.5, legT);
      const calfT = smoothstep(0.5, 1, legT);
      const centerX = side * (1.28 - 0.38 * smoothstep(0.12, 0.52, legT) + 0.08 * smoothstep(0.7, 1, legT));
      const thighRx = lerp(0.88, 0.54, thighT);
      const calfRx = lerp(0.56, 0.3, calfT) + 0.1 * Math.exp(-Math.pow((y + 10.8) / 1.25, 2));
      const radiusX = lerp(thighRx, calfRx, kneeBlend);
      const radiusZ = lerp(lerp(0.88, 0.58, thighT), lerp(0.6, 0.32, calfT), kneeBlend);
      const angle = rand() * TWO_PI;
      const x = centerX + Math.cos(angle) * radiusX;
      const z = Math.sin(angle) * radiusZ + (angle > 0 && angle < Math.PI ? 0.16 : -0.10);
      const tone = legT < 0.22 ? 0.65 : 0.16;
      writePoint(ctx, x, y, z, pickCoreColor(), cCaudaDark, cCaudaMid,
        tone, rand(), lerp(1.55, 2.65, rand()), rand() * TWO_PI,
        ZONE_INDEX.cauda_equina, lerp(0.42, 0.86, rand()));
      continue;
    }
    // Ease outward laterally with a graceful bell-shaped splay
    const splayT = t * t * (3.0 - 2.0 * t);
    const waveEnvelope = Math.sin(t * Math.PI);

    const bx = lerp(root.x0, root.x1, splayT) + Math.sin(t * TWO_PI * root.waveFreq + root.wavePhase) * root.waveAmpX * waveEnvelope;
    const by = lerp(root.y0, root.y1, t);
    const bz = lerp(root.z0, root.z1, splayT) + Math.cos(t * TWO_PI * root.waveFreq * 0.85 + root.wavePhase) * root.waveAmpZ * waveEnvelope;

    const jitter = lerp(0.04, 0.025, t);
    const x = clamp(bx + gaussian(rand) * jitter, -3.3, 3.3);
    const y = clamp(by + gaussian(rand) * jitter * 0.7, SPINE_BOUNDS.minY, -2.2);
    const z = clamp(bz + gaussian(rand) * jitter, -1.9, 1.9);

    const accentBlend = lerp(0.28, 0.80, t);
    const accentWeight = lerp(0.42, 0.88, t);
    const size = lerp(1.48, 2.75, t * 0.55 + rand() * 0.45);

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cCaudaDark,
      cCaudaMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.cauda_equina,
      accentWeight,
    );
  }

  // 4c. Subtle terminal dot clusters at the nerve-root tips
  for (let i = 0; i < rootClusterCount; i++) {
    const root = roots[i % rootCount];
    const theta = rand() * TWO_PI;
    const cosPhi = rand() * 2.0 - 1.0;
    const sinPhi = Math.sqrt(Math.max(0, 1.0 - cosPhi * cosPhi));
    const shell = Math.cbrt(rand());
    const r = root.clusterRadius * shell;

    const x = clamp(root.x1 + r * sinPhi * Math.cos(theta), -3.3, 3.3);
    const y = clamp(root.y1 + r * cosPhi * 1.15, SPINE_BOUNDS.minY, -4.4);
    const z = clamp(root.z1 + r * sinPhi * Math.sin(theta) * 0.85, -1.9, 1.9);

    const accentBlend = lerp(0.35, 0.86, shell);
    const accentWeight = lerp(0.55, 0.92, shell);
    const size = lerp(2.4, 4.2, shell * 0.55 + rand() * 0.45);

    writePoint(
      ctx,
      x,
      y,
      z,
      pickCoreColor(),
      cCaudaDark,
      cCaudaMid,
      accentBlend,
      rand(),
      size,
      rand() * TWO_PI,
      ZONE_INDEX.cauda_equina,
      accentWeight,
    );
  }

  return {
    count,
    positions: ctx.positions,
    colors: ctx.colors,
    sizes: ctx.sizes,
    phases: ctx.phases,
    zones: ctx.zones,
    accentWeights: ctx.accentWeights,
  };
}
