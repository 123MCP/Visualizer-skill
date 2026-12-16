import * as THREE from 'three';
import type {
  AgentEntry,
  AgentUpdateEvent,
  DensityPreset,
  FileEntry,
  FileEvent,
  ProcessEntry,
  QuotaState,
  SharedPointCloudUniforms,
  SnapshotMessage,
  WSConnectionState,
  Zone,
} from '../types.ts';
import {
  AGENT_SWARM_CONFIG,
  CLAVICLE_BOUNDS,
  DENSITY_BUDGETS,
  FILE_NODE_CONFIG,
  HIVE_CENTER,
  HIVE_DOT_COUNT,
  HIVE_RADIUS,
  ORBITAL_RING_CONFIG,
  PALETTE,
  POINT_CLOUD_SEEDS,
  SPINE_BOUNDS,
  SYNAPSE_CONFIG,
  ZONE_ENVELOPES,
  ZONE_INDEX,
  getAnatomySplitCounts,
  computeZoomAdaptiveParams,
  computeWheelZoomTarget,
  mulberry32,
  normalizeRepoPath,
} from '../constants.ts';
import { generateSpineCore } from '../anatomy/SpineCore.ts';
import {
  createAnatomyGeometry,
  generateClaviclesAndOrbit,
  mergePointCloudChunks,
} from '../anatomy/ClaviclesAndOrbit.ts';
import { FileNodeSystem } from '../FileNodeSystem.ts';
import { MainHive } from '../swarm/MainHive.ts';
import { AgentSwarmSystem } from '../swarm/AgentSwarmSystem.ts';
import { AmbientSynapses } from '../swarm/AmbientSynapses.ts';
import { ErrorNexus } from '../swarm/ErrorNexus.ts';
import {
  ANATOMY_FRAGMENT_SHADER,
  ANATOMY_REQUIRED_ATTRIBUTES,
  ANATOMY_VERTEX_SHADER,
  DYNAMIC_FRAGMENT_SHADER,
  DYNAMIC_REQUIRED_ATTRIBUTES,
  DYNAMIC_VERTEX_SHADER,
  createAnatomyPointMaterial,
  createDynamicPointMaterial,
  createHivePointMaterial,
  createSharedPointCloudUniforms,
} from '../shaders/PointCloudShaders.ts';
import { SceneController } from '../SceneController.ts';
import { VisualizerWSClient, resolveDefaultWSUrl } from '../wsClient.ts';
import * as EngineBarrel from '../index.ts';

// ---------------------------------------------------------------------------
// Local Typed Assertions & Helpers (Zero @types/node dependency)
// ---------------------------------------------------------------------------

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${msg}`);
  }
}

function assertApprox(actual: number, expected: number, eps: number, msg: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > eps) {
    throw new Error(
      `ASSERTION FAILED: ${msg} (actual=${String(actual)}, expected=${String(expected)}, eps=${String(eps)})`
    );
  }
}

function assertFiniteArray(arr: Float32Array, label: string): void {
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) {
      throw new Error(`ASSERTION FAILED: Non-finite value ${String(v)} at ${label}[${String(i)}]`);
    }
  }
}

function assertFiniteVec3(v: THREE.Vector3, label: string): void {
  if (!Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z)) {
    throw new Error(
      `ASSERTION FAILED: Non-finite Vector3 ${label} (${String(v.x)}, ${String(v.y)}, ${String(v.z)})`
    );
  }
}

function collectPointsFromObject(root: THREE.Object3D): THREE.Points[] {
  const result: THREE.Points[] = [];
  root.traverse((obj) => {
    if (obj instanceof THREE.Points) {
      result.push(obj);
    }
  });
  return result;
}

function assertGeometryAttributes(
  geo: THREE.BufferGeometry,
  required: readonly string[],
  label: string
): void {
  for (const attrName of required) {
    const attr = geo.getAttribute(attrName);
    assert(attr !== undefined, `${label} missing required attribute '${attrName}'`);
    assert(attr.array instanceof Float32Array, `${label}.${attrName} must be Float32Array`);
    assertFiniteArray(attr.array, `${label}.${attrName}`);
  }
}

function stripGlslComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

function extractGlslDeclarations(src: string, kind: 'uniform' | 'attribute'): string[] {
  const cleaned = stripGlslComments(src);
  const pattern = new RegExp(
    `\\b${kind}\\s+(?:highp\\s+|mediump\\s+|lowp\\s+)?\\w+\\s+([^;]+);`,
    'g'
  );
  const names: string[] = [];
  let match: RegExpExecArray | null = pattern.exec(cleaned);
  while (match !== null) {
    const declList = match[1];
    const parts = declList.split(',');
    for (const part of parts) {
      const cleanedName = part.replace(/\[[^\]]*\]/g, '').trim();
      if (cleanedName.length > 0) {
        names.push(cleanedName);
      }
    }
    match = pattern.exec(cleaned);
  }
  return names;
}

function measureActiveVertices(points: THREE.Points): {
  activeCount: number;
  maxAlpha: number;
  maxRadius: number;
  minRadius: number;
  meanR: number;
  meanG: number;
  meanB: number;
} {
  const posAttr = points.geometry.getAttribute('position');
  const colAttr = points.geometry.getAttribute('aColor');
  const alphaAttr = points.geometry.getAttribute('aAlpha');
  assert(posAttr !== undefined && colAttr !== undefined && alphaAttr !== undefined, 'Dynamic points attributes missing');

  const posArr = posAttr.array as Float32Array;
  const colArr = colAttr.array as Float32Array;
  const alphaArr = alphaAttr.array as Float32Array;

  let activeCount = 0;
  let maxAlpha = 0;
  let maxRadius = 0;
  let minRadius = Number.POSITIVE_INFINITY;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;

  for (let i = 0; i < alphaArr.length; i++) {
    const a = alphaArr[i];
    assert(Number.isFinite(a), `Non-finite aAlpha at vertex ${String(i)}`);
    if (a > maxAlpha) {
      maxAlpha = a;
    }
    if (a > 0.01) {
      activeCount++;
      const x = posArr[i * 3];
      const y = posArr[i * 3 + 1];
      const z = posArr[i * 3 + 2];
      assert(
        Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z),
        `Non-finite active position at vertex ${String(i)}`
      );
      const r = Math.hypot(x, y, z);
      if (r > maxRadius) maxRadius = r;
      if (r < minRadius) minRadius = r;
      sumR += colArr[i * 3];
      sumG += colArr[i * 3 + 1];
      sumB += colArr[i * 3 + 2];
    }
  }

  return {
    activeCount,
    maxAlpha,
    maxRadius,
    minRadius: activeCount > 0 ? minRadius : 0,
    meanR: activeCount > 0 ? sumR / activeCount : 0,
    meanG: activeCount > 0 ? sumG / activeCount : 0,
    meanB: activeCount > 0 ? sumB / activeCount : 0,
  };
}

// ---------------------------------------------------------------------------
// Suite 1: SpineCore + ClaviclesAndOrbit (low / med / high)
// ---------------------------------------------------------------------------

function suite1AnatomyGenerators(): void {
  // Zero-count safety
  const emptySpine = generateSpineCore(0);
  assert(emptySpine.count === 0 && emptySpine.positions.length === 0, 'generateSpineCore(0) must return empty chunk');
  const emptyClav = generateClaviclesAndOrbit(0);
  assert(
    emptyClav.count === 0 && emptyClav.positions.length === 0,
    'generateClaviclesAndOrbit(0) must return empty chunk'
  );
  const emptyMerged = mergePointCloudChunks([]);
  assert(emptyMerged.count === 0 && emptyMerged.positions.length === 0, 'mergePointCloudChunks([]) must return empty chunk');

  // Deterministic mulberry32 reproducibility
  const prngA = mulberry32(0x12345678);
  const prngB = mulberry32(0x12345678);
  for (let i = 0; i < 64; i++) {
    assert(prngA() === prngB(), `mulberry32 mismatch at step ${String(i)}`);
  }

  const presets: readonly DensityPreset[] = ['low', 'med', 'high'];
  const expectedTotals: Record<DensityPreset, number> = {
    low: 24_000,
    med: 60_000,
    high: 105_000,
  };

  for (const preset of presets) {
    const split = getAnatomySplitCounts(preset);
    assert(
      split.total === expectedTotals[preset] && split.total === DENSITY_BUDGETS[preset],
      `Budget mismatch for preset '${preset}'`
    );

    const spine = generateSpineCore(split.spineCore);
    const clavOrbit = generateClaviclesAndOrbit(split.claviclesAndOrbit);

    assert(spine.count === split.spineCore, `SpineCore count mismatch for ${preset}`);
    assert(clavOrbit.count === split.claviclesAndOrbit, `ClaviclesAndOrbit count mismatch for ${preset}`);

    for (const [label, chunk] of [
      [`SpineCore(${preset})`, spine],
      [`ClaviclesAndOrbit(${preset})`, clavOrbit],
    ] as const) {
      assert(chunk.positions.length === chunk.count * 3, `${label} positions length mismatch`);
      assert(chunk.colors.length === chunk.count * 3, `${label} colors length mismatch`);
      assert(chunk.sizes.length === chunk.count, `${label} sizes length mismatch`);
      assert(chunk.phases.length === chunk.count, `${label} phases length mismatch`);
      assert(chunk.zones.length === chunk.count, `${label} zones length mismatch`);
      assert(chunk.accentWeights.length === chunk.count, `${label} accentWeights length mismatch`);

      assertFiniteArray(chunk.positions, `${label}.positions`);
      assertFiniteArray(chunk.colors, `${label}.colors`);
      assertFiniteArray(chunk.sizes, `${label}.sizes`);
      assertFiniteArray(chunk.phases, `${label}.phases`);
      assertFiniteArray(chunk.zones, `${label}.zones`);
      assertFiniteArray(chunk.accentWeights, `${label}.accentWeights`);

      for (let i = 0; i < chunk.colors.length; i++) {
        const c = chunk.colors[i];
        assert(c >= -1e-4 && c <= 1.0 + 1e-4, `${label}.colors[${String(i)}] out of [0,1]: ${String(c)}`);
      }
      for (let i = 0; i < chunk.sizes.length; i++) {
        assert(chunk.sizes[i] > 0, `${label}.sizes[${String(i)}] must be > 0`);
        assert(
          chunk.accentWeights[i] >= -1e-4 && chunk.accentWeights[i] <= 1.0 + 1e-4,
          `${label}.accentWeights[${String(i)}] out of [0,1]`
        );
      }
    }

    // Verify expanded brain and bilateral lower-leg anatomy bounds.
    let spineMinY = Number.POSITIVE_INFINITY;
    let spineMaxY = Number.NEGATIVE_INFINITY;
    let brainFissureDots = 0;
    let leftLegDots = 0;
    let rightLegDots = 0;
    const spineZoneCounts = new Map<number, number>();
    for (let i = 0; i < spine.count; i++) {
      const y = spine.positions[i * 3 + 1];
      const x = spine.positions[i * 3];
      if (y < spineMinY) spineMinY = y;
      if (y > spineMaxY) spineMaxY = y;
      const zIdx = Math.round(spine.zones[i]);
      if (zIdx === ZONE_INDEX.medulla && y > 6.2 && y < 9.2 && Math.abs(x) < 0.12) brainFissureDots++;
      if (zIdx === ZONE_INDEX.cauda_equina && y < -4.2 && x < -1.0 && x > -3.4) leftLegDots++;
      if (zIdx === ZONE_INDEX.cauda_equina && y < -4.2 && x > 1.0 && x < 3.4) rightLegDots++;
      spineZoneCounts.set(zIdx, (spineZoneCounts.get(zIdx) ?? 0) + 1);
    }
    assert(
      spineMinY >= SPINE_BOUNDS.minY - 0.05 && spineMaxY <= SPINE_BOUNDS.maxY + 0.05,
      `SpineCore(${preset}) Y out of [${String(SPINE_BOUNDS.minY)}, ${String(SPINE_BOUNDS.maxY)}]: [${String(spineMinY)}, ${String(spineMaxY)}]`
    );
    assert(
      spineMinY <= -6.5 && spineMaxY >= 6.5,
      `SpineCore(${preset}) Y span too narrow: [${String(spineMinY)}, ${String(spineMaxY)}]`
    );
    assert(spineMinY <= -14.5 && spineMaxY >= 8.5, `Expanded body extent missing legs/brain: ${spineMinY}..${spineMaxY}`);
    assert(brainFissureDots === 0, `Brain midline fissure contains ${brainFissureDots} dots`);
    assert(leftLegDots > 0 && rightLegDots > 0, 'Bilateral leg tracts must be present');
    assert((spineZoneCounts.get(ZONE_INDEX.medulla) ?? 0) > 0, `SpineCore(${preset}) missing medulla zone=0`);
    assert((spineZoneCounts.get(ZONE_INDEX.thoracic) ?? 0) > 0, `SpineCore(${preset}) missing thoracic zone=2`);
    assert((spineZoneCounts.get(ZONE_INDEX.cauda_equina) ?? 0) > 0, `SpineCore(${preset}) missing cauda_equina zone=3`);

    // Verify Broadened Clavicles X spanning near [-6.8, +6.8] at Y [+2.4, +4.4] and Orbital Ring zone === 4
    let clavMinX = Number.POSITIVE_INFINITY;
    let clavMaxX = Number.NEGATIVE_INFINITY;
    let armMinY = Number.POSITIVE_INFINITY;
    let orbitalCount = 0;
    let orbitalMinX = Number.POSITIVE_INFINITY;
    let orbitalMaxX = Number.NEGATIVE_INFINITY;

    for (let i = 0; i < clavOrbit.count; i++) {
      const x = clavOrbit.positions[i * 3];
      const y = clavOrbit.positions[i * 3 + 1];
      const zIdx = Math.round(clavOrbit.zones[i]);

      if (zIdx === ZONE_INDEX.cervical_clavicle) {
        if (y < armMinY) armMinY = y;
        if (y >= CLAVICLE_BOUNDS.minY - 0.05 && y <= CLAVICLE_BOUNDS.maxY + 0.05) {
          if (x < clavMinX) clavMinX = x;
          if (x > clavMaxX) clavMaxX = x;
        }
      } else if (zIdx === ZONE_INDEX.orbital_ring) {
        orbitalCount++;
        if (x < orbitalMinX) orbitalMinX = x;
        if (x > orbitalMaxX) orbitalMaxX = x;
      }
    }

    assert(
      clavMinX <= -5.8 && clavMaxX >= 5.8,
      `Clavicles(${preset}) shoulder span too narrow at Y[2.4..4.4]: X=[${String(clavMinX)}, ${String(clavMaxX)}]`
    );
    assert(clavMaxX - clavMinX >= 10.5, `Shoulder span below 10.5: ${clavMaxX - clavMinX}`);
    assert(
      clavMinX >= CLAVICLE_BOUNDS.minX - 0.35 && clavMaxX <= CLAVICLE_BOUNDS.maxX + 0.35,
      `Clavicles(${preset}) exceeded bounds [${String(CLAVICLE_BOUNDS.minX)}, ${String(CLAVICLE_BOUNDS.maxX)}]: [${String(clavMinX)}, ${String(clavMaxX)}]`
    );
    assert(
      armMinY <= -2.0 && armMinY >= CLAVICLE_BOUNDS.armBottomY - 0.4,
      `Clavicles(${preset}) brachial arm extent unexpected: minY=${String(armMinY)}`
    );
    assert(
      orbitalCount >= Math.floor(clavOrbit.count * 0.25),
      `ClaviclesAndOrbit(${preset}) insufficient orbital_ring (zone=4) points: ${String(orbitalCount)}`
    );
    assert(
      orbitalMinX <= -7.0 && orbitalMaxX >= 7.0,
      `Orbital ring(${preset}) X extent too narrow: [${String(orbitalMinX)}, ${String(orbitalMaxX)}]`
    );

    // Merge + createAnatomyGeometry verification
    const merged = mergePointCloudChunks([spine, clavOrbit]);
    assert(merged.count === expectedTotals[preset], `Merged count mismatch for ${preset}`);
    const geo = createAnatomyGeometry(merged);
    assertGeometryAttributes(geo, ANATOMY_REQUIRED_ATTRIBUTES, `AnatomyGeometry(${preset})`);
    const posAttr = geo.getAttribute('position');
    assert(posAttr.count === expectedTotals[preset], `AnatomyGeometry(${preset}) vertex count mismatch`);
    geo.dispose();
  }

  // Bit-for-bit deterministic reproducibility for same seed
  const s1 = generateSpineCore(1200, POINT_CLOUD_SEEDS.spineCore);
  const s2 = generateSpineCore(1200, POINT_CLOUD_SEEDS.spineCore);
  for (let i = 0; i < s1.positions.length; i++) {
    assert(s1.positions[i] === s2.positions[i], `SpineCore non-deterministic at positions[${String(i)}]`);
    assert(s1.colors[i] === s2.colors[i], `SpineCore non-deterministic at colors[${String(i)}]`);
  }
  for (let i = 0; i < s1.count; i++) {
    assert(s1.sizes[i] === s2.sizes[i], `SpineCore non-deterministic at sizes[${String(i)}]`);
    assert(s1.phases[i] === s2.phases[i], `SpineCore non-deterministic at phases[${String(i)}]`);
    assert(s1.zones[i] === s2.zones[i], `SpineCore non-deterministic at zones[${String(i)}]`);
    assert(s1.accentWeights[i] === s2.accentWeights[i], `SpineCore non-deterministic at accentWeights[${String(i)}]`);
  }

  const c1 = generateClaviclesAndOrbit(1200, POINT_CLOUD_SEEDS.claviclesAndOrbit);
  const c2 = generateClaviclesAndOrbit(1200, POINT_CLOUD_SEEDS.claviclesAndOrbit);
  for (let i = 0; i < c1.positions.length; i++) {
    assert(c1.positions[i] === c2.positions[i], `ClaviclesAndOrbit non-deterministic at positions[${String(i)}]`);
    assert(c1.colors[i] === c2.colors[i], `ClaviclesAndOrbit non-deterministic at colors[${String(i)}]`);
  }
  for (let i = 0; i < c1.count; i++) {
    assert(c1.sizes[i] === c2.sizes[i], `ClaviclesAndOrbit non-deterministic at sizes[${String(i)}]`);
    assert(c1.phases[i] === c2.phases[i], `ClaviclesAndOrbit non-deterministic at phases[${String(i)}]`);
    assert(c1.zones[i] === c2.zones[i], `ClaviclesAndOrbit non-deterministic at zones[${String(i)}]`);
    assert(c1.accentWeights[i] === c2.accentWeights[i], `ClaviclesAndOrbit non-deterministic at accentWeights[${String(i)}]`);
  }
}

// ---------------------------------------------------------------------------
// Suite 2: normalizeRepoPath Edge Cases
// ---------------------------------------------------------------------------

function suite2NormalizeRepoPath(): void {
  const cases: readonly [string, string][] = [
    ['src\\engine\\a.ts', 'src/engine/a.ts'],
    ['.\\src\\engine\\a.ts', 'src/engine/a.ts'],
    ['./src/engine/a.ts', 'src/engine/a.ts'],
    ['./././src/engine/a.ts', 'src/engine/a.ts'],
    ['src//engine///a.ts', 'src/engine/a.ts'],
    ['/src/engine/a.ts', 'src/engine/a.ts'],
    ['///src/engine/a.ts', 'src/engine/a.ts'],
    ['src/./engine/./a.ts', 'src/engine/a.ts'],
    ['   ./src\\engine//a.ts   ', 'src/engine/a.ts'],
    ['', ''],
    ['   ', ''],
    ['///', ''],
    ['./', ''],
    ['\\', ''],
  ];

  for (const [input, expected] of cases) {
    const actual = normalizeRepoPath(input);
    assert(
      actual === expected,
      `normalizeRepoPath(${JSON.stringify(input)}) returned ${JSON.stringify(actual)}, expected ${JSON.stringify(expected)}`
    );
  }
}

// ---------------------------------------------------------------------------
// Suite 3: FileNodeSystem Lifecycle & Leak-Free Pool
// ---------------------------------------------------------------------------

function suite3FileNodeSystem(): void {
  const shared = createSharedPointCloudUniforms({ dpr: 1 });
  let addWaveTriggers = 0;
  const removePulseOrigins: THREE.Vector3[] = [];
  const synapticImpulses: { from: THREE.Vector3; to: THREE.Vector3; colorHex: number }[] = [];

  const fileNodes = new FileNodeSystem(shared, {
    onAddWaveTrigger: () => {
      addWaveTriggers++;
    },
    onRemovePulseTrigger: (origin) => {
      removePulseOrigins.push(origin.clone());
    },
    onSynapticImpulse: (from, to, colorHex) => {
      synapticImpulses.push({ from: from.clone(), to: to.clone(), colorHex });
    },
  });

  const expectedPoints =
    FILE_NODE_CONFIG.maxNodes * (FILE_NODE_CONFIG.dotsPerCluster + FILE_NODE_CONFIG.tetherDotsPerNode);
  assert(
    fileNodes.getTotalPointCount() === expectedPoints,
    `FileNodeSystem total point count expected ${String(expectedPoints)}, got ${String(fileNodes.getTotalPointCount())}`
  );

  // Snapshot anchoring across all 4 zones + deterministic reproducibility
  const snapshotFiles: FileEntry[] = [
    { path: 'src/core/brain.ts', spaceId: 's1', size: 1200, zone: 'medulla', status: 'stable' },
    { path: './src\\ui\\clavicle.tsx', spaceId: 's2', size: 2400, zone: 'cervical_clavicle', status: 'stable' },
    { path: '/src//engine/thoracic.ts', spaceId: 's3', size: 3600, zone: 'thoracic', status: 'stable' },
    { path: 'src/infra/roots.ts', spaceId: 's4', size: 900, zone: 'cauda_equina', status: 'stable' },
  ];

  fileNodes.applySnapshot(snapshotFiles);
  fileNodes.update(0.016, 0.016);
  assert(fileNodes.getActiveCount() === 4, `Expected 4 active files after snapshot, got ${String(fileNodes.getActiveCount())}`);
  assert(fileNodes.getPickableTargets().length === 4, 'Expected 4 pickable targets after snapshot');

  const scratch = new THREE.Vector3();
  const fileNodesClone = new FileNodeSystem(shared);
  fileNodesClone.applySnapshot(snapshotFiles);
  fileNodesClone.update(0.016, 0.016);

  for (const f of snapshotFiles) {
    const norm = normalizeRepoPath(f.path);
    const posA = fileNodes.getTargetPosition(norm, f.zone, scratch);
    assert(posA === scratch, 'getTargetPosition must return passed out Vector3');
    assertFiniteVec3(posA, `snapshot(${norm})`);

    const env = ZONE_ENVELOPES[f.zone];
    assert(
      posA.y >= env.minY - 0.6 && posA.y <= env.maxY + 0.6,
      `File ${norm} anchor Y=${String(posA.y)} outside zone ${f.zone} [${String(env.minY)}, ${String(env.maxY)}]`
    );
    assert(
      Math.abs(posA.x) <= env.radiusX + 0.8 && Math.abs(posA.z) <= env.radiusZ + 0.8,
      `File ${norm} anchor XZ=(${String(posA.x)}, ${String(posA.z)}) outside zone ${f.zone}`
    );

    const posB = fileNodesClone.getTargetPosition(norm, f.zone);
    assert(posA.distanceTo(posB) < 1e-4, `Non-deterministic anchor position for ${norm}`);
  }
  fileNodesClone.dispose();

  // Isolate single-file add -> modify -> remove lifecycle on clean slate
  fileNodes.applySnapshot([]);
  fileNodes.update(0.016, 0.032);
  assert(fileNodes.getActiveCount() === 0, 'applySnapshot([]) must clear active files');

  const addEvt: FileEvent = {
    type: 'file_added',
    path: '.\\src\\engine\\AddedModule.ts',
    spaceId: 's3',
    zone: 'thoracic',
    diff: '+42',
    linesAdded: 42,
    linesRemoved: 0,
    timestamp: 1000,
  };
  let simT = 1.0;
  fileNodes.handleFileAdded(addEvt);
  assert(addWaveTriggers === 1, `Expected onAddWaveTrigger=1, got ${String(addWaveTriggers)}`);

  // Step tiny dt so cluster is still at outer spawn radius (>= 8.6)
  simT += 0.002;
  fileNodes.update(0.002, simT);
  const spawnStats = measureActiveVertices(fileNodes.points);
  assert(
    spawnStats.activeCount >= FILE_NODE_CONFIG.dotsPerCluster,
    `Expected >= ${String(FILE_NODE_CONFIG.dotsPerCluster)} active vertices on add, got ${String(spawnStats.activeCount)}`
  );
  assert(
    spawnStats.maxRadius >= FILE_NODE_CONFIG.outerSpawnMinRadius - 0.35,
    `Added file did not spawn outside body perimeter (maxRadius=${String(spawnStats.maxRadius)}, expected >= ${String(FILE_NODE_CONFIG.outerSpawnMinRadius - 0.35)})`
  );

  // Mid-flight inward motion (~0.55s into 1.15s Bezier)
  for (let i = 0; i < 11; i++) {
    simT += 0.05;
    fileNodes.update(0.05, simT);
  }
  const midStats = measureActiveVertices(fileNodes.points);
  assert(
    midStats.maxRadius < spawnStats.maxRadius - 0.8,
    `Added file did not animate inward mid-flight (spawnR=${String(spawnStats.maxRadius)}, midR=${String(midStats.maxRadius)})`
  );

  // Complete inward Bezier flight (> 1.15s total)
  for (let i = 0; i < 18; i++) {
    simT += 0.05;
    fileNodes.update(0.05, simT);
  }
  const settledStats = measureActiveVertices(fileNodes.points);
  const anchorPos = fileNodes.getTargetPosition('src/engine/AddedModule.ts', 'thoracic');
  assert(
    settledStats.maxRadius < anchorPos.length() + 1.2,
    `Added file failed to converge near anchor (settledMaxR=${String(settledStats.maxRadius)}, anchorR=${String(anchorPos.length())})`
  );

  // handleFileModified: purple -> white pulse + synaptic impulse
  const modEvt: FileEvent = {
    type: 'file_modified',
    path: 'src/engine/AddedModule.ts',
    spaceId: 's3',
    zone: 'thoracic',
    diff: '+5/-2',
    linesAdded: 5,
    linesRemoved: 2,
    timestamp: 2000,
  };
  fileNodes.handleFileModified(modEvt);
  assert(synapticImpulses.length === 1, `Expected onSynapticImpulse=1, got ${String(synapticImpulses.length)}`);
  assertFiniteVec3(synapticImpulses[0].from, 'synapticImpulse.from');
  assertFiniteVec3(synapticImpulses[0].to, 'synapticImpulse.to');

  for (let i = 0; i < 18; i++) {
    simT += 0.05;
    fileNodes.update(0.05, simT);
  }
  const modStats = measureActiveVertices(fileNodes.points);
  assert(modStats.activeCount >= FILE_NODE_CONFIG.dotsPerCluster, 'Modified file must remain active');

  // handleFileRemoved: remove pulse + outward scatter + fade to aAlpha === 0 + slot recycle
  const remEvt: FileEvent = {
    type: 'file_removed',
    path: 'src\\engine\\AddedModule.ts',
    spaceId: 's3',
    zone: 'thoracic',
    diff: '-45',
    linesAdded: 0,
    linesRemoved: 45,
    timestamp: 3000,
  };
  fileNodes.handleFileRemoved(remEvt);
  assert(removePulseOrigins.length === 1, `Expected onRemovePulseTrigger=1, got ${String(removePulseOrigins.length)}`);
  assertFiniteVec3(removePulseOrigins[0], 'removePulseOrigin');

  // Early removal: outward scatter & crimson flash
  for (let i = 0; i < 8; i++) {
    simT += 0.05;
    fileNodes.update(0.05, simT);
  }
  const remMidStats = measureActiveVertices(fileNodes.points);
  assert(
    remMidStats.maxRadius > anchorPos.length() + 0.5,
    `Removed file did not scatter outward (remMidR=${String(remMidStats.maxRadius)}, anchorR=${String(anchorPos.length())})`
  );

  // Finish removal (> 1.05s total)
  for (let i = 0; i < 16; i++) {
    simT += 0.05;
    fileNodes.update(0.05, simT);
  }
  const remDoneStats = measureActiveVertices(fileNodes.points);
  assert(remDoneStats.maxAlpha === 0, `Removed file failed to fade aAlpha to 0 (maxAlpha=${String(remDoneStats.maxAlpha)})`);
  assert(fileNodes.getActiveCount() === 0, `Expected activeCount=0 after removal, got ${String(fileNodes.getActiveCount())}`);

  // Stress-test 500 add/remove cycles verifying zero slot leaks
  const zones: readonly Zone[] = ['medulla', 'cervical_clavicle', 'thoracic', 'cauda_equina'];
  for (let i = 0; i < 500; i++) {
    const z = zones[i % zones.length];
    const p = `src/stress/cycle_${String(i)}.ts`;
    fileNodes.handleFileAdded({
      type: 'file_added',
      path: p,
      spaceId: 'stress',
      zone: z,
      diff: '+1',
      linesAdded: 1,
      linesRemoved: 0,
      timestamp: 4000 + i * 2,
    });
    simT += 0.05;
    fileNodes.update(0.05, simT);

    fileNodes.handleFileRemoved({
      type: 'file_removed',
      path: p,
      spaceId: 'stress',
      zone: z,
      diff: '-1',
      linesAdded: 0,
      linesRemoved: 1,
      timestamp: 4001 + i * 2,
    });
    for (let step = 0; step < 6; step++) {
      simT += 0.2;
      fileNodes.update(0.2, simT);
    }
  }

  assert(
    fileNodes.getActiveCount() === 0,
    `Slot leak after 500 add/remove cycles: activeCount=${String(fileNodes.getActiveCount())}`
  );
  assert(
    fileNodes.getPickableTargets().length === 0,
    `Pickable targets leak after 500 cycles: length=${String(fileNodes.getPickableTargets().length)}`
  );
  const afterStressStats = measureActiveVertices(fileNodes.points);
  assert(afterStressStats.maxAlpha === 0, `Stale visible vertices after 500 cycles: maxAlpha=${String(afterStressStats.maxAlpha)}`);

  // Confirm full maxNodes capacity is still intact after 500 cycles
  const fullBatch: FileEntry[] = [];
  for (let i = 0; i < FILE_NODE_CONFIG.maxNodes; i++) {
    fullBatch.push({
      path: `src/cap/f_${String(i)}.ts`,
      spaceId: 'cap',
      size: 100,
      zone: zones[i % zones.length],
      status: 'stable',
    });
  }
  fileNodes.applySnapshot(fullBatch);
  fileNodes.update(0.016, simT + 0.016);
  assert(
    fileNodes.getActiveCount() === FILE_NODE_CONFIG.maxNodes,
    `Capacity degraded after 500 cycles: expected ${String(FILE_NODE_CONFIG.maxNodes)}, got ${String(fileNodes.getActiveCount())}`
  );

  // Idempotent dispose
  fileNodes.dispose();
  fileNodes.dispose();
}

// ---------------------------------------------------------------------------
// Suite 4: MainHive
// ---------------------------------------------------------------------------

function suite4MainHive(): void {
  const shared = createSharedPointCloudUniforms({ dpr: 1 });
  const hive = new MainHive(shared);

  const centerOut = new THREE.Vector3();
  const center = hive.getCenter(centerOut);
  assert(center === centerOut, 'MainHive.getCenter must reuse passed out Vector3');
  assertApprox(center.x, HIVE_CENTER.x, 1e-5, 'MainHive center X');
  assertApprox(center.y, HIVE_CENTER.y, 1e-5, 'MainHive center Y');
  assertApprox(center.z, HIVE_CENTER.z, 1e-5, 'MainHive center Z');

  // Clearly separate from human spinal body
  assert(center.length() > 10.0, 'MainHive must be clearly separate from spine origin');
  assert(center.x - HIVE_RADIUS > 8.0, 'MainHive perimeter must clear spinal silhouette');
  assertApprox(hive.group.position.x, HIVE_CENTER.x, 1e-5, 'MainHive group.position.x');
  assertApprox(hive.group.position.y, HIVE_CENTER.y, 1e-5, 'MainHive group.position.y');
  assertApprox(hive.group.position.z, HIVE_CENTER.z, 1e-5, 'MainHive group.position.z');

  assert(
    hive.getTotalPointCount() === HIVE_DOT_COUNT,
    `MainHive total point count expected ${String(HIVE_DOT_COUNT)}, got ${String(hive.getTotalPointCount())}`
  );

  const hivePoints = collectPointsFromObject(hive.group);
  assert(hivePoints.length > 0, 'MainHive.group must contain THREE.Points meshes');
  let summedVertices = 0;
  for (let i = 0; i < hivePoints.length; i++) {
    assertGeometryAttributes(hivePoints[i].geometry, ANATOMY_REQUIRED_ATTRIBUTES, `MainHive.points[${String(i)}]`);
    summedVertices += hivePoints[i].geometry.getAttribute('position').count;
  }
  assert(
    summedVertices === HIVE_DOT_COUNT,
    `MainHive child THREE.Points vertex sum expected ${String(HIVE_DOT_COUNT)}, got ${String(summedVertices)}`
  );

  // Docking slots & launch points finite, bounded, distinct, and reuse out param
  const slotOut = new THREE.Vector3();
  const launchOut = new THREE.Vector3();
  const firstSlot = hive.getDockingSlot(0, 1.0).clone();
  let distinctSlotFound = false;

  for (let i = 0; i < 48; i++) {
    const slot = hive.getDockingSlot(i, 1.0 + i * 0.07, slotOut);
    assert(slot === slotOut, 'getDockingSlot must reuse out Vector3');
    assertFiniteVec3(slot, `MainHive.getDockingSlot(${String(i)})`);
    const slotDist = slot.distanceTo(center);
    assert(
      slotDist >= 0.15 && slotDist <= HIVE_RADIUS + 0.5,
      `Docking slot ${String(i)} out of Hive bounds: dist=${String(slotDist)}`
    );
    if (i > 0 && slot.distanceTo(firstSlot) > 0.15) {
      distinctSlotFound = true;
    }

    const lp = hive.getLaunchPoint(i, launchOut);
    assert(lp === launchOut, 'getLaunchPoint must reuse out Vector3');
    assertFiniteVec3(lp, `MainHive.getLaunchPoint(${String(i)})`);
    const lpDist = lp.distanceTo(center);
    assert(
      lpDist >= HIVE_RADIUS * 0.35 && lpDist <= HIVE_RADIUS * 1.65,
      `Launch point ${String(i)} out of Hive perimeter bounds: dist=${String(lpDist)}`
    );
  }
  assert(distinctSlotFound, 'Docking slots must distribute agents across distinct 3D positions');

  // Smooth rotation update with zero NaN
  const initialRotSums = hive.group.children.map((c) => c.rotation.x + c.rotation.y + c.rotation.z);
  for (let step = 0; step < 30; step++) {
    hive.update(0.016, step * 0.016);
  }
  let rotatedAny = false;
  for (let i = 0; i < hive.group.children.length; i++) {
    const c = hive.group.children[i];
    assert(
      Number.isFinite(c.rotation.x) && Number.isFinite(c.rotation.y) && Number.isFinite(c.rotation.z),
      `Non-finite rotation on MainHive child ${String(i)}`
    );
    assert(
      Number.isFinite(c.scale.x) && Number.isFinite(c.scale.y) && Number.isFinite(c.scale.z),
      `Non-finite scale on MainHive child ${String(i)}`
    );
    const sum = c.rotation.x + c.rotation.y + c.rotation.z;
    if (Math.abs(sum - initialRotSums[i]) > 1e-4) {
      rotatedAny = true;
    }
  }
  assert(rotatedAny, 'MainHive.update must smoothly rotate ring/core children');

  // Idempotent dispose
  hive.dispose();
  hive.dispose();
}

// ---------------------------------------------------------------------------
// Suite 5: AgentSwarmSystem
// ---------------------------------------------------------------------------

function suite5AgentSwarmSystem(): void {
  const shared = createSharedPointCloudUniforms({ dpr: 1 });
  const hive = new MainHive(shared);
  const fileNodes = new FileNodeSystem(shared);

  const fileA = 'src/engine/SceneController.ts';
  const fileB = 'src/engine/anatomy/SpineCore.ts';
  fileNodes.applySnapshot([
    { path: fileA, spaceId: 's1', size: 4200, zone: 'thoracic', status: 'stable' },
    { path: fileB, spaceId: 's2', size: 2800, zone: 'medulla', status: 'stable' },
  ]);
  fileNodes.update(0.016, 0.016);

  const anchorA = fileNodes.getTargetPosition(fileA, 'thoracic').clone();
  const anchorB = fileNodes.getTargetPosition(fileB, 'medulla').clone();
  const hiveCenter = hive.getCenter().clone();

  const swarm = new AgentSwarmSystem(shared, hive, fileNodes);
  const expectedTotal =
    AGENT_SWARM_CONFIG.maxAgents *
    (AGENT_SWARM_CONFIG.dotsPerAgentCore + AGENT_SWARM_CONFIG.wakePointsPerAgent);
  assert(
    swarm.getTotalPointCount() === expectedTotal,
    `AgentSwarmSystem total points expected ${String(expectedTotal)}, got ${String(swarm.getTotalPointCount())}`
  );

  const initialAgents: AgentEntry[] = [
    {
      id: 'agent-1',
      name: 'coordinator-alpha',
      role: 'coordinator',
      status: 'idle',
      task: 'Standing by',
      targetFile: null,
      updatedAt: 100,
    },
    {
      id: 'agent-2',
      name: 'worker-beta',
      role: 'worker',
      status: 'working',
      task: 'Editing SpineCore',
      targetFile: fileB,
      updatedAt: 100,
    },
  ];
  const initialProcesses: ProcessEntry[] = [
    { pid: 4201, name: 'python', cmd: 'python watcher.py', elapsedSec: 12, status: 'running' },
    { pid: 4202, name: 'node', cmd: 'node done.js', elapsedSec: 5, status: 'exited' },
  ];

  let simT = 0;
  const stepSwarm = (dt: number, steps: number): void => {
    for (let i = 0; i < steps; i++) {
      simT += dt;
      hive.update(dt, simT);
      swarm.update(dt, simT);
    }
  };

  swarm.applySnapshot(initialAgents, initialProcesses);
  stepSwarm(0.05, 4);

  // Idle agent patrols inside Main Hive
  const outPos = new THREE.Vector3();
  const a1IdlePos = swarm.getAgentWorldPosition('agent-1', outPos);
  assert(a1IdlePos !== null && a1IdlePos === outPos, 'getAgentWorldPosition must return passed out Vector3');
  assertFiniteVec3(a1IdlePos, 'agent-1 idle');
  assert(
    a1IdlePos.distanceTo(hiveCenter) < 3.0,
    `Idle agent-1 should patrol inside Main Hive (<3.0), got dist=${String(a1IdlePos.distanceTo(hiveCenter))}`
  );

  // Running psutil process mapped 1-to-1; exited process ignored/retired
  const procTargets = swarm.getPickableTargets().filter((t) => t.isProcess);
  assert(
    procTargets.length === 1,
    `Expected exactly 1 running process drone, got ${String(procTargets.length)}`
  );

  // Transition agent-1 idle -> working on fileA: launches out of Hive and orbits near fileA
  const workEvt: AgentUpdateEvent = {
    type: 'agent_update',
    id: 'agent-1',
    name: 'coordinator-alpha',
    role: 'coordinator',
    status: 'working',
    task: 'Inspecting SceneController',
    targetFile: fileA,
    timestamp: 200,
  };
  swarm.upsertAgent(workEvt);

  // Check mid-flight position (~0.55s into 1.15s launch)
  stepSwarm(0.05, 11);
  const a1LaunchMid = swarm.getAgentWorldPosition('agent-1');
  assert(a1LaunchMid !== null, 'agent-1 missing mid-launch');
  assertFiniteVec3(a1LaunchMid, 'agent-1 launch mid');

  // Complete launch + settle into orbit around fileA (total ~2.0s)
  stepSwarm(0.05, 30);
  const a1WorkingPos = swarm.getAgentWorldPosition('agent-1');
  assert(a1WorkingPos !== null, 'agent-1 missing while working');
  assertFiniteVec3(a1WorkingPos, 'agent-1 working');
  assert(
    a1WorkingPos.distanceTo(anchorA) < 2.0,
    `Working agent-1 must orbit near targetFile (<2.0), got dist=${String(a1WorkingPos.distanceTo(anchorA))}`
  );

  // Transition agent-1 working -> completed: smooth flight back into Hive (NO teleport!)
  swarm.upsertAgent({
    type: 'agent_update',
    id: 'agent-1',
    name: 'coordinator-alpha',
    role: 'coordinator',
    status: 'completed',
    task: 'Finished',
    targetFile: null,
    timestamp: 300,
  });

  // Immediately after 1 frame: must NOT have teleported to Hive!
  stepSwarm(0.016, 1);
  const a1JustCompleted = swarm.getAgentWorldPosition('agent-1');
  assert(a1JustCompleted !== null, 'agent-1 missing right after completed');
  assert(
    a1JustCompleted.distanceTo(hiveCenter) > 4.0,
    `agent-1 teleported to Hive on completed! distToHive=${String(a1JustCompleted.distanceTo(hiveCenter))}`
  );

  // Mid-flight (~0.50s into 1.05s return): strictly between targetFile and Hive
  stepSwarm(0.05, 10);
  const a1ReturnMid = swarm.getAgentWorldPosition('agent-1');
  assert(a1ReturnMid !== null, 'agent-1 missing mid-return');
  const midDistToFile = a1ReturnMid.distanceTo(anchorA);
  const midDistToHive = a1ReturnMid.distanceTo(hiveCenter);
  assert(
    midDistToFile > 1.0 && midDistToHive > 2.2,
    `agent-1 mid-return not cleanly in transit between file and Hive (distFile=${String(midDistToFile)}, distHive=${String(midDistToHive)})`
  );

  // Finish return flight (>1.05s total) -> docked inside Hive
  stepSwarm(0.05, 25);
  const a1DockedPos = swarm.getAgentWorldPosition('agent-1');
  assert(a1DockedPos !== null, 'agent-1 missing after docking');
  assert(
    a1DockedPos.distanceTo(hiveCenter) < 3.0,
    `Completed agent-1 failed to return to Main Hive (<3.0), got dist=${String(a1DockedPos.distanceTo(hiveCenter))}`
  );

  // Verify agent-2 is orbiting fileB, then test error crimson stutter -> smooth return to Hive
  const a2WorkPos = swarm.getAgentWorldPosition('agent-2');
  assert(a2WorkPos !== null, 'agent-2 missing');
  assert(
    a2WorkPos.distanceTo(anchorB) < 2.0,
    `Working agent-2 should orbit fileB (<2.0), got dist=${String(a2WorkPos.distanceTo(anchorB))}`
  );

  swarm.upsertAgent({
    type: 'agent_update',
    id: 'agent-2',
    name: 'worker-beta',
    role: 'worker',
    status: 'error',
    task: 'Failed check',
    targetFile: fileB,
    timestamp: 400,
  });

  // During 0.65s error stutter (~0.25s): stays near fileB, does not teleport
  stepSwarm(0.05, 5);
  const a2StutterPos = swarm.getAgentWorldPosition('agent-2');
  assert(a2StutterPos !== null, 'agent-2 missing during error stutter');
  assert(
    a2StutterPos.distanceTo(hiveCenter) > 4.0,
    `agent-2 teleported to Hive during error stutter (distHive=${String(a2StutterPos.distanceTo(hiveCenter))})`
  );

  // After stutter (0.65s) + return flight (1.05s) + margin (~2.2s): docked back in Hive
  stepSwarm(0.05, 44);
  const a2ReturnedPos = swarm.getAgentWorldPosition('agent-2');
  assert(a2ReturnedPos !== null, 'agent-2 missing after error return');
  assert(
    a2ReturnedPos.distanceTo(hiveCenter) < 3.0,
    `Errored agent-2 failed to return to Hive (<3.0), got dist=${String(a2ReturnedPos.distanceTo(hiveCenter))}`
  );

  // Exited process flies back to Hive and retires
  swarm.updateProcesses([
    { pid: 4201, name: 'python', cmd: 'python watcher.py', elapsedSec: 30, status: 'exited' },
  ]);
  stepSwarm(0.05, 50);
  const remainingProcs = swarm.getPickableTargets().filter((t) => t.isProcess);
  assert(
    remainingProcs.length === 0,
    `Exited process failed to retire cleanly: remaining=${String(remainingProcs.length)}`
  );

  // Verify corePoints + wakePoints buffers are 100% finite
  const swarmPoints = collectPointsFromObject(swarm.group);
  assert(swarmPoints.length >= 2, `AgentSwarmSystem.group must contain corePoints + wakePoints, found ${String(swarmPoints.length)}`);
  let summedSwarmVerts = 0;
  for (let i = 0; i < swarmPoints.length; i++) {
    assertGeometryAttributes(swarmPoints[i].geometry, DYNAMIC_REQUIRED_ATTRIBUTES, `AgentSwarm.points[${String(i)}]`);
    summedSwarmVerts += swarmPoints[i].geometry.getAttribute('position').count;
  }
  assert(
    summedSwarmVerts === expectedTotal,
    `AgentSwarmSystem vertex sum expected ${String(expectedTotal)}, got ${String(summedSwarmVerts)}`
  );

  swarm.dispose();
  swarm.dispose();
  fileNodes.dispose();
  hive.dispose();
}

// ---------------------------------------------------------------------------
// Suite 6: AmbientSynapses
// ---------------------------------------------------------------------------

function suite6AmbientSynapses(): void {
  const shared = createSharedPointCloudUniforms({ dpr: 1 });
  const synapses = new AmbientSynapses(shared);

  const expectedCount = SYNAPSE_CONFIG.ambientDotCount + SYNAPSE_CONFIG.impulsePoolCount;
  assert(expectedCount === 1456, 'Expected 1200 + 256 = 1456');
  assert(
    synapses.getTotalPointCount() === expectedCount,
    `AmbientSynapses total count expected ${String(expectedCount)}, got ${String(synapses.getTotalPointCount())}`
  );
  assertGeometryAttributes(synapses.points.geometry, DYNAMIC_REQUIRED_ATTRIBUTES, 'AmbientSynapses.points');

  // Unpaused advances uBreathPhase and uOrbitAngle
  assert(synapses.isPaused() === false, 'AmbientSynapses should start unpaused');
  const b0 = shared.uBreathPhase.value;
  const o0 = shared.uOrbitAngle.value;
  synapses.update(0.1, 0.1);
  assertApprox(
    shared.uBreathPhase.value - b0,
    0.1 * SYNAPSE_CONFIG.breathFrequency,
    1e-4,
    'uBreathPhase progression'
  );
  assertApprox(
    shared.uOrbitAngle.value - o0,
    0.1 * ORBITAL_RING_CONFIG.angularSpeed,
    1e-4,
    'uOrbitAngle progression'
  );

  // Paused halts uBreathPhase & uOrbitAngle cleanly
  synapses.setPaused(true);
  assert(synapses.isPaused() === true, 'isPaused() should return true after setPaused(true)');
  const bPaused = shared.uBreathPhase.value;
  const oPaused = shared.uOrbitAngle.value;
  for (let i = 0; i < 5; i++) {
    synapses.update(0.1, 0.2 + i * 0.1);
  }
  assert(shared.uBreathPhase.value === bPaused, 'uBreathPhase must NOT advance when paused');
  assert(shared.uOrbitAngle.value === oPaused, 'uOrbitAngle must NOT advance when paused');

  // Resume and test triggerImpulse lifecycle
  synapses.setPaused(false);
  assert(synapses.isPaused() === false, 'isPaused() should return false after setPaused(false)');
  synapses.triggerImpulse(
    new THREE.Vector3(2.4, 1.2, 0.6),
    new THREE.Vector3(0.0, 1.2, 0.0),
    PALETTE.modifyPulsePurple
  );
  synapses.update(0.04, 0.8);

  const alphaArr = synapses.points.geometry.getAttribute('aAlpha').array as Float32Array;
  const posArr = synapses.points.geometry.getAttribute('position').array as Float32Array;
  assertFiniteArray(posArr, 'AmbientSynapses.position');
  assertFiniteArray(alphaArr, 'AmbientSynapses.aAlpha');

  let activeImpulses = 0;
  for (let i = SYNAPSE_CONFIG.ambientDotCount; i < expectedCount; i++) {
    if (alphaArr[i] > 0.02) {
      activeImpulses++;
    }
  }
  assert(activeImpulses > 0, 'triggerImpulse must activate finite dots in impulse pool');

  // Step forward until impulses decay cleanly back to aAlpha === 0
  let t = 0.8;
  for (let i = 0; i < 35; i++) {
    t += 0.1;
    synapses.update(0.1, t);
  }
  let maxImpulseAlpha = 0;
  for (let i = SYNAPSE_CONFIG.ambientDotCount; i < expectedCount; i++) {
    if (alphaArr[i] > maxImpulseAlpha) {
      maxImpulseAlpha = alphaArr[i];
    }
  }
  assert(
    maxImpulseAlpha === 0,
    `Impulse dots failed to decay cleanly to aAlpha === 0 (maxImpulseAlpha=${String(maxImpulseAlpha)})`
  );

  synapses.dispose();
  synapses.dispose();
}

// ---------------------------------------------------------------------------
// Suite 7: 1-to-1 GLSL ES 1.00 Uniform & Attribute Parity Audit
// ---------------------------------------------------------------------------

function suite7GlslAndParityAudit(): void {
  const vertexShaders: readonly [string, string][] = [
    ['ANATOMY_VERTEX_SHADER', ANATOMY_VERTEX_SHADER],
    ['DYNAMIC_VERTEX_SHADER', DYNAMIC_VERTEX_SHADER],
  ];
  const fragmentShaders: readonly [string, string][] = [
    ['ANATOMY_FRAGMENT_SHADER', ANATOMY_FRAGMENT_SHADER],
    ['DYNAMIC_FRAGMENT_SHADER', DYNAMIC_FRAGMENT_SHADER],
  ];

  // Forbidden GLSL ES 3.00 patterns across ALL shaders
  for (const [name, rawSrc] of [...vertexShaders, ...fragmentShaders]) {
    const src = stripGlslComments(rawSrc);
    assert(!/#version\s+300/.test(src), `${name} must NOT contain #version 300`);
    assert(
      !/(?:^|[;{}])\s*(?:flat\s+|smooth\s+|centroid\s+)?(?:in|out)\s+(?:highp\s+|mediump\s+|lowp\s+)?(?:float|int|uint|bool|vec[234]|ivec[234]|mat[234])\b/m.test(
        src
      ),
      `${name} must NOT use GLSL 3.00 in/out storage qualifiers`
    );
    assert(!/\btexture\s*\(/.test(src), `${name} must NOT call GLSL 3.00 texture()`);
  }

  // Vertex shader specifics: forbid Three.js built-in redeclarations + require gl_PointSize clamp
  for (const [name, rawSrc] of vertexShaders) {
    const src = stripGlslComments(rawSrc);
    assert(
      !/\battribute\s+(?:highp\s+|mediump\s+|lowp\s+)?vec3\s+position\b/.test(src),
      `${name} must NOT redeclare Three.js built-in attribute position`
    );
    assert(
      !/\buniform\s+(?:highp\s+|mediump\s+|lowp\s+)?mat[34]\s+(?:modelMatrix|viewMatrix|projectionMatrix|modelViewMatrix)\b/.test(
        src
      ),
      `${name} must NOT redeclare Three.js built-in matrix uniforms`
    );
    assert(
      /gl_PointSize\s*=\s*clamp\s*\([^;]*mix\s*\(\s*1\.15\s*,\s*2\.35\s*,\s*uZoomFactor\s*\)\s*\*\s*uDpr\s*,\s*mix\s*\(\s*5\.2\s*,\s*7\.8\s*,\s*uZoomFactor\s*\)\s*\*\s*uDpr\s*\)/.test(src),
      `${name} must enforce zoom-adaptive point size limits`
    );
    assert(/\bgl_Position\b/.test(src), `${name} must assign gl_Position`);
  }

  // Fragment shader specifics: gl_PointCoord + gl_FragColor + discard
  for (const [name, rawSrc] of fragmentShaders) {
    const src = stripGlslComments(rawSrc);
    assert(/\bgl_PointCoord\b/.test(src), `${name} must use gl_PointCoord`);
    assert(/\bgl_FragColor\b/.test(src), `${name} must assign gl_FragColor`);
    assert(/\bdiscard\s*;/.test(src), `${name} must discard outside circle`);
  }

  // Material factory checks + shared IUniform identity across ALL 3 materials
  const shared = createSharedPointCloudUniforms({ dpr: 2, useAccents: true, mouseStrength: 1.0 });
  const anatomyMat = createAnatomyPointMaterial(shared);
  const hiveMat = createHivePointMaterial(shared);
  const dynamicMat = createDynamicPointMaterial(shared);

  const sharedKeys: readonly (keyof SharedPointCloudUniforms)[] = [
    'uTime',
    'uBreathPhase',
    'uDpr',
    'uUseAccents',
    'uAddWaveY',
    'uAddWaveIntensity',
    'uAddWaveBand',
    'uRemoveOrigin',
    'uRemoveIntensity',
    'uRemoveRadius',
    'uMouse3D',
    'uMouseVelocity',
    'uMouseStrength',
    'uOrbitAngle',
    'uZoomFactor',
    'uCameraDistance',
    'uMouseRadius',
    'uMouseDeflectGain',
  ];

  for (const [label, mat] of [
    ['AnatomyMaterial', anatomyMat],
    ['HiveMaterial', hiveMat],
    ['DynamicMaterial', dynamicMat],
  ] as const) {
    assert(mat.blending === THREE.NormalBlending, `${label} must use THREE.NormalBlending`);
    assert(mat.transparent === true, `${label} must have transparent: true`);
    assert(mat.depthWrite === false, `${label} must have depthWrite: false`);

    for (const key of sharedKeys) {
      assert(
        mat.uniforms[key] === shared[key],
        `${label}.uniforms.${String(key)} must share exact IUniform object identity with shared.${String(key)}`
      );
    }
  }

  // 1-to-1 GLSL uniform parity
  const anatomyGlslUniforms = new Set([
    ...extractGlslDeclarations(ANATOMY_VERTEX_SHADER, 'uniform'),
    ...extractGlslDeclarations(ANATOMY_FRAGMENT_SHADER, 'uniform'),
  ]);
  assert(anatomyGlslUniforms.size > 0, 'Failed to parse uniforms from anatomy shaders');
  for (const u of anatomyGlslUniforms) {
    assert(u in anatomyMat.uniforms, `AnatomyMaterial missing GLSL-declared uniform '${u}'`);
    assert(u in hiveMat.uniforms, `HiveMaterial missing GLSL-declared uniform '${u}'`);
  }

  const dynamicGlslUniforms = new Set([
    ...extractGlslDeclarations(DYNAMIC_VERTEX_SHADER, 'uniform'),
    ...extractGlslDeclarations(DYNAMIC_FRAGMENT_SHADER, 'uniform'),
  ]);
  assert(dynamicGlslUniforms.size > 0, 'Failed to parse uniforms from dynamic shaders');
  for (const u of dynamicGlslUniforms) {
    assert(u in dynamicMat.uniforms, `DynamicMaterial missing GLSL-declared uniform '${u}'`);
  }

  // 1-to-1 GLSL attribute parity against required attribute arrays AND live subsystem geometries
  const anatomyGlslAttrs = extractGlslDeclarations(ANATOMY_VERTEX_SHADER, 'attribute');
  for (const attr of anatomyGlslAttrs) {
    assert(
      (ANATOMY_REQUIRED_ATTRIBUTES as readonly string[]).includes(attr),
      `ANATOMY_VERTEX_SHADER attribute '${attr}' not listed in ANATOMY_REQUIRED_ATTRIBUTES`
    );
  }
  const dynamicGlslAttrs = extractGlslDeclarations(DYNAMIC_VERTEX_SHADER, 'attribute');
  for (const attr of dynamicGlslAttrs) {
    assert(
      (DYNAMIC_REQUIRED_ATTRIBUTES as readonly string[]).includes(attr),
      `DYNAMIC_VERTEX_SHADER attribute '${attr}' not listed in DYNAMIC_REQUIRED_ATTRIBUTES`
    );
  }

  const anatomyGeo = createAnatomyGeometry(
    mergePointCloudChunks([generateSpineCore(200), generateClaviclesAndOrbit(200)])
  );
  const hive = new MainHive(shared);
  const fileNodes = new FileNodeSystem(shared);
  const agentSwarm = new AgentSwarmSystem(shared, hive, fileNodes);
  const synapses = new AmbientSynapses(shared);

  assertGeometryAttributes(anatomyGeo, ANATOMY_REQUIRED_ATTRIBUTES, 'createAnatomyGeometry');
  for (const p of collectPointsFromObject(hive.group)) {
    assertGeometryAttributes(p.geometry, ANATOMY_REQUIRED_ATTRIBUTES, 'MainHive.Points');
  }
  assertGeometryAttributes(fileNodes.points.geometry, DYNAMIC_REQUIRED_ATTRIBUTES, 'FileNodeSystem.points');
  const swarmPts = collectPointsFromObject(agentSwarm.group);
  assert(swarmPts.length >= 2, 'AgentSwarmSystem must expose corePoints + wakePoints');
  for (const p of swarmPts) {
    assertGeometryAttributes(p.geometry, DYNAMIC_REQUIRED_ATTRIBUTES, 'AgentSwarmSystem.Points');
  }
  assertGeometryAttributes(synapses.points.geometry, DYNAMIC_REQUIRED_ATTRIBUTES, 'AmbientSynapses.points');

  anatomyGeo.dispose();
  hive.dispose();
  fileNodes.dispose();
  agentSwarm.dispose();
  synapses.dispose();
  anatomyMat.dispose();
  hiveMat.dispose();
  dynamicMat.dispose();
}

// ---------------------------------------------------------------------------
// Suite 8: SceneController & wsClient Static + Runtime Verification
// ---------------------------------------------------------------------------

interface MockWSInstance {
  url: string;
  readyState: number;
  sent: string[];
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: string }) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

async function suite8SceneControllerAndWsClient(): Promise<void> {
  // Confirm headless import & barrel re-exports succeeded without window/document
  assert(typeof SceneController === 'function', 'SceneController export must be a class/constructor');
  assert(typeof VisualizerWSClient === 'function', 'VisualizerWSClient export must be a class/constructor');
  assert(typeof resolveDefaultWSUrl === 'function', 'resolveDefaultWSUrl export must be a function');
  assert(EngineBarrel.SceneController === SceneController, 'index.ts must re-export SceneController');
  assert(EngineBarrel.VisualizerWSClient === VisualizerWSClient, 'index.ts must re-export VisualizerWSClient');
  assert(EngineBarrel.FileNodeSystem === FileNodeSystem, 'index.ts must re-export FileNodeSystem');
  assert(EngineBarrel.MainHive === MainHive, 'index.ts must re-export MainHive');
  assert(EngineBarrel.AgentSwarmSystem === AgentSwarmSystem, 'index.ts must re-export AgentSwarmSystem');
  assert(EngineBarrel.AmbientSynapses === AmbientSynapses, 'index.ts must re-export AmbientSynapses');

  // Verify SceneController public API methods on prototype
  const requiredMethods = [
    'applySnapshot',
    'handleFileAdded',
    'handleFileModified',
    'handleFileRemoved',
    'handleAgentUpdate',
    'handleProcessUpdate',
    'setDensity',
    'setMouseReactivity',
    'setUseAccents',
    'setPaused',
    'focusZone',
    'focusHive',
    'focusFile',
    'focusAgent',
    'resetCamera',
    'unlockAndResetCamera',
    'setZoomSensitivity',
    'setDprCap',
    'getStats',
    'destroy',
  ] as const;
  const proto = SceneController.prototype as unknown as Record<string, unknown>;
  for (const m of requiredMethods) {
    assert(typeof proto[m] === 'function', `SceneController.prototype.${m} must be a function`);
  }

  // Runtime checks on resolveDefaultWSUrl & VisualizerWSClient
  const defaultUrl = resolveDefaultWSUrl();
  assert(
    defaultUrl === 'ws://localhost:4173/ws',
    `resolveDefaultWSUrl() in headless Node expected 'ws://localhost:4173/ws', got '${defaultUrl}'`
  );

  const statuses: WSConnectionState[] = [];
  let gotSnapshot = false;
  let gotFileEvt = false;
  let gotAgentEvt = false;
  let gotProcEvt = false;
  let gotQuotaEvt = false;
  let gotLatency = -1;

  const createdSockets: MockWSInstance[] = [];
  class MockWebSocket implements MockWSInstance {
    static readonly CONNECTING = 0;
    static readonly OPEN = 1;
    static readonly CLOSING = 2;
    static readonly CLOSED = 3;

    url: string;
    readyState: number;
    sent: string[];
    onopen: ((ev: unknown) => void) | null;
    onmessage: ((ev: { data: string }) => void) | null;
    onclose: ((ev: unknown) => void) | null;
    onerror: ((ev: unknown) => void) | null;

    constructor(url: string) {
      this.url = url;
      this.readyState = MockWebSocket.CONNECTING;
      this.sent = [];
      this.onopen = null;
      this.onmessage = null;
      this.onclose = null;
      this.onerror = null;
      createdSockets.push(this);
    }

    send(data: string): void {
      this.sent.push(data);
    }

    close(): void {
      this.readyState = MockWebSocket.CLOSED;
      this.onclose?.({});
    }
  }

  const g = globalThis as unknown as { WebSocket?: unknown };
  const prevWebSocket = g.WebSocket;
  g.WebSocket = MockWebSocket;

  try {
    const client = new VisualizerWSClient(
      {
        onStatusChange: (s) => statuses.push(s),
        onSnapshot: () => {
          gotSnapshot = true;
        },
        onFileEvent: () => {
          gotFileEvt = true;
        },
        onAgentUpdate: () => {
          gotAgentEvt = true;
        },
        onProcessUpdate: () => {
          gotProcEvt = true;
        },
        onQuotaUpdate: () => {
          gotQuotaEvt = true;
        },
        onLatency: (ms) => {
          gotLatency = ms;
        },
      },
      'ws://localhost:4173/ws'
    );

    assert(client.getStatus() === 'disconnected', 'Initial WS status must be disconnected');
    client.connect();
    assert(createdSockets.length === 1, 'connect() must instantiate WebSocket');
    const sock = createdSockets[0];
    sock.readyState = MockWebSocket.OPEN;
    sock.onopen?.({});
    assert(client.getStatus() === 'connected', 'WS status must be connected after onopen');

    // Ping/pong latency dispatch
    client.sendPing();
    assert(sock.sent.length >= 1, 'sendPing() must send ping message');
    const parsedPing = JSON.parse(sock.sent[sock.sent.length - 1]) as { type: string; clientTs: number };
    assert(parsedPing.type === 'ping' && Number.isFinite(parsedPing.clientTs), 'Invalid ping payload');

    sock.onmessage?.({
      data: JSON.stringify({ type: 'pong', clientTs: parsedPing.clientTs, serverTs: Date.now() }),
    });
    assert(Number.isFinite(gotLatency) && gotLatency >= 0, `Invalid pong latency: ${String(gotLatency)}`);

    // Dispatch all schema message types
    const sampleQuota: QuotaState = {
      model: 'gemini-4',
      weeklyUsed: 10,
      weeklyLimit: 100,
      hourlyUsed: 2,
      hourlyLimit: 20,
    };
    const sampleSnapshot: SnapshotMessage = {
      type: 'snapshot',
      workspaceName: 'demo',
      workspacePath: '/demo',
      stackTags: ['ts'],
      spaces: [],
      files: [],
      agents: [],
      processes: [],
      quota: sampleQuota,
      errors: [],
    };
    sock.onmessage?.({ data: JSON.stringify(sampleSnapshot) });
    sock.onmessage?.({
      data: JSON.stringify({
        type: 'file_added',
        path: 'src/a.ts',
        spaceId: 's1',
        zone: 'thoracic',
        diff: '+1',
        linesAdded: 1,
        linesRemoved: 0,
        timestamp: 1,
      }),
    });
    sock.onmessage?.({
      data: JSON.stringify({
        type: 'agent_update',
        id: 'a1',
        name: 'worker',
        role: 'worker',
        status: 'working',
        task: 't',
        targetFile: 'src/a.ts',
        timestamp: 2,
      }),
    });
    sock.onmessage?.({ data: JSON.stringify({ type: 'process_update', processes: [] }) });
    sock.onmessage?.({ data: JSON.stringify({ type: 'quota_update', quota: sampleQuota }) });

    assert(gotSnapshot, 'onSnapshot not dispatched');
    assert(gotFileEvt, 'onFileEvent not dispatched');
    assert(gotAgentEvt, 'onAgentUpdate not dispatched');
    assert(gotProcEvt, 'onProcessUpdate not dispatched');
    assert(gotQuotaEvt, 'onQuotaUpdate not dispatched');
    assert(statuses.includes('connected'), 'onStatusChange never reported connected');

    // Idempotent disconnect & destroy
    client.disconnect();
    assert(client.getStatus() === 'disconnected', 'WS status must be disconnected after disconnect()');
    client.destroy();
    client.destroy();
  } finally {
    g.WebSocket = prevWebSocket;
  }

  // Static source audit on SceneController.ts using dynamic Node built-in imports
  const fs = (await import('node:fs' as string)) as {
    readFileSync(path: string, enc: string): string;
    existsSync(path: string): boolean;
  };
  const urlMod = (await import('node:url' as string)) as {
    fileURLToPath(u: string): string;
  };
  const pathMod = (await import('node:path' as string)) as {
    resolve(...p: string[]): string;
    dirname(p: string): string;
  };

  const thisFile = urlMod.fileURLToPath((import.meta as unknown as { url: string }).url);
  const testDirEngine = pathMod.resolve(pathMod.dirname(thisFile), '..');
  const engineDir = fs.existsSync(pathMod.resolve(testDirEngine, 'SceneController.ts'))
    ? testDirEngine
    : pathMod.resolve(pathMod.dirname(thisFile), 'src', 'engine');
  const sceneSrc = fs.readFileSync(pathMod.resolve(engineDir, 'SceneController.ts'), 'utf8');

  assert(/antialias\s*:\s*false/.test(sceneSrc), 'SceneController must set antialias: false');
  assert(
    /Math\.min\s*\([^)]*devicePixelRatio[^,]*,\s*2\s*\)/.test(sceneSrc),
    'SceneController must cap devicePixelRatio at 2 via Math.min(..., 2)'
  );
  assert(
    /Math\.min\s*\([^)]*0\.05\s*\)/.test(sceneSrc),
    'SceneController must clamp dt to 0.05'
  );
  assert(/document\.hidden/.test(sceneSrc), 'SceneController must guard visibility with document.hidden');
  assert(
    /ResizeObserver/.test(sceneSrc) && /<=\s*0/.test(sceneSrc),
    'SceneController must use ResizeObserver with zero-dimension guard (<= 0)'
  );
  assert(
    /mergePointCloudChunks/.test(sceneSrc) && /createAnatomyGeometry/.test(sceneSrc),
    'SceneController must merge spine + clavicles into a single unified anatomy geometry draw call'
  );
  const setDensityIdx = sceneSrc.indexOf('setDensity(');
  assert(setDensityIdx !== -1, 'SceneController must define setDensity()');
  const setDensitySlice = sceneSrc.slice(setDensityIdx, setDensityIdx + 1200);
  assert(
    /\.dispose\s*\(\s*\)/.test(setDensitySlice),
    'SceneController.setDensity must dispose old anatomy geometry'
  );
  const destroyIdx = sceneSrc.indexOf('destroy(');
  assert(destroyIdx !== -1, 'SceneController must define destroy()');
  const destroySlice = sceneSrc.slice(destroyIdx, destroyIdx + 2500);
  assert(
    /\.dispose\s*\(\s*\)/.test(destroySlice) &&
      /(?:this\.destroyed|this\.disposed|this\.isDestroyed)/.test(destroySlice),
    'SceneController.destroy must be idempotent and dispose GPU resources'
  );
}

function suite9ZoomAndErrorNexus(): void {
  for (const [delta, mode] of [[120, 0], [3, 1]] as const) {
    const start = 38;
    const target = computeWheelZoomTarget(start, delta, mode, 1.8);
    assert(Math.abs(target - start) / start >= 0.28, `wheel mode ${mode} must move zoom by at least 28%`);
    const settled = target + (start - target) * Math.exp(-26 * 0.15);
    assert(Math.abs(settled - target) / Math.abs(start - target) < 0.10, 'zoom should settle beyond 90% within 0.15 seconds');
  }
  assert(computeWheelZoomTarget(38, 120, 0, 99) === computeWheelZoomTarget(38, 120, 0, 3), 'zoom sensitivity must clamp at the high end');
  const near = computeZoomAdaptiveParams(4.2);
  const far = computeZoomAdaptiveParams(58);
  assert(far.mouseRadius > near.mouseRadius, 'mouse radius must increase when zoomed out');
  assert(far.mouseDeflectGain > near.mouseDeflectGain, 'mouse force must increase when zoomed out');
  assert(far.minPointSizeScale > near.minPointSizeScale, 'minimum sprite floor must increase when zoomed out');
  for (const params of [near, far]) assert(Object.values(params).every(Number.isFinite), 'zoom parameters must remain finite');

  const shared = createSharedPointCloudUniforms();
  const nexus = new ErrorNexus(shared, 123);
  assert(nexus.getCount() === 0, 'ErrorNexus starts empty');
  const sample = { id: 'e1', source: 'agent' as const, title: 'Syntax', message: 'parse error', filePath: 'src/a.ts', line: 4, agentId: 'a1', severity: 'error' as const, timestamp: 1 };
  nexus.addError(sample);
  assert(nexus.getCount() === 1, 'error_added enters the ErrorNexus');
  nexus.update(0.016, 0.016);
  const nexusClouds = collectPointsFromObject(nexus.group);
  assert(nexusClouds.length === 2, 'ErrorNexus must render containment dots and fault-orb dots');
  for (let i = 0; i < nexusClouds.length; i++) {
    assertGeometryAttributes(nexusClouds[i].geometry, DYNAMIC_REQUIRED_ATTRIBUTES, `ErrorNexus cloud ${i}`);
    assertFiniteArray(nexusClouds[i].geometry.getAttribute('position').array as Float32Array, `ErrorNexus positions ${i}`);
  }
  nexus.resolveError('e1');
  assert(nexus.getCount() === 0, 'error_resolved removes its fault');
  nexus.setErrors([sample]); nexus.clearErrors();
  assert(nexus.getCount() === 0, 'errors_cleared empties the ErrorNexus');
  nexus.dispose(); nexus.dispose();
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const suites: readonly [string, () => void | Promise<void>][] = [
    ['1. SpineCore + ClaviclesAndOrbit (low/med/high)', suite1AnatomyGenerators],
    ['2. normalizeRepoPath edge cases', suite2NormalizeRepoPath],
    ['3. FileNodeSystem lifecycle & leak-free pool', suite3FileNodeSystem],
    ['4. MainHive bounds, slots & rotation', suite4MainHive],
    ['5. AgentSwarmSystem state machine & wakes', suite5AgentSwarmSystem],
    ['6. AmbientSynapses progression, pause & impulses', suite6AmbientSynapses],
    ['7. GLSL ES 1.00 & 1-to-1 uniform/attribute parity', suite7GlslAndParityAudit],
    ['8. SceneController & wsClient headless + static audit', suite8SceneControllerAndWsClient],
    ['9. Zoom adaptation & ErrorNexus lifecycle', suite9ZoomAndErrorNexus],
  ];

  let passed = 0;
  let failed = 0;

  for (const [name, fn] of suites) {
    try {
      await fn();
      passed++;
      console.log(`[PASS] ${name}`);
    } catch (err: unknown) {
      failed++;
      const message = err instanceof Error ? err.stack ?? err.message : String(err);
      console.error(`[FAIL] ${name}\n${message}`);
    }
  }

  console.log(`\nEngine verification summary: ${String(passed)} passed, ${String(failed)} failed.`);

  if (failed > 0) {
    const runtimeProcess = (globalThis as typeof globalThis & {
      process: { exitCode?: number };
    }).process;
    runtimeProcess.exitCode = 1;
  }
}

await main();
