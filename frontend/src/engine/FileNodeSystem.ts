import * as THREE from 'three';
import {
  FILE_NODE_CONFIG,
  HIVE_CENTER,
  HIVE_RADIUS,
  PALETTE,
  SPINE_BOUNDS,
  ZONE_ENVELOPES,
  hashString32,
  hexToRgb01,
  mulberry32,
  normalizeRepoPath,
} from './constants.ts';
import { createDynamicPointMaterial } from './shaders/PointCloudShaders.ts';
import type {
  FileEntry,
  FileEvent,
  FileNodeEffectCallbacks,
  FileStatus,
  PickableFileTarget,
  SharedPointCloudUniforms,
  Zone,
} from './types.ts';

type SlotLifecycleState = 'free' | 'settled' | 'adding' | 'modifying' | 'removing';

interface RgbTuple {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

function toRgb(hex: number): RgbTuple {
  const [r, g, b] = hexToRgb01(hex);
  return { r, g, b };
}

const RGB_WHITE = toRgb(PALETTE.coreWhite);
const RGB_SILVER = toRgb(PALETTE.coreSilver);
const RGB_DIM = toRgb(PALETTE.coreDim);
const RGB_ADD_BRIGHT = toRgb(PALETTE.addFlashGreenBright);
const RGB_ADD_DEEP = toRgb(PALETTE.addFlashGreenDeep);
const RGB_REMOVE_BRIGHT = toRgb(PALETTE.removeFlashCrimsonBright);
const RGB_REMOVE_DEEP = toRgb(PALETTE.removeFlashCrimsonDeep);
const RGB_MODIFY_PURPLE = toRgb(PALETTE.modifyPulsePurple);

const ZONE_ACCENT_RGB: Readonly<Record<Zone, RgbTuple>> = {
  medulla: toRgb(PALETTE.medullaPurpleMid),
  cervical_clavicle: toRgb(PALETTE.clavicleAccent),
  thoracic: toRgb(PALETTE.thoracicGreenMid),
  cauda_equina: toRgb(PALETTE.caudaCrimsonMid),
};

const MAX_NODES = FILE_NODE_CONFIG.maxNodes;
const DOTS_PER_CLUSTER = FILE_NODE_CONFIG.dotsPerCluster;
const TETHER_DOTS = FILE_NODE_CONFIG.tetherDotsPerNode;
const POINTS_PER_NODE = DOTS_PER_CLUSTER + TETHER_DOTS;
const TOTAL_POINTS = MAX_NODES * POINTS_PER_NODE;

interface FileSlot {
  readonly index: number;
  state: SlotLifecycleState;
  path: string;
  spaceId: string;
  zone: Zone;
  status: FileStatus;
  size: number;
  sizeScale: number;
  animElapsed: number;
  modifyOverlayElapsed: number;
  readonly anchorPos: THREE.Vector3;
  readonly spineAxisPos: THREE.Vector3;
  readonly currentPos: THREE.Vector3;
  readonly bezierP0: THREE.Vector3;
  readonly bezierP1: THREE.Vector3;
  readonly bezierP2: THREE.Vector3;
  readonly removeStartPos: THREE.Vector3;
  readonly removeEndPos: THREE.Vector3;
  readonly tetherBow: THREE.Vector3;
  readonly pickable: PickableFileTarget;
  baseColorR: number;
  baseColorG: number;
  baseColorB: number;
  tetherColorR: number;
  tetherColorG: number;
  tetherColorB: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function sanitizeZone(zone: Zone | undefined): Zone {
  if (zone !== undefined && zone in ZONE_ENVELOPES) {
    return zone;
  }
  return 'thoracic';
}

function sanitizeFileSize(size: number): number {
  return Number.isFinite(size) && size > 0 ? size : 1024;
}

function computeSizeScale(size: number): number {
  const log = Math.log10(Math.max(size, 64));
  return clamp(0.84 + (log - 1.8) * 0.14, 0.85, 1.24);
}

/**
 * Pure zero-allocation step functions matching mulberry32(seed) bit-for-bit.
 */
function advanceMulberryState(state: number): number {
  return (state + 0x6d2b79f5) >>> 0;
}

function mulberryFloatFromState(state: number): number {
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function computeSagittalSpineZ(y: number): number {
  return 0.16 * Math.sin(y * 0.42);
}

/**
 * Deterministically maps a normalized path + zone to a 3D anatomical anchor
 * inside ZONE_ENVELOPES[zone] and its nearest spinal axis point, with zero allocations.
 */
function computeAnchorAndSpine(
  normPath: string,
  zone: Zone,
  outAnchor: THREE.Vector3,
  outSpine: THREE.Vector3,
): void {
  const env = ZONE_ENVELOPES[zone];
  let s = hashString32(normPath) >>> 0;

  s = advanceMulberryState(s);
  const uAngle = mulberryFloatFromState(s);
  s = advanceMulberryState(s);
  const uRadial = mulberryFloatFromState(s);
  s = advanceMulberryState(s);
  const uY = mulberryFloatFromState(s);
  s = advanceMulberryState(s);
  const uZBias = mulberryFloatFromState(s);

  const theta = uAngle * Math.PI * 2;
  const side = (s & 1) === 0 ? -1 : 1;
  // Bias radial placement slightly away from the exact spinal centerline so tethers are visible
  const minR = zone === 'cervical_clavicle' ? 0.30 : 0.34;
  const maxR = 0.92;
  const r = minR + Math.sqrt(uRadial) * (maxR - minR);

  let yNorm = uY;
  if (zone === 'cervical_clavicle') {
    // Gently trace the natural shoulder arch while remaining strictly inside [minY, maxY]
    const lateralRatio = Math.abs(Math.cos(theta)) * r;
    const archCenter = 0.68 - lateralRatio * 0.34;
    yNorm = clamp(archCenter + (uY - 0.5) * 0.52, 0.04, 0.96);
  }

  let ax: number; let ay: number; let az: number;
  if (zone === 'medulla') {
    const hemiAngle = theta;
    const latitude = (uY - 0.5) * Math.PI * 0.92;
    const fold = 1 + 0.055 * Math.sin(hemiAngle * 11 + latitude * 5);
    ax = side * (0.18 + Math.max(0.08, Math.cos(hemiAngle)) * 1.55 * Math.cos(latitude) * fold);
    ay = 7.72 + 1.55 * Math.sin(latitude) * fold;
    az = 1.62 * Math.sin(hemiAngle) * Math.cos(latitude) * fold;
  } else if (zone === 'cauda_equina') {
    const phase = uY;
    if (phase < 0.22) {
      ay = -0.8 - (phase / 0.22) * 3.0;
      ax = side * (0.42 + uRadial * 2.8);
      az = Math.sin(theta) * 0.92;
    } else {
      const legT = (phase - 0.22) / 0.78;
      ay = -3.15 - legT * 11.6;
      const kneeBlend = legT * legT * (3 - 2 * legT);
      const thighT = Math.min(1, legT / 0.50);
      const calfT = Math.max(0, (legT - 0.50) / 0.50);
      const thighRadius = 0.92 - 0.34 * thighT;
      const calfRadius = 0.60 - 0.28 * calfT;
      const radius = thighRadius + (calfRadius - thighRadius) * kneeBlend;
      const center = 1.28 - 0.38 * Math.min(1, legT / 0.52) + 0.08 * calfT;
      ax = side * (center + (uRadial - 0.5) * radius);
      az = (uZBias - 0.5) * (1.05 - 0.38 * calfT);
    }
  } else if (zone === 'thoracic') {
    const rib = Math.floor(uY * 12);
    const ribT = uAngle;
    ay = 4.0 - rib * 0.38;
    const spread = 0.45 + Math.sin(ribT * Math.PI) * 3.3;
    ax = side * spread;
    az = -0.2 + Math.cos(ribT * Math.PI) * 1.55 + (uZBias - 0.5) * 0.16;
  } else {
    ax = env.centerX + Math.cos(theta) * r * env.radiusX;
    ay = env.minY + yNorm * (env.maxY - env.minY);
    az = env.centerZ + Math.sin(theta) * r * env.radiusZ + (uZBias - 0.5) * 0.12;
  }
  const clampedAz = clamp(az, env.centerZ - env.radiusZ, env.centerZ + env.radiusZ);

  outAnchor.set(ax, ay, clampedAz);

  const spineY = clamp(ay, SPINE_BOUNDS.minY + 0.35, SPINE_BOUNDS.maxY - 0.35);
  let trunkX = SPINE_BOUNDS.center[0];
  if (zone === 'cauda_equina' && ay < -4.0) trunkX = Math.sign(ax || side) * 1.68;
  else if (zone === 'cervical_clavicle' && Math.abs(ax) > 3.6) trunkX = Math.sign(ax) * 4.25;
  outSpine.set(trunkX, spineY, computeSagittalSpineZ(spineY));
}

export class FileNodeSystem {
  public readonly points: THREE.Points;

  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly callbacks: FileNodeEffectCallbacks | undefined;

  private readonly positions: Float32Array;
  private readonly colors: Float32Array;
  private readonly sizes: Float32Array;
  private readonly phases: Float32Array;
  private readonly alphas: Float32Array;

  private readonly posAttr: THREE.BufferAttribute;
  private readonly colorAttr: THREE.BufferAttribute;
  private readonly sizeAttr: THREE.BufferAttribute;
  private readonly alphaAttr: THREE.BufferAttribute;

  // Pre-computed per-vertex static cluster shape offsets & scatter vectors (zero runtime allocs)
  private readonly dotOffsetX: Float32Array;
  private readonly dotOffsetY: Float32Array;
  private readonly dotOffsetZ: Float32Array;
  private readonly dotScatterX: Float32Array;
  private readonly dotScatterY: Float32Array;
  private readonly dotScatterZ: Float32Array;
  private readonly dotCoreWeight: Float32Array;
  private readonly dotBaseSize: Float32Array;
  private readonly dotBaseAlpha: Float32Array;

  private readonly slots: FileSlot[];
  private readonly pathToSlot: Map<string, number>;
  private readonly freeStack: Int32Array;
  private freeTop: number;

  private readonly activeSlots: Int32Array;
  private readonly activeLookup: Int32Array;
  private activeSlotCount: number;

  private readonly animatingSlots: Int32Array;
  private readonly animatingLookup: Int32Array;
  private animatingCount: number;

  private readonly pickableResult: PickableFileTarget[];
  private pickableListDirty: boolean;
  private activeNonRemovingCount: number;

  private readonly scratchVecA: THREE.Vector3;
  private readonly scratchVecB: THREE.Vector3;
  private readonly snapshotDedupeSeen: Set<string>;
  private disposed: boolean;

  constructor(sharedUniforms: SharedPointCloudUniforms, callbacks?: FileNodeEffectCallbacks) {
    this.callbacks = callbacks;
    this.disposed = false;

    this.positions = new Float32Array(TOTAL_POINTS * 3);
    this.colors = new Float32Array(TOTAL_POINTS * 3);
    this.sizes = new Float32Array(TOTAL_POINTS);
    this.phases = new Float32Array(TOTAL_POINTS);
    this.alphas = new Float32Array(TOTAL_POINTS); // All initialized to 0.0

    this.dotOffsetX = new Float32Array(TOTAL_POINTS);
    this.dotOffsetY = new Float32Array(TOTAL_POINTS);
    this.dotOffsetZ = new Float32Array(TOTAL_POINTS);
    this.dotScatterX = new Float32Array(TOTAL_POINTS);
    this.dotScatterY = new Float32Array(TOTAL_POINTS);
    this.dotScatterZ = new Float32Array(TOTAL_POINTS);
    this.dotCoreWeight = new Float32Array(TOTAL_POINTS);
    this.dotBaseSize = new Float32Array(TOTAL_POINTS);
    this.dotBaseAlpha = new Float32Array(TOTAL_POINTS);

    this.slots = new Array<FileSlot>(MAX_NODES);
    this.pathToSlot = new Map<string, number>();
    this.freeStack = new Int32Array(MAX_NODES);
    this.freeTop = MAX_NODES;

    this.activeSlots = new Int32Array(MAX_NODES);
    this.activeLookup = new Int32Array(MAX_NODES);
    this.activeSlotCount = 0;

    this.animatingSlots = new Int32Array(MAX_NODES);
    this.animatingLookup = new Int32Array(MAX_NODES);
    this.animatingCount = 0;

    this.pickableResult = [];
    this.pickableListDirty = false;
    this.activeNonRemovingCount = 0;

    this.scratchVecA = new THREE.Vector3();
    this.scratchVecB = new THREE.Vector3();
    this.snapshotDedupeSeen = new Set<string>();

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    for (let slotIdx = 0; slotIdx < MAX_NODES; slotIdx++) {
      this.freeStack[slotIdx] = MAX_NODES - 1 - slotIdx;
      this.activeLookup[slotIdx] = -1;
      this.animatingLookup[slotIdx] = -1;

      const pickablePos = new THREE.Vector3();
      this.slots[slotIdx] = {
        index: slotIdx,
        state: 'free',
        path: '',
        spaceId: '',
        zone: 'thoracic',
        status: 'stable',
        size: 1024,
        sizeScale: 1.0,
        animElapsed: 0,
        modifyOverlayElapsed: -1,
        anchorPos: new THREE.Vector3(),
        spineAxisPos: new THREE.Vector3(),
        currentPos: new THREE.Vector3(),
        bezierP0: new THREE.Vector3(),
        bezierP1: new THREE.Vector3(),
        bezierP2: new THREE.Vector3(),
        removeStartPos: new THREE.Vector3(),
        removeEndPos: new THREE.Vector3(),
        tetherBow: new THREE.Vector3(),
        pickable: {
          path: '',
          spaceId: '',
          zone: 'thoracic',
          status: 'stable',
          size: 1024,
          position: pickablePos,
          radius: FILE_NODE_CONFIG.pickRadius,
        },
        baseColorR: RGB_WHITE.r,
        baseColorG: RGB_WHITE.g,
        baseColorB: RGB_WHITE.b,
        tetherColorR: RGB_DIM.r,
        tetherColorG: RGB_DIM.g,
        tetherColorB: RGB_DIM.b,
      };

      const rand = mulberry32((0x9e3779b9 ^ (slotIdx * 0x85ebca6b)) >>> 0);
      const baseV = slotIdx * POINTS_PER_NODE;

      // 24 cluster dots using jittered Fibonacci sphere
      for (let d = 0; d < DOTS_PER_CLUSTER; d++) {
        const vIdx = baseV + d;
        const isInnerCore = d < 7;
        const frac = (d + 0.5) / DOTS_PER_CLUSTER;
        const yUnit = 1 - 2 * frac;
        const ringR = Math.sqrt(Math.max(0, 1 - yUnit * yUnit));
        const theta = goldenAngle * d + (rand() - 0.5) * 0.45;

        let dx = Math.cos(theta) * ringR;
        let dy = yUnit;
        let dz = Math.sin(theta) * ringR;
        const normLen = Math.hypot(dx, dy, dz) || 1;
        dx /= normLen;
        dy /= normLen;
        dz /= normLen;

        const radialFrac = isInnerCore
          ? 0.08 + rand() * 0.34
          : 0.44 + rand() * 0.56;
        const radius = FILE_NODE_CONFIG.clusterRadius * radialFrac;

        this.dotOffsetX[vIdx] = dx * radius;
        this.dotOffsetY[vIdx] = dy * radius;
        this.dotOffsetZ[vIdx] = dz * radius;

        // Outward radial scatter vector (unit direction + speed factor in magnitude 0.75..1.55)
        const scatterSpeed = 0.75 + rand() * 0.80;
        this.dotScatterX[vIdx] = dx * scatterSpeed;
        this.dotScatterY[vIdx] = dy * scatterSpeed;
        this.dotScatterZ[vIdx] = dz * scatterSpeed;

        this.dotCoreWeight[vIdx] = isInnerCore ? 0.85 + rand() * 0.15 : 0.25 + rand() * 0.45;
        this.dotBaseSize[vIdx] = isInnerCore ? 2.5 + rand() * 1.15 : 1.55 + rand() * 1.05;
        this.dotBaseAlpha[vIdx] = isInnerCore ? 0.94 + rand() * 0.06 : 0.74 + rand() * 0.20;
        this.phases[vIdx] = rand() * Math.PI * 2;
        this.sizes[vIdx] = this.dotBaseSize[vIdx];
        this.colors[vIdx * 3] = 1.0;
        this.colors[vIdx * 3 + 1] = 1.0;
        this.colors[vIdx * 3 + 2] = 1.0;
      }

      // 8 tether dots connecting spine axis -> anchor
      for (let t = 0; t < TETHER_DOTS; t++) {
        const vIdx = baseV + DOTS_PER_CLUSTER + t;
        this.dotCoreWeight[vIdx] = 0.0;
        this.dotBaseSize[vIdx] = 1.25 + rand() * 0.55;
        this.dotBaseAlpha[vIdx] = 0.46 + (t / (TETHER_DOTS - 1)) * 0.22;
        this.phases[vIdx] = rand() * Math.PI * 2;
        this.sizes[vIdx] = this.dotBaseSize[vIdx];
        this.colors[vIdx * 3] = RGB_DIM.r;
        this.colors[vIdx * 3 + 1] = RGB_DIM.g;
        this.colors[vIdx * 3 + 2] = RGB_DIM.b;
      }
    }

    this.geometry = new THREE.BufferGeometry();

    this.posAttr = new THREE.BufferAttribute(this.positions, 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.colorAttr = new THREE.BufferAttribute(this.colors, 3);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1);
    this.sizeAttr.setUsage(THREE.DynamicDrawUsage);
    const phaseAttr = new THREE.BufferAttribute(this.phases, 1);
    this.alphaAttr = new THREE.BufferAttribute(this.alphas, 1);
    this.alphaAttr.setUsage(THREE.DynamicDrawUsage);

    this.geometry.setAttribute('position', this.posAttr);
    this.geometry.setAttribute('aColor', this.colorAttr);
    this.geometry.setAttribute('aSize', this.sizeAttr);
    this.geometry.setAttribute('aPhase', phaseAttr);
    this.geometry.setAttribute('aAlpha', this.alphaAttr);

    this.material = createDynamicPointMaterial(sharedUniforms, {
      mouseScale: 0.85,
      baseAlpha: 1.0,
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    this.points.name = 'FileNodeSystemPoints';
  }

  public applySnapshot(files: readonly FileEntry[]): void {
    if (this.disposed) {
      return;
    }

    this.clearAllSlots();
    this.snapshotDedupeSeen.clear();

    const len = files.length;
    for (let i = 0; i < len && this.freeTop > 0; i++) {
      const entry = files[i];
      const normPath = normalizeRepoPath(entry.path);
      if (!normPath || this.snapshotDedupeSeen.has(normPath)) {
        continue;
      }
      this.snapshotDedupeSeen.add(normPath);

      const slotIdx = this.allocateSlot();
      if (slotIdx < 0) {
        break;
      }

      const zone = sanitizeZone(entry.zone);
      const size = sanitizeFileSize(entry.size);
      const slot = this.slots[slotIdx];

      slot.path = normPath;
      slot.spaceId = entry.spaceId || 'root';
      slot.zone = zone;
      slot.status = entry.status;
      slot.size = size;
      slot.sizeScale = computeSizeScale(size);
      slot.animElapsed = 0;
      slot.modifyOverlayElapsed = -1;

      computeAnchorAndSpine(normPath, zone, slot.anchorPos, slot.spineAxisPos);
      slot.currentPos.copy(slot.anchorPos);
      this.computeTetherBow(slot);
      this.computeSlotBaseColors(slot);

      slot.pickable.path = normPath;
      slot.pickable.spaceId = slot.spaceId;
      slot.pickable.zone = zone;
      slot.pickable.status = entry.status;
      slot.pickable.size = size;
      slot.pickable.position.copy(slot.anchorPos);

      this.pathToSlot.set(normPath, slotIdx);
      this.addToActive(slotIdx);
      this.setSlotState(slot, 'settled');
      this.writeSettledSlot(slotIdx);
    }

    this.snapshotDedupeSeen.clear();
    this.markAllAttributesNeedsUpdate();
  }

  public handleFileAdded(event: FileEvent): void {
    if (this.disposed) {
      return;
    }

    const normPath = normalizeRepoPath(event.path);
    if (!normPath) {
      return;
    }

    const zone = sanitizeZone(event.zone);
    let slotIdx = this.pathToSlot.get(normPath);

    if (slotIdx === undefined) {
      slotIdx = this.allocateSlotOrReclaimRemoving();
      if (slotIdx < 0) {
        return;
      }
      this.pathToSlot.set(normPath, slotIdx);
      this.addToActive(slotIdx);
    }

    const slot = this.slots[slotIdx];
    const estimatedSize = sanitizeFileSize(
      slot.state === 'free'
        ? Math.max(384, (event.linesAdded + 2) * 48)
        : slot.size + Math.max(0, event.linesAdded) * 24,
    );

    slot.path = normPath;
    slot.spaceId = event.spaceId || slot.spaceId || 'root';
    slot.zone = zone;
    slot.status = 'added';
    slot.size = estimatedSize;
    slot.sizeScale = computeSizeScale(estimatedSize);
    slot.animElapsed = 0;
    slot.modifyOverlayElapsed = -1;

    computeAnchorAndSpine(normPath, zone, slot.anchorPos, slot.spineAxisPos);
    this.computeTetherBow(slot);
    this.computeSlotBaseColors(slot);
    this.computeInboundBezier(slot);

    slot.currentPos.copy(slot.bezierP0);
    slot.pickable.path = normPath;
    slot.pickable.spaceId = slot.spaceId;
    slot.pickable.zone = zone;
    slot.pickable.status = 'added';
    slot.pickable.size = estimatedSize;
    slot.pickable.position.copy(slot.currentPos);

    this.setSlotState(slot, 'adding');
    this.ensureAnimating(slotIdx);
    this.writeAddingSlot(slotIdx, 0);
    this.markAllAttributesNeedsUpdate();

    this.callbacks?.onAddWaveTrigger?.();
  }

  public handleFileRemoved(event: FileEvent): void {
    if (this.disposed) {
      return;
    }

    const normPath = normalizeRepoPath(event.path);
    if (!normPath) {
      return;
    }

    const slotIdx = this.pathToSlot.get(normPath);
    if (slotIdx === undefined) {
      return;
    }

    const slot = this.slots[slotIdx];
    if (slot.state === 'free' || slot.state === 'removing') {
      return;
    }

    slot.removeStartPos.copy(slot.currentPos);
    this.computeOutwardEscapeTarget(slot);
    slot.animElapsed = 0;
    slot.modifyOverlayElapsed = -1;

    this.setSlotState(slot, 'removing');
    this.ensureAnimating(slotIdx);
    this.writeRemovingSlot(slotIdx, 0);
    this.markAllAttributesNeedsUpdate();

    this.scratchVecA.copy(slot.anchorPos);
    this.callbacks?.onRemovePulseTrigger?.(this.scratchVecA);
  }

  public handleFileModified(event: FileEvent): void {
    if (this.disposed) {
      return;
    }

    const normPath = normalizeRepoPath(event.path);
    if (!normPath) {
      return;
    }

    const zone = sanitizeZone(event.zone);
    let slotIdx = this.pathToSlot.get(normPath);
    let wasAbsent = false;

    if (slotIdx === undefined) {
      slotIdx = this.allocateSlotOrReclaimRemoving();
      if (slotIdx < 0) {
        return;
      }
      wasAbsent = true;
      this.pathToSlot.set(normPath, slotIdx);
      this.addToActive(slotIdx);
    }

    const slot = this.slots[slotIdx];
    const wasAdding = slot.state === 'adding';

    const deltaBytes = (event.linesAdded - event.linesRemoved) * 28;
    const nextSize = sanitizeFileSize(
      wasAbsent ? Math.max(512, (event.linesAdded + 4) * 48) : Math.max(128, slot.size + deltaBytes),
    );

    slot.path = normPath;
    slot.spaceId = event.spaceId || slot.spaceId || 'root';
    slot.zone = zone;
    slot.status = 'modified';
    slot.size = nextSize;
    slot.sizeScale = computeSizeScale(nextSize);

    computeAnchorAndSpine(normPath, zone, slot.anchorPos, slot.spineAxisPos);
    this.computeTetherBow(slot);
    this.computeSlotBaseColors(slot);

    slot.pickable.path = normPath;
    slot.pickable.spaceId = slot.spaceId;
    slot.pickable.zone = zone;
    slot.pickable.status = 'modified';
    slot.pickable.size = nextSize;

    if (wasAdding) {
      // Preserve smooth inward flight while layering the purple->white modify pulse
      slot.modifyOverlayElapsed = 0;
      this.ensureAnimating(slotIdx);
      const uAdd = clamp(slot.animElapsed / FILE_NODE_CONFIG.addDurationSec, 0, 1);
      this.writeAddingSlot(slotIdx, uAdd);
    } else {
      slot.currentPos.copy(slot.anchorPos);
      slot.pickable.position.copy(slot.anchorPos);
      slot.animElapsed = 0;
      slot.modifyOverlayElapsed = -1;
      this.setSlotState(slot, 'modifying');
      this.ensureAnimating(slotIdx);
      this.writeModifyingSlot(slotIdx, 0);
    }

    this.markAllAttributesNeedsUpdate();

    this.scratchVecA.copy(slot.anchorPos);
    this.scratchVecB.copy(slot.spineAxisPos);
    this.callbacks?.onSynapticImpulse?.(
      this.scratchVecA,
      this.scratchVecB,
      PALETTE.modifyPulsePurple,
    );
  }

  public getTargetPosition(
    path: string,
    fallbackZone: Zone = 'thoracic',
    out: THREE.Vector3 = new THREE.Vector3(),
  ): THREE.Vector3 {
    const normPath = normalizeRepoPath(path);
    const slotIdx = this.pathToSlot.get(normPath);
    if (slotIdx !== undefined) {
      const slot = this.slots[slotIdx];
      if (slot.state === 'removing') {
        return out.copy(slot.anchorPos);
      }
      if (slot.state !== 'free') {
        return out.copy(slot.currentPos);
      }
    }

    computeAnchorAndSpine(normPath, sanitizeZone(fallbackZone), out, this.scratchVecB);
    return out;
  }

  public getPickableTargets(): readonly PickableFileTarget[] {
    if (this.pickableListDirty) {
      let writeIdx = 0;
      for (let i = 0; i < this.activeSlotCount; i++) {
        const slot = this.slots[this.activeSlots[i]];
        if (slot.state !== 'free' && slot.state !== 'removing') {
          this.pickableResult[writeIdx++] = slot.pickable;
        }
      }
      this.pickableResult.length = writeIdx;
      this.pickableListDirty = false;
    }
    return this.pickableResult;
  }

  public getActiveCount(): number {
    return this.activeNonRemovingCount;
  }

  public getTotalPointCount(): number {
    return TOTAL_POINTS;
  }

  public update(dt: number, elapsedTime: number): void {
    void elapsedTime;
    if (this.disposed || this.animatingCount === 0) {
      return;
    }

    const clampedDt = Number.isFinite(dt) && dt > 0 ? Math.min(dt, 1.0) : 0;

    let posDirty = false;
    let colorDirty = false;
    let sizeDirty = false;
    let alphaDirty = false;

    const addDur = FILE_NODE_CONFIG.addDurationSec;
    const modDur = FILE_NODE_CONFIG.modifyDurationSec;
    const remDur = FILE_NODE_CONFIG.removeDurationSec;

    for (let i = this.animatingCount - 1; i >= 0; i--) {
      const slotIdx = this.animatingSlots[i];
      const slot = this.slots[slotIdx];

      if (slot.state === 'adding') {
        slot.animElapsed += clampedDt;
        if (slot.modifyOverlayElapsed >= 0) {
          slot.modifyOverlayElapsed += clampedDt;
          if (slot.modifyOverlayElapsed >= modDur) {
            slot.modifyOverlayElapsed = -1;
          }
        }

        const u = clamp(slot.animElapsed / addDur, 0, 1);
        if (u >= 1) {
          slot.currentPos.copy(slot.anchorPos);
          slot.pickable.position.copy(slot.anchorPos);

          if (slot.modifyOverlayElapsed >= 0) {
            slot.animElapsed = slot.modifyOverlayElapsed;
            slot.modifyOverlayElapsed = -1;
            this.setSlotState(slot, 'modifying');
            this.writeModifyingSlot(slotIdx, clamp(slot.animElapsed / modDur, 0, 1));
          } else {
            slot.animElapsed = 0;
            this.setSlotState(slot, 'settled');
            this.removeFromAnimating(slotIdx);
            this.writeSettledSlot(slotIdx);
          }
        } else {
          this.writeAddingSlot(slotIdx, u);
        }

        posDirty = true;
        colorDirty = true;
        sizeDirty = true;
        alphaDirty = true;
      } else if (slot.state === 'modifying') {
        slot.animElapsed += clampedDt;
        const u = clamp(slot.animElapsed / modDur, 0, 1);

        if (u >= 1) {
          slot.animElapsed = 0;
          this.setSlotState(slot, 'settled');
          this.removeFromAnimating(slotIdx);
          this.writeSettledSlot(slotIdx);
        } else {
          this.writeModifyingSlot(slotIdx, u);
        }

        posDirty = true;
        colorDirty = true;
        sizeDirty = true;
        alphaDirty = true;
      } else if (slot.state === 'removing') {
        slot.animElapsed += clampedDt;
        const u = clamp(slot.animElapsed / remDur, 0, 1);

        if (u >= 1) {
          this.clearSlotVerticesAlpha(slotIdx);
          this.recycleSlot(slotIdx);
        } else {
          this.writeRemovingSlot(slotIdx, u);
        }

        posDirty = true;
        colorDirty = true;
        sizeDirty = true;
        alphaDirty = true;
      } else {
        this.removeFromAnimating(slotIdx);
      }
    }

    if (posDirty) {
      this.posAttr.needsUpdate = true;
    }
    if (colorDirty) {
      this.colorAttr.needsUpdate = true;
    }
    if (sizeDirty) {
      this.sizeAttr.needsUpdate = true;
    }
    if (alphaDirty) {
      this.alphaAttr.needsUpdate = true;
    }
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.geometry.dispose();
    this.material.dispose();
    this.pathToSlot.clear();
    this.snapshotDedupeSeen.clear();
    this.activeSlotCount = 0;
    this.animatingCount = 0;
    this.activeNonRemovingCount = 0;
    this.pickableResult.length = 0;
    this.pickableListDirty = false;
  }

  private allocateSlot(): number {
    if (this.freeTop <= 0) {
      return -1;
    }
    return this.freeStack[--this.freeTop];
  }

  private allocateSlotOrReclaimRemoving(): number {
    if (this.freeTop > 0) {
      return this.freeStack[--this.freeTop];
    }

    // Reclaim the removing slot closest to completion if pool is momentarily saturated
    let bestSlotIdx = -1;
    let maxElapsed = -1;
    for (let i = 0; i < this.animatingCount; i++) {
      const idx = this.animatingSlots[i];
      const candidate = this.slots[idx];
      if (candidate.state === 'removing' && candidate.animElapsed > maxElapsed) {
        maxElapsed = candidate.animElapsed;
        bestSlotIdx = idx;
      }
    }

    if (bestSlotIdx < 0) {
      return -1;
    }

    this.clearSlotVerticesAlpha(bestSlotIdx);
    this.recycleSlot(bestSlotIdx);
    return this.allocateSlot();
  }

  private recycleSlot(slotIdx: number): void {
    const slot = this.slots[slotIdx];
    this.removeFromAnimating(slotIdx);
    this.removeFromActive(slotIdx);

    if (slot.path && this.pathToSlot.get(slot.path) === slotIdx) {
      this.pathToSlot.delete(slot.path);
    }

    this.setSlotState(slot, 'free');
    slot.path = '';
    slot.spaceId = '';
    slot.animElapsed = 0;
    slot.modifyOverlayElapsed = -1;
    slot.pickable.path = '';
    slot.pickable.spaceId = '';

    if (this.freeTop < MAX_NODES) {
      this.freeStack[this.freeTop++] = slotIdx;
    }
  }

  private clearAllSlots(): void {
    this.pathToSlot.clear();
    this.activeSlotCount = 0;
    this.animatingCount = 0;
    this.activeNonRemovingCount = 0;
    this.pickableResult.length = 0;
    this.pickableListDirty = false;
    this.freeTop = MAX_NODES;

    for (let i = 0; i < MAX_NODES; i++) {
      this.freeStack[i] = MAX_NODES - 1 - i;
      this.activeLookup[i] = -1;
      this.animatingLookup[i] = -1;
      const slot = this.slots[i];
      slot.state = 'free';
      slot.path = '';
      slot.spaceId = '';
      slot.animElapsed = 0;
      slot.modifyOverlayElapsed = -1;
      slot.pickable.path = '';
    }

    this.alphas.fill(0);
  }

  private setSlotState(slot: FileSlot, nextState: SlotLifecycleState): void {
    const wasActive = slot.state !== 'free' && slot.state !== 'removing';
    const willBeActive = nextState !== 'free' && nextState !== 'removing';
    if (wasActive !== willBeActive) {
      this.activeNonRemovingCount += willBeActive ? 1 : -1;
      this.pickableListDirty = true;
    }
    slot.state = nextState;
  }

  private addToActive(slotIdx: number): void {
    if (this.activeLookup[slotIdx] !== -1) {
      return;
    }
    this.activeLookup[slotIdx] = this.activeSlotCount;
    this.activeSlots[this.activeSlotCount++] = slotIdx;
  }

  private removeFromActive(slotIdx: number): void {
    const idx = this.activeLookup[slotIdx];
    if (idx === -1) {
      return;
    }
    const lastIdx = --this.activeSlotCount;
    if (idx !== lastIdx) {
      const movedSlotIdx = this.activeSlots[lastIdx];
      this.activeSlots[idx] = movedSlotIdx;
      this.activeLookup[movedSlotIdx] = idx;
    }
    this.activeLookup[slotIdx] = -1;
  }

  private ensureAnimating(slotIdx: number): void {
    if (this.animatingLookup[slotIdx] !== -1) {
      return;
    }
    this.animatingLookup[slotIdx] = this.animatingCount;
    this.animatingSlots[this.animatingCount++] = slotIdx;
  }

  private removeFromAnimating(slotIdx: number): void {
    const idx = this.animatingLookup[slotIdx];
    if (idx === -1) {
      return;
    }
    const lastIdx = --this.animatingCount;
    if (idx !== lastIdx) {
      const movedSlotIdx = this.animatingSlots[lastIdx];
      this.animatingSlots[idx] = movedSlotIdx;
      this.animatingLookup[movedSlotIdx] = idx;
    }
    this.animatingLookup[slotIdx] = -1;
  }

  private computeSlotBaseColors(slot: FileSlot): void {
    const zoneAccent = ZONE_ACCENT_RGB[slot.zone];
    // Predominantly crisp white/silver core with subtle zone dark-shade undertone
    let accentMix = 0.24;
    if (slot.status === 'added') {
      accentMix = 0.18;
    } else if (slot.status === 'modified') {
      accentMix = 0.28;
    }

    slot.baseColorR = RGB_SILVER.r * (1 - accentMix) + zoneAccent.r * accentMix;
    slot.baseColorG = RGB_SILVER.g * (1 - accentMix) + zoneAccent.g * accentMix;
    slot.baseColorB = RGB_SILVER.b * (1 - accentMix) + zoneAccent.b * accentMix;

    if (slot.status === 'added') {
      slot.baseColorR = slot.baseColorR * 0.86 + RGB_ADD_DEEP.r * 0.14;
      slot.baseColorG = slot.baseColorG * 0.86 + RGB_ADD_DEEP.g * 0.14;
      slot.baseColorB = slot.baseColorB * 0.86 + RGB_ADD_DEEP.b * 0.14;
    } else if (slot.status === 'modified') {
      slot.baseColorR = slot.baseColorR * 0.84 + RGB_MODIFY_PURPLE.r * 0.16;
      slot.baseColorG = slot.baseColorG * 0.84 + RGB_MODIFY_PURPLE.g * 0.16;
      slot.baseColorB = slot.baseColorB * 0.84 + RGB_MODIFY_PURPLE.b * 0.16;
    }

    slot.tetherColorR = RGB_DIM.r * 0.72 + zoneAccent.r * 0.28;
    slot.tetherColorG = RGB_DIM.g * 0.72 + zoneAccent.g * 0.28;
    slot.tetherColorB = RGB_DIM.b * 0.72 + zoneAccent.b * 0.28;
  }

  private computeTetherBow(slot: FileSlot): void {
    const dx = slot.anchorPos.x - slot.spineAxisPos.x;
    const dz = slot.anchorPos.z - slot.spineAxisPos.z;
    const len = Math.hypot(dx, dz) || 1;
    const s = advanceMulberryState(hashString32(slot.path) >>> 0);
    const sign = mulberryFloatFromState(s) >= 0.5 ? 1 : -1;
    const bowMag = Math.min(0.42, len * 0.14) * sign;
    slot.tetherBow.set((-dz / len) * bowMag, 0.12, (dx / len) * bowMag);
  }

  private computeInboundBezier(slot: FileSlot): void {
    let s = advanceMulberryState(hashString32(slot.path) >>> 0);
    const uRadius = mulberryFloatFromState(s);
    s = advanceMulberryState(s);
    const uAzimuthJitter = mulberryFloatFromState(s);
    s = advanceMulberryState(s);
    const uYShift = mulberryFloatFromState(s);
    s = advanceMulberryState(s);
    const uArcSide = mulberryFloatFromState(s);

    const ax = slot.anchorPos.x;
    const ay = slot.anchorPos.y;
    const az = slot.anchorPos.z;

    let baseAngle = Math.atan2(az, ax);
    if (Math.hypot(ax, az) < 0.15) {
      baseAngle = uAzimuthJitter * Math.PI * 2;
    } else {
      baseAngle += (uAzimuthJitter - 0.5) * 0.85;
    }

    const spawnR =
      FILE_NODE_CONFIG.outerSpawnMinRadius +
      uRadius * (FILE_NODE_CONFIG.outerSpawnMaxRadius - FILE_NODE_CONFIG.outerSpawnMinRadius);

    let spawnX = Math.cos(baseAngle) * spawnR;
    let spawnZ = Math.sin(baseAngle) * spawnR;
    const spawnY = clamp(ay + (uYShift - 0.5) * 3.0, -7.8, 7.8);

    // Keep outer spawn clear of the Main Hive volume on the upper right
    const distHiveSq =
      (spawnX - HIVE_CENTER.x) * (spawnX - HIVE_CENTER.x) +
      (spawnY - HIVE_CENTER.y) * (spawnY - HIVE_CENTER.y) +
      (spawnZ - HIVE_CENTER.z) * (spawnZ - HIVE_CENTER.z);
    const minClearR = HIVE_RADIUS + 1.4;
    if (distHiveSq < minClearR * minClearR) {
      const shiftedAngle = baseAngle + 0.9;
      spawnX = Math.cos(shiftedAngle) * spawnR;
      spawnZ = Math.sin(shiftedAngle) * spawnR;
    }

    slot.bezierP0.set(spawnX, spawnY, spawnZ);

    const dirX = spawnX / spawnR;
    const dirZ = spawnZ / spawnR;
    const arcSign = uArcSide >= 0.5 ? 1 : -1;
    const tanX = -dirZ * arcSign;
    const tanZ = dirX * arcSign;

    const toAx = ax - spawnX;
    const toAy = ay - spawnY;
    const toAz = az - spawnZ;

    slot.bezierP1.set(
      spawnX + toAx * 0.36 + tanX * 2.8,
      spawnY + toAy * 0.25 + 1.15,
      spawnZ + toAz * 0.36 + tanZ * 2.8,
    );
    slot.bezierP2.set(
      ax - toAx * 0.28 + tanX * 1.15,
      ay - toAy * 0.22 + 0.35,
      az - toAz * 0.28 + tanZ * 1.15,
    );
  }

  private computeOutwardEscapeTarget(slot: FileSlot): void {
    const sx = slot.removeStartPos.x;
    const sy = slot.removeStartPos.y;
    const sz = slot.removeStartPos.z;

    let s = advanceMulberryState((hashString32(slot.path) ^ 0x517cc1b7) >>> 0);
    const uDist = mulberryFloatFromState(s);
    s = advanceMulberryState(s);
    const uAngle = mulberryFloatFromState(s);
    s = advanceMulberryState(s);
    const uLift = mulberryFloatFromState(s);

    const horizLen = Math.hypot(sx, sz);
    let dirX: number;
    let dirZ: number;
    if (horizLen > 0.1) {
      dirX = sx / horizLen;
      dirZ = sz / horizLen;
    } else {
      const ang = uAngle * Math.PI * 2;
      dirX = Math.cos(ang);
      dirZ = Math.sin(ang);
    }

    // Swirl outward into peripheral void well beyond spinal silhouette
    const swirl = (uAngle - 0.5) * 0.6;
    const cosS = Math.cos(swirl);
    const sinS = Math.sin(swirl);
    const outX = dirX * cosS - dirZ * sinS;
    const outZ = dirX * sinS + dirZ * cosS;

    const targetRadius = Math.max(horizLen + 6.0, 9.8 + uDist * 3.2);
    const outY = sy + (uLift - 0.45) * 2.6 + (sy >= 0 ? 0.65 : -0.65);

    slot.removeEndPos.set(outX * targetRadius, outY, outZ * targetRadius);
  }

  private writeSettledSlot(slotIdx: number): void {
    const slot = this.slots[slotIdx];
    const baseV = slotIdx * POINTS_PER_NODE;
    const cx = slot.anchorPos.x;
    const cy = slot.anchorPos.y;
    const cz = slot.anchorPos.z;
    const scale = slot.sizeScale;

    for (let d = 0; d < DOTS_PER_CLUSTER; d++) {
      const vIdx = baseV + d;
      const p3 = vIdx * 3;
      this.positions[p3] = cx + this.dotOffsetX[vIdx] * scale;
      this.positions[p3 + 1] = cy + this.dotOffsetY[vIdx] * scale;
      this.positions[p3 + 2] = cz + this.dotOffsetZ[vIdx] * scale;

      const cw = this.dotCoreWeight[vIdx];
      this.colors[p3] = slot.baseColorR * (1 - cw) + RGB_WHITE.r * cw;
      this.colors[p3 + 1] = slot.baseColorG * (1 - cw) + RGB_WHITE.g * cw;
      this.colors[p3 + 2] = slot.baseColorB * (1 - cw) + RGB_WHITE.b * cw;

      this.sizes[vIdx] = this.dotBaseSize[vIdx] * scale;
      this.alphas[vIdx] = this.dotBaseAlpha[vIdx];
    }

    this.writeTetherVertices(slotIdx, cx, cy, cz, 1.0, slot.tetherColorR, slot.tetherColorG, slot.tetherColorB, 1.0);
  }

  private writeAddingSlot(slotIdx: number, rawU: number): void {
    const slot = this.slots[slotIdx];
    const baseV = slotIdx * POINTS_PER_NODE;

    // Ease-out cubic along 3D Bezier curve
    const inv = 1 - rawU;
    const t = 1 - inv * inv * inv;
    const omt = 1 - t;
    const b0 = omt * omt * omt;
    const b1 = 3 * omt * omt * t;
    const b2 = 3 * omt * t * t;
    const b3 = t * t * t;

    const cx =
      b0 * slot.bezierP0.x +
      b1 * slot.bezierP1.x +
      b2 * slot.bezierP2.x +
      b3 * slot.anchorPos.x;
    const cy =
      b0 * slot.bezierP0.y +
      b1 * slot.bezierP1.y +
      b2 * slot.bezierP2.y +
      b3 * slot.anchorPos.y;
    const cz =
      b0 * slot.bezierP0.z +
      b1 * slot.bezierP1.z +
      b2 * slot.bezierP2.z +
      b3 * slot.anchorPos.z;

    slot.currentPos.set(cx, cy, cz);
    slot.pickable.position.copy(slot.currentPos);

    // Emerald flight -> crisp white flash near lock-in -> settled crisp white/silver
    const whiteBlend = rawU < 0.68 ? 0 : clamp((rawU - 0.68) / 0.20, 0, 1);
    const settleBlend = rawU < 0.84 ? 0 : clamp((rawU - 0.84) / 0.16, 0, 1);

    let modPurpleMix = 0;
    let modWhiteMix = 0;
    if (slot.modifyOverlayElapsed >= 0) {
      const mU = clamp(slot.modifyOverlayElapsed / FILE_NODE_CONFIG.modifyDurationSec, 0, 1);
      modPurpleMix = mU < 0.45 ? 1 - mU / 0.45 : 0;
      modWhiteMix = mU < 0.45 ? mU / 0.45 : clamp(1 - (mU - 0.45) / 0.55, 0, 1);
    }

    const alphaRamp = clamp(rawU / 0.12, 0.28, 1.0);
    const sizePulse = 1.0 + Math.sin(rawU * Math.PI) * 0.35;
    const scale = slot.sizeScale;

    for (let d = 0; d < DOTS_PER_CLUSTER; d++) {
      const vIdx = baseV + d;
      const p3 = vIdx * 3;

      this.positions[p3] = cx + this.dotOffsetX[vIdx] * scale;
      this.positions[p3 + 1] = cy + this.dotOffsetY[vIdx] * scale;
      this.positions[p3 + 2] = cz + this.dotOffsetZ[vIdx] * scale;

      const cw = this.dotCoreWeight[vIdx];
      const flightR = RGB_ADD_DEEP.r * (1 - cw) + RGB_ADD_BRIGHT.r * cw;
      const flightG = RGB_ADD_DEEP.g * (1 - cw) + RGB_ADD_BRIGHT.g * cw;
      const flightB = RGB_ADD_DEEP.b * (1 - cw) + RGB_ADD_BRIGHT.b * cw;

      const settledR = slot.baseColorR * (1 - cw) + RGB_WHITE.r * cw;
      const settledG = slot.baseColorG * (1 - cw) + RGB_WHITE.g * cw;
      const settledB = slot.baseColorB * (1 - cw) + RGB_WHITE.b * cw;

      let r = flightR * (1 - whiteBlend) + RGB_WHITE.r * whiteBlend;
      let g = flightG * (1 - whiteBlend) + RGB_WHITE.g * whiteBlend;
      let b = flightB * (1 - whiteBlend) + RGB_WHITE.b * whiteBlend;

      r = r * (1 - settleBlend) + settledR * settleBlend;
      g = g * (1 - settleBlend) + settledG * settleBlend;
      b = b * (1 - settleBlend) + settledB * settleBlend;

      if (modPurpleMix > 0 || modWhiteMix > 0) {
        const modR = RGB_MODIFY_PURPLE.r * modPurpleMix + RGB_WHITE.r * modWhiteMix;
        const modG = RGB_MODIFY_PURPLE.g * modPurpleMix + RGB_WHITE.g * modWhiteMix;
        const modB = RGB_MODIFY_PURPLE.b * modPurpleMix + RGB_WHITE.b * modWhiteMix;
        const mixSum = clamp(modPurpleMix + modWhiteMix, 0, 1);
        r = r * (1 - mixSum) + modR;
        g = g * (1 - mixSum) + modG;
        b = b * (1 - mixSum) + modB;
      }

      this.colors[p3] = r;
      this.colors[p3 + 1] = g;
      this.colors[p3 + 2] = b;

      this.sizes[vIdx] = this.dotBaseSize[vIdx] * scale * sizePulse;
      this.alphas[vIdx] = this.dotBaseAlpha[vIdx] * alphaRamp;
    }

    // Sprout tether smoothly during final approach (rawU 0.50 -> 1.0)
    const tetherAlpha = rawU < 0.50 ? 0 : clamp((rawU - 0.50) / 0.45, 0, 1);
    const tetherExtend = rawU < 0.50 ? 0 : clamp((rawU - 0.50) / 0.50, 0, 1);
    const tetherColorMix = clamp((rawU - 0.55) / 0.45, 0, 1);
    const tr = RGB_ADD_BRIGHT.r * (1 - tetherColorMix) + slot.tetherColorR * tetherColorMix;
    const tg = RGB_ADD_BRIGHT.g * (1 - tetherColorMix) + slot.tetherColorG * tetherColorMix;
    const tb = RGB_ADD_BRIGHT.b * (1 - tetherColorMix) + slot.tetherColorB * tetherColorMix;

    this.writeTetherVertices(slotIdx, cx, cy, cz, tetherExtend, tr, tg, tb, tetherAlpha);
  }

  private writeModifyingSlot(slotIdx: number, rawU: number): void {
    const slot = this.slots[slotIdx];
    const baseV = slotIdx * POINTS_PER_NODE;

    // Dark purple (u=0) -> bright crisp white (u=0.45) -> settled crisp white/silver (u=1)
    const toWhite = clamp(rawU / 0.42, 0, 1);
    const toSettled = rawU < 0.48 ? 0 : clamp((rawU - 0.48) / 0.52, 0, 1);
    const pulseScale = 1.0 + Math.sin(rawU * Math.PI) * 0.46;
    const scale = slot.sizeScale;

    const cx = slot.anchorPos.x;
    const cy = slot.anchorPos.y;
    const cz = slot.anchorPos.z;

    for (let d = 0; d < DOTS_PER_CLUSTER; d++) {
      const vIdx = baseV + d;
      const p3 = vIdx * 3;
      const cw = this.dotCoreWeight[vIdx];

      this.positions[p3] = cx + this.dotOffsetX[vIdx] * scale;
      this.positions[p3 + 1] = cy + this.dotOffsetY[vIdx] * scale;
      this.positions[p3 + 2] = cz + this.dotOffsetZ[vIdx] * scale;

      const settledR = slot.baseColorR * (1 - cw) + RGB_WHITE.r * cw;
      const settledG = slot.baseColorG * (1 - cw) + RGB_WHITE.g * cw;
      const settledB = slot.baseColorB * (1 - cw) + RGB_WHITE.b * cw;

      const flashR = RGB_MODIFY_PURPLE.r * (1 - toWhite) + RGB_WHITE.r * toWhite;
      const flashG = RGB_MODIFY_PURPLE.g * (1 - toWhite) + RGB_WHITE.g * toWhite;
      const flashB = RGB_MODIFY_PURPLE.b * (1 - toWhite) + RGB_WHITE.b * toWhite;

      this.colors[p3] = flashR * (1 - toSettled) + settledR * toSettled;
      this.colors[p3 + 1] = flashG * (1 - toSettled) + settledG * toSettled;
      this.colors[p3 + 2] = flashB * (1 - toSettled) + settledB * toSettled;

      this.sizes[vIdx] = this.dotBaseSize[vIdx] * scale * pulseScale;
      this.alphas[vIdx] = this.dotBaseAlpha[vIdx];
    }

    const tFlashR = RGB_MODIFY_PURPLE.r * (1 - toSettled) + slot.tetherColorR * toSettled;
    const tFlashG = RGB_MODIFY_PURPLE.g * (1 - toSettled) + slot.tetherColorG * toSettled;
    const tFlashB = RGB_MODIFY_PURPLE.b * (1 - toSettled) + slot.tetherColorB * toSettled;
    this.writeTetherVertices(slotIdx, cx, cy, cz, 1.0, tFlashR, tFlashG, tFlashB, 1.0);
  }

  private writeRemovingSlot(slotIdx: number, rawU: number): void {
    const slot = this.slots[slotIdx];
    const baseV = slotIdx * POINTS_PER_NODE;

    // Immediate outward burst toward peripheral void + radial dot scatter + alpha fade
    const inv = 1 - rawU;
    const moveT = 1 - Math.pow(inv, 2.2);

    const cx = slot.removeStartPos.x + (slot.removeEndPos.x - slot.removeStartPos.x) * moveT;
    const cy = slot.removeStartPos.y + (slot.removeEndPos.y - slot.removeStartPos.y) * moveT;
    const cz = slot.removeStartPos.z + (slot.removeEndPos.z - slot.removeStartPos.z) * moveT;
    slot.currentPos.set(cx, cy, cz);

    const scatterDist = Math.pow(rawU, 1.3) * 2.45;
    const fadeAlpha = Math.max(0, 1 - Math.pow(rawU, 1.45));
    const deepenMix = clamp(rawU / 0.75, 0, 1);
    const sizeScale = slot.sizeScale * (1.28 - 0.52 * rawU);

    for (let d = 0; d < DOTS_PER_CLUSTER; d++) {
      const vIdx = baseV + d;
      const p3 = vIdx * 3;

      this.positions[p3] =
        cx + this.dotOffsetX[vIdx] * slot.sizeScale + this.dotScatterX[vIdx] * scatterDist;
      this.positions[p3 + 1] =
        cy + this.dotOffsetY[vIdx] * slot.sizeScale + this.dotScatterY[vIdx] * scatterDist;
      this.positions[p3 + 2] =
        cz + this.dotOffsetZ[vIdx] * slot.sizeScale + this.dotScatterZ[vIdx] * scatterDist;

      const cw = this.dotCoreWeight[vIdx];
      const baseRedR = RGB_REMOVE_DEEP.r * (1 - cw) + RGB_REMOVE_BRIGHT.r * cw;
      const baseRedG = RGB_REMOVE_DEEP.g * (1 - cw) + RGB_REMOVE_BRIGHT.g * cw;
      const baseRedB = RGB_REMOVE_DEEP.b * (1 - cw) + RGB_REMOVE_BRIGHT.b * cw;

      this.colors[p3] = baseRedR * (1 - deepenMix) + RGB_REMOVE_DEEP.r * deepenMix;
      this.colors[p3 + 1] = baseRedG * (1 - deepenMix) + RGB_REMOVE_DEEP.g * deepenMix;
      this.colors[p3 + 2] = baseRedB * (1 - deepenMix) + RGB_REMOVE_DEEP.b * deepenMix;

      this.sizes[vIdx] = this.dotBaseSize[vIdx] * sizeScale;
      this.alphas[vIdx] = this.dotBaseAlpha[vIdx] * fadeAlpha;
    }

    // Detach tether from spine immediately and fade crimson to 0 within first 0.35 of remove duration
    const tetherProgress = clamp(rawU / 0.35, 0, 1);
    const tetherAlpha = Math.max(0, 1 - tetherProgress);
    const sx = slot.spineAxisPos.x;
    const sy = slot.spineAxisPos.y;
    const sz = slot.spineAxisPos.z;

    for (let t = 0; t < TETHER_DOTS; t++) {
      const vIdx = baseV + DOTS_PER_CLUSTER + t;
      const p3 = vIdx * 3;
      const segFrac = 0.08 + (t / (TETHER_DOTS - 1)) * 0.84;
      // Slide detached tether dots away from spine toward the fleeing node
      const detachedFrac = segFrac + (1 - segFrac) * tetherProgress * 0.85;
      const arcWeight = Math.sin(detachedFrac * Math.PI) * (1 - tetherProgress);

      this.positions[p3] = sx + (cx - sx) * detachedFrac + slot.tetherBow.x * arcWeight;
      this.positions[p3 + 1] = sy + (cy - sy) * detachedFrac + slot.tetherBow.y * arcWeight;
      this.positions[p3 + 2] = sz + (cz - sz) * detachedFrac + slot.tetherBow.z * arcWeight;

      this.colors[p3] = RGB_REMOVE_BRIGHT.r;
      this.colors[p3 + 1] = RGB_REMOVE_BRIGHT.g;
      this.colors[p3 + 2] = RGB_REMOVE_BRIGHT.b;

      this.sizes[vIdx] = this.dotBaseSize[vIdx] * (1 - tetherProgress * 0.45);
      this.alphas[vIdx] = this.dotBaseAlpha[vIdx] * tetherAlpha;
    }
  }

  private writeTetherVertices(
    slotIdx: number,
    endX: number,
    endY: number,
    endZ: number,
    extendFraction: number,
    colorR: number,
    colorG: number,
    colorB: number,
    alphaScale: number,
  ): void {
    const slot = this.slots[slotIdx];
    const baseV = slotIdx * POINTS_PER_NODE;
    const sx = slot.spineAxisPos.x;
    const sy = slot.spineAxisPos.y;
    const sz = slot.spineAxisPos.z;
    const bowX = slot.tetherBow.x;
    const bowY = slot.tetherBow.y;
    const bowZ = slot.tetherBow.z;

    for (let t = 0; t < TETHER_DOTS; t++) {
      const vIdx = baseV + DOTS_PER_CLUSTER + t;
      const p3 = vIdx * 3;
      const segFrac = (0.08 + (t / (TETHER_DOTS - 1)) * 0.84) * extendFraction;
      const arcWeight = Math.sin(segFrac * Math.PI);

      this.positions[p3] = sx + (endX - sx) * segFrac + bowX * arcWeight;
      this.positions[p3 + 1] = sy + (endY - sy) * segFrac + bowY * arcWeight;
      this.positions[p3 + 2] = sz + (endZ - sz) * segFrac + bowZ * arcWeight;

      this.colors[p3] = colorR;
      this.colors[p3 + 1] = colorG;
      this.colors[p3 + 2] = colorB;

      this.sizes[vIdx] = this.dotBaseSize[vIdx];
      this.alphas[vIdx] = alphaScale > 0 ? this.dotBaseAlpha[vIdx] * alphaScale : 0;
    }
  }

  private clearSlotVerticesAlpha(slotIdx: number): void {
    const baseV = slotIdx * POINTS_PER_NODE;
    for (let i = 0; i < POINTS_PER_NODE; i++) {
      this.alphas[baseV + i] = 0;
    }
  }

  private markAllAttributesNeedsUpdate(): void {
    this.posAttr.needsUpdate = true;
    this.colorAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
  }
}
