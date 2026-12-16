import * as THREE from 'three';
import {
  AGENT_SWARM_CONFIG,
  HIVE_CENTER,
  HIVE_RADIUS,
  PALETTE,
  POINT_CLOUD_SEEDS,
  hashString32,
  hexToRgb01,
  mulberry32,
  normalizeRepoPath,
} from '../constants.ts';
import { createDynamicPointMaterial } from '../shaders/PointCloudShaders.ts';
import type { FileNodeSystem } from '../FileNodeSystem.ts';
import type {
  AgentEntry,
  AgentRole,
  AgentStatus,
  AgentUpdateEvent,
  PickableAgentTarget,
  ProcessEntry,
  SharedPointCloudUniforms,
  Zone,
} from '../types.ts';
import type { MainHive } from './MainHive.ts';

type MotionPhase =
  | 'free'
  | 'docked'
  | 'launching'
  | 'orbiting'
  | 'retargeting'
  | 'error_stutter'
  | 'returning';

const TWO_PI = Math.PI * 2;
const MAX_AGENTS = AGENT_SWARM_CONFIG.maxAgents;
const DOTS_PER_CORE = AGENT_SWARM_CONFIG.dotsPerAgentCore;
const WAKE_PER_AGENT = AGENT_SWARM_CONFIG.wakePointsPerAgent;
const CORE_POINT_COUNT = MAX_AGENTS * DOTS_PER_CORE; // 48 * 48 = 2,304
const WAKE_POINT_COUNT = MAX_AGENTS * WAKE_PER_AGENT; // 48 * 28 = 1,344
const TOTAL_POINT_COUNT = CORE_POINT_COUNT + WAKE_POINT_COUNT; // 3,648

const NUCLEUS_DOT_END = 10; // [0..9] dense bright nucleus
const HALO_DOT_END = 34; // [10..33] swirling orbital flock shell
// [34..47] 14 energy-stream tendril dots (inward streams when orbiting, outer mantle otherwise)

const ZONES: readonly Zone[] = ['medulla', 'cervical_clavicle', 'thoracic', 'cauda_equina'];

const RGB_COORDINATOR = hexToRgb01(PALETTE.agentCoordinator);
const RGB_HEAD = hexToRgb01(PALETTE.agentHead);
const RGB_WORKER = hexToRgb01(PALETTE.agentWorker);
const RGB_PROCESS = hexToRgb01(PALETTE.agentProcess);
const RGB_CORE_WHITE = hexToRgb01(PALETTE.coreWhite);
const RGB_CRIMSON_BRIGHT = hexToRgb01(PALETTE.removeFlashCrimsonBright);
const RGB_CRIMSON_DEEP = hexToRgb01(PALETTE.removeFlashCrimsonDeep);

interface CoreDotTemplate {
  baseRadius: number;
  baseTheta: number;
  basePhi: number;
  orbitSpeed: number;
  inclination: number;
  yaw: number;
  wobbleFreq: number;
  wobbleAmp: number;
  sizeFactor: number;
  whiteMix: number;
  streamOffset: number;
  streamSpeed: number;
  streamArcAngle: number;
  streamArcBow: number;
}

interface AgentSlot {
  slotIndex: number;
  occupied: boolean;
  retiring: boolean;
  id: string;
  name: string;
  role: AgentRole;
  status: AgentStatus;
  task: string;
  targetFile: string | null;
  normalizedTargetFile: string;
  targetLookupKey: string;
  fallbackZone: Zone;
  isProcess: boolean;
  updatedAt: number;
  lastErrorStamp: number;

  motionPhase: MotionPhase;
  phaseTimer: number;
  phaseDuration: number;

  position: THREE.Vector3;
  prevPosition: THREE.Vector3;
  velocityDir: THREE.Vector3;
  speed: number;

  bezierP0: THREE.Vector3;
  bezierP1: THREE.Vector3;
  bezierP2: THREE.Vector3;
  bezierP3: THREE.Vector3;
  orbitCenter: THREE.Vector3;

  orbitAngle: number;
  orbitSpeed: number;
  orbitRadius: number;
  orbitTiltX: number;
  orbitYaw: number;

  lissajousFreqA: number;
  lissajousFreqB: number;
  lissajousPhase: number;
  arcBiasY: number;
  arcBiasZ: number;
  seedPhase: number;

  dockAlpha: number;
  crimsonBlend: number;
  streamBlend: number;
  roleScale: number;

  baseR: number;
  baseG: number;
  baseB: number;

  wakeX: Float32Array;
  wakeY: Float32Array;
  wakeZ: Float32Array;
  wakeHead: number;
  wakeCount: number;
  wakeSampleAccum: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function easeInOutCubic(t: number): number {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) * 0.5;
}

function evaluateCubicBezier(
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  p2: THREE.Vector3,
  p3: THREE.Vector3,
  u: number,
  out: THREE.Vector3,
): THREE.Vector3 {
  const t = clamp(u, 0, 1);
  const omt = 1 - t;
  const omt2 = omt * omt;
  const omt3 = omt2 * omt;
  const t2 = t * t;
  const t3 = t2 * t;
  const b1 = 3 * omt2 * t;
  const b2 = 3 * omt * t2;

  return out.set(
    omt3 * p0.x + b1 * p1.x + b2 * p2.x + t3 * p3.x,
    omt3 * p0.y + b1 * p1.y + b2 * p2.y + t3 * p3.y,
    omt3 * p0.z + b1 * p1.z + b2 * p2.z + t3 * p3.z,
  );
}

function buildCoreDotTemplates(seed: number): readonly CoreDotTemplate[] {
  const rand = mulberry32(seed);
  const templates: CoreDotTemplate[] = [];

  for (let i = 0; i < DOTS_PER_CORE; i++) {
    const isNucleus = i < NUCLEUS_DOT_END;
    const isHalo = i >= NUCLEUS_DOT_END && i < HALO_DOT_END;

    const baseRadius = isNucleus
      ? 0.03 + Math.pow(rand(), 0.85) * 0.095
      : isHalo
        ? 0.13 + Math.pow(rand(), 0.72) * 0.21
        : 0.17 + rand() * 0.21;

    const dirSign = (i & 1) === 0 ? 1 : -1;
    const orbitSpeed = isNucleus
      ? dirSign * (2.6 + rand() * 1.8)
      : isHalo
        ? dirSign * (1.5 + rand() * 1.6)
        : dirSign * (1.1 + rand() * 1.1);

    templates.push({
      baseRadius,
      baseTheta: rand() * TWO_PI,
      basePhi: Math.acos(rand() * 2 - 1),
      orbitSpeed,
      inclination: (rand() - 0.5) * Math.PI * 0.85,
      yaw: rand() * TWO_PI,
      wobbleFreq: 1.6 + rand() * 2.4,
      wobbleAmp: isNucleus ? 0.014 : 0.038 + rand() * 0.025,
      sizeFactor: isNucleus
        ? 1.18 + rand() * 0.36
        : isHalo
          ? 0.74 + rand() * 0.42
          : 0.68 + rand() * 0.34,
      whiteMix: isNucleus ? 0.45 + rand() * 0.35 : isHalo ? rand() * 0.18 : 0.22 + rand() * 0.24,
      streamOffset: ((i - HALO_DOT_END) / Math.max(1, DOTS_PER_CORE - HALO_DOT_END)) + rand() * 0.08,
      streamSpeed: 0.85 + rand() * 0.45,
      streamArcAngle: rand() * TWO_PI,
      streamArcBow: 0.08 + rand() * 0.16,
    });
  }

  return templates;
}

function getRoleScale(role: AgentRole, isProcess: boolean): number {
  if (isProcess) {
    return 0.82;
  }
  return AGENT_SWARM_CONFIG.roleScale[role];
}

function inferFallbackZone(hint: string, role: AgentRole, id: string): Zone {
  const lower = hint.toLowerCase();
  if (
    lower.includes('medulla') ||
    lower.includes('coord') ||
    lower.includes('plan') ||
    lower.includes('schema') ||
    lower.includes('contract') ||
    lower.includes('readme') ||
    lower.includes('doc')
  ) {
    return 'medulla';
  }
  if (
    lower.includes('cervical') ||
    lower.includes('clavicle') ||
    lower.includes('server') ||
    lower.includes('api') ||
    lower.includes('ws') ||
    lower.includes('socket') ||
    lower.includes('uvicorn') ||
    lower.includes('python') ||
    lower.includes('backend')
  ) {
    return 'cervical_clavicle';
  }
  if (
    lower.includes('thoracic') ||
    lower.includes('engine') ||
    lower.includes('shader') ||
    lower.includes('scene') ||
    lower.includes('swarm') ||
    lower.includes('hive') ||
    lower.includes('component') ||
    lower.includes('vite') ||
    lower.includes('tsc') ||
    lower.includes('node')
  ) {
    return 'thoracic';
  }
  if (
    lower.includes('cauda') ||
    lower.includes('test') ||
    lower.includes('qa') ||
    lower.includes('debug') ||
    lower.includes('verify') ||
    lower.includes('pytest') ||
    lower.includes('vitest') ||
    lower.includes('build')
  ) {
    return 'cauda_equina';
  }

  const h = hashString32(id);
  if (role === 'coordinator') {
    return 'medulla';
  }
  if (role === 'head') {
    return (h & 1) === 0 ? 'cervical_clavicle' : 'thoracic';
  }
  return ZONES[h % ZONES.length];
}

function extractPathFromProcessCmd(cmd: string): string | null {
  if (!cmd) {
    return null;
  }
  const tokens = cmd.trim().split(/\s+/);
  for (let i = tokens.length - 1; i >= 0; i--) {
    const raw = tokens[i].replace(/^["']+|["']+$/g, '');
    if (!raw || raw.startsWith('-')) {
      continue;
    }
    const looksLikeFile =
      raw.includes('/') ||
      raw.includes('\\') ||
      /\.(ts|tsx|js|jsx|mjs|cjs|py|json|css|html|md|glsl|sh|ps1|yaml|yml|toml)$/i.test(raw);
    if (looksLikeFile) {
      const normalized = normalizeRepoPath(raw);
      if (normalized.length > 0) {
        return normalized;
      }
    }
  }
  return null;
}

function createDynamicGeometry(
  pointCount: number,
  rand: () => number,
): {
  geometry: THREE.BufferGeometry;
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  phases: Float32Array;
  alphas: Float32Array;
  posAttr: THREE.BufferAttribute;
  colorAttr: THREE.BufferAttribute;
  sizeAttr: THREE.BufferAttribute;
  alphaAttr: THREE.BufferAttribute;
} {
  const positions = new Float32Array(pointCount * 3);
  const colors = new Float32Array(pointCount * 3);
  const sizes = new Float32Array(pointCount);
  const phases = new Float32Array(pointCount);
  const alphas = new Float32Array(pointCount); // zero-initialized => inactive dots invisible

  for (let i = 0; i < pointCount; i++) {
    const i3 = i * 3;
    positions[i3] = HIVE_CENTER.x;
    positions[i3 + 1] = HIVE_CENTER.y;
    positions[i3 + 2] = HIVE_CENTER.z;
    colors[i3] = RGB_WORKER[0];
    colors[i3 + 1] = RGB_WORKER[1];
    colors[i3 + 2] = RGB_WORKER[2];
    sizes[i] = 2.0;
    phases[i] = rand() * TWO_PI;
    alphas[i] = 0.0;
  }

  const posAttr = new THREE.BufferAttribute(positions, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const colorAttr = new THREE.BufferAttribute(colors, 3);
  colorAttr.setUsage(THREE.DynamicDrawUsage);
  const sizeAttr = new THREE.BufferAttribute(sizes, 1);
  sizeAttr.setUsage(THREE.DynamicDrawUsage);
  const phaseAttr = new THREE.BufferAttribute(phases, 1);
  const alphaAttr = new THREE.BufferAttribute(alphas, 1);
  alphaAttr.setUsage(THREE.DynamicDrawUsage);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', posAttr);
  geometry.setAttribute('aColor', colorAttr);
  geometry.setAttribute('aSize', sizeAttr);
  geometry.setAttribute('aPhase', phaseAttr);
  geometry.setAttribute('aAlpha', alphaAttr);

  return {
    geometry,
    positions,
    colors,
    sizes,
    phases,
    alphas,
    posAttr,
    colorAttr,
    sizeAttr,
    alphaAttr,
  };
}

/**
 * Animated 3D point-cloud Agent Swarm & Process Drone flock.
 * Pre-allocates 48 entity slots (2,304 swirling micro-swarm core dots + 1,344 ring-buffer wake dots)
 * driven by a smooth zero-teleport cubic Bezier flight & orbital state machine with zero per-frame allocations.
 */
export class AgentSwarmSystem {
  public readonly group: THREE.Group;
  public readonly corePoints: THREE.Points;
  public readonly wakePoints: THREE.Points;

  private readonly mainHive: MainHive;
  private readonly fileNodes: FileNodeSystem;
  private readonly material: THREE.ShaderMaterial;

  private readonly coreGeometry: THREE.BufferGeometry;
  private readonly corePositions: Float32Array;
  private readonly coreColors: Float32Array;
  private readonly coreSizes: Float32Array;
  private readonly coreAlphas: Float32Array;
  private readonly corePosAttr: THREE.BufferAttribute;
  private readonly coreColorAttr: THREE.BufferAttribute;
  private readonly coreSizeAttr: THREE.BufferAttribute;
  private readonly coreAlphaAttr: THREE.BufferAttribute;

  private readonly wakeGeometry: THREE.BufferGeometry;
  private readonly wakePositions: Float32Array;
  private readonly wakeColors: Float32Array;
  private readonly wakeSizes: Float32Array;
  private readonly wakeAlphas: Float32Array;
  private readonly wakePosAttr: THREE.BufferAttribute;
  private readonly wakeColorAttr: THREE.BufferAttribute;
  private readonly wakeSizeAttr: THREE.BufferAttribute;
  private readonly wakeAlphaAttr: THREE.BufferAttribute;

  private readonly dotTemplates: readonly CoreDotTemplate[];
  private readonly slots: readonly AgentSlot[];
  private readonly idToSlot: Map<string, number>;
  private readonly seenIds: Set<string>;

  private readonly pickablePool: readonly PickableAgentTarget[];
  private readonly pickableTargets: PickableAgentTarget[];

  // Pre-allocated scratch vectors for zero-allocation update()
  private readonly tmpHiveCenter: THREE.Vector3;
  private readonly tmpLaunch: THREE.Vector3;
  private readonly tmpDock: THREE.Vector3;
  private readonly tmpOrbitOffset: THREE.Vector3;
  private readonly tmpDir: THREE.Vector3;
  private readonly tmpOutward: THREE.Vector3;
  private readonly tmpPerpA: THREE.Vector3;
  private readonly tmpPerpB: THREE.Vector3;

  private lastElapsedTime = 0;
  private activeCount = 0;
  private dockedCount = 0;
  private buffersDirty = true;
  private disposed = false;

  constructor(
    sharedUniforms: SharedPointCloudUniforms,
    mainHive: MainHive,
    fileNodes: FileNodeSystem,
  ) {
    this.mainHive = mainHive;
    this.fileNodes = fileNodes;

    this.group = new THREE.Group();
    this.group.name = 'AgentSwarmSystem';

    this.material = createDynamicPointMaterial(sharedUniforms, {
      mouseScale: 0.45,
      baseAlpha: 1.0,
    });

    const rand = mulberry32(POINT_CLOUD_SEEDS.agentSwarm);
    this.dotTemplates = buildCoreDotTemplates(POINT_CLOUD_SEEDS.agentSwarm ^ 0x41c64e6d);

    const core = createDynamicGeometry(CORE_POINT_COUNT, rand);
    this.coreGeometry = core.geometry;
    this.corePositions = core.positions;
    this.coreColors = core.colors;
    this.coreSizes = core.sizes;
    this.coreAlphas = core.alphas;
    this.corePosAttr = core.posAttr;
    this.coreColorAttr = core.colorAttr;
    this.coreSizeAttr = core.sizeAttr;
    this.coreAlphaAttr = core.alphaAttr;

    const wake = createDynamicGeometry(WAKE_POINT_COUNT, rand);
    this.wakeGeometry = wake.geometry;
    this.wakePositions = wake.positions;
    this.wakeColors = wake.colors;
    this.wakeSizes = wake.sizes;
    this.wakeAlphas = wake.alphas;
    this.wakePosAttr = wake.posAttr;
    this.wakeColorAttr = wake.colorAttr;
    this.wakeSizeAttr = wake.sizeAttr;
    this.wakeAlphaAttr = wake.alphaAttr;

    this.corePoints = new THREE.Points(this.coreGeometry, this.material);
    this.corePoints.name = 'AgentSwarmCorePoints';
    this.corePoints.frustumCulled = false;

    this.wakePoints = new THREE.Points(this.wakeGeometry, this.material);
    this.wakePoints.name = 'AgentSwarmWakePoints';
    this.wakePoints.frustumCulled = false;

    this.group.add(this.wakePoints);
    this.group.add(this.corePoints);

    this.tmpHiveCenter = new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z);
    this.tmpLaunch = new THREE.Vector3();
    this.tmpDock = new THREE.Vector3();
    this.tmpOrbitOffset = new THREE.Vector3();
    this.tmpDir = new THREE.Vector3();
    this.tmpOutward = new THREE.Vector3();
    this.tmpPerpA = new THREE.Vector3();
    this.tmpPerpB = new THREE.Vector3();

    this.idToSlot = new Map<string, number>();
    this.seenIds = new Set<string>();

    const slots: AgentSlot[] = [];
    const pickablePool: PickableAgentTarget[] = [];
    const pickableTargets: PickableAgentTarget[] = [];

    for (let i = 0; i < MAX_AGENTS; i++) {
      slots.push({
        slotIndex: i,
        occupied: false,
        retiring: false,
        id: '',
        name: '',
        role: 'worker',
        status: 'idle',
        task: '',
        targetFile: null,
        normalizedTargetFile: '',
        targetLookupKey: '',
        fallbackZone: ZONES[i % ZONES.length],
        isProcess: false,
        updatedAt: 0,
        lastErrorStamp: -1,

        motionPhase: 'free',
        phaseTimer: 0,
        phaseDuration: 1,

        position: new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z),
        prevPosition: new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z),
        velocityDir: new THREE.Vector3(-1, 0, 0),
        speed: 0,

        bezierP0: new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z),
        bezierP1: new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z),
        bezierP2: new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z),
        bezierP3: new THREE.Vector3(HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z),
        orbitCenter: new THREE.Vector3(),

        orbitAngle: 0,
        orbitSpeed: 2.0,
        orbitRadius: AGENT_SWARM_CONFIG.orbitRadiusBase,
        orbitTiltX: 0.3,
        orbitYaw: 0,

        lissajousFreqA: 0.9,
        lissajousFreqB: 1.3,
        lissajousPhase: 0,
        arcBiasY: 0,
        arcBiasZ: 0,
        seedPhase: 0,

        dockAlpha: 0,
        crimsonBlend: 0,
        streamBlend: 0,
        roleScale: AGENT_SWARM_CONFIG.roleScale.worker,

        baseR: RGB_WORKER[0],
        baseG: RGB_WORKER[1],
        baseB: RGB_WORKER[2],

        wakeX: new Float32Array(WAKE_PER_AGENT),
        wakeY: new Float32Array(WAKE_PER_AGENT),
        wakeZ: new Float32Array(WAKE_PER_AGENT),
        wakeHead: 0,
        wakeCount: 0,
        wakeSampleAccum: 0,
      });

      const pickable: PickableAgentTarget = {
        id: '',
        name: '',
        role: 'worker',
        status: 'idle',
        task: '',
        targetFile: null,
        isProcess: false,
        position: new THREE.Vector3(),
        radius: AGENT_SWARM_CONFIG.pickRadius,
      };
      pickablePool.push(pickable);
      // Pre-grow backing store to MAX_AGENTS so subsequent push/length=0 avoids reallocations
      pickableTargets.push(pickable);
    }
    pickableTargets.length = 0;

    this.slots = slots;
    this.pickablePool = pickablePool;
    this.pickableTargets = pickableTargets;
  }

  public applySnapshot(
    agents: readonly AgentEntry[],
    processes: readonly ProcessEntry[],
  ): void {
    if (this.disposed) {
      return;
    }

    this.seenIds.clear();

    for (let i = 0; i < agents.length; i++) {
      const agent = agents[i];
      if (!agent || !agent.id) {
        continue;
      }
      this.seenIds.add(agent.id);
      this.upsertAgentInternal(
        agent.id,
        agent.name,
        agent.role,
        agent.status,
        agent.task,
        agent.targetFile,
        agent.updatedAt,
        true,
      );
    }

    for (let i = 0; i < processes.length; i++) {
      const proc = processes[i];
      if (!proc) {
        continue;
      }
      const id = `proc:${proc.pid}`;
      if (proc.status === 'running') {
        this.seenIds.add(id);
      }
      this.syncProcessEntry(proc, id);
    }

    // Smoothly return & retire any previously-tracked entity absent from the new snapshot
    for (let s = 0; s < MAX_AGENTS; s++) {
      const slot = this.slots[s];
      if (!slot.occupied || slot.retiring) {
        continue;
      }
      if (!this.seenIds.has(slot.id)) {
        this.retireSlotSmoothly(slot);
      }
    }

    this.recountStates();
    this.buffersDirty = true;
  }

  public upsertAgent(event: AgentUpdateEvent | AgentEntry): void {
    if (this.disposed || !event || !event.id) {
      return;
    }
    const updatedAt = 'updatedAt' in event ? event.updatedAt : event.timestamp;
    this.upsertAgentInternal(
      event.id,
      event.name,
      event.role,
      event.status,
      event.task,
      event.targetFile,
      updatedAt,
      false,
    );
    this.recountStates();
    this.buffersDirty = true;
  }

  public updateProcesses(processes: readonly ProcessEntry[]): void {
    if (this.disposed) {
      return;
    }

    this.seenIds.clear();

    for (let i = 0; i < processes.length; i++) {
      const proc = processes[i];
      if (!proc) {
        continue;
      }
      const id = `proc:${proc.pid}`;
      if (proc.status === 'running') {
        this.seenIds.add(id);
      }
      this.syncProcessEntry(proc, id);
    }

    // Any existing process drone missing from incoming process list returns smoothly to Hive and retires
    for (let s = 0; s < MAX_AGENTS; s++) {
      const slot = this.slots[s];
      if (!slot.occupied || !slot.isProcess || slot.retiring) {
        continue;
      }
      if (!this.seenIds.has(slot.id)) {
        this.retireSlotSmoothly(slot);
      }
    }

    this.recountStates();
    this.buffersDirty = true;
  }

  public update(dt: number, elapsedTime: number): void {
    if (this.disposed) {
      return;
    }

    const clampedDt = Number.isFinite(dt) ? clamp(dt, 0, 0.1) : 0;
    const safeTime = Number.isFinite(elapsedTime) ? elapsedTime : this.lastElapsedTime;
    this.lastElapsedTime = safeTime;

    let activeCount = 0;
    let dockedCount = 0;
    let anyOccupied = false;

    for (let s = 0; s < MAX_AGENTS; s++) {
      const slot = this.slots[s];
      if (!slot.occupied) {
        continue;
      }
      anyOccupied = true;

      slot.prevPosition.copy(slot.position);

      switch (slot.motionPhase) {
        case 'docked': {
          this.computeDockedPosition(slot, safeTime, slot.position);
          slot.crimsonBlend = Math.max(0, slot.crimsonBlend - clampedDt * 3.0);
          slot.streamBlend = Math.max(0, slot.streamBlend - clampedDt * 4.5);

          if (slot.retiring) {
            slot.dockAlpha = Math.max(0, slot.dockAlpha - clampedDt * 2.8);
            if (slot.dockAlpha <= 0.005) {
              this.releaseSlot(slot);
              continue;
            }
          } else if (slot.dockAlpha < 1.0) {
            slot.dockAlpha = Math.min(1.0, slot.dockAlpha + clampedDt * 3.2);
          }
          break;
        }

        case 'launching':
        case 'retargeting': {
          slot.phaseTimer += clampedDt;
          slot.crimsonBlend = Math.max(0, slot.crimsonBlend - clampedDt * 3.0);
          slot.streamBlend = Math.max(0, slot.streamBlend - clampedDt * 4.0);
          if (slot.dockAlpha < 1.0) {
            slot.dockAlpha = Math.min(1.0, slot.dockAlpha + clampedDt * 4.0);
          }

          // Track live target node position so arrival is C0 continuous even if file node is moving
          this.fileNodes.getTargetPosition(
            slot.targetLookupKey,
            slot.fallbackZone,
            slot.orbitCenter,
          );
          this.computeOrbitOffset(slot, slot.orbitAngle, this.tmpOrbitOffset);
          slot.bezierP3.copy(slot.orbitCenter).add(this.tmpOrbitOffset);

          const progress = slot.phaseDuration > 1e-5 ? slot.phaseTimer / slot.phaseDuration : 1;
          if (progress >= 1.0) {
            slot.position.copy(slot.bezierP3);
            slot.motionPhase = 'orbiting';
            slot.phaseTimer = 0;
          } else {
            const eased = easeInOutCubic(progress);
            evaluateCubicBezier(
              slot.bezierP0,
              slot.bezierP1,
              slot.bezierP2,
              slot.bezierP3,
              eased,
              slot.position,
            );
          }
          break;
        }

        case 'orbiting': {
          slot.orbitAngle += slot.orbitSpeed * clampedDt;
          if (slot.orbitAngle > TWO_PI) {
            slot.orbitAngle -= TWO_PI;
          } else if (slot.orbitAngle < -TWO_PI) {
            slot.orbitAngle += TWO_PI;
          }

          slot.crimsonBlend = Math.max(0, slot.crimsonBlend - clampedDt * 3.5);
          slot.streamBlend = Math.min(1.0, slot.streamBlend + clampedDt * 3.4);
          if (slot.dockAlpha < 1.0) {
            slot.dockAlpha = Math.min(1.0, slot.dockAlpha + clampedDt * 4.0);
          }

          this.fileNodes.getTargetPosition(
            slot.targetLookupKey,
            slot.fallbackZone,
            slot.orbitCenter,
          );
          this.computeOrbitOffset(slot, slot.orbitAngle, this.tmpOrbitOffset);
          slot.position.copy(slot.orbitCenter).add(this.tmpOrbitOffset);
          break;
        }

        case 'error_stutter': {
          slot.phaseTimer += clampedDt;
          slot.crimsonBlend = 1.0;
          slot.streamBlend = Math.max(0, slot.streamBlend - clampedDt * 6.0);
          if (slot.dockAlpha < 1.0) {
            slot.dockAlpha = Math.min(1.0, slot.dockAlpha + clampedDt * 4.0);
          }

          const progress = slot.phaseDuration > 1e-5 ? slot.phaseTimer / slot.phaseDuration : 1;
          const amp = (1 - clamp(progress, 0, 1) * 0.5) * 0.16 * slot.roleScale;
          const pt = slot.phaseTimer;
          const sp = slot.seedPhase;

          const jx =
            Math.sin(pt * 62.0 + sp) * amp + Math.cos(pt * 97.0 + sp * 1.7) * amp * 0.42;
          const jy = Math.cos(pt * 71.0 + sp * 1.3) * amp;
          const jz = Math.sin(pt * 83.0 + sp * 2.1) * amp;
          slot.position.set(slot.bezierP0.x + jx, slot.bezierP0.y + jy, slot.bezierP0.z + jz);

          if (progress >= 1.0) {
            // Automatically fly smoothly back into Main Hive after crimson stutter!
            this.beginReturnFlight(slot, safeTime);
          }
          break;
        }

        case 'returning': {
          slot.phaseTimer += clampedDt;
          slot.crimsonBlend = Math.max(0, slot.crimsonBlend - clampedDt * 2.2);
          slot.streamBlend = Math.max(0, slot.streamBlend - clampedDt * 4.5);

          // Dynamically track live Main Hive docking slot so arrival merges seamlessly into Hive patrol
          this.computeDockedPosition(slot, safeTime, slot.bezierP3);

          const progress = slot.phaseDuration > 1e-5 ? slot.phaseTimer / slot.phaseDuration : 1;
          if (slot.retiring && progress > 0.78) {
            // Smoothly dissolve into Hive core during final 22% inside Hive perimeter
            slot.dockAlpha = clamp((1.0 - progress) / 0.22, 0, 1);
          }

          if (progress >= 1.0) {
            if (slot.retiring) {
              this.releaseSlot(slot);
              continue;
            }
            slot.position.copy(slot.bezierP3);
            slot.motionPhase = 'docked';
            slot.phaseTimer = 0;
            slot.dockAlpha = 1.0;
          } else {
            const eased = easeInOutCubic(progress);
            evaluateCubicBezier(
              slot.bezierP0,
              slot.bezierP1,
              slot.bezierP2,
              slot.bezierP3,
              eased,
              slot.position,
            );
          }
          break;
        }

        case 'free':
        default: {
          this.releaseSlot(slot);
          continue;
        }
      }

      // Compute instantaneous velocity direction & speed (zero allocations)
      if (clampedDt > 1e-5) {
        const vx = (slot.position.x - slot.prevPosition.x) / clampedDt;
        const vy = (slot.position.y - slot.prevPosition.y) / clampedDt;
        const vz = (slot.position.z - slot.prevPosition.z) / clampedDt;
        const spd = Math.sqrt(vx * vx + vy * vy + vz * vz);
        slot.speed = spd;
        if (spd > 1e-3) {
          const invSpd = 1 / spd;
          const blend = clamp(clampedDt * 12.0, 0, 1);
          slot.velocityDir.x += (vx * invSpd - slot.velocityDir.x) * blend;
          slot.velocityDir.y += (vy * invSpd - slot.velocityDir.y) * blend;
          slot.velocityDir.z += (vz * invSpd - slot.velocityDir.z) * blend;
          const vLen = slot.velocityDir.length();
          if (vLen > 1e-4) {
            slot.velocityDir.multiplyScalar(1 / vLen);
          }
        }
      }

      // Update pre-allocated ring-buffer trailing wake
      this.updateSlotWakeRing(slot, clampedDt);

      // Write animated 48-dot micro-swarm core + 28-point luminous wake to GPU typed arrays
      this.writeSlotCorePoints(slot, safeTime);
      this.writeSlotWakePoints(slot);

      if (slot.motionPhase === 'docked') {
        if (!slot.retiring) {
          dockedCount++;
        }
      } else {
        activeCount++;
      }
    }

    this.activeCount = activeCount;
    this.dockedCount = dockedCount;

    if (anyOccupied || this.buffersDirty) {
      this.corePosAttr.needsUpdate = true;
      this.coreColorAttr.needsUpdate = true;
      this.coreSizeAttr.needsUpdate = true;
      this.coreAlphaAttr.needsUpdate = true;

      this.wakePosAttr.needsUpdate = true;
      this.wakeColorAttr.needsUpdate = true;
      this.wakeSizeAttr.needsUpdate = true;
      this.wakeAlphaAttr.needsUpdate = true;
      this.buffersDirty = false;
    }
  }

  public getPickableTargets(): readonly PickableAgentTarget[] {
    this.pickableTargets.length = 0;
    if (this.disposed) {
      return this.pickableTargets;
    }

    let writeIdx = 0;
    for (let s = 0; s < MAX_AGENTS; s++) {
      const slot = this.slots[s];
      if (!slot.occupied || slot.retiring) {
        continue;
      }
      const item = this.pickablePool[writeIdx++];
      item.id = slot.id;
      item.name = slot.name;
      item.role = slot.role;
      item.status = slot.status;
      item.task = slot.task;
      item.targetFile = slot.targetFile;
      item.isProcess = slot.isProcess;
      item.position.copy(slot.position);
      item.radius = AGENT_SWARM_CONFIG.pickRadius * slot.roleScale;
      this.pickableTargets.push(item);
    }

    return this.pickableTargets;
  }

  public getAgentWorldPosition(id: string, out?: THREE.Vector3): THREE.Vector3 | null {
    if (this.disposed) {
      return null;
    }
    const slotIndex = this.idToSlot.get(id);
    if (slotIndex === undefined) {
      return null;
    }
    const slot = this.slots[slotIndex];
    if (!slot.occupied) {
      return null;
    }
    if (out) {
      return out.copy(slot.position);
    }
    return slot.position.clone();
  }

  public getActiveCount(): number {
    return this.activeCount;
  }

  public getDockedCount(): number {
    return this.dockedCount;
  }

  public getTotalPointCount(): number {
    return TOTAL_POINT_COUNT;
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.coreGeometry.dispose();
    this.wakeGeometry.dispose();
    this.material.dispose();
    this.group.clear();
    this.idToSlot.clear();
    this.seenIds.clear();
    this.pickableTargets.length = 0;
    this.activeCount = 0;
    this.dockedCount = 0;
  }

  private upsertAgentInternal(
    id: string,
    name: string,
    role: AgentRole,
    status: AgentStatus,
    task: string,
    targetFile: string | null,
    updatedAt: number,
    fromSnapshot: boolean,
  ): void {
    const normalizedTarget = targetFile ? normalizeRepoPath(targetFile) : '';
    const existingIdx = this.idToSlot.get(id);

    if (existingIdx !== undefined) {
      const slot = this.slots[existingIdx];
      const prevStatus = slot.status;
      const prevTarget = slot.normalizedTargetFile;
      const prevUpdatedAt = slot.updatedAt;
      const targetChanged = normalizedTarget !== prevTarget;

      slot.retiring = false;
      slot.isProcess = false;
      slot.name = name || id;
      slot.role = role;
      slot.status = status;
      slot.task = task || '';
      slot.targetFile = targetFile;
      slot.normalizedTargetFile = normalizedTarget;
      slot.targetLookupKey = normalizedTarget || `agent/${id}`;
      slot.fallbackZone = inferFallbackZone(normalizedTarget || task || name, role, id);
      slot.updatedAt = Number.isFinite(updatedAt) ? updatedAt : prevUpdatedAt;
      this.applyRoleAppearance(slot);

      this.transitionExistingSlot(
        slot,
        status,
        prevStatus,
        targetChanged,
        updatedAt > prevUpdatedAt,
      );
      return;
    }

    const slot = this.claimSlot(false);
    if (!slot) {
      return;
    }

    this.initializeSlotMetadata(
      slot,
      id,
      name || id,
      role,
      status,
      task || '',
      targetFile,
      normalizedTarget,
      normalizedTarget || `agent/${id}`,
      inferFallbackZone(normalizedTarget || task || name, role, id),
      false,
      Number.isFinite(updatedAt) ? updatedAt : 0,
    );

    if (status === 'working') {
      this.mainHive.getLaunchPoint(slot.slotIndex, slot.position);
      slot.prevPosition.copy(slot.position);
      slot.dockAlpha = 1.0;
      this.beginLaunchFlight(slot, true);
    } else if (status === 'error') {
      slot.lastErrorStamp = slot.updatedAt;
      if (normalizedTarget) {
        this.fileNodes.getTargetPosition(
          slot.targetLookupKey,
          slot.fallbackZone,
          slot.orbitCenter,
        );
        this.computeOrbitOffset(slot, slot.orbitAngle, this.tmpOrbitOffset);
        slot.position.copy(slot.orbitCenter).add(this.tmpOrbitOffset);
      } else {
        this.mainHive.getLaunchPoint(slot.slotIndex, slot.position);
      }
      slot.prevPosition.copy(slot.position);
      slot.dockAlpha = 1.0;
      this.beginErrorStutter(slot);
    } else {
      // Initial snapshot idle/completed agents start smoothly docked inside Main Hive
      this.computeDockedPosition(slot, this.lastElapsedTime, slot.position);
      slot.prevPosition.copy(slot.position);
      slot.motionPhase = 'docked';
      slot.phaseTimer = 0;
      slot.dockAlpha = fromSnapshot ? 1.0 : 0.05;
    }

    // Immediate GPU buffer write so frame 0 renders accurate coordinates even before first update()
    this.writeSlotCorePoints(slot, this.lastElapsedTime);
    this.writeSlotWakePoints(slot);
  }

  private syncProcessEntry(proc: ProcessEntry, id: string): void {
    const existingIdx = this.idToSlot.get(id);

    if (proc.status === 'exited') {
      if (existingIdx !== undefined) {
        const slot = this.slots[existingIdx];
        if (!slot.retiring) {
          this.retireSlotSmoothly(slot);
        }
      }
      return;
    }

    const inferredPath = extractPathFromProcessCmd(proc.cmd);
    const lookupKey = inferredPath ?? `process/${proc.name || 'proc'}/${proc.pid}`;
    const fallbackZone = inferFallbackZone(
      `${proc.name} ${proc.cmd}`,
      'worker',
      id,
    );

    if (existingIdx !== undefined) {
      const slot = this.slots[existingIdx];
      const targetChanged = lookupKey !== slot.targetLookupKey;
      slot.retiring = false;
      slot.name = proc.name || id;
      slot.task = proc.cmd || proc.name || id;
      slot.status = 'working';
      slot.targetFile = inferredPath;
      slot.normalizedTargetFile = inferredPath ?? '';
      slot.targetLookupKey = lookupKey;
      slot.fallbackZone = fallbackZone;

      if (slot.motionPhase === 'docked' || slot.motionPhase === 'returning') {
        this.beginLaunchFlight(slot, false);
      } else if (targetChanged) {
        this.beginRetargetFlight(slot);
      }
      return;
    }

    const slot = this.claimSlot(true);
    if (!slot) {
      return;
    }

    this.initializeSlotMetadata(
      slot,
      id,
      proc.name || id,
      'worker',
      'working',
      proc.cmd || proc.name || id,
      inferredPath,
      inferredPath ?? '',
      lookupKey,
      fallbackZone,
      true,
      0,
    );

    this.mainHive.getLaunchPoint(slot.slotIndex, slot.position);
    slot.prevPosition.copy(slot.position);
    slot.dockAlpha = 1.0;
    this.beginLaunchFlight(slot, true);
    this.writeSlotCorePoints(slot, this.lastElapsedTime);
    this.writeSlotWakePoints(slot);
  }

  private transitionExistingSlot(
    slot: AgentSlot,
    nextStatus: AgentStatus,
    prevStatus: AgentStatus,
    targetChanged: boolean,
    isNewerTimestamp: boolean,
  ): void {
    if (nextStatus === 'working') {
      if (
        slot.motionPhase === 'docked' ||
        slot.motionPhase === 'returning' ||
        slot.motionPhase === 'free'
      ) {
        this.beginLaunchFlight(slot, false);
      } else if (slot.motionPhase === 'error_stutter') {
        this.beginRetargetFlight(slot);
      } else if (targetChanged) {
        this.beginRetargetFlight(slot);
      }
      return;
    }

    if (nextStatus === 'completed' || nextStatus === 'idle') {
      if (
        slot.motionPhase === 'launching' ||
        slot.motionPhase === 'orbiting' ||
        slot.motionPhase === 'retargeting' ||
        slot.motionPhase === 'error_stutter'
      ) {
        this.beginReturnFlight(slot, this.lastElapsedTime);
      }
      return;
    }

    if (nextStatus === 'error') {
      const shouldTriggerError =
        prevStatus !== 'error' || (isNewerTimestamp && slot.updatedAt !== slot.lastErrorStamp);
      if (shouldTriggerError && slot.motionPhase !== 'error_stutter') {
        slot.lastErrorStamp = slot.updatedAt;
        this.beginErrorStutter(slot);
      }
    }
  }

  private retireSlotSmoothly(slot: AgentSlot): void {
    slot.retiring = true;
    slot.status = 'completed';
    if (
      slot.motionPhase === 'launching' ||
      slot.motionPhase === 'orbiting' ||
      slot.motionPhase === 'retargeting' ||
      slot.motionPhase === 'error_stutter'
    ) {
      this.beginReturnFlight(slot, this.lastElapsedTime);
    }
    // If already 'returning', it continues to Main Hive and retires upon docking.
    // If already 'docked', update() smoothly fades dockAlpha -> 0 inside Hive and releases slot.
  }

  private initializeSlotMetadata(
    slot: AgentSlot,
    id: string,
    name: string,
    role: AgentRole,
    status: AgentStatus,
    task: string,
    targetFile: string | null,
    normalizedTargetFile: string,
    targetLookupKey: string,
    fallbackZone: Zone,
    isProcess: boolean,
    updatedAt: number,
  ): void {
    const h = hashString32(id);
    const u1 = ((h & 0xffff) / 65535) * 2 - 1;
    const u2 = (((h >>> 16) & 0xffff) / 65535) * 2 - 1;

    slot.occupied = true;
    slot.retiring = false;
    slot.id = id;
    slot.name = name;
    slot.role = role;
    slot.status = status;
    slot.task = task;
    slot.targetFile = targetFile;
    slot.normalizedTargetFile = normalizedTargetFile;
    slot.targetLookupKey = targetLookupKey;
    slot.fallbackZone = fallbackZone;
    slot.isProcess = isProcess;
    slot.updatedAt = updatedAt;
    slot.lastErrorStamp = -1;

    slot.orbitAngle = (h % 360) * (TWO_PI / 360);
    const orbitDir = (h & 1) === 0 ? 1 : -1;
    slot.orbitSpeed = orbitDir * (1.75 + (((h >>> 4) & 0xff) / 255) * 0.95);
    const roleOrbitFactor = isProcess
      ? 0.88
      : role === 'coordinator'
        ? 1.24
        : role === 'head'
          ? 1.08
          : 0.94;
    slot.orbitRadius =
      AGENT_SWARM_CONFIG.orbitRadiusBase * roleOrbitFactor + u1 * 0.08;
    slot.orbitTiltX = 0.25 + Math.abs(u1) * 0.85;
    slot.orbitYaw = u2 * Math.PI;

    slot.lissajousFreqA = 0.72 + Math.abs(u1) * 0.45;
    slot.lissajousFreqB = 1.05 + Math.abs(u2) * 0.55;
    slot.lissajousPhase = ((h >>> 8) & 0xff) * (TWO_PI / 255);
    slot.arcBiasY = u1;
    slot.arcBiasZ = u2;
    slot.seedPhase = ((h >>> 12) & 0xfff) * (TWO_PI / 4095);

    slot.crimsonBlend = 0;
    slot.streamBlend = 0;
    slot.speed = 0;
    slot.velocityDir.set(-1, 0, 0);

    slot.wakeHead = 0;
    slot.wakeCount = 0;
    slot.wakeSampleAccum = 0;

    this.applyRoleAppearance(slot);
    this.idToSlot.set(id, slot.slotIndex);
  }

  private applyRoleAppearance(slot: AgentSlot): void {
    slot.roleScale = getRoleScale(slot.role, slot.isProcess);
    const rgb = slot.isProcess
      ? RGB_PROCESS
      : slot.role === 'coordinator'
        ? RGB_COORDINATOR
        : slot.role === 'head'
          ? RGB_HEAD
          : RGB_WORKER;
    slot.baseR = rgb[0];
    slot.baseG = rgb[1];
    slot.baseB = rgb[2];
  }

  private claimSlot(isProcess: boolean): AgentSlot | null {
    // 1. Prefer completely free slot
    for (let s = 0; s < MAX_AGENTS; s++) {
      if (!this.slots[s].occupied) {
        return this.slots[s];
      }
    }

    // 2. Reuse a docked retiring slot immediately if at capacity
    for (let s = 0; s < MAX_AGENTS; s++) {
      const slot = this.slots[s];
      if (slot.retiring && slot.motionPhase === 'docked') {
        this.releaseSlot(slot);
        return slot;
      }
    }

    // 3. Real agents can preempt a retiring process drone if pool is full
    if (!isProcess) {
      for (let s = 0; s < MAX_AGENTS; s++) {
        const slot = this.slots[s];
        if (slot.isProcess && slot.retiring) {
          this.releaseSlot(slot);
          return slot;
        }
      }
    }

    return null;
  }

  private releaseSlot(slot: AgentSlot): void {
    if (slot.id) {
      const mapped = this.idToSlot.get(slot.id);
      if (mapped === slot.slotIndex) {
        this.idToSlot.delete(slot.id);
      }
    }
    slot.occupied = false;
    slot.retiring = false;
    slot.id = '';
    slot.motionPhase = 'free';
    slot.dockAlpha = 0;
    slot.crimsonBlend = 0;
    slot.streamBlend = 0;
    slot.wakeCount = 0;
    slot.wakeHead = 0;
    slot.wakeSampleAccum = 0;

    // Explicitly zero all core & wake alpha values so inactive vertices are 100% invisible
    const coreBase = slot.slotIndex * DOTS_PER_CORE;
    for (let i = 0; i < DOTS_PER_CORE; i++) {
      this.coreAlphas[coreBase + i] = 0.0;
    }
    const wakeBase = slot.slotIndex * WAKE_PER_AGENT;
    for (let i = 0; i < WAKE_PER_AGENT; i++) {
      this.wakeAlphas[wakeBase + i] = 0.0;
    }
    this.buffersDirty = true;
  }

  private computeDockedPosition(
    slot: AgentSlot,
    elapsedTime: number,
    out: THREE.Vector3,
  ): THREE.Vector3 {
    this.mainHive.getDockingSlot(slot.slotIndex, elapsedTime, out);
    // Subtle per-agent 3D Lissajous modulation keeping total radius strictly inside Main Hive
    const lx = 0.065 * Math.sin(elapsedTime * slot.lissajousFreqA + slot.lissajousPhase);
    const ly = 0.055 * Math.sin(elapsedTime * slot.lissajousFreqB + slot.lissajousPhase * 1.4);
    const lz = 0.065 * Math.cos(elapsedTime * slot.lissajousFreqA * 0.85 + slot.lissajousPhase);
    return out.set(out.x + lx, out.y + ly, out.z + lz);
  }

  private computeOrbitOffset(
    slot: AgentSlot,
    angle: number,
    out: THREE.Vector3,
  ): THREE.Vector3 {
    const r = slot.orbitRadius;
    const lx = r * Math.cos(angle);
    const ly = 0.14 * r * Math.sin(angle * 2.0);
    const lz = r * Math.sin(angle);

    const cosT = Math.cos(slot.orbitTiltX);
    const sinT = Math.sin(slot.orbitTiltX);
    const y1 = ly * cosT - lz * sinT;
    const z1 = ly * sinT + lz * cosT;

    const cosY = Math.cos(slot.orbitYaw);
    const sinY = Math.sin(slot.orbitYaw);
    const x2 = lx * cosY + z1 * sinY;
    const z2 = -lx * sinY + z1 * cosY;

    return out.set(x2, y1, z2);
  }

  private beginLaunchFlight(slot: AgentSlot, freshFromLaunchPoint: boolean): void {
    this.mainHive.getCenter(this.tmpHiveCenter);
    this.mainHive.getLaunchPoint(slot.slotIndex, this.tmpLaunch);

    if (freshFromLaunchPoint) {
      slot.bezierP0.copy(this.tmpLaunch);
      slot.position.copy(this.tmpLaunch);
    } else {
      // Zero-teleport launch: start seamlessly from live position and sweep outward through launch point
      slot.bezierP0.copy(slot.position);
    }

    this.fileNodes.getTargetPosition(
      slot.targetLookupKey,
      slot.fallbackZone,
      slot.orbitCenter,
    );
    this.computeOrbitOffset(slot, slot.orbitAngle, this.tmpOrbitOffset);
    slot.bezierP3.copy(slot.orbitCenter).add(this.tmpOrbitOffset);

    const span = slot.bezierP0.distanceTo(slot.bezierP3);

    // Outward launch vector exiting Hive perimeter facing the spinal body
    this.tmpOutward.subVectors(this.tmpLaunch, this.tmpHiveCenter);
    const outLen = this.tmpOutward.length();
    if (outLen > 1e-4) {
      this.tmpOutward.multiplyScalar(1 / outLen);
    } else {
      this.tmpOutward.set(-1, 0.2, 0);
    }

    const p1Push = clamp(span * 0.28, 2.1, 4.4);
    slot.bezierP1.set(
      this.tmpLaunch.x + this.tmpOutward.x * p1Push,
      this.tmpLaunch.y + this.tmpOutward.y * p1Push + 1.35 + slot.arcBiasY * 1.45,
      this.tmpLaunch.z + this.tmpOutward.z * p1Push + slot.arcBiasZ * 2.35,
    );

    // Approach target tangentially from elevated/lateral arc
    this.tmpDir.subVectors(slot.bezierP0, slot.bezierP3);
    const dirLen = this.tmpDir.length();
    if (dirLen > 1e-4) {
      this.tmpDir.multiplyScalar(1 / dirLen);
    } else {
      this.tmpDir.set(1, 0.3, 0);
    }
    const p2Pull = clamp(span * 0.3, 1.7, 3.8);
    slot.bezierP2.set(
      slot.bezierP3.x + this.tmpDir.x * p2Pull,
      slot.bezierP3.y + this.tmpDir.y * p2Pull + 0.95 + slot.arcBiasY * 1.05,
      slot.bezierP3.z + this.tmpDir.z * p2Pull + slot.arcBiasZ * 1.85,
    );

    slot.motionPhase = 'launching';
    slot.phaseTimer = 0;
    slot.phaseDuration = AGENT_SWARM_CONFIG.launchDurationSec;
  }

  private beginRetargetFlight(slot: AgentSlot): void {
    slot.bezierP0.copy(slot.position);

    this.fileNodes.getTargetPosition(
      slot.targetLookupKey,
      slot.fallbackZone,
      slot.orbitCenter,
    );
    this.computeOrbitOffset(slot, slot.orbitAngle, this.tmpOrbitOffset);
    slot.bezierP3.copy(slot.orbitCenter).add(this.tmpOrbitOffset);

    const span = slot.bezierP0.distanceTo(slot.bezierP3);

    // Bow gracefully outward around the spinal column so retarget arcs never clip harshly through core
    const radialLen = Math.sqrt(
      slot.bezierP0.x * slot.bezierP0.x + slot.bezierP0.z * slot.bezierP0.z,
    );
    if (radialLen > 1e-3) {
      this.tmpOutward.set(slot.bezierP0.x / radialLen, 0, slot.bezierP0.z / radialLen);
    } else {
      this.tmpOutward.set(1, 0, 0);
    }

    const bow = clamp(span * 0.34, 1.15, 3.1);
    const velPush = clamp(span * 0.22, 0.75, 2.2);

    slot.bezierP1.set(
      slot.bezierP0.x + slot.velocityDir.x * velPush + this.tmpOutward.x * bow * 0.55,
      slot.bezierP0.y + slot.velocityDir.y * velPush + slot.arcBiasY * 0.85,
      slot.bezierP0.z +
        slot.velocityDir.z * velPush +
        this.tmpOutward.z * bow * 0.55 +
        slot.arcBiasZ * 1.1,
    );

    this.tmpDir.subVectors(slot.bezierP0, slot.bezierP3);
    const dirLen = this.tmpDir.length();
    if (dirLen > 1e-4) {
      this.tmpDir.multiplyScalar(1 / dirLen);
    } else {
      this.tmpDir.set(0, 1, 0);
    }

    const pull = clamp(span * 0.28, 0.9, 2.5);
    slot.bezierP2.set(
      slot.bezierP3.x + this.tmpDir.x * pull + this.tmpOutward.x * bow * 0.65,
      slot.bezierP3.y + this.tmpDir.y * pull - slot.arcBiasY * 0.65,
      slot.bezierP3.z + this.tmpDir.z * pull + this.tmpOutward.z * bow * 0.65 - slot.arcBiasZ * 0.9,
    );

    slot.motionPhase = 'retargeting';
    slot.phaseTimer = 0;
    slot.phaseDuration = AGENT_SWARM_CONFIG.launchDurationSec;
  }

  private beginReturnFlight(slot: AgentSlot, elapsedTime: number): void {
    slot.bezierP0.copy(slot.position);
    this.mainHive.getCenter(this.tmpHiveCenter);

    // Predict approximate arrival docking point to shape graceful inbound corridor control points
    this.computeDockedPosition(
      slot,
      elapsedTime + AGENT_SWARM_CONFIG.returnDurationSec,
      this.tmpDock,
    );
    slot.bezierP3.copy(this.tmpDock);

    const span = slot.bezierP0.distanceTo(slot.bezierP3);

    // Opposite-side sweeping return arc (distinct lower/lateral lane vs. outbound launch lane)
    this.tmpDir.subVectors(slot.bezierP3, slot.bezierP0);
    const dirLen = this.tmpDir.length();
    if (dirLen > 1e-4) {
      this.tmpDir.multiplyScalar(1 / dirLen);
    } else {
      this.tmpDir.set(1, 0.2, 0);
    }

    const p1Push = clamp(span * 0.28, 1.5, 4.0);
    slot.bezierP1.set(
      slot.bezierP0.x + this.tmpDir.x * p1Push,
      slot.bezierP0.y + this.tmpDir.y * p1Push - 1.05 - slot.arcBiasY * 1.2,
      slot.bezierP0.z + this.tmpDir.z * p1Push - slot.arcBiasZ * 2.1,
    );

    this.tmpOutward.subVectors(slot.bezierP0, this.tmpHiveCenter);
    const outLen = this.tmpOutward.length();
    if (outLen > 1e-4) {
      this.tmpOutward.multiplyScalar(1 / outLen);
    } else {
      this.tmpOutward.set(-1, 0, 0);
    }
    const hiveApproach = HIVE_RADIUS * 1.38;
    slot.bezierP2.set(
      this.tmpHiveCenter.x + this.tmpOutward.x * hiveApproach,
      this.tmpHiveCenter.y + this.tmpOutward.y * hiveApproach - 0.65 - slot.arcBiasY * 0.9,
      this.tmpHiveCenter.z + this.tmpOutward.z * hiveApproach - slot.arcBiasZ * 1.55,
    );

    slot.motionPhase = 'returning';
    slot.phaseTimer = 0;
    slot.phaseDuration = AGENT_SWARM_CONFIG.returnDurationSec;
  }

  private beginErrorStutter(slot: AgentSlot): void {
    slot.bezierP0.copy(slot.position);
    slot.motionPhase = 'error_stutter';
    slot.phaseTimer = 0;
    slot.phaseDuration = AGENT_SWARM_CONFIG.errorStutterSec;
    slot.crimsonBlend = 1.0;
  }

  private updateSlotWakeRing(slot: AgentSlot, dt: number): void {
    if (slot.wakeCount === 0) {
      slot.wakeHead = 0;
      slot.wakeX[0] = slot.position.x;
      slot.wakeY[0] = slot.position.y;
      slot.wakeZ[0] = slot.position.z;
      slot.wakeCount = 1;
      slot.wakeSampleAccum = 0;
      return;
    }

    const interval =
      slot.motionPhase === 'launching' ||
      slot.motionPhase === 'retargeting' ||
      slot.motionPhase === 'returning'
        ? 0.02
        : slot.motionPhase === 'orbiting'
          ? 0.026
          : slot.motionPhase === 'error_stutter'
            ? 0.018
            : 0.045;

    slot.wakeSampleAccum += dt;
    if (slot.wakeSampleAccum >= interval) {
      slot.wakeSampleAccum = slot.wakeSampleAccum % interval;
      slot.wakeHead = (slot.wakeHead + 1) % WAKE_PER_AGENT;
      slot.wakeX[slot.wakeHead] = slot.position.x;
      slot.wakeY[slot.wakeHead] = slot.position.y;
      slot.wakeZ[slot.wakeHead] = slot.position.z;
      if (slot.wakeCount < WAKE_PER_AGENT) {
        slot.wakeCount++;
      }
    }
  }

  private writeSlotCorePoints(slot: AgentSlot, elapsedTime: number): void {
    const baseIdx = slot.slotIndex * DOTS_PER_CORE;
    const scale = slot.roleScale;
    const px = slot.position.x;
    const py = slot.position.y;
    const pz = slot.position.z;

    const isFlying =
      slot.motionPhase === 'launching' ||
      slot.motionPhase === 'retargeting' ||
      slot.motionPhase === 'returning';
    const isDocked = slot.motionPhase === 'docked';
    const isError = slot.motionPhase === 'error_stutter';

    const radiusScale = isDocked
      ? 0.78 * scale
      : isError
        ? (1.18 + 0.14 * Math.sin(elapsedTime * 54.0 + slot.seedPhase)) * scale
        : isFlying
          ? 0.94 * scale
          : 1.04 * scale;

    const swirlRate = isDocked ? 0.62 : isFlying ? 1.25 : isError ? 2.4 : 1.48;
    const stretchFactor = isFlying ? clamp(slot.speed * 0.014, 0, 0.22) * scale : 0;

    // Pre-compute inward stream basis vectors from agent position toward target file node
    const streamBlend = slot.streamBlend;
    let toTx = 0;
    let toTy = 0;
    let toTz = 0;
    if (streamBlend > 0.005) {
      toTx = slot.orbitCenter.x - px;
      toTy = slot.orbitCenter.y - py;
      toTz = slot.orbitCenter.z - pz;
      const toLen = Math.sqrt(toTx * toTx + toTy * toTy + toTz * toTz);
      if (toLen > 1e-4) {
        this.tmpDir.set(toTx / toLen, toTy / toLen, toTz / toLen);
      } else {
        this.tmpDir.set(0, 1, 0);
      }
      // Orthonormal basis perpendicular to agent->file vector for helical energy streams
      if (Math.abs(this.tmpDir.y) < 0.9) {
        this.tmpPerpA.set(0, 1, 0).cross(this.tmpDir).normalize();
      } else {
        this.tmpPerpA.set(1, 0, 0).cross(this.tmpDir).normalize();
      }
      this.tmpPerpB.crossVectors(this.tmpDir, this.tmpPerpA);
    }

    const crimson = slot.crimsonBlend;
    const dockAlpha = slot.dockAlpha;
    const vx = slot.velocityDir.x;
    const vy = slot.velocityDir.y;
    const vz = slot.velocityDir.z;

    for (let i = 0; i < DOTS_PER_CORE; i++) {
      const tpl = this.dotTemplates[i];
      const vIdx = baseIdx + i;
      const v3 = vIdx * 3;

      const theta = tpl.baseTheta + elapsedTime * tpl.orbitSpeed * swirlRate + slot.seedPhase;
      const wobble =
        1.0 +
        tpl.wobbleAmp * Math.sin(elapsedTime * tpl.wobbleFreq + tpl.basePhi + slot.seedPhase);
      const r = tpl.baseRadius * radiusScale * wobble;

      const sinPhi = Math.sin(tpl.basePhi);
      const lx = r * sinPhi * Math.cos(theta);
      const ly = r * Math.cos(tpl.basePhi);
      const lz = r * sinPhi * Math.sin(theta);

      const cosInc = Math.cos(tpl.inclination);
      const sinInc = Math.sin(tpl.inclination);
      const y1 = ly * cosInc - lz * sinInc;
      const z1 = ly * sinInc + lz * cosInc;

      const cosYaw = Math.cos(tpl.yaw);
      const sinYaw = Math.sin(tpl.yaw);
      let ox = lx * cosYaw + z1 * sinYaw;
      let oy = y1;
      let oz = -lx * sinYaw + z1 * cosYaw;

      // Streamlined comet elongation along negative velocity during Bezier flight
      if (stretchFactor > 0.001 && i >= NUCLEUS_DOT_END) {
        const tailBias = ((i - NUCLEUS_DOT_END) / (DOTS_PER_CORE - NUCLEUS_DOT_END)) * stretchFactor;
        ox -= vx * tailBias;
        oy -= vy * tailBias;
        oz -= vz * tailBias;
      }

      let wx = px + ox;
      let wy = py + oy;
      let wz = pz + oz;
      let dotAlpha = (i < NUCLEUS_DOT_END ? 0.98 : i < HALO_DOT_END ? 0.84 : 0.72) * dockAlpha;
      let size = (2.15 + 1.15 * scale) * tpl.sizeFactor;

      // Energy-stream tendril dots [34..47] pulse inward toward targetFile node when orbiting
      if (i >= HALO_DOT_END && streamBlend > 0.005) {
        const rawPhase = elapsedTime * tpl.streamSpeed + tpl.streamOffset;
        const u = rawPhase - Math.floor(rawPhase); // [0..1) flowing agent -> file node
        const arcEnv = Math.sin(u * Math.PI);
        const helixAngle = tpl.streamArcAngle + u * 5.2 + elapsedTime * 2.2;
        const bowR = tpl.streamArcBow * arcEnv * scale;
        const cosH = Math.cos(helixAngle);
        const sinH = Math.sin(helixAngle);

        const sx =
          px +
          toTx * u +
          (this.tmpPerpA.x * cosH + this.tmpPerpB.x * sinH) * bowR;
        const sy =
          py +
          toTy * u +
          (this.tmpPerpA.y * cosH + this.tmpPerpB.y * sinH) * bowR;
        const sz =
          pz +
          toTz * u +
          (this.tmpPerpA.z * cosH + this.tmpPerpB.z * sinH) * bowR;

        wx += (sx - wx) * streamBlend;
        wy += (sy - wy) * streamBlend;
        wz += (sz - wz) * streamBlend;

        const streamAlpha = (0.18 + 0.82 * arcEnv) * dockAlpha;
        dotAlpha += (streamAlpha - dotAlpha) * streamBlend;
        size *= 1.0 + 0.22 * arcEnv * streamBlend;
      }

      this.corePositions[v3] = wx;
      this.corePositions[v3 + 1] = wy;
      this.corePositions[v3 + 2] = wz;

      // Role color blended toward bright white nucleus, overridden smoothly by crimson during error
      let cr = slot.baseR + (RGB_CORE_WHITE[0] - slot.baseR) * tpl.whiteMix;
      let cg = slot.baseG + (RGB_CORE_WHITE[1] - slot.baseG) * tpl.whiteMix;
      let cb = slot.baseB + (RGB_CORE_WHITE[2] - slot.baseB) * tpl.whiteMix;

      if (crimson > 0.005) {
        const errR = i < HALO_DOT_END ? RGB_CRIMSON_BRIGHT[0] : RGB_CRIMSON_DEEP[0];
        const errG = i < HALO_DOT_END ? RGB_CRIMSON_BRIGHT[1] : RGB_CRIMSON_DEEP[1];
        const errB = i < HALO_DOT_END ? RGB_CRIMSON_BRIGHT[2] : RGB_CRIMSON_DEEP[2];
        cr += (errR - cr) * crimson;
        cg += (errG - cg) * crimson;
        cb += (errB - cb) * crimson;
      }

      this.coreColors[v3] = cr;
      this.coreColors[v3 + 1] = cg;
      this.coreColors[v3 + 2] = cb;
      this.coreSizes[vIdx] = isDocked ? size * 0.88 : size;
      this.coreAlphas[vIdx] = isDocked ? dotAlpha * 0.86 : dotAlpha;
    }
  }

  private writeSlotWakePoints(slot: AgentSlot): void {
    const baseIdx = slot.slotIndex * WAKE_PER_AGENT;
    const count = slot.wakeCount;
    const head = slot.wakeHead;
    const scale = slot.roleScale;
    const crimson = slot.crimsonBlend;

    const phaseAlpha =
      slot.motionPhase === 'launching' ||
      slot.motionPhase === 'retargeting' ||
      slot.motionPhase === 'returning'
        ? 0.92
        : slot.motionPhase === 'orbiting'
          ? 0.64
          : slot.motionPhase === 'error_stutter'
            ? 0.82
            : 0.24;

    const baseAlpha = phaseAlpha * slot.dockAlpha;
    const invDenom = WAKE_PER_AGENT > 1 ? 1 / (WAKE_PER_AGENT - 1) : 1;

    for (let i = 0; i < WAKE_PER_AGENT; i++) {
      const vIdx = baseIdx + i;
      const v3 = vIdx * 3;

      if (i >= count || baseAlpha <= 0.005) {
        this.wakeAlphas[vIdx] = 0.0;
        continue;
      }

      if (i === 0) {
        // Pin head sample directly to live position for seamless connection to the swarm core
        this.wakePositions[v3] = slot.position.x;
        this.wakePositions[v3 + 1] = slot.position.y;
        this.wakePositions[v3 + 2] = slot.position.z;
      } else {
        const ringIdx = (head - i + WAKE_PER_AGENT) % WAKE_PER_AGENT;
        this.wakePositions[v3] = slot.wakeX[ringIdx];
        this.wakePositions[v3 + 1] = slot.wakeY[ringIdx];
        this.wakePositions[v3 + 2] = slot.wakeZ[ringIdx];
      }

      const frac = i * invDenom; // 0 = head, 1 = tail
      const falloff = (1 - frac) * (1 - frac);
      const shade = 1.0 - frac * 0.34;

      let cr = slot.baseR * shade;
      let cg = slot.baseG * shade;
      let cb = slot.baseB * shade;

      if (crimson > 0.005) {
        cr += (RGB_CRIMSON_BRIGHT[0] * shade - cr) * crimson;
        cg += (RGB_CRIMSON_BRIGHT[1] * shade - cg) * crimson;
        cb += (RGB_CRIMSON_BRIGHT[2] * shade - cb) * crimson;
      }

      this.wakeColors[v3] = cr;
      this.wakeColors[v3 + 1] = cg;
      this.wakeColors[v3 + 2] = cb;
      this.wakeSizes[vIdx] = (2.65 * scale) * (1.0 - frac * 0.65);
      this.wakeAlphas[vIdx] = baseAlpha * falloff;
    }
  }

  private recountStates(): void {
    let active = 0;
    let docked = 0;
    for (let s = 0; s < MAX_AGENTS; s++) {
      const slot = this.slots[s];
      if (!slot.occupied) {
        continue;
      }
      if (slot.motionPhase === 'docked') {
        if (!slot.retiring) {
          docked++;
        }
      } else {
        active++;
      }
    }
    this.activeCount = active;
    this.dockedCount = docked;
  }
}
