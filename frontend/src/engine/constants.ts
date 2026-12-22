import type {
  AgentRole,
  DensityPreset,
  ExtendedZone,
  MouseReactivityMode,
  Zone,
  ZoneIndex,
} from './types.ts';

/**
 * Locked Spatial, Density, Color, Timing & Deterministic PRNG Constants.
 */

export const DENSITY_BUDGETS: Readonly<Record<DensityPreset, number>> = {
  low: 24_000,
  med: 60_000,
  high: 105_000,
};

/** Exact anatomy budget split between SpineCore (W1) and ClaviclesAndOrbit (W2). */
export const ANATOMY_SPLIT_RATIO = {
  spineCore: 0.62,
  claviclesAndOrbit: 0.38,
} as const;

export function getAnatomySplitCounts(preset: DensityPreset): {
  total: number;
  spineCore: number;
  claviclesAndOrbit: number;
} {
  const total = DENSITY_BUDGETS[preset];
  const spineCore = Math.round(total * ANATOMY_SPLIT_RATIO.spineCore);
  const claviclesAndOrbit = total - spineCore;
  return { total, spineCore, claviclesAndOrbit };
}

export const MOUSE_REACTIVITY_VALUES: Readonly<Record<MouseReactivityMode, number>> = {
  off: 0.0,
  subtle: 0.45,
  full: 1.0,
};

export const ZONE_INDEX: Readonly<Record<ExtendedZone, ZoneIndex>> = {
  medulla: 0,
  cervical_clavicle: 1,
  thoracic: 2,
  cauda_equina: 3,
  orbital_ring: 4,
};

export const SPINE_BOUNDS = {
  center: [0, 0, 0] as readonly [number, number, number],
  minY: -15.3,
  maxY: 9.6,
} as const;

export const CLAVICLE_BOUNDS = {
  minX: -5.0,
  maxX: 5.0,
  minY: 2.4,
  maxY: 4.4,
  armBottomY: -4.2,
} as const;

export const ORBITAL_RING_CONFIG = {
  center: [0, 2.1, 0] as readonly [number, number, number],
  outerRadiusX: 9.8,
  outerRadiusZ: 4.8,
  innerRadiusX: 7.2,
  innerRadiusZ: 3.4,
  tiltX: 0.32,
  tiltZ: -0.14,
  angularSpeed: 0.14,
} as const;

/**
 * Separate 3D Main Hive coordinates, clearly outside the human spinal silhouette.
 */
export const HIVE_CENTER = {
  x: 14.4,
  y: 3.6,
  z: -2.0,
} as const;

export const HIVE_RADIUS = 2.2;
export const HIVE_DOT_COUNT = 3_500;
export const ERROR_NEXUS_CENTER = { x: -14.4, y: 0.4, z: -1.8 } as const;
export const ERROR_NEXUS_DOT_COUNT = 2_600;

export const ZONE_ENVELOPES: Readonly<
  Record<
    Zone,
    {
      minY: number;
      maxY: number;
      radiusX: number;
      radiusZ: number;
      centerX: number;
      centerZ: number;
    }
  >
> = {
  medulla: {
    minY: 5.0,
    maxY: 9.4,
    radiusX: 1.8,
    radiusZ: 1.85,
    centerX: 0,
    centerZ: 0,
  },
  cervical_clavicle: {
    minY: -4.2,
    maxY: 4.9,
    radiusX: 5.0,
    radiusZ: 1.8,
    centerX: 0,
    centerZ: 0,
  },
  thoracic: {
    minY: -0.8,
    maxY: 4.2,
    radiusX: 4.0,
    radiusZ: 2.3,
    centerX: 0,
    centerZ: 0,
  },
  cauda_equina: {
    minY: -15.0,
    maxY: -0.4,
    radiusX: 3.5,
    radiusZ: 1.6,
    centerX: 0,
    centerZ: 0,
  },
};

export const FILE_NODE_CONFIG = {
  maxNodes: 600,
  dotsPerCluster: 24,
  tetherDotsPerNode: 8,
  clusterRadius: 0.28,
  pickRadius: 0.48,
  addDurationSec: 1.15,
  removeDurationSec: 1.05,
  modifyDurationSec: 0.8,
  outerSpawnMinRadius: 8.6,
  outerSpawnMaxRadius: 11.2,
} as const;

export const WAVE_TIMINGS = {
  addWaveStartY: 8.0,
  addWaveEndY: -8.0,
  addWaveDurationSec: 1.1,
  addWaveBand: 2.2,
  removePulseDurationSec: 0.95,
  removePulseRadius: 4.2,
} as const;

export const AGENT_SWARM_CONFIG = {
  maxAgents: 48,
  dotsPerAgentCore: 48,
  wakePointsPerAgent: 28,
  launchDurationSec: 1.15,
  returnDurationSec: 1.05,
  errorStutterSec: 0.65,
  orbitRadiusBase: 0.62,
  pickRadius: 0.72,
  roleScale: {
    coordinator: 1.38,
    head: 1.14,
    worker: 0.94,
  } as Readonly<Record<AgentRole, number>>,
} as const;

export const SYNAPSE_CONFIG = {
  ambientDotCount: 1_200,
  impulsePoolCount: 256,
  breathFrequency: 0.85,
} as const;

export const MOUSE_FORCE_FIELD = {
  radius: 3.8,
  swirlStrength: 0.52,
  repelStrength: 0.92,
  velocityDamping: 8.0,
} as const;

/**
 * Monochrome core + moody dark-shade accents (strictly NO neon/pastel).
 */
export const PALETTE = {
  background: 0x000000,
  coreWhite: 0xffffff,
  coreSilver: 0xb8c0cc,
  coreDim: 0x6f7885,

  // Medulla / Upper Cervical: moody dark purple
  medullaPurpleDark: 0x4a235a,
  medullaPurpleMid: 0x6c3483,

  // Broadened Clavicles / Shoulders: subtle dark purple-silver
  clavicleAccent: 0x5c3a6e,

  // Thoracic Spine Core & Ribs: dark forest/emerald green
  thoracicGreenDark: 0x1b4d3e,
  thoracicGreenMid: 0x2e6f56,

  // Cauda Equina / Lower Lumbar: dark crimson/burgundy red
  caudaCrimsonDark: 0x641e25,
  caudaCrimsonMid: 0x8e2a34,

  // Dynamic File Events
  addFlashGreenBright: 0x22c55e,
  addFlashGreenDeep: 0x1e6b45,
  removeFlashCrimsonBright: 0xdc2626,
  removeFlashCrimsonDeep: 0x8e2a34,
  modifyPulsePurple: 0x6c3483,

  // Main Hive & Agents
  hiveCoreSilver: 0xdce3ec,
  hiveRingSlate: 0x8c96a6,
  agentCoordinator: 0xffffff,
  agentHead: 0xd9e1ec,
  agentWorker: 0xb8c0cc,
  agentProcess: 0x7c8b9e,
} as const;

export interface StaticAnchorDef {
  id: string;
  label: string;
  zone: Zone | 'hive' | 'error_nexus';
  position: readonly [number, number, number];
}

export const ANATOMY_ANCHORS: readonly StaticAnchorDef[] = [
  {
    id: 'anchor-medulla',
    label: '[MEDULLA_SPINALIS]',
    zone: 'medulla',
    position: [0.9, 6.2, 0.3],
  },
  {
    id: 'anchor-cervical',
    label: '[CERVICAL_PLEXUS]',
    zone: 'cervical_clavicle',
    position: [2.5, 3.8, 0.4],
  },
  {
    id: 'anchor-thoracic',
    label: '[THORACIC_SEGMENT]',
    zone: 'thoracic',
    position: [2.8, 0.3, 0.5],
  },
  {
    id: 'anchor-cauda',
    label: '[CAUDA_EQUINA]',
    zone: 'cauda_equina',
    position: [1.3, -4.8, 0.3],
  },
  {
    id: 'anchor-hive',
    label: '[MAIN_HIVE]',
    zone: 'hive',
    position: [HIVE_CENTER.x, HIVE_CENTER.y + HIVE_RADIUS + 0.55, HIVE_CENTER.z],
  },
  {
    id: 'anchor-error-nexus',
    label: '[ERROR_NEXUS]',
    zone: 'error_nexus',
    position: [ERROR_NEXUS_CENTER.x, ERROR_NEXUS_CENTER.y + 2.1, ERROR_NEXUS_CENTER.z],
  },
] as const;

export const CAMERA_DEFAULTS = {
  fov: 45,
  near: 0.1,
  far: 140,
  target: [0, -2.4, 0] as readonly [number, number, number],
  distance: 44.0,
  minDistance: 3.8,
  maxDistance: 72.0,
  polar: Math.PI * 0.5 - 0.04,
  azimuth: 0.0,
  minPolar: 0.28,
  maxPolar: Math.PI - 0.28,
  parallaxX: 0.85,
  parallaxY: 0.55,
  damping: 7.5,
} as const;

export function computeZoomAdaptiveParams(distance: number): {
  zoomNorm: number; mouseRadius: number; mouseDeflectGain: number; minPointSizeScale: number;
} {
  const zoomNorm = Math.max(0, Math.min(1, (distance - CAMERA_DEFAULTS.minDistance) / (CAMERA_DEFAULTS.maxDistance - CAMERA_DEFAULTS.minDistance)));
  return {
    zoomNorm,
    mouseRadius: 1.45 + (6.4 - 1.45) * Math.pow(zoomNorm, 0.85),
    mouseDeflectGain: 0.32 + (1.65 - 0.32) * Math.pow(zoomNorm, 0.8),
    minPointSizeScale: 1.15 + (2.35 - 1.15) * zoomNorm,
  };
}

export function computeWheelZoomTarget(distance: number, deltaY: number, deltaMode: number, sensitivity = 1.8, shift = false): number {
  const scale = deltaMode === 1 ? 42 : deltaMode === 2 ? 450 : 1;
  const rawDelta = deltaY * scale;
  const normalizedDelta = deltaMode === 0 ? Math.max(-600, Math.min(600, rawDelta)) : rawDelta;
  const factor = Math.exp(normalizedDelta * 0.0042 * Math.max(0.5, Math.min(3, sensitivity)) * (shift ? 2 : 1));
  return Math.max(CAMERA_DEFAULTS.minDistance, Math.min(CAMERA_DEFAULTS.maxDistance, distance * factor));
}

export const ZONE_CAMERA_PRESETS: Readonly<
  Record<
    Zone | 'hive',
    {
      target: readonly [number, number, number];
      distance: number;
      azimuth: number;
      polar: number;
    }
  >
> = {
  medulla: {
    target: [0, 5.4, 0],
    distance: 10.5,
    azimuth: 0.05,
    polar: Math.PI * 0.47,
  },
  cervical_clavicle: {
    target: [0, 3.2, 0],
    distance: 14.2,
    azimuth: 0.0,
    polar: Math.PI * 0.48,
  },
  thoracic: {
    target: [0, 0.5, 0],
    distance: 12.2,
    azimuth: 0.04,
    polar: Math.PI * 0.5,
  },
  cauda_equina: {
    target: [0, -4.5, 0],
    distance: 11.8,
    azimuth: -0.04,
    polar: Math.PI * 0.52,
  },
  hive: {
    target: [HIVE_CENTER.x, HIVE_CENTER.y, HIVE_CENTER.z],
    distance: 9.2,
    azimuth: -0.18,
    polar: Math.PI * 0.46,
  },
};

export const POINT_CLOUD_SEEDS = {
  spineCore: 0x51a7c0de,
  claviclesAndOrbit: 0x7b3c9e11,
  mainHive: 0x9f24a107,
  ambientSynapses: 0x31415927,
  agentSwarm: 0x27182819,
} as const;

/**
 * Canonicalize any repository-relative file path to clean POSIX slashes.
 * Converts '\' -> '/', strips leading './' and '/', collapses duplicate slashes and '.' segments.
 */
export function normalizeRepoPath(p: string): string {
  if (!p) {
    return '';
  }
  let cleaned = p.replace(/\\/g, '/').trim();
  while (cleaned.startsWith('./')) {
    cleaned = cleaned.slice(2);
  }
  cleaned = cleaned.replace(/^\/+/, '');
  const segments = cleaned.split('/').filter((seg) => seg.length > 0 && seg !== '.');
  return segments.join('/');
}

/** Deterministic 32-bit FNV-1a hash for mapping paths/IDs to stable coordinates. */
export function hashString32(input: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/** Deterministic fast seeded PRNG (mulberry32) yielding values in [0, 1). */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Convert 24-bit hex RGB integer into normalized [0..1] RGB components. */
export function hexToRgb01(hex: number): [number, number, number] {
  return [((hex >> 16) & 0xff) / 255, ((hex >> 8) & 0xff) / 255, (hex & 0xff) / 255];
}
