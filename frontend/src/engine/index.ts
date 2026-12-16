export type * from './types.ts';

export {
  ANATOMY_ANCHORS,
  ANATOMY_SPLIT_RATIO,
  AGENT_SWARM_CONFIG,
  CAMERA_DEFAULTS,
  CLAVICLE_BOUNDS,
  DENSITY_BUDGETS,
  FILE_NODE_CONFIG,
  HIVE_CENTER,
  ERROR_NEXUS_CENTER,
  ERROR_NEXUS_DOT_COUNT,
  HIVE_DOT_COUNT,
  HIVE_RADIUS,
  MOUSE_FORCE_FIELD,
  MOUSE_REACTIVITY_VALUES,
  ORBITAL_RING_CONFIG,
  PALETTE,
  POINT_CLOUD_SEEDS,
  SPINE_BOUNDS,
  SYNAPSE_CONFIG,
  WAVE_TIMINGS,
  ZONE_CAMERA_PRESETS,
  ZONE_ENVELOPES,
  ZONE_INDEX,
  getAnatomySplitCounts,
  computeZoomAdaptiveParams,
  computeWheelZoomTarget,
  hashString32,
  hexToRgb01,
  mulberry32,
  normalizeRepoPath,
} from './constants.ts';
export type { StaticAnchorDef } from './constants.ts';

export {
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
} from './shaders/PointCloudShaders.ts';

export { generateSpineCore } from './anatomy/SpineCore.ts';
export {
  createAnatomyGeometry,
  generateClaviclesAndOrbit,
  mergePointCloudChunks,
} from './anatomy/ClaviclesAndOrbit.ts';

export { FileNodeSystem } from './FileNodeSystem.ts';
export { MainHive } from './swarm/MainHive.ts';
export { AgentSwarmSystem } from './swarm/AgentSwarmSystem.ts';
export { AmbientSynapses } from './swarm/AmbientSynapses.ts';
export { ErrorNexus } from './swarm/ErrorNexus.ts';

export { SceneController } from './SceneController.ts';
export { VisualizerWSClient, resolveDefaultWSUrl } from './wsClient.ts';
