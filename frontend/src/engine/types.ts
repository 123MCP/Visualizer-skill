import type * as THREE from 'three';

/**
 * Locked Wave 2 Engine & Wire Protocol Contracts.
 * Matches contracts/schema.json (v1.0.0) 1-to-1.
 */

export type Zone = 'medulla' | 'cervical_clavicle' | 'thoracic' | 'cauda_equina';
export type ExtendedZone = Zone | 'orbital_ring';
export type ZoneIndex = 0 | 1 | 2 | 3 | 4;

export type AgentRole = 'coordinator' | 'head' | 'worker';
export type AgentStatus = 'idle' | 'working' | 'completed' | 'error';
export type FileStatus = 'stable' | 'added' | 'modified';
export type ProcessStatus = 'running' | 'exited';

export interface SpaceSummary {
  id: string;
  name: string;
  fileCount: number;
  nodeCount: number;
  zone: Zone;
}

export interface FileEntry {
  path: string;
  spaceId: string;
  size: number;
  zone: Zone;
  status: FileStatus;
}

export interface AgentEntry {
  id: string;
  name: string;
  role: AgentRole;
  status: AgentStatus;
  task: string;
  targetFile: string | null;
  updatedAt: number;
}

export interface ProcessEntry {
  pid: number;
  name: string;
  cmd: string;
  elapsedSec: number;
  status: ProcessStatus;
}

export interface QuotaState {
  model: string;
  weeklyUsed: number;
  weeklyLimit: number;
  hourlyUsed: number;
  hourlyLimit: number;
}

export interface SnapshotMessage {
  type: 'snapshot';
  workspaceName: string;
  workspacePath: string;
  stackTags: string[];
  spaces: SpaceSummary[];
  files: FileEntry[];
  agents: AgentEntry[];
  processes: ProcessEntry[];
  quota: QuotaState;
  errors: ErrorRecord[];
}

export interface ErrorRecord {
  id: string;
  source: 'agent' | 'process' | 'file' | 'system';
  title: string;
  message: string;
  filePath: string | null;
  line: number | null;
  agentId: string | null;
  severity: 'error' | 'critical';
  timestamp: number;
}

export type FileEventType = 'file_added' | 'file_modified' | 'file_removed';

export interface FileEvent {
  type: FileEventType;
  path: string;
  spaceId: string;
  zone: Zone;
  diff: string;
  linesAdded: number;
  linesRemoved: number;
  timestamp: number;
}

export interface AgentUpdateEvent {
  type: 'agent_update';
  id: string;
  name: string;
  role: AgentRole;
  status: AgentStatus;
  task: string;
  targetFile: string | null;
  timestamp: number;
}

export interface ProcessUpdateEvent {
  type: 'process_update';
  processes: ProcessEntry[];
}

export interface QuotaUpdateEvent {
  type: 'quota_update';
  quota: QuotaState;
}

export interface PingMessage {
  type: 'ping';
  clientTs: number;
}

export interface PongMessage {
  type: 'pong';
  clientTs: number;
  serverTs: number;
}

export type ServerMessage =
  | SnapshotMessage
  | FileEvent
  | AgentUpdateEvent
  | ProcessUpdateEvent
  | QuotaUpdateEvent
  | PongMessage;

/**
 * Unified point cloud geometry buffer chunk returned by procedural anatomy builders.
 * zone float encodes: 0=medulla, 1=cervical_clavicle, 2=thoracic, 3=cauda_equina, 4=orbital_ring.
 */
export interface PointCloudChunk {
  count: number;
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  phases: Float32Array;
  zones: Float32Array;
  accentWeights: Float32Array;
}

export type DensityPreset = 'low' | 'med' | 'high';
export type MouseReactivityMode = 'off' | 'subtle' | 'full';
export type WSConnectionState = 'connecting' | 'connected' | 'disconnected' | 'reconnecting';

/**
 * Shared GPU uniform table referenced by ALL point-cloud ShaderMaterials
 * (Anatomy, Main Hive, File Nodes, Agent Swarm, Ambient Synapses).
 */
export interface SharedPointCloudUniforms {
  [uniform: string]: THREE.IUniform<unknown>;
  uTime: THREE.IUniform<number>;
  uBreathPhase: THREE.IUniform<number>;
  uDpr: THREE.IUniform<number>;
  uUseAccents: THREE.IUniform<number>;
  uOrbitVisible: THREE.IUniform<number>;
  uAddWaveY: THREE.IUniform<number>;
  uAddWaveIntensity: THREE.IUniform<number>;
  uAddWaveBand: THREE.IUniform<number>;
  uRemoveOrigin: THREE.IUniform<THREE.Vector3>;
  uRemoveIntensity: THREE.IUniform<number>;
  uRemoveRadius: THREE.IUniform<number>;
  uMouse3D: THREE.IUniform<THREE.Vector3>;
  uMouseVelocity: THREE.IUniform<THREE.Vector3>;
  uMouseStrength: THREE.IUniform<number>;
  uOrbitAngle: THREE.IUniform<number>;
  uZoomFactor: THREE.IUniform<number>;
  uCameraDistance: THREE.IUniform<number>;
  uMouseRadius: THREE.IUniform<number>;
  uMouseDeflectGain: THREE.IUniform<number>;
}

export interface ProjectedAnchor {
  id: string;
  label: string;
  zone: Zone | 'hive' | 'error_nexus';
  worldX: number;
  worldY: number;
  worldZ: number;
  screenX: number;
  screenY: number;
  visible: boolean;
}

export interface ProjectedAgentLabel {
  id: string;
  name: string;
  role: AgentRole;
  status: AgentStatus;
  task: string;
  targetFile: string | null;
  isProcess: boolean;
  screenX: number;
  screenY: number;
  visible: boolean;
}

export type HoveredEntity =
  | {
      kind: 'file';
      path: string;
      spaceId: string;
      zone: Zone;
      status: FileStatus;
      size: number;
      screenX: number;
      screenY: number;
    }
  | {
      kind: 'agent';
      id: string;
      name: string;
      role: AgentRole;
      status: AgentStatus;
      task: string;
      targetFile: string | null;
      isProcess: boolean;
      screenX: number;
      screenY: number;
    }
  | {
      kind: 'hive';
      id: 'main_hive';
      name: string;
      activeAgents: number;
      dockedAgents: number;
      screenX: number;
      screenY: number;
    }
  | {
      kind: 'error_nexus';
      id: 'error_nexus';
      name: 'ERROR NEXUS';
      activeErrors: number;
      screenX: number;
      screenY: number;
    };

/**
 * Reused pre-allocated overlay frame passed to onFrameOverlay every RAF tick
 * for direct DOM-ref SVG/HUD updates with near-zero GC pressure at 120+ FPS.
 */
export interface ProjectedOverlayFrame {
  anchors: ProjectedAnchor[];
  agents: ProjectedAgentLabel[];
  hovered: HoveredEntity | null;
}

export interface PickableFileTarget {
  path: string;
  spaceId: string;
  zone: Zone;
  status: FileStatus;
  size: number;
  position: THREE.Vector3;
  radius: number;
}

export interface PickableAgentTarget {
  id: string;
  name: string;
  role: AgentRole;
  status: AgentStatus;
  task: string;
  targetFile: string | null;
  isProcess: boolean;
  position: THREE.Vector3;
  radius: number;
}

export interface FileNodeEffectCallbacks {
  onAddWaveTrigger?: () => void;
  onRemovePulseTrigger?: (origin: THREE.Vector3) => void;
  onSynapticImpulse?: (from: THREE.Vector3, to: THREE.Vector3, colorHex: number) => void;
}

export interface EngineStats {
  fps: number;
  zoomPct: number;
  totalPoints: number;
  anatomyPoints: number;
  fileNodePoints: number;
  hivePoints: number;
  agentPoints: number;
  synapsePoints: number;
  activeFiles: number;
  activeAgents: number;
  drawCalls: number;
  density: DensityPreset;
  mouseReactivity: MouseReactivityMode;
  useAccents: boolean;
  paused: boolean;
  autoLod: boolean;
}

export interface SceneControllerOptions {
  density?: DensityPreset;
  mouseReactivity?: MouseReactivityMode;
  useAccents?: boolean;
  onFrameOverlay?: (frame: ProjectedOverlayFrame) => void;
  onStatsTick?: (stats: EngineStats) => void;
  onHoverChange?: (hovered: HoveredEntity | null) => void;
  onSelectEntity?: (entity: HoveredEntity | null) => void;
}

export interface VisualizerWSHandlers {
  onSnapshot?: (msg: SnapshotMessage) => void;
  onFileEvent?: (msg: FileEvent) => void;
  onAgentUpdate?: (msg: AgentUpdateEvent) => void;
  onProcessUpdate?: (msg: ProcessUpdateEvent) => void;
  onQuotaUpdate?: (msg: QuotaUpdateEvent) => void;
  onErrorEvent?: (msg: { type: 'error_added'; error: ErrorRecord } | { type: 'error_resolved'; id: string; timestamp: number } | { type: 'errors_cleared'; timestamp: number }) => void;
  onLatency?: (latencyMs: number) => void;
  onStatusChange?: (status: WSConnectionState) => void;
}
