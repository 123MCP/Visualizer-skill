import * as THREE from 'three';
import {
  AGENT_SWARM_CONFIG,
  ANATOMY_ANCHORS,
  CAMERA_DEFAULTS,
  computeZoomAdaptiveParams,
  computeWheelZoomTarget,
  HIVE_CENTER,
  ERROR_NEXUS_CENTER,
  HIVE_RADIUS,
  MOUSE_FORCE_FIELD,
  MOUSE_REACTIVITY_VALUES,
  PALETTE,
  POINT_CLOUD_SEEDS,
  WAVE_TIMINGS,
  ZONE_CAMERA_PRESETS,
  getAnatomySplitCounts,
  normalizeRepoPath,
} from './constants.ts';
import type {
  AgentUpdateEvent,
  DensityPreset,
  EngineStats,
  FileEvent,
  HoveredEntity,
  MouseReactivityMode,
  PickableAgentTarget,
  PickableFileTarget,
  ProcessUpdateEvent,
  ProjectedAgentLabel,
  ProjectedAnchor,
  ProjectedOverlayFrame,
  SceneControllerOptions,
  SharedPointCloudUniforms,
  SnapshotMessage,
  Zone,
} from './types.ts';
import {
  createAnatomyPointMaterial,
  createSharedPointCloudUniforms,
} from './shaders/PointCloudShaders.ts';
import { generateSpineCore } from './anatomy/SpineCore.ts';
import {
  createAnatomyGeometry,
  generateClaviclesAndOrbit,
  mergePointCloudChunks,
} from './anatomy/ClaviclesAndOrbit.ts';
import { FileNodeSystem } from './FileNodeSystem.ts';
import { MainHive } from './swarm/MainHive.ts';
import { AgentSwarmSystem } from './swarm/AgentSwarmSystem.ts';
import { AmbientSynapses } from './swarm/AmbientSynapses.ts';
import { ErrorNexus } from './swarm/ErrorNexus.ts';

const STATS_EMIT_INTERVAL_MS = 500;
const CLICK_MAX_TRAVEL_PX = 4;
const MOUSE_OFFSCREEN_POS = 9999;
const MAX_CURSOR_WORLD_SPEED = 45.0;

type HoveredKind = 'none' | 'file' | 'agent' | 'hive' | 'error_nexus';
type FileHoveredEntity = Extract<HoveredEntity, { kind: 'file' }>;
type AgentHoveredEntity = Extract<HoveredEntity, { kind: 'agent' }>;
type HiveHoveredEntity = Extract<HoveredEntity, { kind: 'hive' }>;
type ErrorHoveredEntity = Extract<HoveredEntity, { kind: 'error_nexus' }>;

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function getSafeDpr(): number {
  if (typeof window === 'undefined') {
    return 1;
  }
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  return Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
}

/**
 * Pure ray-sphere intersection distance returning nearest non-negative hit distance
 * along unit ray direction, or -1 if missed. Zero allocations.
 */
function intersectRaySphere(
  ray: THREE.Ray,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
): number {
  const dx = cx - ray.origin.x;
  const dy = cy - ray.origin.y;
  const dz = cz - ray.origin.z;
  const tca = dx * ray.direction.x + dy * ray.direction.y + dz * ray.direction.z;
  if (tca < 0) {
    return -1;
  }
  const distSq = dx * dx + dy * dy + dz * dz - tca * tca;
  const radiusSq = radius * radius;
  if (distSq > radiusSq) {
    return -1;
  }
  const thc = Math.sqrt(radiusSq - distSq);
  return Math.max(0, tca - thc);
}

/**
 * Main Three.js WebGL orchestrator coordinating the single unified anatomy point cloud,
 * FileNodeSystem, MainHive, AgentSwarmSystem, AmbientSynapses, camera rig, picking,
 * and zero-allocation 2D projected overlay synchronization.
 */
export class SceneController {
  private readonly container: HTMLElement;
  private options: SceneControllerOptions;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly canvas: HTMLCanvasElement;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly sharedUniforms: SharedPointCloudUniforms;

  private anatomyGeometry: THREE.BufferGeometry;
  private readonly anatomyMaterial: THREE.ShaderMaterial;
  private readonly anatomyPoints: THREE.Points;
  private anatomyPointCount = 0;

  private readonly ambientSynapses: AmbientSynapses;
  private readonly errorNexus: ErrorNexus;
  private readonly mainHive: MainHive;
  private readonly fileNodes: FileNodeSystem;
  private readonly agentSwarm: AgentSwarmSystem;

  private density: DensityPreset;
  private mouseReactivity: MouseReactivityMode;
  private useAccents: boolean;
  private zoomSensitivity = 1.8;
  private dprCap = 2.0;
  private autoLodEnabled = true;
  private autoLodActive = false;
  private fpsEma = 60;
  private ambientDrift = true;
  private lowFpsSince = 0;
  private highFpsSince = 0;
  private orbitSensitivity = 1.0;
  private cameraLocked = false;
  private focusedName = '';
  private paused = false;
  private isHidden = false;
  private inactiveTab = false;
  private destroyed = false;

  private viewportWidth: number;
  private viewportHeight: number;
  private resizeObserver: ResizeObserver | null = null;
  private rafId: number | null = null;
  private lastFrameTs = 0;
  private simElapsedSec = 0;

  // Wave / pulse uniform animation timers
  private addWaveActive = false;
  private addWaveTimer = 0;
  private removePulseActive = false;
  private removePulseTimer = 0;

  // FPS & throttled stats telemetry
  private statsFrameCount = 0;
  private statsAccumSec = 0;
  private currentFps = 0;
  private lastStatsEmitMs = 0;

  // Camera spherical + parallax state
  private readonly targetTarget = new THREE.Vector3(
    CAMERA_DEFAULTS.target[0],
    CAMERA_DEFAULTS.target[1],
    CAMERA_DEFAULTS.target[2],
  );
  private readonly currentTarget = new THREE.Vector3(
    CAMERA_DEFAULTS.target[0],
    CAMERA_DEFAULTS.target[1],
    CAMERA_DEFAULTS.target[2],
  );
  private targetDistance: number = CAMERA_DEFAULTS.distance;
  private currentDistance: number = CAMERA_DEFAULTS.distance;
  private targetAzimuth: number = CAMERA_DEFAULTS.azimuth;
  private currentAzimuth: number = CAMERA_DEFAULTS.azimuth;
  private targetPolar: number = CAMERA_DEFAULTS.polar;
  private currentPolar: number = CAMERA_DEFAULTS.polar;

  // Pointer & orbit interaction state
  private pointerActive = false;
  private pointerJustEntered = false;
  private pointerNdcX = 0;
  private pointerNdcY = 0;
  private currentParallaxX = 0;
  private currentParallaxY = 0;
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private pointerTravelPx = 0;

  // Pre-allocated math scratch objects (zero per-frame allocations)
  private readonly raycaster = new THREE.Raycaster();
  private readonly scratchPointerNdc = new THREE.Vector2();
  private readonly scratchCamForward = new THREE.Vector3();
  private readonly scratchCamRight = new THREE.Vector3();
  private readonly scratchCamUp = new THREE.Vector3();
  private readonly scratchCamOffset = new THREE.Vector3();
  private readonly scratchPlane = new THREE.Plane();
  private readonly scratchWorldHit = new THREE.Vector3();
  private readonly scratchPrevMouse3D = new THREE.Vector3(
    MOUSE_OFFSCREEN_POS,
    MOUSE_OFFSCREEN_POS,
    MOUSE_OFFSCREEN_POS,
  );
  private readonly scratchInstVelocity = new THREE.Vector3();
  private readonly scratchZeroVec = new THREE.Vector3(0, 0, 0);
  private readonly scratchFocusPos = new THREE.Vector3();
  private readonly scratchProjVec = new THREE.Vector3();
  private readonly worldUp = new THREE.Vector3(0, 1, 0);

  // Pre-allocated ProjectedOverlayFrame pools
  private readonly overlayAnchors: ProjectedAnchor[];
  private readonly overlayAgentsPool: ProjectedAgentLabel[];
  private readonly overlayAgents: ProjectedAgentLabel[];
  private readonly hoveredFileScratch: FileHoveredEntity;
  private readonly hoveredAgentScratch: AgentHoveredEntity;
  private readonly hoveredHiveScratch: HiveHoveredEntity;
  private readonly hoveredErrorScratch: ErrorHoveredEntity;
  private readonly overlayFrame: ProjectedOverlayFrame;
  private readonly projOutScratch = { screenX: 0, screenY: 0, visible: false };

  private hoveredKind: HoveredKind = 'none';
  private hoveredKey = '';

  constructor(container: HTMLElement, options: SceneControllerOptions = {}) {
    this.container = container;
    this.options = options;
    this.density = options.density ?? 'med';
    this.mouseReactivity = options.mouseReactivity ?? 'full';
    this.useAccents = options.useAccents ?? true;

    const initialWidth = Math.max(container.clientWidth || 0, 1);
    const initialHeight = Math.max(container.clientHeight || 0, 1);
    this.viewportWidth = initialWidth;
    this.viewportHeight = initialHeight;

    const dpr = getSafeDpr();

    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.setPixelRatio(dpr);
    this.renderer.setClearColor(PALETTE.background, 1);
    this.renderer.setSize(initialWidth, initialHeight, false);

    this.canvas = this.renderer.domElement;
    this.canvas.style.display = 'block';
    this.canvas.style.width = '100%';
    this.canvas.style.height = '100%';
    this.container.appendChild(this.canvas);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(PALETTE.background);

    this.camera = new THREE.PerspectiveCamera(
      CAMERA_DEFAULTS.fov,
      initialWidth / initialHeight,
      CAMERA_DEFAULTS.near,
      CAMERA_DEFAULTS.far,
    );
    if (initialWidth / initialHeight < 0.85) {
      this.camera.fov = 66;
      this.targetDistance = CAMERA_DEFAULTS.maxDistance;
      this.currentDistance = CAMERA_DEFAULTS.maxDistance;
    }
    this.camera.updateProjectionMatrix();

    this.sharedUniforms = createSharedPointCloudUniforms({
      dpr,
      useAccents: this.useAccents,
      mouseStrength: MOUSE_REACTIVITY_VALUES[this.mouseReactivity],
    });

    // Single unified anatomy draw call
    this.anatomyGeometry = this.buildAnatomyGeometry(this.density);
    this.anatomyMaterial = createAnatomyPointMaterial(this.sharedUniforms);
    this.anatomyPoints = new THREE.Points(this.anatomyGeometry, this.anatomyMaterial);
    this.anatomyPoints.name = 'UnifiedAnatomyPointCloud';
    this.anatomyPoints.frustumCulled = false;
    this.scene.add(this.anatomyPoints);

    // Subsystems sharing the exact same SharedPointCloudUniforms reference
    this.ambientSynapses = new AmbientSynapses(
      this.sharedUniforms,
      POINT_CLOUD_SEEDS.ambientSynapses,
    );
    this.ambientSynapses.points.frustumCulled = false;
    this.scene.add(this.ambientSynapses.points);

    this.mainHive = new MainHive(this.sharedUniforms, POINT_CLOUD_SEEDS.mainHive);
    this.mainHive.group.frustumCulled = false;
    this.scene.add(this.mainHive.group);
    this.errorNexus = new ErrorNexus(this.sharedUniforms);
    this.errorNexus.group.frustumCulled = false;
    this.scene.add(this.errorNexus.group);

    this.fileNodes = new FileNodeSystem(this.sharedUniforms, {
      onAddWaveTrigger: () => {
        if (this.destroyed) {
          return;
        }
        this.addWaveActive = true;
        this.addWaveTimer = 0;
        this.sharedUniforms.uAddWaveY.value = WAVE_TIMINGS.addWaveStartY;
        this.sharedUniforms.uAddWaveIntensity.value = 1.0;
      },
      onRemovePulseTrigger: (origin: THREE.Vector3) => {
        if (this.destroyed) {
          return;
        }
        this.removePulseActive = true;
        this.removePulseTimer = 0;
        this.sharedUniforms.uRemoveOrigin.value.copy(origin);
        this.sharedUniforms.uRemoveRadius.value = 0.0;
        this.sharedUniforms.uRemoveIntensity.value = 1.0;
      },
      onSynapticImpulse: (from: THREE.Vector3, to: THREE.Vector3, colorHex: number) => {
        if (this.destroyed) {
          return;
        }
        this.ambientSynapses.triggerImpulse(from, to, colorHex);
      },
    });
    this.fileNodes.points.frustumCulled = false;
    this.scene.add(this.fileNodes.points);

    this.agentSwarm = new AgentSwarmSystem(this.sharedUniforms, this.mainHive, this.fileNodes);
    this.agentSwarm.group.frustumCulled = false;
    this.scene.add(this.agentSwarm.group);

    // Pre-allocate overlay frame pools once
    this.overlayAnchors = ANATOMY_ANCHORS.map((anchor) => ({
      id: anchor.id,
      label: anchor.label,
      zone: anchor.zone,
      worldX: anchor.position[0],
      worldY: anchor.position[1],
      worldZ: anchor.position[2],
      screenX: 0,
      screenY: 0,
      visible: false,
    }));

    this.overlayAgentsPool = new Array<ProjectedAgentLabel>(AGENT_SWARM_CONFIG.maxAgents);
    this.overlayAgents = [];
    for (let i = 0; i < AGENT_SWARM_CONFIG.maxAgents; i++) {
      const slot: ProjectedAgentLabel = {
        id: '',
        name: '',
        role: 'worker',
        status: 'idle',
        task: '',
        targetFile: null,
        isProcess: false,
        screenX: 0,
        screenY: 0,
        visible: false,
      };
      this.overlayAgentsPool[i] = slot;
      this.overlayAgents.push(slot);
    }
    // Warm backing store to full capacity, then empty without reallocating
    while (this.overlayAgents.length > 0) {
      this.overlayAgents.pop();
    }

    this.hoveredFileScratch = {
      kind: 'file',
      path: '',
      spaceId: '',
      zone: 'thoracic',
      status: 'stable',
      size: 0,
      screenX: 0,
      screenY: 0,
    };
    this.hoveredAgentScratch = {
      kind: 'agent',
      id: '',
      name: '',
      role: 'worker',
      status: 'idle',
      task: '',
      targetFile: null,
      isProcess: false,
      screenX: 0,
      screenY: 0,
    };
    this.hoveredHiveScratch = {
      kind: 'hive',
      id: 'main_hive',
      name: 'MAIN HIVE',
      activeAgents: 0,
      dockedAgents: 0,
      screenX: 0,
      screenY: 0,
    };
    this.hoveredErrorScratch = { kind: 'error_nexus', id: 'error_nexus', name: 'ERROR NEXUS', activeErrors: 0, screenX: 0, screenY: 0 };
    this.overlayFrame = {
      anchors: this.overlayAnchors,
      agents: this.overlayAgents,
      hovered: null,
    };

    // Position camera cleanly before first RAF tick
    this.updateCameraTransform(1);

    // Attach listeners & observers safely
    this.isHidden = typeof document !== 'undefined' ? Boolean(document.hidden) : false;
    this.ambientSynapses.setPaused(this.paused || this.isHidden);

    this.canvas.addEventListener('pointerdown', this.handlePointerDown);
    this.canvas.addEventListener('pointermove', this.handlePointerMove);
    this.canvas.addEventListener('pointerup', this.handlePointerUp);
    this.canvas.addEventListener('pointercancel', this.handlePointerCancel);
    this.canvas.addEventListener('pointerleave', this.handlePointerLeave);
    this.canvas.addEventListener('wheel', this.handleWheel, { passive: false });
    if (typeof window !== 'undefined') window.addEventListener('keydown', this.handleZoomKeys);

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
    }

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver((entries) => {
        if (this.destroyed) {
          return;
        }
        const entry = entries[0];
        const width = entry ? Math.round(entry.contentRect.width) : this.container.clientWidth;
        const height = entry ? Math.round(entry.contentRect.height) : this.container.clientHeight;
        if (width <= 0 || height <= 0) {
          return;
        }
        this.applyResize(width, height);
      });
      this.resizeObserver.observe(this.container);
    }

    const startNow = nowMs();
    this.lastFrameTs = startNow;
    this.lastStatsEmitMs = startNow;
    this.scheduleNextFrame();
  }

  public applySnapshot(snapshot: SnapshotMessage): void {
    if (this.destroyed) {
      return;
    }
    this.fileNodes.applySnapshot(snapshot.files);
    this.agentSwarm.applySnapshot(snapshot.agents, snapshot.processes);
    this.errorNexus.setErrors(snapshot.errors ?? []);
  }

  public focusErrorNexus(): void {
    this.cameraLocked = true; this.focusedName = 'ERROR NEXUS';
    this.targetTarget.set(ERROR_NEXUS_CENTER.x, ERROR_NEXUS_CENTER.y, ERROR_NEXUS_CENTER.z);
    this.targetDistance = 9.5;
    this.targetAzimuth = 0.18;
    this.targetPolar = Math.PI * 0.5;
  }

  public handleErrorAdded(error: import('./types.ts').ErrorRecord): void {
    let source: THREE.Vector3 | null = null;
    if (error.filePath) source = this.fileNodes.getTargetPosition(error.filePath, 'thoracic', this.scratchFocusPos);
    else if (error.agentId) source = this.agentSwarm.getAgentWorldPosition(error.agentId, this.scratchFocusPos);
    if (!source) source = this.scratchFocusPos.set(0, 0.2, 0);
    this.errorNexus.addError(error, source);
  }
  public handleErrorResolved(id: string): void { this.errorNexus.resolveError(id); }
  public handleErrorsCleared(): void { this.errorNexus.clearErrors(); }

  public handleFileAdded(event: FileEvent): void {
    if (this.destroyed) {
      return;
    }
    this.fileNodes.handleFileAdded(event);
  }

  public handleFileModified(event: FileEvent): void {
    if (this.destroyed) {
      return;
    }
    this.fileNodes.handleFileModified(event);
  }

  public handleFileRemoved(event: FileEvent): void {
    if (this.destroyed) {
      return;
    }
    this.fileNodes.handleFileRemoved(event);
  }

  public handleAgentUpdate(event: AgentUpdateEvent): void {
    if (this.destroyed) {
      return;
    }
    this.agentSwarm.upsertAgent(event);
  }

  public handleProcessUpdate(event: ProcessUpdateEvent): void {
    if (this.destroyed) {
      return;
    }
    this.agentSwarm.updateProcesses(event.processes);
  }

  public setDensity(density: DensityPreset): void {
    if (this.destroyed || this.density === density) {
      return;
    }
    this.density = density;
    // Dispose old anatomy BufferGeometry BEFORE allocating the replacement
    this.anatomyGeometry.dispose();
    const nextGeometry = this.buildAnatomyGeometry(density);
    this.anatomyGeometry = nextGeometry;
    this.anatomyPoints.geometry = nextGeometry;
  }

  public setMouseReactivity(mode: MouseReactivityMode): void {
    if (this.destroyed) {
      return;
    }
    this.mouseReactivity = mode;
    this.sharedUniforms.uMouseStrength.value = MOUSE_REACTIVITY_VALUES[mode];
  }

  public setUseAccents(enabled: boolean): void {
    if (this.destroyed) {
      return;
    }
    this.useAccents = Boolean(enabled);
    this.sharedUniforms.uUseAccents.value = this.useAccents ? 1.0 : 0.0;
  }

  public setPaused(paused: boolean): void {
    if (this.destroyed) {
      return;
    }
    this.paused = Boolean(paused);
    this.ambientSynapses.setPaused(this.paused || this.isHidden);
    if (!this.paused && !this.isHidden) {
      this.lastFrameTs = nowMs();
    }
  }

  public focusZone(zone: Zone | 'hive'): void {
    if (this.destroyed) {
      return;
    }
    const preset = ZONE_CAMERA_PRESETS[zone];
    if (!preset) {
      return;
    }
    this.cameraLocked = true; this.focusedName = zone === 'hive' ? 'MAIN HIVE' : zone.replace('_', ' ').toUpperCase();
    this.targetTarget.set(preset.target[0], preset.target[1], preset.target[2]);
    this.targetDistance = clamp(
      preset.distance,
      CAMERA_DEFAULTS.minDistance,
      CAMERA_DEFAULTS.maxDistance,
    );
    this.targetAzimuth = preset.azimuth;
    this.targetPolar = clamp(preset.polar, CAMERA_DEFAULTS.minPolar, CAMERA_DEFAULTS.maxPolar);
  }

  public focusHive(): void {
    this.focusZone('hive');
  }

  public focusFile(path: string): void {
    if (this.destroyed) {
      return;
    }
    const normalized = normalizeRepoPath(path);
    this.cameraLocked = true; this.focusedName = normalized;
    const pos = this.fileNodes.getTargetPosition(normalized, 'thoracic', this.scratchFocusPos);
    this.targetTarget.copy(pos);
    this.targetDistance = clamp(8.2, CAMERA_DEFAULTS.minDistance, CAMERA_DEFAULTS.maxDistance);
  }

  public focusAgent(id: string): void {
    if (this.destroyed) {
      return;
    }
    const pos = this.agentSwarm.getAgentWorldPosition(id, this.scratchFocusPos);
    this.cameraLocked = true; this.focusedName = id;
    if (pos) {
      this.targetTarget.copy(pos);
      this.targetDistance = clamp(8.5, CAMERA_DEFAULTS.minDistance, CAMERA_DEFAULTS.maxDistance);
    } else {
      this.focusHive();
    }
  }

  public resetCamera(): void {
    this.unlockAndResetCamera();
  }

  public unlockAndResetCamera(): void {
    if (this.destroyed) {
      return;
    }
    this.cameraLocked = false; this.focusedName = '';
    this.currentParallaxX = 0; this.currentParallaxY = 0;
    this.targetTarget.set(
      CAMERA_DEFAULTS.target[0],
      CAMERA_DEFAULTS.target[1],
      CAMERA_DEFAULTS.target[2],
    );
    this.targetDistance = this.camera.aspect < 0.85 ? 54 : CAMERA_DEFAULTS.distance;
    this.targetAzimuth = CAMERA_DEFAULTS.azimuth;
    this.targetPolar = CAMERA_DEFAULTS.polar;
  }

  public setZoomSensitivity(value: number): void { this.zoomSensitivity = clamp(value, 0.5, 3); }
  public setDprCap(value: number): void { this.dprCap = clamp(value, 1, 2); this.applyResize(this.viewportWidth, this.viewportHeight); }
  public setAutoLod(enabled: boolean): void { this.autoLodEnabled = Boolean(enabled); if (!this.autoLodEnabled) { this.autoLodActive = false; this.applyResize(this.viewportWidth, this.viewportHeight); } }
  public setAmbientDrift(enabled: boolean): void { this.ambientDrift = Boolean(enabled); }
  public setOrbitalRingVisible(enabled: boolean): void { this.sharedUniforms.uOrbitVisible.value = enabled ? 1 : 0; }
  public setOrbitSensitivity(value: number): void { this.orbitSensitivity = clamp(value, 0.5, 2); }
  public setActive(active: boolean): void {
    this.inactiveTab = !active;
    this.isHidden = this.inactiveTab || (typeof document !== 'undefined' && document.hidden);
    this.ambientSynapses.setPaused(this.paused || this.isHidden);
    if (this.isHidden && this.rafId !== null && typeof cancelAnimationFrame !== 'undefined') { cancelAnimationFrame(this.rafId); this.rafId = null; }
    if (!this.isHidden) { this.lastFrameTs = nowMs(); if (this.rafId === null) this.scheduleNextFrame(); }
  }
  public getCameraLock(): string | null { return this.cameraLocked ? this.focusedName : null; }

  public getStats(): EngineStats {
    const anatomyPoints = this.anatomyPointCount;
    const fileNodePoints = this.fileNodes.getTotalPointCount();
    const hivePoints = this.mainHive.getTotalPointCount();
    const agentPoints = this.agentSwarm.getTotalPointCount();
    const synapsePoints = this.ambientSynapses.getTotalPointCount();

    return {
      fps: this.currentFps,
      zoomPct: Math.round((1 - computeZoomAdaptiveParams(this.currentDistance).zoomNorm) * 100),
      totalPoints: anatomyPoints + fileNodePoints + hivePoints + agentPoints + synapsePoints + this.errorNexus.getTotalPointCount(),
      anatomyPoints,
      fileNodePoints,
      hivePoints,
      agentPoints,
      synapsePoints,
      activeFiles: this.fileNodes.getActiveCount(),
      activeAgents: this.agentSwarm.getActiveCount(),
      drawCalls: this.renderer.info.render.calls,
      density: this.density,
      mouseReactivity: this.mouseReactivity,
      useAccents: this.useAccents,
      paused: this.paused,
      autoLod: this.autoLodActive,
    };
  }

  public destroy(): void {
    if (this.destroyed) {
      return;
    }
    this.destroyed = true;

    if (this.rafId !== null && typeof cancelAnimationFrame !== 'undefined') {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }

    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }

    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointermove', this.handlePointerMove);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.canvas.removeEventListener('pointercancel', this.handlePointerCancel);
    this.canvas.removeEventListener('pointerleave', this.handlePointerLeave);
    this.canvas.removeEventListener('wheel', this.handleWheel);
    if (typeof window !== 'undefined') window.removeEventListener('keydown', this.handleZoomKeys);

    this.fileNodes.dispose();
    this.mainHive.dispose();
    this.agentSwarm.dispose();
    this.ambientSynapses.dispose();
    this.errorNexus.dispose();

    this.anatomyGeometry.dispose();
    this.anatomyMaterial.dispose();

    if (this.canvas.parentElement) {
      this.canvas.parentElement.removeChild(this.canvas);
    }
    this.renderer.dispose();

    this.options = {};
  }

  private buildAnatomyGeometry(density: DensityPreset): THREE.BufferGeometry {
    const counts = getAnatomySplitCounts(density);
    const spineChunk = generateSpineCore(counts.spineCore, POINT_CLOUD_SEEDS.spineCore);
    const clavChunk = generateClaviclesAndOrbit(
      counts.claviclesAndOrbit,
      POINT_CLOUD_SEEDS.claviclesAndOrbit,
    );
    const merged = mergePointCloudChunks([spineChunk, clavChunk]);
    this.anatomyPointCount = merged.count;
    return createAnatomyGeometry(merged);
  }

  private applyResize(width: number, height: number): void {
    if (width <= 0 || height <= 0) {
      return;
    }
    const effectiveCap = this.autoLodActive ? Math.max(1, this.dprCap - 0.5) : this.dprCap;
    const dpr = Math.min(getSafeDpr(), effectiveCap);
    if (
      width === this.viewportWidth &&
      height === this.viewportHeight &&
      dpr === this.sharedUniforms.uDpr.value
    ) {
      return;
    }
    this.viewportWidth = width;
    this.viewportHeight = height;

    this.renderer.setPixelRatio(dpr);
    this.sharedUniforms.uDpr.value = dpr;
    this.renderer.setSize(width, height, false);

    this.camera.aspect = width / height;
    this.camera.fov = this.camera.aspect < 0.85 ? 66 : CAMERA_DEFAULTS.fov;
    this.camera.updateProjectionMatrix();
  }

  private scheduleNextFrame(): void {
    if (this.destroyed || typeof requestAnimationFrame === 'undefined') {
      return;
    }
    this.rafId = requestAnimationFrame(this.onAnimationFrame);
  }

  private readonly onAnimationFrame = (): void => {
    if (this.destroyed) {
      return;
    }

    const now = nowMs();
    const rawDt = (now - this.lastFrameTs) * 0.001;
    this.lastFrameTs = now;
    const positiveDt = Number.isFinite(rawDt) && rawDt > 0 ? rawDt : 0;
    const dt = Math.min(positiveDt, 0.05);

    if (this.isHidden) {
      this.rafId = null;
      return;
    }

    // Advance simulation only when unpaused and visible
    if (!this.paused) {
      this.simElapsedSec += dt;
      this.sharedUniforms.uTime.value = this.simElapsedSec;
      this.updateWaveUniforms(dt);

      this.fileNodes.update(dt, this.simElapsedSec);
      this.mainHive.update(dt, this.simElapsedSec);
      this.agentSwarm.update(dt, this.simElapsedSec);
      this.ambientSynapses.update(dt, this.simElapsedSec);
      this.errorNexus.update(dt, this.simElapsedSec);
    }

    // Camera parallax + orbit damping stay responsive even while paused
    const camAlpha = 1 - Math.exp(-CAMERA_DEFAULTS.damping * dt);
    this.updateCameraTransform(camAlpha, 1 - Math.exp(-26 * dt));
    this.updateWorldCursorUniforms(dt);

    // Ray-sphere picking & pre-allocated overlay projection
    if (this.pointerActive && !this.isDragging) {
      this.updatePickingAndHover(this.pointerNdcX, this.pointerNdcY);
    } else if (!this.pointerActive) {
      this.clearHoverState();
    }

    if (this.options.onFrameOverlay) {
      this.updateProjectedOverlayFrame();
      this.options.onFrameOverlay(this.overlayFrame);
    }

    this.renderer.render(this.scene, this.camera);

    // FPS & throttled stats emission (~500ms)
    this.statsFrameCount += 1;
    this.statsAccumSec += dt;
    if (now - this.lastStatsEmitMs >= STATS_EMIT_INTERVAL_MS) {
      this.currentFps =
        this.statsAccumSec > 0 ? Math.round(this.statsFrameCount / this.statsAccumSec) : 0;
      this.fpsEma = this.fpsEma * 0.75 + this.currentFps * 0.25;
      if (this.autoLodEnabled && !this.isHidden) {
        if (this.fpsEma < 48) { this.highFpsSince = 0; if (!this.lowFpsSince) this.lowFpsSince = now; if (now - this.lowFpsSince >= 2500 && !this.autoLodActive) { this.autoLodActive = true; this.applyResize(this.viewportWidth, this.viewportHeight); } }
        else { this.lowFpsSince = 0; if (this.autoLodActive && this.fpsEma > 55) { if (!this.highFpsSince) this.highFpsSince = now; if (now - this.highFpsSince > 8000) { this.autoLodActive = false; this.highFpsSince = 0; this.applyResize(this.viewportWidth, this.viewportHeight); } } }
      }
      this.statsFrameCount = 0;
      this.statsAccumSec = 0;
      this.lastStatsEmitMs = now;
      this.options.onStatsTick?.(this.getStats());
    }

    this.scheduleNextFrame();
  };

  private updateWaveUniforms(dt: number): void {
    if (this.addWaveActive) {
      this.addWaveTimer += dt;
      const t = Math.min(this.addWaveTimer / WAVE_TIMINGS.addWaveDurationSec, 1.0);
      this.sharedUniforms.uAddWaveY.value =
        WAVE_TIMINGS.addWaveStartY +
        (WAVE_TIMINGS.addWaveEndY - WAVE_TIMINGS.addWaveStartY) * t;
      const envelope = t < 0.12 ? t / 0.12 : t > 0.8 ? (1.0 - t) / 0.2 : 1.0;
      this.sharedUniforms.uAddWaveIntensity.value = clamp(envelope, 0, 1);
      if (t >= 1.0) {
        this.addWaveActive = false;
        this.sharedUniforms.uAddWaveIntensity.value = 0.0;
      }
    }

    if (this.removePulseActive) {
      this.removePulseTimer += dt;
      const t = Math.min(this.removePulseTimer / WAVE_TIMINGS.removePulseDurationSec, 1.0);
      const easeOut = 1.0 - Math.pow(1.0 - t, 2.0);
      this.sharedUniforms.uRemoveRadius.value = WAVE_TIMINGS.removePulseRadius * easeOut;
      this.sharedUniforms.uRemoveIntensity.value = Math.max(0, 1.0 - t);
      if (t >= 1.0) {
        this.removePulseActive = false;
        this.sharedUniforms.uRemoveIntensity.value = 0.0;
      }
    }
  }

  private updateCameraTransform(alpha: number, distanceAlpha = alpha): void {
    this.currentTarget.lerp(this.targetTarget, alpha);
    this.currentDistance += (this.targetDistance - this.currentDistance) * distanceAlpha;
    const zoom = computeZoomAdaptiveParams(this.currentDistance);
    this.sharedUniforms.uCameraDistance.value = this.currentDistance;
    this.sharedUniforms.uZoomFactor.value = zoom.zoomNorm;
    this.sharedUniforms.uMouseRadius.value = zoom.mouseRadius;
    this.sharedUniforms.uMouseDeflectGain.value = zoom.mouseDeflectGain;
    this.currentAzimuth += (this.targetAzimuth - this.currentAzimuth) * alpha;
    this.currentPolar += (this.targetPolar - this.currentPolar) * alpha;

    const targetParallaxX = this.pointerActive ? this.pointerNdcX : this.ambientDrift ? Math.sin(this.simElapsedSec * 0.11) * 0.08 : 0;
    const targetParallaxY = this.pointerActive ? this.pointerNdcY : this.ambientDrift ? Math.cos(this.simElapsedSec * 0.09) * 0.05 : 0;
    this.currentParallaxX += (targetParallaxX - this.currentParallaxX) * alpha;
    this.currentParallaxY += (targetParallaxY - this.currentParallaxY) * alpha;

    const sinPolar = Math.sin(this.currentPolar);
    const cosPolar = Math.cos(this.currentPolar);
    const sinAz = Math.sin(this.currentAzimuth);
    const cosAz = Math.cos(this.currentAzimuth);

    this.scratchCamOffset.set(
      this.currentDistance * sinPolar * sinAz,
      this.currentDistance * cosPolar,
      this.currentDistance * sinPolar * cosAz,
    );

    this.camera.position.copy(this.currentTarget).add(this.scratchCamOffset);

    // Compute camera local right/up axes from offset -> target for parallax
    this.scratchCamForward.copy(this.scratchCamOffset).multiplyScalar(-1).normalize();
    this.scratchCamRight.crossVectors(this.scratchCamForward, this.worldUp);
    if (this.scratchCamRight.lengthSq() < 1e-6) {
      this.scratchCamRight.set(1, 0, 0);
    } else {
      this.scratchCamRight.normalize();
    }
    this.scratchCamUp.crossVectors(this.scratchCamRight, this.scratchCamForward).normalize();

    this.camera.position.addScaledVector(
      this.scratchCamRight,
      this.currentParallaxX * CAMERA_DEFAULTS.parallaxX,
    );
    this.camera.position.addScaledVector(
      this.scratchCamUp,
      this.currentParallaxY * CAMERA_DEFAULTS.parallaxY,
    );

    this.camera.lookAt(this.currentTarget);
    this.camera.updateMatrixWorld();
  }

  private updateWorldCursorUniforms(dt: number): void {
    const velAlpha = 1 - Math.exp(-MOUSE_FORCE_FIELD.velocityDamping * dt);

    if (!this.pointerActive) {
      this.sharedUniforms.uMouse3D.value.set(
        MOUSE_OFFSCREEN_POS,
        MOUSE_OFFSCREEN_POS,
        MOUSE_OFFSCREEN_POS,
      );
      this.sharedUniforms.uMouseVelocity.value.lerp(this.scratchZeroVec, velAlpha);
      return;
    }

    this.scratchPointerNdc.set(this.pointerNdcX, this.pointerNdcY);
    this.raycaster.setFromCamera(this.scratchPointerNdc, this.camera);
    this.camera.getWorldDirection(this.scratchCamForward);
    this.scratchPlane.setFromNormalAndCoplanarPoint(this.scratchCamForward, this.currentTarget);

    const hit = this.raycaster.ray.intersectPlane(this.scratchPlane, this.scratchWorldHit);
    if (!hit) {
      this.sharedUniforms.uMouseVelocity.value.lerp(this.scratchZeroVec, velAlpha);
      return;
    }

    if (this.pointerJustEntered) {
      this.pointerJustEntered = false;
      this.sharedUniforms.uMouse3D.value.copy(hit);
      this.scratchPrevMouse3D.copy(hit);
      this.sharedUniforms.uMouseVelocity.value.set(0, 0, 0);
      return;
    }

    this.scratchPrevMouse3D.copy(this.sharedUniforms.uMouse3D.value);
    this.sharedUniforms.uMouse3D.value.copy(hit);

    if (dt > 1e-5 && this.scratchPrevMouse3D.x < 1000) {
      this.scratchInstVelocity.subVectors(hit, this.scratchPrevMouse3D).divideScalar(dt);
      const speed = this.scratchInstVelocity.length();
      if (speed > MAX_CURSOR_WORLD_SPEED) {
        this.scratchInstVelocity.multiplyScalar(MAX_CURSOR_WORLD_SPEED / speed);
      }
      this.sharedUniforms.uMouseVelocity.value.lerp(this.scratchInstVelocity, velAlpha);
    } else {
      this.sharedUniforms.uMouseVelocity.value.lerp(this.scratchZeroVec, velAlpha);
    }
  }

  private projectWorldToScreen(
    wx: number,
    wy: number,
    wz: number,
    out: { screenX: number; screenY: number; visible: boolean },
  ): void {
    this.scratchProjVec.set(wx, wy, wz);
    this.scratchProjVec.project(this.camera);

    const inDepth = this.scratchProjVec.z >= -1 && this.scratchProjVec.z <= 1;
    const sx = (this.scratchProjVec.x * 0.5 + 0.5) * this.viewportWidth;
    const sy = (-this.scratchProjVec.y * 0.5 + 0.5) * this.viewportHeight;

    out.screenX = sx;
    out.screenY = sy;
    out.visible =
      inDepth &&
      Number.isFinite(sx) &&
      Number.isFinite(sy) &&
      sx >= -80 &&
      sx <= this.viewportWidth + 80 &&
      sy >= -80 &&
      sy <= this.viewportHeight + 80;
  }

  private pickTargetAtNdc(ndcX: number, ndcY: number): HoveredEntity | null {
    this.scratchPointerNdc.set(ndcX, ndcY);
    this.raycaster.setFromCamera(this.scratchPointerNdc, this.camera);
    const ray = this.raycaster.ray;

    // 1. Agent Swarm targets
    const agents = this.agentSwarm.getPickableTargets();
    const pickScale = 0.62 + 0.03 * this.currentDistance;
    let bestAgent: PickableAgentTarget | null = null;
    let bestAgentDist = Infinity;
    for (let i = 0; i < agents.length; i++) {
      const target = agents[i];
      const hitDist = intersectRaySphere(
        ray,
        target.position.x,
        target.position.y,
        target.position.z,
        target.radius * pickScale,
      );
      if (hitDist >= 0 && hitDist < bestAgentDist) {
        bestAgentDist = hitDist;
        bestAgent = target;
      }
    }

    // 2. File Node targets
    const files = this.fileNodes.getPickableTargets();
    let bestFile: PickableFileTarget | null = null;
    let bestFileDist = Infinity;
    for (let i = 0; i < files.length; i++) {
      const target = files[i];
      const hitDist = intersectRaySphere(
        ray,
        target.position.x,
        target.position.y,
        target.position.z,
        target.radius * pickScale,
      );
      if (hitDist >= 0 && hitDist < bestFileDist) {
        bestFileDist = hitDist;
        bestFile = target;
      }
    }

    // 3. Side structures
    const hiveDist = intersectRaySphere(
      ray,
      HIVE_CENTER.x,
      HIVE_CENTER.y,
      HIVE_CENTER.z,
      HIVE_RADIUS,
    );
    const errorDist = intersectRaySphere(ray, ERROR_NEXUS_CENTER.x, ERROR_NEXUS_CENTER.y, ERROR_NEXUS_CENTER.z, 2.75);

    // Resolution: Agents win over enclosing Hive container and get slight edge near files
    if (bestAgent && (!bestFile || bestAgentDist <= bestFileDist + 0.35)) {
      this.projectWorldToScreen(
        bestAgent.position.x,
        bestAgent.position.y,
        bestAgent.position.z,
        this.projOutScratch,
      );
      this.hoveredAgentScratch.id = bestAgent.id;
      this.hoveredAgentScratch.name = bestAgent.name;
      this.hoveredAgentScratch.role = bestAgent.role;
      this.hoveredAgentScratch.status = bestAgent.status;
      this.hoveredAgentScratch.task = bestAgent.task;
      this.hoveredAgentScratch.targetFile = bestAgent.targetFile;
      this.hoveredAgentScratch.isProcess = bestAgent.isProcess;
      this.hoveredAgentScratch.screenX = this.projOutScratch.screenX;
      this.hoveredAgentScratch.screenY = this.projOutScratch.screenY;
      return this.hoveredAgentScratch;
    }

    if (bestFile && (hiveDist < 0 || bestFileDist <= hiveDist)) {
      this.projectWorldToScreen(
        bestFile.position.x,
        bestFile.position.y,
        bestFile.position.z,
        this.projOutScratch,
      );
      this.hoveredFileScratch.path = bestFile.path;
      this.hoveredFileScratch.spaceId = bestFile.spaceId;
      this.hoveredFileScratch.zone = bestFile.zone;
      this.hoveredFileScratch.status = bestFile.status;
      this.hoveredFileScratch.size = bestFile.size;
      this.hoveredFileScratch.screenX = this.projOutScratch.screenX;
      this.hoveredFileScratch.screenY = this.projOutScratch.screenY;
      return this.hoveredFileScratch;
    }

    if (hiveDist >= 0) {
      this.projectWorldToScreen(
        HIVE_CENTER.x,
        HIVE_CENTER.y,
        HIVE_CENTER.z,
        this.projOutScratch,
      );
      this.hoveredHiveScratch.activeAgents = this.agentSwarm.getActiveCount();
      this.hoveredHiveScratch.dockedAgents = this.agentSwarm.getDockedCount();
      this.hoveredHiveScratch.screenX = this.projOutScratch.screenX;
      this.hoveredHiveScratch.screenY = this.projOutScratch.screenY;
      if (errorDist >= 0 && errorDist < hiveDist) {
        this.projectWorldToScreen(ERROR_NEXUS_CENTER.x, ERROR_NEXUS_CENTER.y, ERROR_NEXUS_CENTER.z, this.projOutScratch);
        this.hoveredErrorScratch.activeErrors = this.errorNexus.getCount();
        this.hoveredErrorScratch.screenX = this.projOutScratch.screenX;
        this.hoveredErrorScratch.screenY = this.projOutScratch.screenY;
        return this.hoveredErrorScratch;
      }
      return this.hoveredHiveScratch;
    }

    if (errorDist >= 0) {
      this.projectWorldToScreen(ERROR_NEXUS_CENTER.x, ERROR_NEXUS_CENTER.y, ERROR_NEXUS_CENTER.z, this.projOutScratch);
      this.hoveredErrorScratch.activeErrors = this.errorNexus.getCount();
      this.hoveredErrorScratch.screenX = this.projOutScratch.screenX;
      this.hoveredErrorScratch.screenY = this.projOutScratch.screenY;
      return this.hoveredErrorScratch;
    }

    return null;
  }

  private updatePickingAndHover(ndcX: number, ndcY: number): void {
    const picked = this.pickTargetAtNdc(ndcX, ndcY);
    this.overlayFrame.hovered = picked;

    let nextKind: HoveredKind = 'none';
    let nextKey = '';
    if (picked) {
      nextKind = picked.kind;
      nextKey = picked.kind === 'file' ? picked.path : picked.id;
    }

    if (nextKind !== this.hoveredKind || nextKey !== this.hoveredKey) {
      this.hoveredKind = nextKind;
      this.hoveredKey = nextKey;
      this.options.onHoverChange?.(this.cloneHoveredEntity(picked));
    }
  }

  private clearHoverState(): void {
    this.overlayFrame.hovered = null;
    if (this.hoveredKind !== 'none') {
      this.hoveredKind = 'none';
      this.hoveredKey = '';
      this.options.onHoverChange?.(null);
    }
  }

  private cloneHoveredEntity(entity: HoveredEntity | null): HoveredEntity | null {
    if (!entity) {
      return null;
    }
    return { ...entity } as HoveredEntity;
  }

  private updateProjectedOverlayFrame(): void {
    for (let i = 0; i < this.overlayAnchors.length; i++) {
      const anchor = this.overlayAnchors[i];
      this.projectWorldToScreen(anchor.worldX, anchor.worldY, anchor.worldZ, anchor);
    }

    const targets = this.agentSwarm.getPickableTargets();
    const count = Math.min(targets.length, this.overlayAgentsPool.length);

    while (this.overlayAgents.length < count) {
      this.overlayAgents.push(this.overlayAgentsPool[this.overlayAgents.length]);
    }
    while (this.overlayAgents.length > count) {
      this.overlayAgents.pop();
    }

    for (let i = 0; i < count; i++) {
      const src = targets[i];
      const dst = this.overlayAgents[i];
      dst.id = src.id;
      dst.name = src.name;
      dst.role = src.role;
      dst.status = src.status;
      dst.task = src.task;
      dst.targetFile = src.targetFile;
      dst.isProcess = src.isProcess;
      this.projectWorldToScreen(src.position.x, src.position.y, src.position.z, dst);
    }
  }

  private updatePointerNdcFromClient(clientX: number, clientY: number): void {
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width > 0 ? rect.width : this.viewportWidth;
    const h = rect.height > 0 ? rect.height : this.viewportHeight;
    if (w <= 0 || h <= 0) {
      return;
    }
    this.pointerNdcX = clamp(((clientX - rect.left) / w) * 2 - 1, -1, 1);
    this.pointerNdcY = clamp(-((clientY - rect.top) / h) * 2 + 1, -1, 1);
  }

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (this.destroyed || event.button !== 0) {
      return;
    }
    this.updatePointerNdcFromClient(event.clientX, event.clientY);
    if (!this.pointerActive) {
      this.pointerActive = true;
      this.pointerJustEntered = true;
    }
    this.isDragging = true;
    this.activePointerId = event.pointerId;
    this.lastPointerX = event.clientX;
    this.lastPointerY = event.clientY;
    this.pointerTravelPx = 0;

    try {
      this.canvas.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic PointerEvent environments without pointer capture
    }
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (this.destroyed) {
      return;
    }
    this.updatePointerNdcFromClient(event.clientX, event.clientY);
    if (!this.pointerActive) {
      this.pointerActive = true;
      this.pointerJustEntered = true;
    }

    if (this.isDragging && (this.activePointerId === null || event.pointerId === this.activePointerId)) {
      const dx = event.clientX - this.lastPointerX;
      const dy = event.clientY - this.lastPointerY;
      this.pointerTravelPx += Math.hypot(dx, dy);
      this.lastPointerX = event.clientX;
      this.lastPointerY = event.clientY;

      this.cameraLocked = false; this.focusedName = '';
      this.targetAzimuth -= dx * 0.006 * this.orbitSensitivity;
      this.targetPolar = clamp(
        this.targetPolar - dy * 0.0055 * this.orbitSensitivity,
        CAMERA_DEFAULTS.minPolar,
        CAMERA_DEFAULTS.maxPolar,
      );
    }
  };

  private readonly handlePointerUp = (event: PointerEvent): void => {
    if (this.destroyed) {
      return;
    }
    const wasDragging = this.isDragging;
    const pointerId = this.activePointerId;
    this.isDragging = false;
    this.activePointerId = null;

    if (pointerId !== null) {
      try {
        if (this.canvas.hasPointerCapture(pointerId)) {
          this.canvas.releasePointerCapture(pointerId);
        }
      } catch {
        // Ignore capture release errors
      }
    }

    if (wasDragging && event.button === 0 && this.pointerTravelPx < CLICK_MAX_TRAVEL_PX) {
      this.updatePointerNdcFromClient(event.clientX, event.clientY);
      const picked = this.pickTargetAtNdc(this.pointerNdcX, this.pointerNdcY);
      this.overlayFrame.hovered = picked;
      this.options.onSelectEntity?.(this.cloneHoveredEntity(picked));
    }
  };

  private readonly handlePointerCancel = (event: PointerEvent): void => {
    if (this.destroyed) {
      return;
    }
    this.isDragging = false;
    this.activePointerId = null;
    try {
      if (this.canvas.hasPointerCapture(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore capture release errors
    }
  };

  private readonly handlePointerLeave = (): void => {
    if (this.destroyed) {
      return;
    }
    this.pointerActive = false;
    this.pointerJustEntered = false;
    this.pointerNdcX = 0;
    this.pointerNdcY = 0;
    this.sharedUniforms.uMouse3D.value.set(
      MOUSE_OFFSCREEN_POS,
      MOUSE_OFFSCREEN_POS,
      MOUSE_OFFSCREEN_POS,
    );
    this.clearHoverState();
  };

  private readonly handleWheel = (event: WheelEvent): void => {
    if (this.destroyed) {
      return;
    }
    event.preventDefault();
    this.cameraLocked = false; this.focusedName = '';
    this.targetDistance = computeWheelZoomTarget(this.targetDistance, event.deltaY, event.deltaMode, this.zoomSensitivity, event.shiftKey);
    this.currentDistance += (this.targetDistance - this.currentDistance) * 0.35;
  };

  private readonly handleVisibilityChange = (): void => {
    if (this.destroyed || typeof document === 'undefined') {
      return;
    }
    this.isHidden = this.inactiveTab || Boolean(document.hidden);
    this.ambientSynapses.setPaused(this.paused || this.isHidden);
    if (!this.isHidden) {
      this.lastFrameTs = nowMs();
      if (this.rafId === null) this.scheduleNextFrame();
    } else if (this.rafId !== null && typeof cancelAnimationFrame !== 'undefined') {
      cancelAnimationFrame(this.rafId); this.rafId = null;
    }
  };

  private readonly handleZoomKeys = (event: KeyboardEvent): void => {
    const target = event.target;
    if (target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))) return;
    if (event.key === '+' || event.key === '=') this.targetDistance = clamp(this.targetDistance * 0.74, CAMERA_DEFAULTS.minDistance, CAMERA_DEFAULTS.maxDistance);
    else if (event.key === '-') this.targetDistance = clamp(this.targetDistance * 1.35, CAMERA_DEFAULTS.minDistance, CAMERA_DEFAULTS.maxDistance);
    else return;
    event.preventDefault();
  };
}
