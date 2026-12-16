import * as THREE from 'three';
import { ERROR_NEXUS_CENTER, ERROR_NEXUS_DOT_COUNT, PALETTE, hexToRgb01, mulberry32 } from '../constants.ts';
import { createDynamicPointMaterial } from '../shaders/PointCloudShaders.ts';
import type { ErrorRecord, SharedPointCloudUniforms } from '../types.ts';

/** A discrete-dot containment field for live workspace errors. */
export class ErrorNexus {
  public readonly group = new THREE.Group();
  public readonly points: THREE.Points;
  private readonly geometry: THREE.BufferGeometry;
  private readonly positions: Float32Array;
  private readonly colors: Float32Array;
  private readonly sizes: Float32Array;
  private readonly phases: Float32Array;
  private readonly alphas: Float32Array;
  private readonly material: THREE.ShaderMaterial;
  private readonly errors = new Map<string, ErrorRecord>();
  private readonly faultGeometry = new THREE.BufferGeometry();
  private readonly faultMaterial: THREE.ShaderMaterial;
  private readonly faultPositions = new Float32Array(24 * 16 * 3);
  private readonly faultColors = new Float32Array(24 * 16 * 3);
  private readonly faultSizes = new Float32Array(24 * 16);
  private readonly faultPhases = new Float32Array(24 * 16);
  private readonly faultAlphas = new Float32Array(24 * 16);
  private readonly faultPoints: THREE.Points;
  private readonly faults = Array.from({ length: 24 }, () => ({ id: '', start: new THREE.Vector3(), elapsed: 0, fadeElapsed: 0, fading: false, angle: 0 }));
  private elapsed = 0;
  private disposed = false;

  constructor(shared: SharedPointCloudUniforms, seed = 0x72a110) {
    const count = ERROR_NEXUS_DOT_COUNT;
    const random = mulberry32(seed);
    this.positions = new Float32Array(count * 3); this.colors = new Float32Array(count * 3);
    this.sizes = new Float32Array(count); this.phases = new Float32Array(count); this.alphas = new Float32Array(count);
    const calm = hexToRgb01(PALETTE.coreDim);
    for (let i = 0; i < count; i++) {
      const layer = i % 2; const theta = random() * Math.PI * 2;
      const radius = 1.05 + random() * 1.45;
      const y = (random() * 2 - 1) * 1.8;
      const skew = layer ? 0.42 : -0.36;
      const p = i * 3;
      this.positions[p] = Math.cos(theta) * radius + y * skew;
      this.positions[p + 1] = y;
      this.positions[p + 2] = Math.sin(theta) * radius * (layer ? 0.72 : 0.95);
      this.colors.set(calm, p); this.sizes[i] = 1.2 + random() * 1.8; this.phases[i] = random() * Math.PI * 2; this.alphas[i] = 0.42 + random() * 0.3;
    }
    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute('aColor', new THREE.BufferAttribute(this.colors, 3));
    this.geometry.setAttribute('aSize', new THREE.BufferAttribute(this.sizes, 1));
    this.geometry.setAttribute('aPhase', new THREE.BufferAttribute(this.phases, 1));
    this.geometry.setAttribute('aAlpha', new THREE.BufferAttribute(this.alphas, 1));
    this.material = createDynamicPointMaterial(shared, { mouseScale: 0.7, baseAlpha: 0.9 });
    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false; this.group.add(this.points);
    for (let i = 0; i < this.faultSizes.length; i++) {
      this.faultColors[i * 3] = 0.86; this.faultColors[i * 3 + 1] = 0.12; this.faultColors[i * 3 + 2] = 0.18;
      this.faultSizes[i] = 1.8 + random() * 2.2; this.faultPhases[i] = random() * Math.PI * 2;
    }
    this.faultGeometry.setAttribute('position', new THREE.BufferAttribute(this.faultPositions, 3));
    this.faultGeometry.setAttribute('aColor', new THREE.BufferAttribute(this.faultColors, 3));
    this.faultGeometry.setAttribute('aSize', new THREE.BufferAttribute(this.faultSizes, 1));
    this.faultGeometry.setAttribute('aPhase', new THREE.BufferAttribute(this.faultPhases, 1));
    this.faultGeometry.setAttribute('aAlpha', new THREE.BufferAttribute(this.faultAlphas, 1));
    this.faultMaterial = createDynamicPointMaterial(shared, { mouseScale: 0.55, baseAlpha: 1 });
    this.faultPoints = new THREE.Points(this.faultGeometry, this.faultMaterial);
    this.faultPoints.frustumCulled = false; this.group.add(this.faultPoints);
    this.group.position.set(ERROR_NEXUS_CENTER.x, ERROR_NEXUS_CENTER.y, ERROR_NEXUS_CENTER.z);
  }

  public setErrors(errors: readonly ErrorRecord[]): void {
    this.errors.clear(); for (const fault of this.faults) fault.id = '';
    for (const error of errors.slice(0, this.faults.length)) {
      this.errors.set(error.id, error);
      const slot = this.faults[this.errors.size - 1]; slot.id = error.id; slot.elapsed = 1.15; slot.fadeElapsed = 0; slot.fading = false; slot.angle = (this.errors.size - 1) * 2.399963;
      slot.start.set(0, 0, 0);
    }
    this.updatePalette();
  }
  public addError(error: ErrorRecord, source?: THREE.Vector3): void {
    this.errors.set(error.id, error);
    let slot = this.faults.find((fault) => !fault.id || fault.fading);
    if (!slot) slot = this.faults[0];
    slot.id = error.id; slot.elapsed = 0; slot.fadeElapsed = 0; slot.fading = false; slot.angle = this.faults.indexOf(slot) * 2.399963;
    if (source) slot.start.copy(source).sub(this.group.position); else slot.start.set(-4.0, 0.0, 0.0);
    this.updatePalette();
  }
  public resolveError(id: string): void { this.errors.delete(id); const slot = this.faults.find((fault) => fault.id === id); if (slot) { slot.fading = true; slot.fadeElapsed = 0; } this.updatePalette(); }
  public clearErrors(): void { this.errors.clear(); for (const slot of this.faults) if (slot.id) { slot.fading = true; slot.fadeElapsed = 0; } this.updatePalette(); }
  public getCount(): number { return this.errors.size; }
  public getTotalPointCount(): number { return this.positions.length / 3 + this.faultPositions.length / 3; }
  public update(dt: number, elapsed: number): void {
    if (this.disposed) return; this.elapsed = elapsed;
    this.group.rotation.y = Math.sin(elapsed * 0.17) * 0.035 + elapsed * 0.025;
    this.group.rotation.z = Math.sin(elapsed * 0.21) * Math.min(0.07, this.errors.size * 0.012);
    this.material.uniforms.uTime.value = elapsed;
    for (let slotIndex = 0; slotIndex < this.faults.length; slotIndex++) {
      const slot = this.faults[slotIndex]; if (!slot.id) continue;
      slot.elapsed += dt; if (slot.fading) slot.fadeElapsed += dt;
      const progress = Math.min(1, slot.elapsed / 1.15);
      const fade = slot.fading ? Math.max(0, 1 - slot.fadeElapsed / 0.7) : 1;
      if (slot.fading && fade <= 0) { slot.id = ''; continue; }
      const endX = Math.cos(slot.angle + elapsed * 0.7) * (0.65 + (slotIndex % 4) * 0.16);
      const endY = Math.sin(slot.angle + elapsed * 0.7) * (0.55 + (slotIndex % 3) * 0.13);
      const endZ = Math.sin(slot.angle * 1.7 + elapsed * 0.6) * 0.6;
      const t = slot.fading ? 1 : progress;
      const controlX = (slot.start.x + endX) * 0.5;
      const controlY = (slot.start.y + endY) * 0.5 + 2.0;
      const controlZ = (slot.start.z + endZ) * 0.5 + 1.0;
      for (let dot = 0; dot < 16; dot++) {
        const theta = dot * 2.399963 + elapsed * (0.7 + slotIndex * 0.003);
        const radius = 0.07 + (dot % 5) * 0.025;
        const bx = (1-t)*(1-t)*slot.start.x + 2*(1-t)*t*controlX + t*t*endX;
        const by = (1-t)*(1-t)*slot.start.y + 2*(1-t)*t*controlY + t*t*endY;
        const bz = (1-t)*(1-t)*slot.start.z + 2*(1-t)*t*controlZ + t*t*endZ;
        const p = (slotIndex * 16 + dot) * 3;
        this.faultPositions[p] = bx + Math.cos(theta) * radius;
        this.faultPositions[p+1] = by + Math.sin(theta) * radius;
        this.faultPositions[p+2] = bz + Math.sin(theta * 0.7) * radius;
        this.faultAlphas[slotIndex * 16 + dot] = fade * (0.55 + 0.4 * (0.5 + 0.5 * Math.sin(elapsed * 5 + dot)));
      }
    }
    (this.faultGeometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.faultGeometry.attributes.aAlpha as THREE.BufferAttribute).needsUpdate = true;
    this.faultMaterial.uniforms.uTime.value = elapsed;
  }
  public dispose(): void {
    if (this.disposed) return; this.disposed = true; this.geometry.dispose(); this.material.dispose(); this.faultGeometry.dispose(); this.faultMaterial.dispose(); this.group.remove(this.points, this.faultPoints);
  }
  private updatePalette(): void {
    const active = this.errors.size > 0;
    const palette = active ? [0x7f1d1d, 0xdc2626, 0xf87171] : [0x6b7280, 0x9ca3af, 0xd1d5db];
    const rgb = palette.map(hexToRgb01);
    for (let i = 0; i < this.sizes.length; i++) {
      const p = i * 3; const c = rgb[i % 3];
      this.colors[p] = c[0]; this.colors[p + 1] = c[1]; this.colors[p + 2] = c[2];
      this.alphas[i] = active ? 0.5 + 0.36 * (0.5 + 0.5 * Math.sin(this.elapsed * 3 + this.phases[i])) : 0.28 + 0.24 * (i % 5) / 5;
    }
    (this.geometry.attributes.aColor as THREE.BufferAttribute).needsUpdate = true;
    (this.geometry.attributes.aAlpha as THREE.BufferAttribute).needsUpdate = true;
  }
}
