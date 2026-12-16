import * as THREE from 'three';
import type { SharedPointCloudUniforms } from '../types.ts';
import {
  MOUSE_FORCE_FIELD,
  ORBITAL_RING_CONFIG,
  PALETTE,
  WAVE_TIMINGS,
  hexToRgb01,
} from '../constants.ts';

function glslFloat(n: number): string {
  const formatted = n.toFixed(4);
  return formatted.includes('.') ? formatted : `${formatted}.0`;
}

function glslVec3FromHex(hex: number): string {
  const [r, g, b] = hexToRgb01(hex);
  return `vec3(${glslFloat(r)}, ${glslFloat(g)}, ${glslFloat(b)})`;
}

const ADD_GREEN_BRIGHT_GLSL = glslVec3FromHex(PALETTE.addFlashGreenBright);
const ADD_GREEN_DEEP_GLSL = glslVec3FromHex(PALETTE.addFlashGreenDeep);
const REMOVE_CRIMSON_BRIGHT_GLSL = glslVec3FromHex(PALETTE.removeFlashCrimsonBright);
const REMOVE_CRIMSON_DEEP_GLSL = glslVec3FromHex(PALETTE.removeFlashCrimsonDeep);
const REPEL_STRENGTH_GLSL = glslFloat(MOUSE_FORCE_FIELD.repelStrength);
const SWIRL_STRENGTH_GLSL = glslFloat(MOUSE_FORCE_FIELD.swirlStrength);

export const ANATOMY_REQUIRED_ATTRIBUTES = [
  'position',
  'aColor',
  'aSize',
  'aPhase',
  'aZone',
  'aAccentWeight',
] as const;

export const DYNAMIC_REQUIRED_ATTRIBUTES = [
  'position',
  'aColor',
  'aSize',
  'aPhase',
  'aAlpha',
] as const;

export const ANATOMY_VERTEX_SHADER: string = `
uniform float uTime;
uniform float uBreathPhase;
uniform float uDpr;
uniform float uUseAccents;
uniform float uOrbitVisible;
uniform float uAddWaveY;
uniform float uAddWaveIntensity;
uniform float uAddWaveBand;
uniform vec3 uRemoveOrigin;
uniform float uRemoveIntensity;
uniform float uRemoveRadius;
uniform vec3 uMouse3D;
uniform vec3 uMouseVelocity;
uniform float uMouseStrength;
uniform float uOrbitAngle;
uniform float uWaveEnabled;
uniform float uBreathScale;
uniform float uMouseScale;
uniform float uBaseAlpha;
uniform vec3 uOrbitCenter;
uniform float uOrbitTiltX;
uniform float uOrbitTiltZ;
uniform vec2 uOrbitRadii;
uniform float uForceRadius;
uniform float uZoomFactor;
uniform float uCameraDistance;
uniform float uMouseRadius;
uniform float uMouseDeflectGain;

attribute vec3 aColor;
attribute float aSize;
attribute float aPhase;
attribute float aZone;
attribute float aAccentWeight;

varying vec3 vColor;
varying float vAlpha;
varying float vBrightness;

const vec3 ADD_GREEN_BRIGHT = ${ADD_GREEN_BRIGHT_GLSL};
const vec3 ADD_GREEN_DEEP = ${ADD_GREEN_DEEP_GLSL};
const vec3 REMOVE_CRIMSON_BRIGHT = ${REMOVE_CRIMSON_BRIGHT_GLSL};
const vec3 REMOVE_CRIMSON_DEEP = ${REMOVE_CRIMSON_DEEP_GLSL};
const float REPEL_STRENGTH = ${REPEL_STRENGTH_GLSL};
const float SWIRL_STRENGTH = ${SWIRL_STRENGTH_GLSL};

vec3 rotateX(vec3 v, float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return vec3(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}

vec3 rotateZ(vec3 v, float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return vec3(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}

void main() {
  vec3 localPos = position;
  float sizeScale = 1.0;
  float shimmer = 1.0 + 0.04 * sin(uTime * 1.35 + aPhase * 2.7);

  if (aZone > 3.5) {
    vec3 rel = localPos - uOrbitCenter;
    rel = rotateZ(rel, -uOrbitTiltZ);
    rel = rotateX(rel, -uOrbitTiltX);

    vec2 safeRadii = max(uOrbitRadii, vec2(0.0001));
    vec2 normXZ = rel.xz / safeRadii;
    float oc = cos(uOrbitAngle);
    float os = sin(uOrbitAngle);
    rel.xz = vec2(
      normXZ.x * oc - normXZ.y * os,
      normXZ.x * os + normXZ.y * oc
    ) * safeRadii;

    rel = rotateX(rel, uOrbitTiltX);
    rel = rotateZ(rel, uOrbitTiltZ);
    localPos = uOrbitCenter + rel;
    sizeScale *= 0.96 + 0.06 * sin(uBreathPhase * uBreathScale + aPhase * 1.9);
  } else {
    float breathWave = sin(uBreathPhase * uBreathScale + aPhase * 1.7 + localPos.y * 0.45);
    float radialLen = length(localPos.xz);
    vec2 radialDir = radialLen > 0.0001
      ? (localPos.xz / radialLen)
      : vec2(cos(aPhase), sin(aPhase));
    float breathAmp = (0.028 + 0.022 * smoothstep(0.0, 3.5, radialLen)) * uBreathScale * mix(0.55, 1.25, uZoomFactor);
    localPos.xz += radialDir * (breathWave * breathAmp);
    localPos.y += breathWave * 0.015 * uBreathScale;
    sizeScale *= 1.0 + 0.07 * breathWave;
  }

  vec4 worldPos = modelMatrix * vec4(localPos, 1.0);

  vec3 toPoint = worldPos.xyz - uMouse3D;
  float mouseDist = length(toPoint);
  float safeForceRadius = max(uMouseRadius, 0.0001);
  float mouseFalloff = 1.0 - smoothstep(0.0, safeForceRadius, mouseDist);
  float mouseGain = clamp(uMouseStrength * uMouseScale * uMouseDeflectGain, 0.0, 2.0);
  float mouseInfluence = mouseFalloff * mouseFalloff * mouseGain;
  float hoverBoost = 0.0;

  if (mouseInfluence > 0.0001) {
    vec3 radialAway = toPoint / max(mouseDist, 0.0001);
    vec3 repelOffset = radialAway * (REPEL_STRENGTH * mouseInfluence);

    float velMag = length(uMouseVelocity);
    vec3 swirlOffset = vec3(0.0);
    if (velMag > 0.0001) {
      vec3 velDir = uMouseVelocity / max(velMag, 0.0001);
      vec3 tangent = cross(radialAway, velDir);
      vec3 swirlVec = mix(velDir, tangent, 0.55);
      vec3 swirlDir = swirlVec / max(length(swirlVec), 0.0001);
      float speedGain = smoothstep(0.0, 14.0, velMag) * 1.5;
      swirlOffset = swirlDir * (SWIRL_STRENGTH * mouseInfluence * speedGain);
    }

    worldPos.xyz += repelOffset + swirlOffset;
    sizeScale *= 1.0 + 0.18 * mouseFalloff * min(mouseGain, 1.0);
    hoverBoost = 0.28 * mouseFalloff * min(mouseGain, 1.0);
  }

  float rawLuma = dot(aColor, vec3(0.299, 0.587, 0.114));
  float liftedCurve = 0.56 + 0.42 * pow(max(rawLuma, 0.0001), 0.65);
  float liftBlend = clamp(aAccentWeight * 0.90 + 0.15, 0.0, 1.0);
  float liftedLuma = mix(rawLuma, liftedCurve, liftBlend);
  vec3 monoColor = vec3(
    clamp(liftedLuma * 0.98, 0.0, 1.0),
    clamp(liftedLuma * 0.99, 0.0, 1.0),
    clamp(liftedLuma * 1.02, 0.0, 1.0)
  );
  float accentMix = clamp(uUseAccents * aAccentWeight, 0.0, 1.0);
  vec3 finalColor = mix(monoColor, aColor, accentMix);

  if (uWaveEnabled > 0.5 && uAddWaveIntensity > 0.001) {
    float safeBand = max(uAddWaveBand, 0.0001);
    float bandNorm = abs(worldPos.y - uAddWaveY) / safeBand;
    float waveEnvelope = 1.0 - smoothstep(0.0, 1.6, bandNorm);
    float waveBand = exp(-bandNorm * bandNorm * 2.2) * waveEnvelope;
    float waveStrength = clamp(waveBand * uAddWaveIntensity, 0.0, 1.0);
    vec3 addColor = mix(ADD_GREEN_DEEP, ADD_GREEN_BRIGHT, smoothstep(0.15, 0.85, waveBand));
    finalColor = mix(finalColor, addColor, waveStrength * 0.88);
    sizeScale *= 1.0 + 0.32 * waveStrength;
    hoverBoost += 0.24 * waveStrength;
  }

  if (uWaveEnabled > 0.5 && uRemoveIntensity > 0.001) {
    float removeDist = length(worldPos.xyz - uRemoveOrigin);
    float safeRadius = max(uRemoveRadius, 0.0001);
    float ringWidth = max(safeRadius * 0.35, 0.65);
    float ringDelta = (removeDist - safeRadius * 0.78) / ringWidth;
    float ringMask = exp(-ringDelta * ringDelta * 2.4);
    float coreMask = 1.0 - smoothstep(0.0, safeRadius, removeDist);
    float outerClip = 1.0 - smoothstep(safeRadius * 0.75, safeRadius * 1.25, removeDist);
    float pulseMask = clamp(max(coreMask * 0.75, ringMask) * outerClip, 0.0, 1.0);
    float removeStrength = clamp(pulseMask * uRemoveIntensity, 0.0, 1.0);
    vec3 removeColor = mix(
      REMOVE_CRIMSON_DEEP,
      REMOVE_CRIMSON_BRIGHT,
      smoothstep(0.20, 0.85, pulseMask)
    );
    finalColor = mix(finalColor, removeColor, removeStrength * 0.90);
    sizeScale *= 1.0 + 0.28 * removeStrength;
    hoverBoost += 0.20 * removeStrength;
  }

  vec4 mvPosition = viewMatrix * worldPos;
  gl_Position = projectionMatrix * mvPosition;

  float viewDepth = max(-mvPosition.z, 1.0);
  float perspectiveScale = 22.0 / viewDepth;
  float rawSize = aSize * sizeScale * uDpr * perspectiveScale;
  gl_PointSize = clamp(rawSize, mix(1.15, 2.35, uZoomFactor) * uDpr, mix(5.2, 7.8, uZoomFactor) * uDpr);

  vColor = finalColor;
  vAlpha = clamp(uBaseAlpha * shimmer * mix(1.0, 1.42, uZoomFactor) * ((aZone > 3.5) ? uOrbitVisible : 1.0), 0.0, 1.0);
  vBrightness = hoverBoost;
}
`;

export const ANATOMY_FRAGMENT_SHADER: string = `
uniform float uZoomFactor;
varying vec3 vColor;
varying float vAlpha;
varying float vBrightness;

void main() {
  float dist = length(gl_PointCoord - vec2(0.5));
  if (dist > 0.5) {
    discard;
  }

  float soft = 1.0 - smoothstep(mix(0.22, 0.08, uZoomFactor), 0.5, dist);
  float core = 1.0 - smoothstep(0.0, 0.28, dist);

  float coreLift = core * (0.10 + vBrightness * 0.30);
  vec3 litColor = vColor * (1.0 + core * 0.18 + vBrightness * 0.32) + vec3(coreLift);
  litColor = clamp(litColor, 0.0, 1.0);

  float alpha = clamp(soft * vAlpha, 0.0, 1.0);
  if (alpha <= 0.004) {
    discard;
  }

  gl_FragColor = vec4(litColor, alpha);
}
`;

export const DYNAMIC_VERTEX_SHADER: string = `
uniform float uTime;
uniform float uDpr;
uniform vec3 uMouse3D;
uniform vec3 uMouseVelocity;
uniform float uMouseStrength;
uniform float uMouseScale;
uniform float uBaseAlpha;
uniform float uForceRadius;
uniform float uZoomFactor;
uniform float uCameraDistance;
uniform float uMouseRadius;
uniform float uMouseDeflectGain;

attribute vec3 aColor;
attribute float aSize;
attribute float aPhase;
attribute float aAlpha;

varying vec3 vColor;
varying float vAlpha;
varying float vBrightness;

const float REPEL_STRENGTH = ${REPEL_STRENGTH_GLSL};
const float SWIRL_STRENGTH = ${SWIRL_STRENGTH_GLSL};

void main() {
  if (aAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vAlpha = 0.0;
    vColor = vec3(0.0);
    vBrightness = 0.0;
    return;
  }

  vec4 worldPos = modelMatrix * vec4(position, 1.0);

  vec3 toPoint = worldPos.xyz - uMouse3D;
  float mouseDist = length(toPoint);
  float safeForceRadius = max(uMouseRadius, 0.0001);
  float mouseFalloff = 1.0 - smoothstep(0.0, safeForceRadius, mouseDist);
  float mouseGain = clamp(uMouseStrength * uMouseScale * uMouseDeflectGain, 0.0, 2.0);
  float mouseInfluence = mouseFalloff * mouseFalloff * mouseGain;

  float sizeScale = 1.0 + 0.05 * sin(uTime * 2.1 + aPhase * 2.3) * mix(0.55, 1.25, uZoomFactor);
  float hoverBoost = 0.0;

  if (mouseInfluence > 0.0001) {
    vec3 radialAway = toPoint / max(mouseDist, 0.0001);
    vec3 repelOffset = radialAway * (REPEL_STRENGTH * mouseInfluence);

    float velMag = length(uMouseVelocity);
    vec3 swirlOffset = vec3(0.0);
    if (velMag > 0.0001) {
      vec3 velDir = uMouseVelocity / max(velMag, 0.0001);
      vec3 tangent = cross(radialAway, velDir);
      vec3 swirlVec = mix(velDir, tangent, 0.55);
      vec3 swirlDir = swirlVec / max(length(swirlVec), 0.0001);
      float speedGain = smoothstep(0.0, 14.0, velMag) * 1.5;
      swirlOffset = swirlDir * (SWIRL_STRENGTH * mouseInfluence * speedGain);
    }

    worldPos.xyz += repelOffset + swirlOffset;
    sizeScale *= 1.0 + 0.16 * mouseFalloff * min(mouseGain, 1.0);
    hoverBoost = 0.28 * mouseFalloff * min(mouseGain, 1.0);
  }

  vec4 mvPosition = viewMatrix * worldPos;
  gl_Position = projectionMatrix * mvPosition;

  float viewDepth = max(-mvPosition.z, 1.0);
  float perspectiveScale = 22.0 / viewDepth;
  float rawSize = aSize * sizeScale * uDpr * perspectiveScale;
  gl_PointSize = clamp(rawSize, mix(1.15, 2.35, uZoomFactor) * uDpr, mix(5.2, 7.8, uZoomFactor) * uDpr);

  vColor = aColor;
  vAlpha = clamp(aAlpha * uBaseAlpha * mix(1.0, 1.42, uZoomFactor), 0.0, 1.0);
  vBrightness = hoverBoost;
}
`;

export const DYNAMIC_FRAGMENT_SHADER: string = `
uniform float uZoomFactor;
varying vec3 vColor;
varying float vAlpha;
varying float vBrightness;

void main() {
  if (vAlpha <= 0.005) {
    discard;
  }

  float dist = length(gl_PointCoord - vec2(0.5));
  if (dist > 0.5) {
    discard;
  }

  float soft = 1.0 - smoothstep(mix(0.22, 0.08, uZoomFactor), 0.5, dist);
  float core = 1.0 - smoothstep(0.0, 0.28, dist);

  float coreLift = core * (0.12 + vBrightness * 0.30);
  vec3 litColor = vColor * (1.0 + core * 0.18 + vBrightness * 0.30) + vec3(coreLift);
  litColor = clamp(litColor, 0.0, 1.0);

  float alpha = clamp(soft * vAlpha, 0.0, 1.0);
  if (alpha <= 0.004) {
    discard;
  }

  gl_FragColor = vec4(litColor, alpha);
}
`;

export function createSharedPointCloudUniforms(initial?: {
  dpr?: number;
  useAccents?: boolean;
  mouseStrength?: number;
}): SharedPointCloudUniforms {
  return {
    uTime: { value: 0 },
    uBreathPhase: { value: 0 },
    uDpr: { value: initial?.dpr ?? 1 },
    uUseAccents: { value: initial?.useAccents === false ? 0.0 : 1.0 },
    uOrbitVisible: { value: 1 },
    uAddWaveY: { value: WAVE_TIMINGS.addWaveStartY },
    uAddWaveIntensity: { value: 0 },
    uAddWaveBand: { value: WAVE_TIMINGS.addWaveBand },
    uRemoveOrigin: { value: new THREE.Vector3(0, 0, 0) },
    uRemoveIntensity: { value: 0 },
    uRemoveRadius: { value: WAVE_TIMINGS.removePulseRadius },
    uMouse3D: { value: new THREE.Vector3(9999, 9999, 9999) },
    uMouseVelocity: { value: new THREE.Vector3(0, 0, 0) },
    uMouseStrength: { value: initial?.mouseStrength ?? 1.0 },
    uOrbitAngle: { value: 0 },
    uZoomFactor: { value: 0.6 },
    uCameraDistance: { value: 38 },
    uMouseRadius: { value: MOUSE_FORCE_FIELD.radius },
    uMouseDeflectGain: { value: 1 },
  };
}

export function createAnatomyPointMaterial(
  shared: SharedPointCloudUniforms,
  options?: {
    waveEnabled?: boolean;
    breathScale?: number;
    mouseScale?: number;
    baseAlpha?: number;
  },
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      ...shared,
      uWaveEnabled: { value: options?.waveEnabled === false ? 0.0 : 1.0 },
      uBreathScale: { value: options?.breathScale ?? 1.0 },
      uMouseScale: { value: options?.mouseScale ?? 1.0 },
      uBaseAlpha: { value: options?.baseAlpha ?? 0.94 },
      uOrbitCenter: { value: new THREE.Vector3(...ORBITAL_RING_CONFIG.center) },
      uOrbitTiltX: { value: ORBITAL_RING_CONFIG.tiltX },
      uOrbitTiltZ: { value: ORBITAL_RING_CONFIG.tiltZ },
      uOrbitRadii: {
        value: new THREE.Vector2(
          ORBITAL_RING_CONFIG.outerRadiusX,
          ORBITAL_RING_CONFIG.outerRadiusZ,
        ),
      },
      uForceRadius: shared.uMouseRadius,
    },
    vertexShader: ANATOMY_VERTEX_SHADER,
    fragmentShader: ANATOMY_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    depthTest: true,
  });
}

export function createHivePointMaterial(
  shared: SharedPointCloudUniforms,
): THREE.ShaderMaterial {
  return createAnatomyPointMaterial(shared, {
    waveEnabled: false,
    breathScale: 0.75,
    mouseScale: 1.0,
    baseAlpha: 0.96,
  });
}

export function createDynamicPointMaterial(
  shared: SharedPointCloudUniforms,
  options?: {
    mouseScale?: number;
    baseAlpha?: number;
  },
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      ...shared,
      uMouseScale: { value: options?.mouseScale ?? 1.0 },
      uBaseAlpha: { value: options?.baseAlpha ?? 1.0 },
      uForceRadius: shared.uMouseRadius,
    },
    vertexShader: DYNAMIC_VERTEX_SHADER,
    fragmentShader: DYNAMIC_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    depthTest: true,
  });
}
