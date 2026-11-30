import {
  AdditiveBlending,
  BackSide,
  DoubleSide,
  FrontSide,
  MeshBasicNodeMaterial,
  NormalBlending,
  type DirectionalLight
} from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  frontFacing,
  fwidth,
  length,
  max,
  min,
  mix,
  normalLocal,
  normalWorld,
  normalize,
  PI,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  select,
  shadow,
  sign,
  sin,
  smoothstep,
  sqrt,
  step,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type ShadowNode from 'three/src/nodes/lighting/ShadowNode.js';
import type UniformNode from 'three/src/nodes/core/UniformNode.js';
import { SUN_DIR, WATER_Y } from './world';

export type FloatNode = Node<'float'>;
export type Vec2Node = Node<'vec2'>;
export type Vec3Node = Node<'vec3'>;
export type Vec4Node = Node<'vec4'>;

export interface SharedUniforms {
  readonly time: UniformNode<'float', number>;
  readonly sunShadow: ShadowNode;
}

export function createSharedUniforms(sunLight: DirectionalLight): SharedUniforms {
  return {
    time: uniform(0),
    sunShadow: shadow(sunLight)
  };
}

const SUN_VEC = vec3(SUN_DIR[0], SUN_DIR[1], SUN_DIR[2]);
const WATER_Y_NODE = float(WATER_Y);

// ============================================================================
// REUSABLE TSL HELPER FUNCTIONS (EMITTED ONCE IN WGSL / GLSL)
// ============================================================================

const hash21 = Fn(([p]: [Vec2Node]): FloatNode => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

const hash31 = Fn(([p]: [Vec3Node]): FloatNode => {
  const p3 = fract(p.mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.z, p3.y, p3.x).add(31.32)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

const vnoise2 = Fn(([p]: [Vec2Node]): FloatNode => {
  const i = floor(p).toVar();
  const f = fract(p).toVar();
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0))).toVar();
  const a = hash21(i);
  const b = hash21(i.add(vec2(1.0, 0.0)));
  const c = hash21(i.add(vec2(0.0, 1.0)));
  const d = hash21(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
});

const fbm2w = Fn(([pIn]: [Vec2Node]): FloatNode => {
  const p = pIn.toVar();
  const v = float(0.0).toVar();
  let amp = 0.5;
  for (let oct = 0; oct < 4; oct++) {
    v.addAssign(vnoise2(p).mul(amp));
    const nx = p.x.mul(0.8).add(p.y.mul(0.6)).mul(2.03).add(13.7);
    const ny = p.x.mul(-0.6).add(p.y.mul(0.8)).mul(2.03).sub(9.2);
    p.assign(vec2(nx, ny));
    amp *= 0.5;
  }
  return v;
});

const vnoise3 = Fn(([p]: [Vec3Node]): FloatNode => {
  const i = floor(p).toVar();
  const f = fract(p).toVar();
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0))).toVar();
  const c000 = hash31(i);
  const c100 = hash31(i.add(vec3(1.0, 0.0, 0.0)));
  const c010 = hash31(i.add(vec3(0.0, 1.0, 0.0)));
  const c110 = hash31(i.add(vec3(1.0, 1.0, 0.0)));
  const c001 = hash31(i.add(vec3(0.0, 0.0, 1.0)));
  const c101 = hash31(i.add(vec3(1.0, 0.0, 1.0)));
  const c011 = hash31(i.add(vec3(0.0, 1.0, 1.0)));
  const c111 = hash31(i.add(vec3(1.0, 1.0, 1.0)));
  return mix(
    mix(mix(c000, c100, u.x), mix(c010, c110, u.x), u.y),
    mix(mix(c001, c101, u.x), mix(c011, c111, u.x), u.y),
    u.z
  );
});

const fbm3w = Fn(([pIn]: [Vec3Node]): FloatNode => {
  const p = pIn.toVar();
  const v = float(0.0).toVar();
  let amp = 0.5;
  for (let oct = 0; oct < 3; oct++) {
    v.addAssign(vnoise3(p).mul(amp));
    p.assign(p.mul(2.07).add(vec3(7.3, -11.1, 5.9)));
    amp *= 0.5;
  }
  return v;
});

const stoneRidge3 = Fn(([pIn]: [Vec3Node]): FloatNode => {
  const p = pIn.toVar();
  const sum = float(0.0).toVar();
  const weight = float(1.0).toVar();
  let amp = 0.56;
  for (let oct = 0; oct < 3; oct++) {
    const raw = float(1.0).sub(abs(vnoise3(p).mul(2.0).sub(1.0))).toVar();
    const n = raw.mul(raw).mul(weight).toVar();
    weight.assign(clamp(n.mul(1.8), 0.24, 1.0));
    sum.addAssign(n.mul(amp));
    p.assign(p.mul(2.12).add(vec3(11.4, -7.8, 15.2)));
    amp *= 0.5;
  }
  return clamp(sum, 0.0, 1.0);
});

const rotY = Fn(([v, yaw]: [Vec3Node, FloatNode]): Vec3Node => {
  const cy = cos(yaw).toVar();
  const sy = sin(yaw).toVar();
  return vec3(v.x.mul(cy).add(v.z.mul(sy)), v.y, v.x.negate().mul(sy).add(v.z.mul(cy)));
});

const rotYPR = Fn(([v, yaw, pitch, roll]: [Vec3Node, FloatNode, FloatNode, FloatNode]): Vec3Node => {
  const cr = cos(roll).toVar();
  const sr = sin(roll).toVar();
  const cp = cos(pitch).toVar();
  const sp = sin(pitch).toVar();
  const cy = cos(yaw).toVar();
  const sy = sin(yaw).toVar();
  const v1 = vec3(v.x.mul(cr).sub(v.y.mul(sr)), v.x.mul(sr).add(v.y.mul(cr)), v.z).toVar();
  const v2 = vec3(v1.x, v1.y.mul(cp).sub(v1.z.mul(sp)), v1.y.mul(sp).add(v1.z.mul(cp))).toVar();
  return vec3(v2.x.mul(cy).add(v2.z.mul(sy)), v2.y, v2.x.negate().mul(sy).add(v2.z.mul(cy)));
});

const evalCausticPattern = Fn(([proj, t]: [Vec2Node, FloatNode]): FloatNode => {
  const warpX = sin(proj.y.mul(0.24).add(t.mul(0.82)))
    .mul(1.25)
    .add(cos(proj.x.mul(0.31).sub(proj.y.mul(0.19)).add(t.mul(1.08))).mul(0.72));
  const warpY = cos(proj.x.mul(0.23).sub(t.mul(0.76)))
    .mul(1.25)
    .add(sin(proj.y.mul(0.29).add(proj.x.mul(0.21)).sub(t.mul(1.02))).mul(0.72));
  const p = proj.add(vec2(warpX, warpY)).toVar();

  const w1 = float(1.0).sub(abs(sin(p.x.mul(0.62).add(p.y.mul(0.34)).add(t.mul(1.18))))).toVar();
  const w2 = float(1.0).sub(abs(sin(p.x.mul(-0.41).add(p.y.mul(0.74)).sub(t.mul(1.36))))).toVar();
  const w3 = float(1.0).sub(abs(sin(p.x.mul(0.29).sub(p.y.mul(0.86)).add(t.mul(1.54))))).toVar();
  const w4 = float(1.0).sub(abs(sin(p.x.mul(0.95).add(p.y.mul(-0.52)).sub(t.mul(1.72))))).toVar();

  const r1 = pow(clamp(w1.mul(w2), 0.0, 1.0), 2.8).toVar();
  const r2 = pow(clamp(w2.mul(w3), 0.0, 1.0), 3.1).toVar();
  const r3 = pow(clamp(w3.mul(w4), 0.0, 1.0), 3.4).toVar();

  const focusMod = float(0.58)
    .add(
      sin(proj.x.mul(0.16).add(proj.y.mul(0.21)).add(t.mul(0.65)))
        .mul(cos(proj.x.mul(0.22).sub(proj.y.mul(0.14)).sub(t.mul(0.52))))
        .mul(0.42)
    )
    .toVar();
  return clamp(r1.mul(0.65).add(r2.mul(0.82)).add(r3.mul(0.7)).add(r1.mul(r3).mul(1.85)).mul(focusMod), 0.0, 1.9);
});

const evalCausticsRGB = Fn(([worldPos, N, distCam, t]: [Vec3Node, Vec3Node, FloatNode, FloatNode]): Vec3Node => {
  const depth = max(0.0, WATER_Y_NODE.sub(worldPos.y)).toVar();
  const upMask = smoothstep(0.12, 0.62, N.y).mul(0.72).add(0.28);
  const ndl = smoothstep(0.06, 0.58, dot(N, SUN_VEC)).mul(upMask).toVar();
  const distFade = smoothstep(92.0, 12.0, distCam).div(float(1.0).add(distCam.mul(0.015))).toVar();
  const depthFade = exp(depth.mul(-0.0085)).mul(smoothstep(0.4, 3.0, depth)).toVar();

  const proj = worldPos.xz.sub(SUN_VEC.xz.mul(depth.div(max(SUN_VEC.y, 0.25)))).toVar();
  const disp = vec2(0.11, 0.065);
  const cR = evalCausticPattern(proj.add(disp), t);
  const cG = evalCausticPattern(proj, t);
  const cB = evalCausticPattern(proj.sub(disp), t);

  const atten = vec3(exp(depth.mul(-0.01)), exp(depth.mul(-0.003)), exp(depth.mul(-0.001)));
  const tint = vec3(0.88, 1.24, 1.32).mul(atten);
  return vec3(cR, cG, cB).mul(tint).mul(ndl).mul(distFade).mul(depthFade).mul(1.85);
});

const getWaterFogColor = Fn(([viewDir, targetY, camY]: [Vec3Node, FloatNode, FloatNode]): Vec3Node => {
  const rayAlt = clamp(mix(camY, targetY, 0.5).add(18.0).div(WATER_Y_NODE.add(18.0)), 0.0, 1.0);
  const upFactor = smoothstep(-0.2, 0.72, viewDir.y);

  const deepAbyss = vec3(0.003, 0.018, 0.118);
  const midCobalt = vec3(0.007, 0.068, 0.258);
  const upperCyan = vec3(0.018, 0.32, 0.515);
  const surfAqua = vec3(0.055, 0.58, 0.74);

  const hMix = clamp(rayAlt.mul(0.44).add(upFactor.mul(0.62)), 0.0, 1.0).toVar();
  const col = mix(deepAbyss, midCobalt, smoothstep(0.0, 0.46, hMix)).toVar();
  col.assign(mix(col, upperCyan, smoothstep(0.42, 0.84, hMix)));
  col.assign(mix(col, surfAqua, smoothstep(0.78, 1.0, hMix).mul(smoothstep(0.1, 0.62, viewDir.y))));

  const sunCos = max(0.0, dot(viewDir, SUN_VEC)).toVar();
  const sunHalo = pow(sunCos, 6.0).mul(0.24).add(pow(sunCos, 20.0).mul(0.26));
  return col.add(vec3(0.1, 0.48, 0.6).mul(sunHalo).mul(float(0.24).add(hMix.mul(0.76))));
});

const applyUnderwaterFog = Fn(([litColor, wp]: [Vec3Node, Vec3Node]): Vec3Node => {
  const toFrag = wp.sub(cameraPosition).toVar();
  const dist = length(toFrag).toVar();
  const viewDir = toFrag.div(max(dist, 0.0001)).toVar();

  const transmittance = vec3(exp(dist.mul(-0.032)), exp(dist.mul(-0.0185)), exp(dist.mul(-0.0102)));
  const farFade = exp(pow(dist.mul(0.0118), 2.5).negate());
  const finalTrans = transmittance.mul(farFade).toVar();

  const fogBase = getWaterFogColor(viewDir, wp.y, cameraPosition.y);
  const distDeepen = smoothstep(18.0, 76.0, dist);
  const deepFar = mix(
    vec3(0.004, 0.022, 0.148),
    vec3(0.012, 0.145, 0.375),
    smoothstep(0.06, 0.62, viewDir.y)
  );
  const fogCol = mix(fogBase, deepFar, distDeepen.mul(0.88)).toVar();
  return litColor.mul(finalTrans).add(fogCol.mul(vec3(1.0).sub(finalTrans)));
});

const sunIrradianceAtDepth = Fn(([y]: [FloatNode]): Vec3Node => {
  const d = max(0.0, WATER_Y_NODE.sub(y)).toVar();
  return vec3(2.65, 2.52, 2.25).mul(vec3(exp(d.mul(-0.015)), exp(d.mul(-0.006)), exp(d.mul(-0.0036))));
});

const underwaterAmbient = Fn(([N, y]: [Vec3Node, FloatNode]): Vec3Node => {
  const d = max(0.0, WATER_Y_NODE.sub(y));
  const depthScale = exp(d.mul(-0.0095));
  const skyCol = vec3(0.074, 0.295, 0.405).mul(float(0.45).add(depthScale.mul(0.55)));
  const groundCol = vec3(0.015, 0.044, 0.112);
  return mix(groundCol, skyCol, N.y.mul(0.5).add(0.5));
});

const sampleShadowFeathered = Fn(([rawShadow, wp]: [FloatNode, Vec3Node]): FloatNode => {
  const maxEdge = max(abs(wp.x), abs(wp.z.add(20.0)));
  const inFade = smoothstep(108.0, 92.0, maxEdge);
  return mix(float(1.0), rawShadow, inFade);
});

// ============================================================================
// 0. UNDERWATER GRADIENT BACKDROP DOME
// ============================================================================

export function createBackdropMaterial(): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({
    side: BackSide,
    depthWrite: false,
    fog: false
  });
  mat.colorNode = Fn(() => {
    const dir = normalize(positionWorld.sub(cameraPosition)).toVar();
    const targetY = cameraPosition.y.add(dir.y.mul(160.0));
    const baseCol = getWaterFogColor(dir, targetY, cameraPosition.y);
    const downDark = smoothstep(0.08, -0.52, dir.y);
    return mix(baseCol, vec3(0.004, 0.022, 0.11), downDark.mul(0.8));
  })();
  return mat;
}

// ============================================================================
// 1. SCULPTED CANYON TERRAIN
// ============================================================================

export function createTerrainMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ fog: false });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');

  mat.colorNode = Fn(() => {
    const wp = positionWorld.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const N0 = normalize(normalWorld).toVar();
    const bio0 = aAttr.toVar();
    const uvCoord = uv().toVar();

    // Inverse-yaw grounded contact AO under entire 28m Shipwreck & Whale Sanctuary plinth
    const dShip = wp.xz.sub(vec2(20.5, -8.5)).toVar();
    const shipCS = Math.cos(-2.18);
    const shipSN = Math.sin(-2.18);
    const shipLoc = vec2(dShip.x.mul(shipCS).sub(dShip.y.mul(shipSN)), dShip.x.mul(shipSN).add(dShip.y.mul(shipCS)));
    const shipEll = length(shipLoc.sub(vec2(0.0, 0.5)).div(vec2(5.8, 15.8))).toVar();
    const shipAO = smoothstep(0.62, 1.24, shipEll).toVar();
    const whaleEll = length(wp.xz.sub(vec2(-10.5, -56.0)).div(14.5));
    const whaleAO = smoothstep(0.62, 1.15, whaleEll);
    const ao = uvCoord.x.mul(mix(0.14, 1.0, shipAO)).mul(mix(0.32, 1.0, whaleAO)).toVar();

    const detailFade = float(1.0).div(float(1.0).add(dist.mul(0.015))).toVar();
    const nCoarse = fbm2w(wp.xz.mul(0.16)).toVar();
    const rStone = stoneRidge3(wp.mul(0.24)).toVar();
    const nMicro = vnoise3(wp.mul(3.8)).toVar();
    const pebble = vnoise2(wp.xz.mul(6.5)).toVar();

    const dapple = fbm2w(wp.xz.mul(0.65)).sub(0.5).mul(0.44).add(pebble.sub(0.5).mul(0.18));
    const magW = clamp(bio0.z.add(dapple.mul(step(0.05, bio0.z))).mul(smoothstep(0.75, 1.32, shipEll)), 0.0, 1.0).toVar();
    const bxRaw = clamp(bio0.x.add(bio0.z.sub(magW)), 0.0, 1.0).toVar();
    const bSum = max(bxRaw.add(bio0.y).add(magW).add(bio0.w), 0.001).toVar();
    const bx = bxRaw.div(bSum).toVar();
    const by = bio0.y.div(bSum).toVar();
    const bz = magW.div(bSum).toVar();
    const bw = bio0.w.div(bSum).toVar();

    // Rippled coral sand
    const ripplePhase = wp.x.mul(2.4).add(wp.z.mul(0.85)).add(sin(wp.z.mul(0.42).add(nCoarse.mul(3.2))).mul(2.1)).toVar();
    const ripple = sin(ripplePhase);
    const fineGrit = vnoise2(wp.xz.mul(26.0)).toVar();
    const sandCol = mix(
      vec3(0.34, 0.35, 0.29),
      vec3(0.62, 0.57, 0.44),
      nCoarse.mul(0.58).add(ripple.mul(0.14)).add(0.16)
    ).mul(float(0.82).add(pebble.mul(0.22)).add(fineGrit.mul(0.14))).toVar();

    // Matte layered sedimentary canyon rock
    const strataPhase = wp.y.mul(1.65).add(rStone.mul(1.15)).toVar();
    const strataCrack = smoothstep(0.04, 0.22, abs(sin(strataPhase))).toVar();
    const fineGrain = vnoise3(wp.mul(9.5)).toVar();
    const rockCrev = smoothstep(0.06, 0.58, rStone).mul(float(0.52).add(strataCrack.mul(0.48)));
    const rockDeep = vec3(0.052, 0.08, 0.108);
    const rockMid = vec3(0.155, 0.188, 0.198);
    const rockWarm = vec3(0.258, 0.226, 0.178);
    const rockCol = mix(rockDeep, rockMid, rockCrev.mul(0.72).add(nMicro.mul(0.28))).toVar();
    rockCol.assign(
      mix(rockCol, rockWarm, smoothstep(0.45, 0.85, rStone).mul(smoothstep(-4.0, 16.0, wp.y)).mul(0.42))
    );
    const cliffLedge = smoothstep(0.48, 0.86, N0.y).mul(smoothstep(0.35, 0.75, nCoarse));
    rockCol.assign(mix(rockCol, vec3(0.11, 0.24, 0.17), cliffLedge.mul(0.45)).mul(float(0.8).add(fineGrain.mul(0.34))));

    // Tactile magenta coralline crust, mossy micro-tufts & shell gravel
    const turfMacro = fbm2w(wp.xz.mul(2.6));
    const turfMid = fbm2w(wp.xz.mul(10.5).add(vec2(3.1, -5.4))).toVar();
    const tuftFine = float(1.0).sub(abs(vnoise2(wp.xz.mul(24.0)).mul(2.0).sub(1.0)));
    const polypDot = vnoise2(wp.xz.mul(48.0));
    const shellFleck = smoothstep(0.84, 0.96, vnoise2(wp.xz.mul(34.0).add(vec2(11.2, 4.7))));
    const rockBreak = smoothstep(0.62, 0.8, fbm2w(wp.xz.mul(1.9).add(vec2(-4.5, 6.2))));
    const magCol = mix(
      vec3(0.1, 0.014, 0.12),
      vec3(0.48, 0.058, 0.36),
      smoothstep(0.14, 0.72, turfMacro.mul(0.42).add(turfMid.mul(0.58)))
    ).toVar();
    magCol.assign(mix(magCol, vec3(0.84, 0.185, 0.58), smoothstep(0.38, 0.86, tuftFine.mul(0.65).add(polypDot.mul(0.35))).mul(0.62)));
    magCol.assign(mix(magCol, rockMid.mul(0.62), rockBreak.mul(0.68)));
    magCol.assign(mix(magCol, vec3(0.76, 0.68, 0.58), shellFleck.mul(0.65)));

    const crustCol = mix(vec3(0.22, 0.09, 0.22), vec3(0.15, 0.26, 0.28), rStone);
    const albedo = sandCol.mul(bx).add(rockCol.mul(by)).add(magCol.mul(bz)).add(crustCol.mul(bw)).toVar();

    // Procedural normal relief
    const rockW = by.add(bw.mul(0.7)).mul(smoothstep(95.0, 55.0, dist)).toVar();
    const rP = wp.mul(0.24).toVar();
    const rx = stoneRidge3(rP.add(vec3(0.16, 0.0, 0.0))).sub(rStone);
    const ry = stoneRidge3(rP.add(vec3(0.0, 0.16, 0.0))).sub(rStone);
    const rz = stoneRidge3(rP.add(vec3(0.0, 0.0, 0.16))).sub(rStone);
    const strataNY = cos(strataPhase).negate().mul(float(1.0).sub(strataCrack)).mul(0.45);
    const rockBump = vec3(rx.mul(2.8), ry.mul(2.8).add(strataNY), rz.mul(2.8))
      .add(vec3(nMicro.sub(0.5), fineGrain.sub(0.5), nMicro.sub(fineGrain)).mul(0.65))
      .mul(rockW);

    const magMask = bz.mul(smoothstep(50.0, 26.0, dist));
    const tmX = fbm2w(wp.xz.add(vec2(0.045, 0.0)).mul(10.5).add(vec2(3.1, -5.4))).sub(turfMid);
    const tmZ = fbm2w(wp.xz.add(vec2(0.0, 0.045)).mul(10.5).add(vec2(3.1, -5.4))).sub(turfMid);
    const magBump = vec3(tmX.mul(7.0), 0.0, tmZ.mul(7.0)).mul(magMask);

    const sandBump = vec3(
      cos(ripplePhase).mul(0.28).add(fineGrit.sub(0.5).mul(0.16)),
      0.0,
      pebble.sub(0.5).mul(0.26)
    ).mul(bx);

    const N = normalize(N0.add(clamp(rockBump.add(magBump).add(sandBump).mul(detailFade), vec3(-0.72), vec3(0.72)))).toVar();

    const sh = sampleShadowFeathered(float(u.sunShadow), wp).mul(mix(0.12, 1.0, shipAO)).toVar();
    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const wrapDiff = max(0.0, dot(N, SUN_VEC).add(0.18).div(1.18));

    const caustics = evalCausticsRGB(wp, N, dist, u.time)
      .mul(float(0.06).add(sh.mul(0.94)))
      .mul(smoothstep(0.18, 0.72, ao))
      .toVar();
    const amb = underwaterAmbient(N, wp.y).mul(ao);

    const H = normalize(SUN_VEC.add(V));
    const spec = pow(max(0.0, dot(N, H)), 56.0).mul(0.2).mul(bx).mul(detailFade).mul(sh);
    const fres = pow(float(1.0).sub(max(0.0, dot(N, V))), 3.5);
    const magVelvet = vec3(0.55, 0.1, 0.4).mul(fres).mul(bz).mul(0.22).mul(ao);

    const direct = sunIrr.mul(ndl.mul(sh).mul(0.78).add(wrapDiff.mul(0.08)));
    const lit = albedo
      .mul(amb.add(direct))
      .add(caustics.mul(albedo.mul(1.15).add(vec3(0.18, 0.28, 0.3).mul(float(0.45).add(bx.mul(0.55))))))
      .add(sunIrr.mul(spec))
      .add(magVelvet);

    return applyUnderwaterFog(lit, wp);
  })();

  return mat;
}

// ============================================================================
// 2. ROCK ARCHES, CANTILEVERED OVERHANGS & FLOATING BOULDERS
// ============================================================================

export function createRockMaterial(u: SharedUniforms, mode: 0 | 1 | 2): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ fog: false });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');

  let vWp: Vec3Node = positionWorld;
  let vWn: Vec3Node = normalWorld;
  let vLocalY: FloatNode = varying(positionLocal.y);
  let vPhase: FloatNode = float(0.0);

  if (mode === 2) {
    const instPosScale = attribute<'vec4'>('aInstPosScale', 'vec4');
    const instRotExtra = attribute<'vec4'>('aInstRotExtra', 'vec4');

    const wpVert = Fn(() => {
      const bobAmp = instRotExtra.y.toVar();
      const phase = instRotExtra.z.toVar();
      const yaw = instRotExtra.x.add(sin(u.time.mul(0.22).add(phase)).mul(0.12));
      const basePos = vec3(
        instPosScale.x.add(cos(u.time.mul(0.34).add(phase.mul(1.3))).mul(bobAmp.mul(0.22))),
        instPosScale.y.add(sin(u.time.mul(0.62).add(phase)).mul(bobAmp)),
        instPosScale.z
      );
      return basePos.add(rotY(positionLocal.mul(instPosScale.w), yaw));
    })();

    const wnVert = Fn(() => {
      const phase = instRotExtra.z;
      const yaw = instRotExtra.x.add(sin(u.time.mul(0.22).add(phase)).mul(0.12));
      return normalize(rotY(normalLocal, yaw));
    })();

    mat.positionNode = wpVert;
    vWp = varying(wpVert);
    vWn = varying(wnVert);
    vLocalY = varying(positionLocal.y);
    vPhase = varying(instRotExtra.z);
  }

  mat.colorNode = Fn(() => {
    const wp = vWp.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const N0 = normalize(vWn).toVar();
    const detailFade = float(1.0).div(float(1.0).add(dist.mul(0.011))).toVar();

    const pMacro = wp.mul(0.24).toVar();
    const pMid = wp.mul(2.4).toVar();
    const r0 = stoneRidge3(pMacro).toVar();
    const rx = stoneRidge3(pMacro.add(vec3(0.15, 0.0, 0.0)));
    const ry = stoneRidge3(pMacro.add(vec3(0.0, 0.15, 0.0)));
    const rz = stoneRidge3(pMacro.add(vec3(0.0, 0.0, 0.15)));

    const mBase = vnoise3(pMid).toVar();
    const m0 = mBase.mul(0.62).add(vnoise3(pMid.mul(2.5)).mul(0.38)).toVar();
    const grit = vnoise3(wp.mul(10.5)).toVar();
    const fineMask = smoothstep(64.0, 34.0, dist);
    const mx = vnoise3(pMid.add(vec3(0.2, 0.0, 0.0)));
    const my = vnoise3(pMid.add(vec3(0.0, 0.2, 0.0)));
    const mz = vnoise3(pMid.add(vec3(0.0, 0.0, 0.2)));
    const fineGrad = vec3(mBase.sub(mx), mBase.sub(my), mBase.sub(mz))
      .mul(3.0)
      .add(vec3(grit.sub(0.5)).mul(0.38))
      .mul(fineMask);

    const bedPhase = wp.y.mul(1.85).add(r0.mul(1.35)).add(m0.mul(0.35)).toVar();
    const strataCrack = smoothstep(0.04, 0.24, abs(sin(bedPhase))).toVar();
    const strataLayer = float(0.72).add(sin(floor(bedPhase.div(PI)).mul(2.7).add(0.5)).mul(0.28));
    const creviceAO = smoothstep(0.06, 0.58, r0).mul(float(0.44).add(strataCrack.mul(0.56))).toVar();

    const baseDeep = vec3(0.048, 0.074, 0.106);
    const baseMid = vec3(0.158, 0.188, 0.2).mul(strataLayer);
    const baseOchre = vec3(0.268, 0.232, 0.176);
    const albedo = mix(baseDeep, baseMid, creviceAO.mul(0.74).add(m0.mul(0.26))).toVar();
    albedo.assign(
      mix(albedo, baseOchre, smoothstep(0.46, 0.86, r0).mul(smoothstep(0.06, 0.72, N0.y)).mul(0.46)).mul(
        float(0.78).add(grit.mul(0.38))
      )
    );

    const upMoss = smoothstep(0.36, 0.8, N0.y).mul(smoothstep(0.26, 0.72, m0));
    const mossPick = smoothstep(0.38, 0.68, vnoise3(wp.mul(0.18).add(vec3(5.3))));
    const mossTint = mix(vec3(0.1, 0.28, 0.19), vec3(0.46, 0.12, 0.36), mossPick).mul(
      float(0.76).add(grit.mul(0.38))
    );
    albedo.assign(mix(albedo, mossTint, upMoss.mul(0.62)));

    const strataNormalY = cos(bedPhase).negate().mul(float(1.0).sub(strataCrack)).mul(0.65);
    const macroGrad = vec3(r0.sub(rx), r0.sub(ry).add(strataNormalY), r0.sub(rz)).mul(2.4);
    const N = normalize(N0.add(clamp(macroGrad.add(fineGrad).mul(detailFade), vec3(-0.68), vec3(0.68)))).toVar();

    const sh = mode === 2 ? float(1.0) : sampleShadowFeathered(float(u.sunShadow), wp).toVar();
    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const wrap = max(0.0, dot(N, SUN_VEC).add(0.18).div(1.18));
    const caustics = evalCausticsRGB(wp, N, dist, u.time).mul(float(0.06).add(sh.mul(0.94)));
    const ao = mix(0.24, 1.0, aAttr.x).mul(float(0.48).add(creviceAO.mul(0.52)));
    const amb = underwaterAmbient(N, wp.y).mul(ao);

    const fres = pow(float(1.0).sub(max(0.0, dot(N, V))), 4.2).toVar();
    const rimAmt = mode === 2 ? 0.26 : 0.07;
    const rim = vec3(0.07, 0.34, 0.46).mul(fres).mul(smoothstep(-0.1, 0.85, N.y)).mul(rimAmt);

    const color = albedo
      .mul(amb.add(sunIrr.mul(ndl.mul(sh).mul(0.88).add(wrap.mul(0.12)))))
      .add(caustics.mul(albedo.mul(1.1).add(vec3(0.1, 0.18, 0.2))))
      .add(rim)
      .toVar();

    if (mode === 2) {
      const pulse = float(0.84).add(sin(u.time.mul(1.35).add(vPhase.mul(2.1)).add(wp.y.mul(0.35))).mul(0.16)).toVar();
      const crystalCol = mix(vec3(0.16, 0.68, 0.82), vec3(0.48, 0.28, 0.72), smoothstep(0.32, 0.76, m0)).toVar();
      const shardFac = clamp(float(0.44).add(fres.mul(0.4)).add(max(0.0, dot(N, SUN_VEC)).mul(0.36)), 0.38, 0.82);
      const shardCol = mix(albedo.mul(0.5), crystalCol.mul(0.72).mul(pulse), shardFac);

      const lowerMask = smoothstep(-0.28, -0.72, vLocalY).mul(float(1.0).sub(creviceAO.mul(0.75)));
      const crackNoise = float(1.0).sub(abs(fbm3w(wp.mul(1.35).add(vec3(vPhase))).mul(2.0).sub(1.0)));
      const fineCrack = pow(clamp(crackNoise, 0.0, 1.0), 30.0).mul(lowerMask);
      const bodyWithCrack = color.add(crystalCol.mul(fineCrack).mul(0.46).mul(pulse));
      color.assign(select(aAttr.y.greaterThan(0.88), shardCol, bodyWithCrack));
    }

    return applyUnderwaterFog(color, wp);
  })();

  return mat;
}

// ============================================================================
// 3. HERO SET PIECES: SUNKEN SHIP HULL (mode 0) & STONE WHALE-FLUKE (mode 1)
// ============================================================================

export function createHeroMaterial(u: SharedUniforms, mode: 0 | 1): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ fog: false });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');

  const localPosVert =
    mode === 0
      ? Fn(() => {
          const swayX = sin(u.time.mul(1.15).add(positionLocal.y.mul(0.18)).add(positionLocal.z.mul(0.1)))
            .mul(0.12)
            .mul(aAttr.z);
          const swayZ = cos(u.time.mul(0.95).add(positionLocal.y.mul(0.16))).mul(0.08).mul(aAttr.z);
          return vec3(positionLocal.x.add(swayX), positionLocal.y, positionLocal.z.add(swayZ));
        })()
      : positionLocal;

  if (mode === 0) {
    mat.positionNode = localPosVert;
  }
  const vLocal = varying(localPosVert);

  mat.colorNode = Fn(() => {
    const wp = positionWorld.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const N0 = normalize(normalWorld).toVar();
    const detailFade = float(1.0).div(float(1.0).add(dist.mul(0.02))).toVar();
    const matId = aAttr.y.toVar();
    const ao = aAttr.x.toVar();
    const uvCoord = uv().toVar();
    const loc = vLocal.toVar();

    const n1 = fbm3w(wp.mul(0.55)).toVar();
    const n2 = vnoise3(wp.mul(2.8)).toVar();

    const albedo = vec3(0.25).toVar();
    const emissive = vec3(0.0).toVar();
    const specPower = float(20.0).toVar();
    const specStr = float(0.04).toVar();
    const N = N0.toVar();

    if (mode === 0) {
      // --- SUNKEN GALLEON SHIP HULL ---
      const boardRow = floor(loc.z.mul(1.85).add(loc.x.mul(0.35)));
      const boardVar = hash21(vec2(boardRow, floor(loc.y.mul(2.2)))).toVar();
      const fiber = fbm2w(vec2(loc.z.mul(1.6).add(boardVar.mul(9.0)), loc.x.add(loc.y).mul(16.0))).toVar();
      const seamH = smoothstep(0.03, 0.1, abs(fract(loc.y.mul(2.2)).sub(0.5))).toVar();
      const seamDeck = smoothstep(0.03, 0.1, abs(fract(loc.x.mul(2.4).add(boardVar.mul(0.15))).sub(0.5)));
      const buttJoint = smoothstep(0.02, 0.06, abs(fract(loc.z.mul(0.35).add(boardVar.mul(3.7))).sub(0.5))).toVar();

      const deepOak = vec3(0.1, 0.06, 0.035);
      const agedOak = vec3(0.27, 0.165, 0.096);
      const bleached = vec3(0.36, 0.245, 0.15);
      const verdigris = vec3(0.1, 0.26, 0.22);
      const wetHemp = vec3(0.17, 0.14, 0.09);

      const rotStreak = smoothstep(0.36, 0.76, fbm2w(vec2(loc.z.mul(0.9), loc.y.mul(0.25))));
      const barnacle = smoothstep(0.68, 0.86, vnoise3(wp.mul(5.8))).mul(smoothstep(0.25, 0.75, n1));
      const fouling = smoothstep(0.16, 0.74, N0.y).mul(smoothstep(0.32, 0.72, n1));
      const hullCol = mix(deepOak, agedOak, fiber.mul(0.68).add(boardVar.mul(0.32)))
        .mul(float(0.58).add(seamH.mul(buttJoint).mul(0.42)))
        .toVar();
      hullCol.assign(mix(hullCol, vec3(0.06, 0.16, 0.1), rotStreak.mul(0.48)));
      hullCol.assign(mix(hullCol, vec3(0.54, 0.48, 0.38), barnacle.mul(0.62)));
      hullCol.assign(mix(hullCol, mix(vec3(0.07, 0.24, 0.14), vec3(0.48, 0.11, 0.34), n2), fouling.mul(0.56)));

      const deckCol = mix(
        mix(deepOak.mul(0.95), bleached, fiber.mul(0.62).add(boardVar.mul(0.38))).mul(
          float(0.64).add(seamDeck.mul(buttJoint).mul(0.36))
        ),
        vec3(0.07, 0.22, 0.14),
        smoothstep(0.38, 0.76, n1).mul(0.48)
      ).toVar();

      const holdCol = mix(vec3(0.04, 0.05, 0.06), vec3(0.11, 0.11, 0.09), fiber).mul(float(0.55).add(n2.mul(0.45))).toVar();
      const ironCol = mix(vec3(0.22, 0.16, 0.1), verdigris, n1.mul(0.78)).toVar();
      const encCol = mix(vec3(0.68, 0.24, 0.44), vec3(0.58, 0.48, 0.3), n2)
        .mul(float(0.65).add(vnoise3(wp.mul(11.0)).mul(0.45)))
        .toVar();
      const ropeCol = mix(wetHemp, vec3(0.11, 0.19, 0.12), n2.mul(0.45)).toVar();
      const lanternCol = vec3(0.34, 0.58, 0.58);
      const flicker = float(0.88).add(sin(u.time.mul(2.1).add(wp.x.mul(1.7))).mul(0.12));
      const lanternGlow = vec3(1.45, 0.88, 0.26).mul(1.65).mul(flicker);

      albedo.assign(hullCol);
      albedo.assign(select(matId.greaterThanEqual(0.18), deckCol, albedo));
      albedo.assign(select(matId.greaterThanEqual(0.32), holdCol, albedo));
      albedo.assign(select(matId.greaterThanEqual(0.44), ironCol, albedo));
      albedo.assign(select(matId.greaterThanEqual(0.56), encCol, albedo));
      albedo.assign(select(matId.greaterThanEqual(0.68), ropeCol, albedo));
      albedo.assign(select(matId.greaterThanEqual(0.84), lanternCol, albedo));

      const isIron = matId.greaterThanEqual(0.44).and(matId.lessThan(0.56));
      specPower.assign(select(isIron, float(40.0), float(18.0)));
      specStr.assign(select(isIron, float(0.24), float(0.04)));
      emissive.assign(select(matId.greaterThanEqual(0.84), lanternGlow, vec3(0.0)));

      const sandLap = smoothstep(1.15, -0.35, loc.y.add(n1.sub(0.5).mul(0.75))).mul(smoothstep(0.24, 0.04, matId));
      const siltSand = mix(vec3(0.34, 0.34, 0.26), vec3(0.52, 0.48, 0.36), n2);
      albedo.assign(mix(albedo, siltSand, sandLap.mul(0.75)));

      const woodBump = clamp(
        vec3(fiber.sub(0.5).mul(0.48), seamH.sub(0.72).mul(0.36), n2.sub(0.5).mul(0.32)).mul(detailFade),
        vec3(-0.55),
        vec3(0.55)
      );
      N.assign(normalize(N0.add(woodBump)));
    } else {
      // --- MONUMENTAL CARVED ANCIENT LIMESTONE WHALE-FLUKE SCULPTURE ---
      const pS = wp.mul(1.85).toVar();
      const g0 = vnoise3(pS).toVar();
      const gx = vnoise3(pS.add(vec3(0.12, 0.0, 0.0)));
      const gy = vnoise3(pS.add(vec3(0.0, 0.12, 0.0)));
      const gz = vnoise3(pS.add(vec3(0.0, 0.0, 0.12)));
      const macroVar = fbm3w(wp.mul(0.34)).toVar();
      const fineChisel = vnoise3(wp.mul(6.8)).toVar();
      const pit = vnoise3(wp.mul(14.5)).toVar();
      const strataLine = float(0.91).add(sin(wp.y.mul(3.4).add(macroVar.mul(1.6))).mul(0.09));

      const stoneAlb = mix(
        vec3(0.36, 0.41, 0.44),
        vec3(0.58, 0.61, 0.57),
        macroVar.mul(0.42).add(g0.mul(0.38)).add(fineChisel.mul(0.2))
      )
        .mul(strataLine)
        .toVar();
      stoneAlb.assign(mix(stoneAlb, vec3(0.7, 0.67, 0.58), smoothstep(0.25, 0.82, N0.y).mul(0.36)).mul(float(0.84).add(pit.mul(0.28))));

      const mossZone = clamp(
        smoothstep(7.5, 0.5, loc.y).mul(0.68).add(smoothstep(0.42, 0.85, N0.y).mul(0.45)),
        0.0,
        1.0
      );
      const patinaMask = mossZone.mul(smoothstep(0.36, 0.76, macroVar.mul(0.55).add(g0.mul(0.45))));
      const patinaCol = mix(vec3(0.08, 0.28, 0.2), vec3(0.38, 0.14, 0.32), pit);
      stoneAlb.assign(mix(stoneAlb, patinaCol, patinaMask.mul(0.55)));

      const locY = loc.y;
      const flukeGroove = fract(uvCoord.y.mul(1.25).sub(uvCoord.x.mul(0.34)).add(sin(uvCoord.x.mul(2.8)).mul(0.08))).sub(0.5);
      const flukeReg = smoothstep(0.32, 0.68, uvCoord.x)
        .mul(smoothstep(2.68, 2.15, uvCoord.x))
        .mul(smoothstep(0.24, 0.48, uvCoord.y))
        .mul(smoothstep(1.74, 1.46, uvCoord.y));
      const stalkGroove = fract(uvCoord.y.mul(1.1).add(uvCoord.x.mul(0.5)).add(sin(locY.mul(0.38)).mul(0.06))).sub(0.5);
      const stalkReg = smoothstep(3.4, 5.0, locY).mul(smoothstep(13.6, 11.8, locY));
      const baseGroove = fract(locY.mul(0.92).add(0.28)).sub(0.5);
      const baseReg = smoothstep(-0.2, 0.3, locY).mul(float(1.0).sub(smoothstep(0.55, 0.78, abs(N0.y))));

      const grooveSigned = select(
        matId.greaterThan(0.25),
        select(locY.greaterThan(13.5), flukeGroove, select(locY.greaterThan(2.9), stalkGroove, baseGroove)),
        float(1.0)
      ).toVar();
      const runeRegion = select(
        matId.greaterThan(0.25),
        select(locY.greaterThan(13.5), flukeReg, select(locY.greaterThan(2.9), stalkReg, baseReg)),
        float(0.0)
      ).toVar();

      const grooveDist = abs(grooveSigned).toVar();
      const bevelWall = float(1.0).sub(smoothstep(0.02, 0.092, grooveDist)).mul(runeRegion).toVar();
      const glowCore = float(1.0).sub(smoothstep(0.006, 0.028, grooveDist)).mul(runeRegion);
      const glowSpill = exp(grooveDist.mul(-13.0)).mul(runeRegion);

      albedo.assign(stoneAlb.mul(float(1.0).sub(bevelWall.mul(0.66))));
      const wavePulse = float(0.85).add(sin(u.time.mul(1.2).sub(locY.mul(0.22))).mul(0.15));
      const flukeRim = pow(float(1.0).sub(max(0.0, dot(N0, V))), 2.8)
        .mul(smoothstep(11.0, 17.0, locY))
        .mul(vec3(0.1, 0.42, 0.56))
        .mul(0.36);
      emissive.assign(vec3(0.42, 0.96, 0.86).mul(glowCore.mul(1.05).add(glowSpill.mul(0.3))).mul(wavePulse).add(flukeRim));

      const bevelTiltY = sign(grooveSigned).mul(bevelWall).mul(0.72);
      const stoneGrad = clamp(
        vec3(g0.sub(gx), g0.sub(gy).add(bevelTiltY), g0.sub(gz))
          .mul(2.6)
          .add(vec3(fineChisel.sub(0.5), pit.sub(0.5), fineChisel.sub(pit)).mul(0.42)),
        vec3(-0.56),
        vec3(0.56)
      );
      N.assign(normalize(N0.add(stoneGrad.mul(detailFade))));
    }

    const sh = sampleShadowFeathered(float(u.sunShadow), wp).toVar();
    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const wrapDiff = max(0.0, dot(N, SUN_VEC).add(0.18).div(1.18));
    const caustics = evalCausticsRGB(wp, N, dist, u.time).mul(float(0.08).add(sh.mul(0.92)));
    const amb = underwaterAmbient(N, wp.y).mul(ao);

    const H = normalize(SUN_VEC.add(V));
    const spec = pow(max(0.0, dot(N, H)), specPower).mul(specStr).mul(sh).mul(detailFade);
    const fres = pow(float(1.0).sub(max(0.0, dot(N, V))), 3.4);
    const rim = vec3(0.09, 0.44, 0.58).mul(fres).mul(float(0.25).add(sh.mul(0.75))).mul(0.34);

    const lit = albedo
      .mul(amb.add(sunIrr.mul(ndl.mul(sh).mul(0.84).add(wrapDiff.mul(0.1)))))
      .add(caustics.mul(albedo.mul(1.2).add(vec3(0.16, 0.26, 0.28))))
      .add(sunIrr.mul(spec))
      .add(rim)
      .add(emissive);

    return applyUnderwaterFog(lit, wp);
  })();

  return mat;
}

// ============================================================================
// 4. TOWERING KELP COLUMNS WITH SPARKLING GREEN/GOLD MICRO-GLINTS
// ============================================================================

export function createKelpMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({
    side: DoubleSide,
    fog: false
  });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');
  const instPosScale = attribute<'vec4'>('aInstPosScale', 'vec4');
  const instRotExtra = attribute<'vec4'>('aInstRotExtra', 'vec4');
  const instStyle = attribute<'vec4'>('aInstStyle', 'vec4');
  const uvCoord = uv();

  const wpVert = Fn(() => {
    const h = instRotExtra.w;
    const radSc = instStyle.z;
    const yaw = instRotExtra.x;
    const phase = instStyle.y.toVar();
    const horizSc = radSc.mul(13.0).toVar();
    const scaled = vec3(positionLocal.x.mul(horizSc), positionLocal.y.mul(h), positionLocal.z.mul(horizSc));
    const lpRot = rotY(scaled, yaw).toVar();

    const h01 = clamp(aAttr.z, 0.0, 1.15).toVar();
    const bend = h01.mul(h01).toVar();
    const basePos = instPosScale.xyz.toVar();
    const wave1 = sin(u.time.mul(0.88).add(phase).add(basePos.x.mul(0.045)).add(basePos.z.mul(0.035)).add(h01.mul(2.1))).toVar();
    const wave2 = cos(u.time.mul(1.42).sub(phase.mul(1.3)).add(basePos.z.mul(0.065)).sub(h01.mul(3.4))).toVar();
    const flutter = sin(u.time.mul(2.2).add(phase.mul(3.1)).add(uvCoord.y.mul(5.2)).add(aAttr.w.mul(6.28)))
      .mul(0.22)
      .mul(uvCoord.y)
      .mul(step(0.25, aAttr.y))
      .toVar();

    const driftX = sin(phase.mul(1.7).add(h01.mul(2.8))).mul(0.95).mul(bend);
    const driftZ = cos(phase.mul(2.1).sub(h01.mul(2.4))).mul(0.85).mul(bend);
    const dispX = wave1.mul(1.85).add(wave2.mul(0.68)).mul(bend).add(driftX).add(flutter);
    const dispZ = wave2.mul(1.35).sub(wave1.mul(0.52)).mul(bend).add(driftZ).add(flutter.mul(0.55));

    return basePos.add(vec3(lpRot.x.add(dispX), lpRot.y, lpRot.z.add(dispZ)));
  })();

  const wnVert = Fn(() => normalize(rotY(normalLocal, instRotExtra.x)))();

  mat.positionNode = wpVert;
  const vWp = varying(wpVert);
  const vWn = varying(wnVert);
  const vExtra = varying(vec4(instStyle.x, instStyle.y, clamp(aAttr.z, 0.0, 1.15), 0.0));

  mat.colorNode = Fn(() => {
    const wp = vWp.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const Nraw = normalize(vWn).toVar();
    const N = select(frontFacing, Nraw, Nraw.negate()).toVar();

    const isBlade = step(0.25, aAttr.y).toVar();
    const isBulb = step(0.75, aAttr.y).toVar();
    const hueVar = vExtra.x;
    const hVal = vExtra.z.toVar();
    const ao = mix(0.42, 1.0, aAttr.x);

    const albedo = mix(
      vec3(0.02, 0.135, 0.078),
      vec3(0.062, 0.305, 0.128),
      smoothstep(0.05, 0.72, hVal).mul(0.72).add(hueVar.mul(0.28))
    ).toVar();
    albedo.assign(mix(albedo, vec3(0.285, 0.4, 0.088), smoothstep(0.42, 0.96, hVal).mul(float(0.38).add(hueVar.mul(0.42))).mul(isBlade)));
    albedo.assign(mix(albedo, vec3(0.42, 0.48, 0.12), isBulb.mul(0.75)));

    const rib = exp(pow(uvCoord.x.sub(0.5).mul(9.0), 2.0).negate()).mul(isBlade).mul(float(1.0).sub(isBulb));
    const veinWave = sin(uvCoord.y.mul(34.0).add(abs(uvCoord.x.sub(0.5)).mul(18.0))).mul(0.5).add(0.5);
    albedo.assign(mix(albedo, albedo.mul(1.24).add(vec3(0.03, 0.06, 0.01)), rib.mul(0.4)).mul(float(0.88).add(veinWave.mul(0.16))));

    const sh = sampleShadowFeathered(float(u.sunShadow), wp).toVar();
    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const wrapDiff = max(0.0, dot(N, SUN_VEC).add(0.3).div(1.3));
    const caustics = evalCausticsRGB(wp, N, dist, u.time).mul(float(0.2).add(sh.mul(0.8)));
    const amb = underwaterAmbient(N, wp.y).mul(ao);

    const backScatter = pow(clamp(dot(V.negate(), SUN_VEC), 0.0, 1.0), 3.0)
      .mul(0.9)
      .add(max(0.0, dot(N.negate(), SUN_VEC)).mul(0.45));
    const sss = vec3(0.18, 0.72, 0.25)
      .mul(float(0.42).add(hVal.mul(0.58)))
      .mul(float(0.35).add(sh.mul(0.65)))
      .mul(backScatter)
      .mul(isBlade)
      .mul(sunIrr)
      .mul(0.36);

    // Pinpoint sparkling green & gold micro-specks
    const speckCoord = vec2(uvCoord.x.mul(16.0).add(aAttr.w.mul(29.0)), uvCoord.y.mul(54.0).add(vExtra.y.mul(11.0))).toVar();
    const cellId = floor(speckCoord).toVar();
    const cellF = fract(speckCoord).sub(0.5);
    const rnd = hash21(cellId.add(vec2(aAttr.w.mul(43.0), 3.1))).toVar();
    const rnd2 = hash21(cellId.mul(1.7).add(vec2(11.4, 7.2))).toVar();
    const diff = cellF.sub(vec2(rnd, rnd2).sub(0.5).mul(0.56)).toVar();
    const d2 = dot(diff, diff);

    const fw = max(length(fwidth(speckCoord)), 0.12).toVar();
    const distAA = smoothstep(72.0, 10.0, dist).div(float(1.0).add(fw.mul(1.8)));
    const glint = exp(d2.negate().mul(float(52.0).div(float(1.0).add(fw.mul(1.2))))).mul(step(0.54, rnd));

    const twinkle = pow(
      float(0.5).add(sin(u.time.mul(float(2.6).add(rnd2.mul(3.0))).add(rnd.mul(31.0)).add(dot(V, N).mul(5.0))).mul(0.5)),
      2.6
    );
    const speckCol = mix(vec3(0.24, 2.25, 0.78), vec3(2.45, 1.75, 0.28), step(0.45, rnd2));
    const sparkles = speckCol
      .mul(glint)
      .mul(float(0.25).add(twinkle.mul(1.35)))
      .mul(distAA)
      .mul(isBlade)
      .mul(float(0.75).add(hVal.mul(0.75)));

    const lit = albedo
      .mul(amb.add(sunIrr.mul(ndl.mul(sh).mul(0.72).add(wrapDiff.mul(0.16)))).add(caustics.mul(0.68)))
      .add(sss)
      .add(sparkles);

    return applyUnderwaterFog(lit, wp);
  })();

  return mat;
}

// ============================================================================
// 5. REEF FLORA, MAGENTA COVER, BARREL SPONGES & CORALS
// ============================================================================

export function createFloraMaterial(
  u: SharedUniforms,
  mode: 0 | 1 | 2 | 3 | 4 | 5 | 6
): MeshBasicNodeMaterial {
  const isSwaying = mode <= 1;
  const mat = new MeshBasicNodeMaterial({
    side: isSwaying ? DoubleSide : FrontSide,
    fog: false
  });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');
  const instStyle = attribute<'vec4'>('aInstStyle', 'vec4');
  const uvCoord = uv();

  let vWp: Vec3Node = positionWorld;
  let vWn: Vec3Node = normalWorld;
  const vVarA: FloatNode = varying(instStyle.x);

  if (isSwaying) {
    const instPosScale = attribute<'vec4'>('aInstPosScale', 'vec4');
    const instRotExtra = attribute<'vec4'>('aInstRotExtra', 'vec4');

    const wpVert = Fn(() => {
      const sc = instPosScale.w.toVar();
      const phase = instStyle.y.toVar();
      const lp0 = positionLocal.mul(sc).toVar();
      const sw = aAttr.z.mul(sc).toVar();
      const lp = vec3(
        lp0.x.add(sin(u.time.mul(1.35).add(phase).add(lp0.y.mul(0.65))).mul(0.22).mul(sw)),
        lp0.y,
        lp0.z.add(cos(u.time.mul(1.08).add(phase.mul(1.4)).add(lp0.x.mul(0.5))).mul(0.143).mul(sw))
      );
      return instPosScale.xyz.add(rotYPR(lp, instRotExtra.x, instRotExtra.y, instRotExtra.z));
    })();

    const wnVert = Fn(() => normalize(rotYPR(normalLocal, instRotExtra.x, instRotExtra.y, instRotExtra.z)))();

    mat.positionNode = wpVert;
    vWp = varying(wpVert);
    vWn = varying(wnVert);
  }

  mat.colorNode = Fn(() => {
    const wp = vWp.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const Nraw = normalize(vWn).toVar();
    const N0 = (isSwaying ? select(frontFacing, Nraw, Nraw.negate()) : Nraw).toVar();

    const varA = vVarA.toVar();
    const ao = aAttr.x.toVar();
    const detailFade = float(1.0).div(float(1.0).add(dist.mul(0.024))).toVar();
    const ndv = clamp(dot(N0, V), 0.0, 1.0).toVar();
    const fres = pow(float(1.0).sub(ndv), 2.3).toVar();

    const albedo = vec3(0.5).toVar();
    const emissive = vec3(0.0).toVar();
    const sssTint = vec3(0.0).toVar();
    let specStr = 0.24;
    const N = N0.toVar();

    if (mode === 0 || mode === 1) {
      const midRib = exp(pow(uvCoord.x.sub(0.5).mul(11.0), 2.0).negate()).toVar();
      const sideVein = pow(sin(uvCoord.y.mul(42.0).sub(abs(uvCoord.x.sub(0.5)).mul(26.0))).mul(0.5).add(0.5), 3.0).toVar();
      const vein = clamp(midRib.mul(0.85).add(sideVein.mul(0.55)), 0.0, 1.0).toVar();
      const gradH = smoothstep(0.06, 0.92, uvCoord.y.mul(0.74).add(varA.mul(0.3)));
      albedo.assign(mix(vec3(0.13, 0.022, 0.34), vec3(0.68, 0.12, 0.58), gradH).mul(float(0.72).add(vein.mul(0.38))));

      const filmPhase = float(1.0).sub(ndv).mul(3.4).add(uvCoord.y.mul(1.2)).add(varA.mul(0.85));
      const iridCol = mix(vec3(1.08, 0.24, 0.72), vec3(0.24, 0.94, 1.15), sin(filmPhase.mul(3.14)).mul(0.5).add(0.5));
      const edgeRim = smoothstep(0.52, 0.98, abs(uvCoord.x.sub(0.5)).mul(2.0)).mul(mode === 0 ? 0.85 : 0.35);
      emissive.assign(
        iridCol
          .mul(fres.mul(0.62).add(edgeRim.mul(0.26)).add(vein.mul(0.14)).add(aAttr.w.mul(0.16 * mode)))
          .mul(float(0.42).add(ao.mul(0.58)))
      );
      N.assign(normalize(N0.add(vec3(sideVein.sub(0.5).mul(0.22), 0.0, midRib.sub(0.5).mul(0.18)).mul(detailFade))));
      sssTint.assign(vec3(1.05, 0.28, 0.76));
      specStr = 0.52;
    } else if (mode === 2) {
      const grain = vnoise3(wp.mul(6.5));
      const alb0 = mix(vec3(0.16, 0.018, 0.16), vec3(0.62, 0.068, 0.42), smoothstep(0.12, 0.82, ao.mul(0.75).add(varA.mul(0.28)))).mul(
        float(0.82).add(grain.mul(0.34))
      );
      albedo.assign(mix(alb0, vec3(0.96, 0.26, 0.66), smoothstep(0.45, 0.96, aAttr.w).mul(0.62)));
      emissive.assign(vec3(0.52, 0.1, 0.36).mul(fres.mul(0.24).add(aAttr.w.mul(0.18))).mul(ao));
      sssTint.assign(vec3(0.85, 0.15, 0.54));
    } else if (mode === 3) {
      const pCell = wp.mul(11.5).toVar();
      const p0 = vnoise3(pCell).toVar();
      const px = vnoise3(pCell.add(vec3(0.1, 0.0, 0.0)));
      const py = vnoise3(pCell.add(vec3(0.0, 0.1, 0.0)));
      const pz = vnoise3(pCell.add(vec3(0.0, 0.0, 0.1)));
      const finePore = vnoise3(wp.mul(26.0)).toVar();
      const ribBump = sin(uvCoord.x.mul(16.0).mul(PI)).mul(0.5).add(0.5);
      const spongeDetail = float(1.0).div(float(1.0).add(dist.mul(0.01))).toVar();

      const p1 = mix(vec3(0.96, 0.44, 0.24), vec3(0.92, 0.28, 0.48), smoothstep(0.0, 0.38, varA));
      const p2 = mix(vec3(0.88, 0.6, 0.24), vec3(0.7, 0.3, 0.64), smoothstep(0.55, 1.0, varA));
      const outerHi = mix(p1, p2, smoothstep(0.32, 0.68, varA)).toVar();
      const rimWarm = outerHi.mul(1.24).add(vec3(0.16, 0.1, 0.05)).toVar();

      const alb0 = mix(outerHi.mul(0.56), outerHi, p0.mul(0.36).add(ribBump.mul(0.48)).add(finePore.mul(0.16)));
      albedo.assign(mix(alb0, rimWarm, aAttr.w.mul(0.42)).mul(mix(0.24, 1.0, smoothstep(0.04, 0.52, ao))));
      N.assign(
        normalize(
          N0.add(
            clamp(
              vec3(p0.sub(px), p0.sub(py), p0.sub(pz))
                .mul(2.4)
                .mul(spongeDetail)
                .add(vec3(finePore.sub(0.5)).mul(0.28).mul(spongeDetail)),
              vec3(-0.44),
              vec3(0.44)
            )
          )
        )
      );
      sssTint.assign(outerHi.mul(0.72));
      emissive.assign(rimWarm.mul(fres.mul(0.16).add(aAttr.w.mul(0.1))).mul(ao));
    } else if (mode === 4) {
      const pPoly = wp.mul(24.0).toVar();
      const polyp = vnoise3(pPoly).toVar();
      const px = vnoise3(pPoly.add(vec3(0.25, 0.0, 0.0)));
      const py = vnoise3(pPoly.add(vec3(0.0, 0.25, 0.0)));
      const pz = vnoise3(pPoly.add(vec3(0.0, 0.0, 0.25)));
      const c12 = mix(vec3(0.96, 0.26, 0.36), vec3(0.98, 0.48, 0.22), smoothstep(0.0, 0.52, varA));
      const baseAlb = mix(c12, vec3(0.76, 0.24, 0.86), smoothstep(0.55, 1.0, varA))
        .mul(float(0.74).add(polyp.mul(0.42)))
        .toVar();
      const tipCol = baseAlb.mul(1.32).add(vec3(0.26, 0.2, 0.16)).toVar();
      albedo.assign(mix(baseAlb, tipCol, aAttr.w.mul(0.72)));
      emissive.assign(tipCol.mul(aAttr.w).mul(0.2));
      N.assign(
        normalize(N0.add(clamp(vec3(polyp.sub(px), polyp.sub(py), polyp.sub(pz)).mul(3.8).mul(detailFade), vec3(-0.55), vec3(0.55))))
      );
      sssTint.assign(albedo.mul(0.65));
    } else if (mode === 5) {
      const radialRib = sin(uvCoord.x.mul(26.0).mul(PI)).mul(0.5).add(0.5).toVar();
      const polyp = vnoise3(wp.mul(14.0)).toVar();
      const bodyCol = mix(vec3(0.42, 0.11, 0.38), vec3(0.74, 0.22, 0.34), varA)
        .mul(float(0.74).add(radialRib.mul(polyp).mul(0.4)))
        .toVar();
      const rimCol = mix(vec3(0.18, 0.88, 0.85), vec3(0.98, 0.38, 0.66), step(0.45, varA)).toVar();
      albedo.assign(mix(bodyCol, rimCol, smoothstep(0.62, 0.96, aAttr.w)));
      emissive.assign(rimCol.mul(smoothstep(0.7, 1.0, aAttr.w)).mul(0.24));
      N.assign(normalize(N0.add(vec3(radialRib.sub(0.5), 0.0, polyp.sub(0.5)).mul(0.58).mul(detailFade))));
      sssTint.assign(bodyCol.mul(0.55));
    } else {
      const ridge3D = aAttr.w.toVar();
      const microPolyp = vnoise3(wp.mul(34.0)).toVar();
      const septa = sin(wp.x.add(wp.z).mul(75.0).add(microPolyp.mul(3.0))).mul(0.5).add(0.5).toVar();
      const valley = mix(vec3(0.14, 0.04, 0.12), vec3(0.2, 0.07, 0.08), varA);
      const ridge = mix(vec3(1.04, 0.54, 0.58), vec3(1.08, 0.68, 0.34), varA)
        .mul(float(0.78).add(septa.mul(0.24)).add(microPolyp.mul(0.16)))
        .toVar();
      albedo.assign(mix(valley, ridge, smoothstep(0.18, 0.82, ridge3D)));
      N.assign(
        normalize(
          N0.add(
            clamp(
              vec3(septa.sub(0.5).mul(0.32), microPolyp.sub(0.5).mul(0.28), microPolyp.sub(septa).mul(0.28)).mul(detailFade),
              vec3(-0.45),
              vec3(0.45)
            )
          )
        )
      );
      sssTint.assign(ridge.mul(0.45).mul(ridge3D));
      specStr = 0.09;
    }

    const sh = sampleShadowFeathered(float(u.sunShadow), wp).toVar();
    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const wrap = max(0.0, dot(N, SUN_VEC).add(0.22).div(1.22));
    const caustics = evalCausticsRGB(wp, N, dist, u.time).mul(float(0.1).add(sh.mul(0.9)));
    const amb = underwaterAmbient(N, wp.y).mul(ao);

    const H = normalize(SUN_VEC.add(V));
    const spec = pow(max(0.0, dot(N, H)), 38.0).mul(specStr).mul(sh).mul(detailFade);
    const backSss = sssTint
      .mul(pow(clamp(dot(V.negate(), SUN_VEC), 0.0, 1.0), 2.8).mul(0.42).add(max(0.0, dot(N.negate(), SUN_VEC)).mul(0.22)))
      .mul(sunIrr)
      .mul(0.25);

    const lit = albedo
      .mul(amb.add(sunIrr.mul(ndl.mul(sh).mul(0.8).add(wrap.mul(0.12)))))
      .add(caustics.mul(albedo.mul(1.15).add(vec3(0.12, 0.2, 0.22))))
      .add(sunIrr.mul(spec))
      .add(backSss)
      .add(emissive);

    return applyUnderwaterFog(lit, wp);
  })();

  return mat;
}

// ============================================================================
// 6. ANIMATED GLIDING MANTA RAYS
// ============================================================================

const evalMantaPath = Fn(([center, rotExtra, style, t]: [Vec3Node, Vec4Node, Vec4Node, FloatNode]): Vec3Node => {
  const a = t.mul(rotExtra.w).add(style.x).toVar();
  const x = center.x.add(cos(a).mul(rotExtra.x));
  const z = center.z.add(sin(a).mul(rotExtra.y)).add(sin(a.mul(2.0)).mul(rotExtra.y).mul(style.y).mul(0.32));
  const y = center.y.add(sin(a.mul(1.5).add(style.x)).mul(rotExtra.z));
  return vec3(x, y, z);
});

const evalMantaBasis = Fn(([center, rotExtra, style, t]: [Vec3Node, Vec4Node, Vec4Node, FloatNode]): Vec4Node => {
  const p0 = evalMantaPath(center, rotExtra, style, t).toVar();
  const p1 = evalMantaPath(center, rotExtra, style, t.add(0.08)).toVar();
  const pPrev = evalMantaPath(center, rotExtra, style, t.sub(0.08));
  const fwd = normalize(p1.sub(p0)).toVar();
  const accel = p1.sub(p0.mul(2.0)).add(pPrev);
  const right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd));
  const bank = clamp(dot(accel, right).mul(5.5), -0.46, 0.46);
  return vec4(fwd, bank);
});

export function createMantaMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ fog: false });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');
  const instPosScale = attribute<'vec4'>('aInstPosScale', 'vec4');
  const instRotExtra = attribute<'vec4'>('aInstRotExtra', 'vec4');
  const instStyle = attribute<'vec4'>('aInstStyle', 'vec4');
  const uvCoord = uv();

  const wpVert = Fn(() => {
    const p0 = evalMantaPath(instPosScale.xyz, instRotExtra, instStyle, u.time).toVar();
    const basis = evalMantaBasis(instPosScale.xyz, instRotExtra, instStyle, u.time).toVar();
    const fwd = basis.xyz.toVar();
    const bank = basis.w;
    const right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd)).toVar();
    const up = cross(fwd, right).toVar();
    const cb = cos(bank).toVar();
    const sb = sin(bank).toVar();
    const bRight = right.mul(cb).add(up.mul(sb));
    const bUp = right.negate().mul(sb).add(up.mul(cb));

    const wingW = aAttr.z.toVar();
    const flapArg = u.time.mul(instStyle.w).sub(aAttr.w).add(instStyle.x.mul(2.0));
    const flap = sin(flapArg).mul(wingW).mul(1.05).toVar();
    const bodyHeave = sin(u.time.mul(instStyle.w).add(instStyle.x.mul(2.0))).negate().mul(0.16).mul(float(1.0).sub(wingW));
    const lp = vec3(
      positionLocal.x.sub(sign(positionLocal.x).mul(abs(flap)).mul(0.11)),
      positionLocal.y.add(flap).add(bodyHeave),
      positionLocal.z
    ).toVar();
    return p0.add(bRight.mul(lp.x).add(bUp.mul(lp.y)).add(fwd.mul(lp.z)).mul(instPosScale.w));
  })();

  const wnVert = Fn(() => {
    const basis = evalMantaBasis(instPosScale.xyz, instRotExtra, instStyle, u.time).toVar();
    const fwd = basis.xyz.toVar();
    const bank = basis.w;
    const right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd)).toVar();
    const up = cross(fwd, right).toVar();
    const cb = cos(bank).toVar();
    const sb = sin(bank).toVar();
    const bRight = right.mul(cb).add(up.mul(sb));
    const bUp = right.negate().mul(sb).add(up.mul(cb));
    const flapArg = u.time.mul(instStyle.w).sub(aAttr.w).add(instStyle.x.mul(2.0));
    const tipCurl = cos(flapArg).mul(aAttr.z).mul(0.24);
    const ln = normalize(normalLocal.add(vec3(sign(positionLocal.x).negate().mul(tipCurl), 0.0, 0.0))).toVar();
    return normalize(bRight.mul(ln.x).add(bUp.mul(ln.y)).add(fwd.mul(ln.z)));
  })();

  mat.positionNode = wpVert;
  const vWp = varying(wpVert);
  const vWn = varying(wnVert);
  const vPalVar = varying(instStyle.z);

  mat.colorNode = Fn(() => {
    const wp = vWp.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const N = normalize(vWn).toVar();
    const belly = aAttr.y.toVar();
    const palVar = vPalVar.toVar();
    const ax = abs(uvCoord.x.sub(0.5)).mul(2.0).toVar();
    const z01 = uvCoord.y.toVar();

    const mottle = fbm2w(vec2(ax.mul(7.5), z01.mul(7.5))).toVar();
    const dorsalDark = mix(vec3(0.018, 0.042, 0.115), vec3(0.048, 0.032, 0.148), palVar).mul(
      float(0.76).add(mottle.mul(0.38))
    );
    const gillZone = smoothstep(0.06, 0.14, ax)
      .mul(smoothstep(0.28, 0.19, ax))
      .mul(smoothstep(0.16, 0.24, z01))
      .mul(smoothstep(0.54, 0.44, z01));
    const gillSlits = pow(sin(z01.mul(52.0)).mul(0.5).add(0.5), 3.0).mul(gillZone).mul(belly);
    const bellyShaded = mix(
      vec3(0.54, 0.68, 0.76),
      vec3(0.18, 0.28, 0.38),
      gillSlits.mul(0.65).add(smoothstep(0.55, 0.95, ax).mul(0.42))
    );

    const shoulderPatch = exp(
      pow(ax.sub(0.24).mul(5.2), 2.0).negate().sub(pow(z01.sub(0.28).mul(5.0), 2.0))
    ).mul(float(0.65).add(mottle.mul(0.35)));
    const wingDots = smoothstep(0.68, 0.88, vnoise2(vec2(ax.mul(16.0), z01.mul(16.0))))
      .mul(smoothstep(0.2, 0.6, ax))
      .mul(smoothstep(0.92, 0.62, ax));
    const markMask = clamp(shoulderPatch.mul(0.85).add(wingDots.mul(0.55)).mul(float(1.0).sub(belly)), 0.0, 1.0).toVar();
    const markCol = mix(vec3(0.22, 0.82, 0.96), vec3(0.68, 0.36, 0.94), palVar).toVar();
    const albedo = mix(mix(dorsalDark, markCol, markMask.mul(0.74)), bellyShaded, belly).toVar();

    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const caustics = evalCausticsRGB(wp, N, dist, u.time);
    const amb = underwaterAmbient(N, wp.y).mul(aAttr.x);
    const H = normalize(SUN_VEC.add(V));
    const spec = pow(max(0.0, dot(N, H)), 24.0).mul(0.16);
    const fres = pow(float(1.0).sub(max(0.0, dot(N, V))), 3.2);

    const tipThin = smoothstep(0.52, 0.96, ax);
    const backLight = pow(clamp(dot(V.negate(), SUN_VEC), 0.0, 1.0), 3.0)
      .mul(tipThin)
      .mul(vec3(0.1, 0.42, 0.56))
      .mul(0.24);
    const bioGlow = markCol.mul(markMask).mul(0.2).add(vec3(0.08, 0.28, 0.44).mul(fres).mul(0.1));

    const lit = albedo
      .mul(amb.add(sunIrr.mul(ndl.mul(0.8).add(0.1))))
      .add(caustics.mul(albedo.add(vec3(0.12, 0.22, 0.24))))
      .add(sunIrr.mul(spec))
      .add(backLight)
      .add(bioGlow);

    return applyUnderwaterFog(lit, wp);
  })();

  return mat;
}

// ============================================================================
// 7. ANIMATED REEF FISH SCHOOLS
// ============================================================================

const evalFishPath = Fn(([center, rotExtra, style, t]: [Vec3Node, Vec4Node, Vec4Node, FloatNode]): Vec3Node => {
  const ph = style.x.toVar();
  const a = t.mul(rotExtra.w).add(ph).toVar();
  const swirl = sin(t.mul(1.15).add(ph.mul(4.3))).mul(0.75).toVar();
  const rLocX = rotExtra.x.add(style.y).add(swirl);
  const rLocZ = rotExtra.y.add(style.y.mul(0.85)).sub(swirl.mul(0.55));
  const x = center.x.add(cos(a).mul(rLocX)).add(sin(a.mul(2.0).add(ph.mul(0.4))).mul(1.8));
  const z = center.z.add(sin(a).mul(rLocZ));
  const y = center.y.add(sin(a.mul(1.7).add(ph.mul(0.65))).mul(rotExtra.z)).add(style.z).add(cos(t.mul(1.35).add(ph.mul(3.1))).mul(0.45));
  return vec3(x, y, z);
});

const evalFishBasis = Fn(([center, rotExtra, style, t]: [Vec3Node, Vec4Node, Vec4Node, FloatNode]): Vec4Node => {
  const ph = style.x.toVar();
  const p0 = evalFishPath(center, rotExtra, style, t).toVar();
  const p1 = evalFishPath(center, rotExtra, style, t.add(0.06));
  const fwdRaw = normalize(p1.sub(p0)).toVar();
  const fwdBase = normalize(vec3(fwdRaw.x, clamp(fwdRaw.y, -0.22, 0.22), fwdRaw.z)).toVar();
  const right0 = normalize(cross(vec3(0.0, 1.0, 0.0), fwdBase)).toVar();
  const up0 = cross(fwdBase, right0);

  const idHash = fract(sin(ph.mul(43.71)).mul(43758.5453)).toVar();
  const idHash2 = fract(sin(ph.mul(91.13).add(7.3)).mul(28461.23)).toVar();
  const yawJit = sin(t.mul(float(1.3).add(idHash.mul(1.1))).add(idHash.mul(27.3)))
    .mul(0.19)
    .add(idHash2.sub(0.5).mul(0.14));
  const pitchJit = cos(t.mul(float(1.1).add(idHash.mul(0.9))).add(idHash.mul(19.1))).mul(0.07);
  const rollBank = sin(t.mul(1.4).add(idHash.mul(15.7))).mul(0.26).add(idHash2.sub(0.5).mul(0.18));
  const fwd = normalize(fwdBase.add(right0.mul(yawJit)).add(up0.mul(pitchJit)));
  return vec4(fwd, rollBank);
});

export function createFishMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({ side: DoubleSide, fog: false });
  const aAttr = attribute<'vec4'>('aAttr', 'vec4');
  const instPosScale = attribute<'vec4'>('aInstPosScale', 'vec4');
  const instRotExtra = attribute<'vec4'>('aInstRotExtra', 'vec4');
  const instStyle = attribute<'vec4'>('aInstStyle', 'vec4');
  const uvCoord = uv();

  const wpVert = Fn(() => {
    const p0 = evalFishPath(instPosScale.xyz, instRotExtra, instStyle, u.time).toVar();
    const basis = evalFishBasis(instPosScale.xyz, instRotExtra, instStyle, u.time).toVar();
    const fwd = basis.xyz.toVar();
    const rollBank = basis.w;
    const right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd)).toVar();
    const up = cross(fwd, right).toVar();
    const cr = cos(rollBank).toVar();
    const sr = sin(rollBank).toVar();
    const bRight = right.mul(cr).add(up.mul(sr));
    const bUp = right.negate().mul(sr).add(up.mul(cr));

    const ph = instStyle.x;
    const idHash = fract(sin(ph.mul(43.71)).mul(43758.5453)).toVar();
    const idHash2 = fract(sin(ph.mul(91.13).add(7.3)).mul(28461.23));
    const swimFreq = float(8.5).add(idHash.mul(5.2));
    const swimPhase = idHash.mul(31.4).add(idHash2.mul(19.7));
    const swim = sin(u.time.mul(swimFreq).add(swimPhase).sub(aAttr.w.mul(1.45))).mul(float(0.018).add(aAttr.z.mul(0.125)));
    const lp = vec3(positionLocal.x.add(swim), positionLocal.y, positionLocal.z);
    return p0.add(bRight.mul(lp.x).add(bUp.mul(lp.y)).add(fwd.mul(lp.z)).mul(instPosScale.w));
  })();

  const wnVert = Fn(() => {
    const basis = evalFishBasis(instPosScale.xyz, instRotExtra, instStyle, u.time).toVar();
    const fwd = basis.xyz.toVar();
    const rollBank = basis.w;
    const right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd)).toVar();
    const up = cross(fwd, right).toVar();
    const cr = cos(rollBank).toVar();
    const sr = sin(rollBank).toVar();
    const bRight = right.mul(cr).add(up.mul(sr));
    const bUp = right.negate().mul(sr).add(up.mul(cr));
    return normalize(bRight.mul(normalLocal.x).add(bUp.mul(normalLocal.y)).add(fwd.mul(normalLocal.z)));
  })();

  mat.positionNode = wpVert;
  const vWp = varying(wpVert);
  const vWn = varying(wnVert);
  const vPal = varying(instStyle.w);

  mat.colorNode = Fn(() => {
    const wp = vWp.toVar();
    const dist = length(wp.sub(cameraPosition)).toVar();
    const V = cameraPosition.sub(wp).div(max(dist, 0.0001)).toVar();
    const Nraw = normalize(vWn).toVar();
    const N = select(frontFacing, Nraw, Nraw.negate()).toVar();
    const pal = vPal.toVar();
    const belly = aAttr.y.toVar();

    const bodyCol = mix(
      mix(vec3(0.24, 0.46, 0.56), vec3(0.78, 0.44, 0.1), smoothstep(0.18, 0.46, pal)),
      vec3(0.54, 0.16, 0.56),
      smoothstep(0.56, 0.84, pal)
    ).toVar();

    const stripe = smoothstep(0.45, 0.92, sin(uvCoord.x.mul(24.0)).mul(0.5).add(0.5))
      .mul(smoothstep(0.18, 0.32, uvCoord.x))
      .mul(smoothstep(0.72, 0.58, uvCoord.x));
    const latBand = exp(pow(abs(uvCoord.y.sub(0.5)).sub(0.04).mul(10.0), 2.0).negate());
    const dorsal = mix(bodyCol.mul(0.34), bodyCol.mul(1.16), smoothstep(-0.18, 0.52, N.y));
    const albedo = mix(dorsal, vec3(0.72, 0.82, 0.86), belly.mul(0.62)).toVar();
    albedo.assign(
      mix(albedo, bodyCol.mul(0.52), stripe.mul(0.28).mul(float(1.0).sub(belly))).add(
        mix(vec3(0.12, 0.35, 0.42), vec3(0.42, 0.28, 0.08), smoothstep(0.2, 0.5, pal)).mul(latBand).mul(0.32)
      )
    );
    albedo.assign(mix(albedo, bodyCol.mul(1.25).add(vec3(0.15)), smoothstep(0.74, 0.96, uvCoord.x).mul(0.45)));

    const sideSym = abs(fract(uvCoord.y.add(0.25)).sub(0.5));
    const eyeD = length(vec2(uvCoord.x.sub(0.14).mul(14.0), sideSym.sub(0.22).mul(9.0))).toVar();
    const iris = smoothstep(0.68, 0.48, eyeD).mul(smoothstep(0.22, 0.36, eyeD));
    const pupil = smoothstep(0.32, 0.16, eyeD);
    albedo.assign(mix(mix(albedo, vec3(0.88, 0.72, 0.22), iris.mul(0.85)), vec3(0.02, 0.03, 0.05), pupil));

    const sunIrr = sunIrradianceAtDepth(wp.y).toVar();
    const ndl = max(0.0, dot(N, SUN_VEC));
    const caustics = evalCausticsRGB(wp, N, dist, u.time);
    const amb = underwaterAmbient(N, wp.y).mul(aAttr.x);
    const H = normalize(SUN_VEC.add(V));
    const spec = pow(max(0.0, dot(N, H)), 48.0).mul(1.45).div(float(1.0).add(dist.mul(0.022)));
    const fres = pow(float(1.0).sub(max(0.0, dot(N, V))), 2.6);
    const iridScale = mix(vec3(0.22, 0.78, 0.92), vec3(0.95, 0.78, 0.35), smoothstep(0.2, 0.5, pal));

    const lit = albedo
      .mul(amb.add(sunIrr.mul(ndl.mul(0.82).add(0.1))))
      .add(caustics.mul(albedo.mul(0.85)))
      .add(sunIrr.mul(spec))
      .add(iridScale.mul(fres).mul(0.34));

    return applyUnderwaterFog(lit, wp);
  })();

  return mat;
}

// ============================================================================
// 8. WAVY REFRACTIVE WATER SURFACE FROM BELOW (SNELL'S WINDOW + TIR SWELLS)
// ============================================================================

const GERSTNER_WAVES: readonly (readonly [number, number, number, number, number])[] = [
  [0.82, 0.57, 0.085, 1.15, 1.05],
  [-0.45, 0.89, 0.135, 0.76, 1.32],
  [0.24, -0.97, 0.21, 0.42, 1.65],
  [-0.91, -0.41, 0.31, 0.24, 1.98],
  [0.63, -0.78, 0.46, 0.12, 2.35]
];

const CAPILLARY_WAVES: readonly (readonly [number, number, number, number, number])[] = [
  [1.0, 0.0, 0.28, 0.24, 1.25],
  [-0.737, 0.675, 0.44, 0.18, 1.58],
  [0.087, -0.996, 0.7, 0.13, 1.96],
  [0.608, 0.794, 1.08, 0.092, 2.4],
  [-0.985, -0.174, 1.62, 0.064, 2.9],
  [0.844, -0.537, 2.38, 0.044, 3.45],
  [-0.259, 0.966, 3.45, 0.03, 4.08],
  [-0.462, -0.887, 4.9, 0.02, 4.78],
  [0.938, 0.346, 6.8, 0.013, 5.55]
];

const evalWaterWave = Fn(([xz, t]: [Vec2Node, FloatNode]): Vec4Node => {
  const dx = float(0.0).toVar();
  const dy = float(0.0).toVar();
  const dz = float(0.0).toVar();
  const slope = float(0.0).toVar();

  for (const [wx, wz, freq, amp, spd] of GERSTNER_WAVES) {
    const ph = xz.x.mul(wx).add(xz.y.mul(wz)).mul(freq).add(t.mul(spd)).toVar();
    const s = sin(ph);
    const c = cos(ph).toVar();
    dx.addAssign(c.mul(wx * amp * 0.46));
    dz.addAssign(c.mul(wz * amp * 0.46));
    dy.addAssign(s.mul(amp));
    slope.addAssign(c.mul(amp * freq));
  }
  return vec4(dx, dy, dz, slope);
});

export function createWaterSurfaceMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({
    side: DoubleSide,
    fog: false
  });

  const wpVert = Fn(() => {
    const w = evalWaterWave(positionLocal.xz, u.time).toVar();
    return vec3(positionLocal.x.add(w.x), WATER_Y_NODE.add(w.y), positionLocal.z.add(w.z));
  })();

  const wnVert = Fn(() => {
    const xz = positionLocal.xz.toVar();
    const w = evalWaterWave(xz, u.time).toVar();
    const wp = vec3(positionLocal.x.add(w.x), WATER_Y_NODE.add(w.y), positionLocal.z.add(w.z)).toVar();
    const eps = 0.65;
    const wR = evalWaterWave(xz.add(vec2(eps, 0.0)), u.time).toVar();
    const wF = evalWaterWave(xz.add(vec2(0.0, eps)), u.time).toVar();
    const pR = vec3(positionLocal.x.add(eps).add(wR.x), WATER_Y_NODE.add(wR.y), positionLocal.z.add(wR.z));
    const pF = vec3(positionLocal.x.add(wF.x), WATER_Y_NODE.add(wF.y), positionLocal.z.add(eps).add(wF.z));
    return normalize(cross(pR.sub(wp), pF.sub(wp)));
  })();

  mat.positionNode = wpVert;
  const vWp = varying(wpVert);
  const vWn = varying(wnVert);

  mat.colorNode = Fn(() => {
    const wp = vWp.toVar();
    const toSurf = wp.sub(cameraPosition).toVar();
    const dist = length(toSurf).toVar();
    const I = toSurf.div(max(dist, 0.0001)).toVar();

    const rippleFade = float(1.0).div(float(1.0).add(dist.mul(0.0055)).add(dist.mul(dist).mul(0.00003)));
    const dhdx = float(0.0).toVar();
    const dhdz = float(0.0).toVar();
    const crestSum = float(0.0).toVar();

    for (const [dx, dz, f, amp, spd] of CAPILLARY_WAVES) {
      const ph = wp.x.mul(dx).add(wp.z.mul(dz)).mul(f).add(u.time.mul(spd)).toVar();
      const a = float(amp).div(float(1.0).add(dist.mul(0.0052 * f))).toVar();
      const c = cos(ph).mul(a).mul(f).toVar();
      dhdx.addAssign(c.mul(dx));
      dhdz.addAssign(c.mul(dz));
      crestSum.addAssign(sin(ph).mul(a));
    }

    const N = normalize(vWn.add(vec3(dhdx.negate(), 0.0, dhdz.negate()).mul(1.18).mul(rippleFade))).toVar();

    // Physical Snell's Window (water n1 = 1.333 -> air n2 = 1.0)
    const cosI = clamp(dot(I.negate(), N), 0.0, 1.0).toVar();
    const eta = 1.333;
    const sin2T = float(eta * eta).mul(max(0.0, float(1.0).sub(cosI.mul(cosI)))).toVar();
    const snellWindow = float(1.0).sub(smoothstep(0.82, 1.04, sin2T)).toVar();

    const cosT = sqrt(max(0.001, float(1.0).sub(min(sin2T, 0.999)))).toVar();
    const refrDir = normalize(I.mul(eta).add(N.mul(cosI.mul(eta).sub(cosT)))).toVar();

    const skyGrad = mix(vec3(0.18, 0.72, 0.92), vec3(0.07, 0.44, 0.88), smoothstep(0.04, 0.84, refrDir.y));
    const sunAlign = max(0.0, dot(refrDir, SUN_VEC)).toVar();
    const sunHalo = pow(sunAlign, 12.0).mul(vec3(0.78, 0.96, 0.86)).mul(0.65);
    const sunGlint = pow(sunAlign, 160.0)
      .mul(vec3(4.8, 4.1, 2.5))
      .mul(2.2)
      .add(
        pow(sunAlign, 42.0)
          .mul(smoothstep(0.15, 0.75, crestSum.mul(2.6).add(dhdx.sub(dhdz).mul(0.5))))
          .mul(vec3(1.8, 1.7, 1.1))
          .mul(1.25)
      );
    const waveSlope = clamp(length(vec2(dhdx, dhdz)).mul(1.45), 0.0, 1.0).toVar();
    const facetContrast = float(0.74).add(smoothstep(-0.36, 0.48, crestSum.mul(2.6).add(dhdx.mul(0.42))).mul(0.52));
    const refractedCol = skyGrad.mul(0.92).add(sunHalo).mul(facetContrast).add(sunGlint).toVar();

    const rimBand = smoothstep(0.74, 0.93, sin2T).mul(float(1.0).sub(smoothstep(0.95, 1.12, sin2T)));
    const chromaRim = vec3(0.3, 1.15, 1.32)
      .mul(rimBand)
      .mul(float(0.4).add(smoothstep(-0.25, 0.45, crestSum.mul(2.5).add(waveSlope.mul(0.5))).mul(0.8)));

    const reflDir = reflect(I, N).toVar();
    const deepMirror = mix(
      vec3(0.003, 0.028, 0.125),
      vec3(0.012, 0.145, 0.305),
      smoothstep(-0.62, 0.18, reflDir.y)
    );
    const waveHeight = wp.y.sub(WATER_Y_NODE);
    const swellBright = smoothstep(-0.42, 0.44, waveHeight.mul(0.52).add(crestSum.mul(2.5))).toVar();
    const tirCrestSheen = vec3(0.06, 0.46, 0.66)
      .mul(pow(waveSlope, 1.25))
      .mul(float(0.3).add(swellBright.mul(0.7)))
      .mul(0.95);
    const tirSunSpark = pow(max(0.0, dot(reflDir, SUN_VEC.negate())), 64.0).mul(vec3(0.95, 1.55, 1.65)).mul(1.45);
    const tirCol = deepMirror.mul(float(0.5).add(swellBright.mul(0.78))).add(tirCrestSheen).add(tirSunSpark).toVar();

    const fres = float(0.02).add(pow(clamp(float(1.0).sub(cosT), 0.0, 1.0), 2.8).mul(0.98));
    const surfaceCol = mix(tirCol, mix(refractedCol, tirCol, fres.mul(0.42)), snellWindow).add(chromaRim);

    const horizFade = exp(dist.mul(-0.0068));
    const farOcean = mix(
      vec3(0.005, 0.042, 0.185),
      vec3(0.015, 0.18, 0.38),
      smoothstep(0.05, 0.45, I.y)
    );
    return mix(farOcean, surfaceCol, horizFade);
  })();

  return mat;
}

// ============================================================================
// 9. VOLUMETRIC SHIMMERING CATHEDRAL GOD RAY LIGHT SHAFTS
// ============================================================================

export function createGodRayMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
    fog: false
  });
  const instStyle = attribute<'vec4'>('aInstStyle', 'vec4');
  const vStyle = varying(instStyle);
  const uvCoord = uv();

  const rayEval = Fn(() => {
    const wp = positionWorld.toVar();
    const toCam = cameraPosition.sub(wp).toVar();
    const dist = length(toCam).toVar();
    const V = toCam.div(max(dist, 0.0001));
    const N = normalize(normalWorld);

    const viewSoft = pow(abs(dot(N, V)), 1.35);
    const horizBell = pow(sin(clamp(uvCoord.x, 0.0, 1.0).mul(PI)), 1.85);
    const vertFade = smoothstep(0.0, 0.24, uvCoord.y).mul(smoothstep(1.0, 0.65, uvCoord.y));

    const depth = max(0.0, WATER_Y_NODE.sub(wp.y)).toVar();
    const proj = wp.xz.sub(SUN_VEC.xz.mul(depth.div(max(SUN_VEC.y, 0.25))));
    const phase = vStyle.x;
    const spd = vStyle.w;
    const nBreak = vnoise2(proj.mul(0.11).add(vec2(u.time.mul(0.08), u.time.mul(-0.06)))).toVar();
    const shimmerA = sin(uvCoord.x.mul(10.5).add(nBreak.mul(2.1)).add(u.time.mul(0.55).mul(spd)).add(phase))
      .mul(0.5)
      .add(0.5);
    const shimmerB = sin(uvCoord.x.mul(19.0).sub(nBreak.mul(1.6)).sub(u.time.mul(0.42).mul(spd)).add(phase.mul(1.7)))
      .mul(0.5)
      .add(0.5);
    const ribbons = pow(shimmerA, 1.9).mul(0.62).add(pow(shimmerB, 2.6).mul(0.48)).add(0.18);

    const sunAtten = vec3(exp(depth.mul(-0.014)), exp(depth.mul(-0.0062)), exp(depth.mul(-0.0038)));
    const distFade = smoothstep(5.5, 16.0, dist).mul(smoothstep(118.0, 32.0, dist));
    const intensity = horizBell.mul(vertFade).mul(viewSoft).mul(ribbons).mul(distFade).mul(vStyle.y).toVar();

    const col = vec3(0.48, 0.92, 1.05).mul(sunAtten).mul(intensity);
    return vec4(col, clamp(intensity, 0.0, 1.0));
  })();

  mat.colorNode = rayEval.rgb;
  mat.opacityNode = rayEval.a;
  return mat;
}

// ============================================================================
// 10. RISING REFRACTIVE BUBBLES, DRIFTING MARINE SNOW & SPARKLING KELP MOTES
// ============================================================================

const evalParticleCenter = Fn(
  ([posScale, motion, info, t]: [Vec4Node, Vec4Node, Vec4Node, FloatNode]): Vec4Node => {
    const kind = info.x;
    const seed = info.y.toVar();
    const isBubble = kind.lessThan(0.5);
    const isSnow = kind.greaterThanEqual(0.5).and(kind.lessThan(1.5));

    const maxH = max(motion.y, 4.0).toVar();
    const cycle = fract(motion.z.add(t.mul(motion.x).div(maxH))).toVar();
    const yOff = cycle.mul(maxH).toVar();
    const bubWp = vec3(
      posScale.x
        .add(sin(t.mul(1.9).add(seed.mul(19.0)).add(yOff.mul(0.34))).mul(motion.w))
        .add(sin(yOff.mul(0.14).add(seed.mul(11.0))).mul(0.72)),
      posScale.y.add(yOff),
      posScale.z
        .add(cos(t.mul(1.6).add(seed.mul(23.0)).add(yOff.mul(0.28))).mul(motion.w))
        .add(cos(yOff.mul(0.12).sub(seed.mul(13.0))).mul(0.72))
    );

    const spd = motion.x.toVar();
    const dRad = motion.y.toVar();
    const ph = motion.z.toVar();
    const snowWp = vec3(
      posScale.x.add(sin(t.mul(spd).add(ph)).mul(dRad)),
      posScale.y.add(sin(t.mul(spd).mul(0.65).add(ph.mul(1.7))).mul(dRad).mul(0.45)),
      posScale.z.add(cos(t.mul(spd).mul(0.85).add(ph.mul(1.3))).mul(dRad))
    );

    const moteWp = vec3(
      posScale.x.add(sin(t.mul(spd).add(ph)).mul(dRad).mul(0.68)),
      posScale.y.add(sin(t.mul(spd).mul(0.72).add(ph.mul(1.4))).mul(dRad).mul(0.78)),
      posScale.z.add(cos(t.mul(spd).mul(0.88).add(ph.mul(1.1))).mul(dRad).mul(0.68))
    );

    const centerWp = select(isBubble, bubWp, select(isSnow, snowWp, moteWp));
    return vec4(centerWp, cycle);
  }
);

export function createParticleMaterial(u: SharedUniforms): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: NormalBlending,
    side: DoubleSide,
    fog: false
  });
  const instPosScale = attribute<'vec4'>('aInstPosScale', 'vec4');
  const instMotion = attribute<'vec4'>('aInstRotExtra', 'vec4');
  const instInfo = attribute<'vec4'>('aInstStyle', 'vec4');

  const wpVert = Fn(() => {
    const centerCycle = evalParticleCenter(instPosScale, instMotion, instInfo, u.time).toVar();
    const centerWp = centerCycle.xyz.toVar();
    const cycle = centerCycle.w;
    const kind = instInfo.x;
    const seed = instInfo.y.toVar();
    const isBubble = kind.lessThan(0.5);
    const isSnow = kind.greaterThanEqual(0.5).and(kind.lessThan(1.5));

    const osc = sin(u.time.mul(5.4).add(seed.mul(31.0))).mul(0.12).toVar();
    const twinkle = float(0.25).add(
      pow(sin(u.time.mul(float(2.6).add(seed.mul(2.4))).add(instMotion.w)).mul(0.5).add(0.5), 2.4).mul(0.75)
    );
    const rad = select(
      isBubble,
      instPosScale.w.mul(float(0.76).add(cycle.mul(0.36))),
      select(isSnow, instPosScale.w, instPosScale.w.mul(float(0.65).add(twinkle.mul(0.45))))
    );
    const sqX = select(isBubble, float(1.0).add(osc), float(1.0));
    const sqY = select(isBubble, float(1.0).sub(osc.mul(0.85)), float(1.0));

    const toCam = cameraPosition.sub(centerWp).toVar();
    const dist = length(toCam).toVar();
    const fwd = toCam.div(max(dist, 0.0001)).toVar();
    const right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd)).toVar();
    const up = cross(fwd, right);

    return centerWp.add(right.mul(positionLocal.x.mul(sqX)).add(up.mul(positionLocal.y.mul(sqY))).mul(rad));
  })();

  const vColVert = Fn(() => {
    const centerCycle = evalParticleCenter(instPosScale, instMotion, instInfo, u.time).toVar();
    const centerWp = centerCycle.xyz.toVar();
    const kind = instInfo.x;
    const seed = instInfo.y.toVar();
    const isBubble = kind.lessThan(0.5);
    const isSnow = kind.greaterThanEqual(0.5).and(kind.lessThan(1.5));

    const snowDepthFade = exp(max(0.0, WATER_Y_NODE.sub(centerWp.y)).mul(-0.015));
    const snowCol = mix(vec3(0.36, 0.8, 0.94), vec3(0.74, 0.96, 0.98), seed).mul(float(0.45).add(snowDepthFade.mul(0.55)));
    const twinkle = float(0.25).add(
      pow(sin(u.time.mul(float(2.6).add(seed.mul(2.4))).add(instMotion.w)).mul(0.5).add(0.5), 2.4).mul(0.75)
    );
    const moteCol = mix(vec3(0.22, 1.65, 0.68), vec3(1.85, 1.38, 0.28), step(0.42, seed)).mul(
      float(0.65).add(twinkle.mul(0.95))
    );
    const rawCol = select(isBubble, vec3(0.68, 0.98, 1.08), select(isSnow, snowCol, moteCol));
    const dist = length(cameraPosition.sub(centerWp)).toVar();
    return rawCol.mul(vec3(exp(dist.mul(-0.015)), exp(dist.mul(-0.008)), exp(dist.mul(-0.005))));
  })();

  const vParamsVert = Fn(() => {
    const centerCycle = evalParticleCenter(instPosScale, instMotion, instInfo, u.time).toVar();
    const centerWp = centerCycle.xyz;
    const cycle = centerCycle.w;
    const kind = instInfo.x;
    const seed = instInfo.y;
    const isBubble = kind.lessThan(0.5);
    const isSnow = kind.greaterThanEqual(0.5).and(kind.lessThan(1.5));

    const bubAlpha = smoothstep(0.0, 0.05, cycle).mul(smoothstep(1.0, 0.88, cycle));
    const twinkle = float(0.25).add(
      pow(sin(u.time.mul(float(2.6).add(seed.mul(2.4))).add(instMotion.w)).mul(0.5).add(0.5), 2.4).mul(0.75)
    );
    const rawAlpha = select(isBubble, bubAlpha, select(isSnow, float(0.52), twinkle.mul(0.92)));
    const dist = length(cameraPosition.sub(centerWp)).toVar();
    const nearMin = select(isBubble, float(2.4), float(2.0));
    const nearMax = select(isBubble, float(5.2), float(4.2));
    const distAlpha = smoothstep(nearMin, nearMax, dist).mul(smoothstep(95.0, 18.0, dist));
    return vec4(kind, rawAlpha.mul(distAlpha), dist, seed);
  })();

  mat.positionNode = wpVert;
  const vQuad = varying(positionLocal.xy);
  const vCol = varying(vColVert);
  const vParams = varying(vParamsVert);

  const fragEval = Fn(() => {
    const q = vQuad.toVar();
    const r2 = dot(q, q).toVar();
    const r = sqrt(r2).toVar();
    const k = vParams.x.toVar();
    const baseA = vParams.y.toVar();
    const sd = vParams.w.toVar();
    const inside = float(1.0).sub(smoothstep(0.92, 1.0, r)).toVar();

    const wobUv = q.add(vec2(sin(q.y.mul(3.5).add(sd.mul(14.0))), cos(q.x.mul(3.5).sub(sd.mul(11.0)))).mul(0.06)).toVar();
    const wr2 = dot(wobUv, wobUv).toVar();
    const nz = sqrt(max(0.0, float(1.0).sub(wr2))).toVar();
    const n = vec3(wobUv.x, wobUv.y, nz).toVar();
    const fres = pow(float(1.0).sub(nz), 2.9).toVar();
    const angOff = sd.sub(0.5).mul(0.85).toVar();
    const lDir = normalize(vec3(float(0.36).add(sin(angOff).mul(0.25)), float(0.72).add(cos(angOff).mul(0.14)), 0.56));
    const spec1 = pow(max(0.0, dot(n, lDir)), 44.0).toVar();
    const spec2 = pow(max(0.0, dot(n, normalize(vec3(-0.3, -0.74, 0.58)))), 14.0).mul(0.34);
    const edgeSoft = float(1.0).sub(smoothstep(0.82, 1.0, sqrt(wr2))).toVar();
    const irid = mix(vec3(0.55, 0.96, 1.12), vec3(0.96, 0.72, 1.08), sin(wobUv.x.mul(4.0).add(sd.mul(9.0))).mul(0.5).add(0.5));
    const bubRgb = irid
      .mul(fres.mul(1.38).add(spec2).add(0.06))
      .add(vec3(2.7, 2.9, 3.0).mul(spec1))
      .mul(edgeSoft);
    const bubA = clamp(fres.mul(0.45).add(spec1.mul(0.68)).mul(edgeSoft).mul(baseA), 0.0, 0.78);

    const snowA = exp(r2.negate().mul(5.0)).mul(inside).mul(baseA).mul(0.55);
    const moteI = exp(r2.negate().mul(16.0)).add(exp(r2.negate().mul(3.8)).mul(0.38).mul(max(0.0, float(1.0).sub(r))));
    const moteA = clamp(moteI.mul(baseA), 0.0, 1.0).mul(inside);

    const isBubFrag = k.lessThan(0.5);
    const isSnowFrag = k.greaterThanEqual(0.5).and(k.lessThan(1.5));
    const outRgb = select(isBubFrag, bubRgb, select(isSnowFrag, vCol, vCol.mul(1.35)));
    const outA = select(isBubFrag, bubA, select(isSnowFrag, snowA, moteA));
    return vec4(outRgb, outA);
  })();

  mat.colorNode = fragEval.rgb;
  mat.opacityNode = fragEval.a;
  return mat;
}
