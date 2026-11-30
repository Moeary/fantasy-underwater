import { clamp, fbm2, lerp, mulberry32, ridge2, smoothstep } from './math';
import type {
  CameraPose,
  FloatingBoulderSpec,
  RockArchSpec,
  RockOverhangSpec,
  ShipAnchor,
  Vec3Tuple,
  Vec4Tuple,
  WhaleAnchor
} from './types';

export const WATER_Y = 52.0;
export const WORLD_HALF = 210.0;
export const NAV_RADIUS = 160.0;

const _sunLen = Math.hypot(0.42, 0.86, -0.28);
export const SUN_DIR: readonly [number, number, number] = [
  0.42 / _sunLen,
  0.86 / _sunLen,
  -0.28 / _sunLen
];

export const SHIP_ANCHOR: ShipAnchor = {
  x: 20.5,
  y: -9.1,
  z: -8.5,
  yaw: -2.18,
  pitch: 0.02,
  roll: -0.11
};

export const WHALE_ANCHOR: WhaleAnchor = {
  x: -10.5,
  y: -9.8,
  z: -56.0,
  yaw: 0.36
};

export function canyonCenterX(z: number): number {
  return Math.sin(z * 0.024) * 14.0 - Math.cos(z * 0.013) * 4.5;
}

export function sampleTerrainHeight(x: number, z: number): number {
  const cx = canyonCenterX(z);
  const dx = x - cx;

  const dShip = Math.hypot(x - SHIP_ANCHOR.x, z - SHIP_ANCHOR.z);
  const dWhale = Math.hypot(x - WHALE_ANCHOR.x, z - WHALE_ANCHOR.z);

  let halfWidth = 22.0 + 5.0 * Math.sin(z * 0.045 + 0.8);
  halfWidth += 14.0 * (1 - smoothstep(14, 48, Math.abs(z - WHALE_ANCHOR.z)));

  const wallT = smoothstep(halfWidth * 0.50, halfWidth * 2.15, Math.abs(dx));

  const nMacro = fbm2(x * 0.016 + 3.1, z * 0.016 - 2.4, 4);
  const nMid = fbm2(x * 0.055 - 7.2, z * 0.055 + 4.9, 3);
  const nRidge = ridge2(x * 0.022 + 1.5, z * 0.022 - 6.1, 4);

  let h = -12.6 + (nMacro - 0.5) * 4.2 + (nMid - 0.5) * 1.4;
  const wallH = wallT * wallT * (24.0 + nRidge * 16.0 + (nMacro - 0.5) * 7.0);
  h += wallH;

  // Smooth gently rolling foreground coral terrace (Pose 6 macro reef)
  const dMacroReef = Math.hypot(x + 9.0, z - 11.0);
  const shelfW = 1 - smoothstep(4.0, 24.0, dMacroReef);
  h = lerp(h, -6.5 + (nMid - 0.5) * 1.1, shelfW * shelfW * 0.68);

  // Inverse-yaw oriented drifted sand bank cradling the entire 28m ship hull from bow to stern
  const sdX = x - SHIP_ANCHOR.x;
  const sdZ = z - SHIP_ANCHOR.z;
  const sCY = Math.cos(SHIP_ANCHOR.yaw);
  const sSY = Math.sin(SHIP_ANCHOR.yaw);
  const shipLX = sdX * sCY - sdZ * sSY;
  const shipLZ = sdX * sSY + sdZ * sCY;
  const hullEll = Math.hypot(shipLX / 6.2, (shipLZ - 0.5) / 16.8);
  const shipSlopeW = 1 - smoothstep(13.0, 32.0, dShip);
  const sternDrift = smoothstep(-3.0, -13.0, shipLZ) * (1 - smoothstep(4.0, 11.0, Math.abs(shipLX))) * 0.75;
  const outerBerm = (1 - smoothstep(0.68, 1.58, hullEll)) * 2.05 + sternDrift;
  const holdDip = (1 - smoothstep(0.18, 0.60, hullEll)) * 1.05;
  const shipTargetH = -9.65 + outerBerm - holdDip + (nMid - 0.5) * 0.42;
  h = lerp(h, shipTargetH, shipSlopeW * 0.98);

  // Rolling reef rises behind Whale Sanctuary right background
  const dBackMound = Math.hypot(x - 14.0, z + 92.0);
  h += (1 - smoothstep(10.0, 36.0, dBackMound)) * (7.5 + nRidge * 6.0);

  // Organically feathered Whale Sanctuary basin
  const whaleEdgeNoise = (nMacro - 0.5) * 9.0 + (nMid - 0.5) * 4.0;
  const whaleFlat = 1 - smoothstep(10.0, 28.0 + whaleEdgeNoise, dWhale);
  h = lerp(h, WHALE_ANCHOR.y, whaleFlat * whaleFlat);

  // Irregular staggered outer abyssal ridges enclosing bounded world invisibly beyond fog
  const r = Math.hypot(x, z);
  const rimT = smoothstep(134.0, 204.0, r);
  const spireMod = 0.35 + 0.95 * ridge2(x * 0.018 - 4.2, z * 0.018 + 8.3, 3);
  h += rimT * rimT * (26.0 * spireMod);

  return Math.min(h, WATER_Y - 5.5);
}

export function sampleTerrainNormal(out: Vec3Tuple, x: number, z: number): Vec3Tuple {
  const e = 0.65;
  const hL = sampleTerrainHeight(x - e, z);
  const hR = sampleTerrainHeight(x + e, z);
  const hD = sampleTerrainHeight(x, z - e);
  const hU = sampleTerrainHeight(x, z + e);
  const nx = hL - hR;
  const ny = 2 * e;
  const nz = hD - hU;
  const inv = 1 / (Math.hypot(nx, ny, nz) || 1);
  out[0] = nx * inv;
  out[1] = ny * inv;
  out[2] = nz * inv;
  return out;
}

export function sampleTerrainBiome(out: Vec4Tuple, x: number, z: number, h: number, ny: number): Vec4Tuple {
  const slope = 1 - clamp(ny, 0, 1);
  const nBio = fbm2(x * 0.045 + 11.4, z * 0.045 - 8.2, 3);
  const nPatch = fbm2(x * 0.09 - 4.1, z * 0.09 + 6.7, 3);

  const rock = smoothstep(0.14, 0.36, slope) + smoothstep(11.0, 22.0, h) * 0.65;
  const sand = smoothstep(0.28, 0.05, slope) * smoothstep(-5.5, -11.5, h) * (0.65 + 0.5 * nBio);

  const dWhale = Math.hypot(x - WHALE_ANCHOR.x, z - WHALE_ANCHOR.z);
  const dShip = Math.hypot(x - SHIP_ANCHOR.x, z - SHIP_ANCHOR.z);
  const dShelf = Math.hypot(x + 9.0, z - 11.0);

  let magenta = smoothstep(0.32, 0.06, slope)
    * smoothstep(-11.8, -7.0, h)
    * smoothstep(15.0, 3.0, h)
    * smoothstep(0.34, 0.68, nPatch);
  magenta += (1 - smoothstep(7.0, 20.0, dShelf)) * smoothstep(0.34, 0.08, slope) * 0.95;
  magenta += (1 - smoothstep(12.0, 25.0, dWhale)) * smoothstep(0.30, 0.05, slope) * 0.72;
  magenta += smoothstep(10.0, 16.0, dShip) * (1 - smoothstep(15.0, 26.0, dShip)) * smoothstep(0.34, 0.08, slope) * 0.58;

  const crust = smoothstep(0.08, 0.28, slope) * smoothstep(0.55, 0.22, slope) * smoothstep(0.35, 0.72, nBio);

  const rawSum = sand + rock + magenta + crust;
  if (rawSum > 1e-6) {
    out[0] = sand / rawSum;
    out[1] = rock / rawSum;
    out[2] = magenta / rawSum;
    out[3] = crust / rawSum;
  } else {
    out[0] = 0;
    out[1] = 1;
    out[2] = 0;
    out[3] = 0;
  }
  return out;
}

export const ROCK_ARCHES: readonly RockArchSpec[] = [
  { x: -4.2, y: -11.5, z: -31.5, yaw: 0.14, span: 64.0, height: 40.0, thick: 4.3, kind: 0 },
  { x: -36.0, y: -6.0, z: 10.0, yaw: -0.78, span: 38.0, height: 26.0, thick: 4.2, kind: 0 },
  { x: 43.0, y: -6.0, z: -28.0, yaw: 0.82, span: 38.0, height: 26.0, thick: 4.4, kind: 0 },
  { x: -12.0, y: -4.0, z: -112.0, yaw: -0.18, span: 88.0, height: 54.0, thick: 6.2, kind: 0 },
  { x: -46.0, y: -2.0, z: -12.0, yaw: 1.12, span: 40.0, height: 25.0, thick: 4.5, kind: 0 },
  { x: 10.0, y: -9.5, z: 76.0, yaw: -0.25, span: 46.0, height: 29.0, thick: 4.8, kind: 0 }
];

export const ROCK_OVERHANGS: readonly RockOverhangSpec[] = [
  { x: -34.0, y: 11.5, z: 26.0, yaw: 0.35, sx: 18.0, sy: 7.5, sz: 13.0 },
  { x: 35.0, y: 13.0, z: 18.0, yaw: 2.85, sx: 19.0, sy: 8.2, sz: 14.0 },
  { x: -39.0, y: 15.0, z: -36.0, yaw: -0.25, sx: 21.0, sy: 9.0, sz: 15.0 },
  { x: 34.0, y: 14.0, z: -48.0, yaw: 3.32, sx: 20.0, sy: 8.5, sz: 15.0 },
  { x: -46.0, y: 14.0, z: -68.0, yaw: 0.55, sx: 21.0, sy: 9.0, sz: 15.0 },
  { x: 25.0, y: 16.5, z: -68.0, yaw: 2.55, sx: 20.0, sy: 9.0, sz: 15.0 },
  { x: -31.0, y: 9.0, z: -4.0, yaw: 0.15, sx: 15.5, sy: 6.8, sz: 12.0 },
  { x: 41.0, y: 11.0, z: -5.0, yaw: 3.05, sx: 16.5, sy: 7.5, sz: 13.0 }
];

export function generateFloatingBoulders(): FloatingBoulderSpec[] {
  const rng = mulberry32(7731);
  const list: FloatingBoulderSpec[] = [
    { x: -20.5, y: 19.5, z: 16.0, s: 3.8, yaw: 0.4, phase: 0.2, amp: 0.68, kind: 1 },
    { x: -26.5, y: 25.5, z: 8.5, s: 2.3, yaw: 1.7, phase: 1.5, amp: 0.85, kind: 0 },
    { x: 19.5, y: 23.0, z: 14.0, s: 3.5, yaw: 2.1, phase: 2.4, amp: 0.72, kind: 2 },
    { x: 25.0, y: 17.5, z: 8.0, s: 2.1, yaw: 0.9, phase: 3.1, amp: 0.82, kind: 0 },
    { x: -25.0, y: 22.0, z: -40.0, s: 4.3, yaw: 1.2, phase: 0.8, amp: 0.65, kind: 0 },
    { x: -30.5, y: 28.5, z: -47.0, s: 2.8, yaw: 2.9, phase: 2.1, amp: 0.85, kind: 1 },
    { x: 14.5, y: 25.5, z: -43.0, s: 4.1, yaw: 3.4, phase: 4.0, amp: 0.70, kind: 2 },
    { x: 19.5, y: 19.5, z: -49.5, s: 2.4, yaw: 0.6, phase: 5.2, amp: 0.80, kind: 0 },
    { x: -2.5, y: 35.0, z: -20.0, s: 3.2, yaw: 2.5, phase: 1.1, amp: 0.78, kind: 1 },
    { x: -26.0, y: 31.0, z: -65.0, s: 3.8, yaw: 1.9, phase: 3.7, amp: 0.68, kind: 2 },
    { x: 7.5, y: 31.5, z: -70.0, s: 3.4, yaw: 4.2, phase: 0.4, amp: 0.75, kind: 0 },
    { x: 32.0, y: 20.5, z: -2.0, s: 3.1, yaw: 5.1, phase: 2.8, amp: 0.75, kind: 1 },
    { x: 37.5, y: 24.5, z: -15.5, s: 2.7, yaw: 0.3, phase: 4.5, amp: 0.82, kind: 2 },
    { x: -15.0, y: 18.0, z: -10.0, s: 2.9, yaw: 1.5, phase: 1.9, amp: 0.72, kind: 2 },
    { x: -32.0, y: 24.5, z: -15.0, s: 4.2, yaw: 3.8, phase: 3.2, amp: 0.68, kind: 1 },
    { x: 14.5, y: 29.0, z: 32.0, s: 2.6, yaw: 4.9, phase: 0.9, amp: 0.82, kind: 0 }
  ];

  for (let i = 0; i < 9; i++) {
    const ang = (i / 9) * Math.PI * 2 + 0.35;
    const rad = 48 + rng() * 44;
    const bx = Math.cos(ang) * rad;
    const bz = -15 + Math.sin(ang) * rad;
    const by = Math.max(sampleTerrainHeight(bx, bz) + 12, 16 + rng() * 19);
    const kind = (i % 3) as 0 | 1 | 2;
    list.push({
      x: bx,
      y: Math.min(by, WATER_Y - 12),
      z: bz,
      s: 2.0 + rng() * 2.5,
      yaw: rng() * Math.PI * 2,
      phase: rng() * Math.PI * 2,
      amp: 0.62 + rng() * 0.35,
      kind
    });
  }
  return list;
}

export const CAMERA_POSES: readonly CameraPose[] = [
  { name: 'Kelp Canyon Vista', pos: [1.5, 9.8, 50.0], target: [-1.5, 11.2, -26.0] },
  { name: 'Sunken Shipwreck', pos: [2.5, 1.4, 8.5], target: [20.5, -3.5, -8.5] },
  { name: 'Whale-Fluke Shrine', pos: [0.6, 5.5, -27.5], target: [-10.5, 9.2, -56.0] },
  { name: "Snell's Window Canopy", pos: [-2.0, 22.0, 15.0], target: [5.0, 49.0, -14.0] },
  { name: 'Arch & Manta Panorama', pos: [-4.5, 24.5, 24.0], target: [3.5, 9.5, -36.0] },
  { name: 'Coral Reef Macro', pos: [-14.2, -1.8, 19.5], target: [-7.0, -5.2, 9.8] }
];

export const TOUR_POS_KNOTS: readonly Vec3Tuple[] = [
  [1.5, 9.8, 46.0],
  [-4.0, 3.5, 26.0],
  [-1.5, 3.2, 10.5],
  [-3.8, 6.2, -4.5],
  [-6.8, 11.2, -19.0],
  [-7.2, 11.8, -32.0],
  [-3.2, 9.2, -43.5],
  [-5.5, 13.5, -67.0],
  [-17.5, 19.5, -52.0],
  [-9.0, 24.5, -24.0],
  [-2.5, 24.5, 4.0],
  [4.5, 19.5, 26.0]
];

export const TOUR_TGT_KNOTS: readonly Vec3Tuple[] = [
  [-1.5, 10.2, -24.0],
  [-7.0, -3.2, 8.0],
  [20.0, -2.5, -8.5],
  [14.0, 1.5, -18.0],
  [-8.5, 9.5, -52.0],
  [-10.5, 9.5, -56.0],
  [-10.5, 9.8, -56.0],
  [-10.5, 11.0, -52.0],
  [-4.0, 14.5, -28.0],
  [4.0, 15.0, -8.0],
  [5.0, 50.0, -12.0],
  [-1.5, 11.0, -16.0]
];

export function clampCameraPos(pos: Float32Array | Vec3Tuple): void {
  const r = Math.hypot(pos[0], pos[2]);
  if (r > NAV_RADIUS) {
    const s = NAV_RADIUS / r;
    pos[0] *= s;
    pos[2] *= s;
  }
  const floorY = sampleTerrainHeight(pos[0], pos[2]) + 1.8;
  pos[1] = clamp(pos[1], floorY, WATER_Y - 1.6);
}
