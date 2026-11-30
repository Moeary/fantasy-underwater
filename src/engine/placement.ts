import { clamp, lerp, mulberry32 } from './math';
import type { ContactProp, InstanceRecord, Vec3Tuple, Vec4Tuple, WorldPlacements } from './types';
import {
  canyonCenterX,
  generateFloatingBoulders,
  ROCK_ARCHES,
  ROCK_OVERHANGS,
  sampleTerrainBiome,
  sampleTerrainHeight,
  sampleTerrainNormal,
  SHIP_ANCHOR,
  WATER_Y,
  WHALE_ANCHOR
} from './world';

function packInstances(records: readonly InstanceRecord[]): Float32Array {
  const out = new Float32Array(records.length * 12);
  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    const o = i * 12;
    for (let k = 0; k < 12; k++) out[o + k] = r[k];
  }
  return out;
}

function alignToNormal(nx: number, ny: number, nz: number, yaw: number): [number, number] {
  const tx = nx * 0.50;
  const ty = lerp(1.0, ny, 0.50);
  const tz = nz * 0.50;
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const lx = tx * cy - tz * sy;
  const lz = tx * sy + tz * cy;
  return [Math.atan2(lz, ty), -Math.atan2(lx, ty)];
}

export function buildAllPlacements(): WorldPlacements {
  const rng = mulberry32(202611);
  const norm: Vec3Tuple = [0, 1, 0];
  const bio: Vec4Tuple = [0, 0, 0, 0];

  const shipCY = Math.cos(SHIP_ANCHOR.yaw);
  const shipSY = Math.sin(SHIP_ANCHOR.yaw);
  function inShipFootprint(x: number, z: number, padX = 2.2, padZ = 2.4): boolean {
    const dx = x - SHIP_ANCHOR.x;
    const dz = z - SHIP_ANCHOR.z;
    const lx = dx * shipCY - dz * shipSY;
    const lz = dx * shipSY + dz * shipCY;
    return Math.abs(lx) < 5.6 + padX && lz > -15.0 - padZ && lz < 18.0 + padZ;
  }

  function inWhaleCore(x: number, z: number, pad = 12.8): boolean {
    return Math.hypot(x - WHALE_ANCHOR.x, z - WHALE_ANCHOR.z) < pad;
  }

  function distToSeg(px: number, pz: number, ax: number, az: number, bx: number, bz: number): number {
    const dx = bx - ax;
    const dz = bz - az;
    const l2 = dx * dx + dz * dz || 1;
    const t = clamp(((px - ax) * dx + (pz - az) * dz) / l2, 0, 1);
    return Math.hypot(px - (ax + t * dx), pz - (az + t * dz));
  }

  function inPoseCameraKeepout(x: number, z: number): boolean {
    if (Math.hypot(x - 1.5, z - 50.0) < 12.0) return true;
    if (Math.hypot(x - 2.5, z - 8.5) < 11.0) return true;
    if (Math.hypot(x - 0.6, z + 27.5) < 11.0) return true;
    if (Math.hypot(x + 2.0, z - 15.0) < 6.5) return true;
    if (Math.hypot(x + 4.5, z - 24.0) < 11.5) return true;
    if (Math.hypot(x + 14.2, z - 19.5) < 8.5) return true;
    if (distToSeg(x, z, 2.5, 8.5, 20.5, -8.5) < 10.5) return true;
    if (distToSeg(x, z, 0.6, -27.5, -10.5, -56.0) < 10.5) return true;
    if (distToSeg(x, z, -14.2, 19.5, -6.5, 9.0) < 7.2) return true;
    if (distToSeg(x, z, 1.5, 50.0, -1.5, -26.0) < 7.8) return true;
    return false;
  }

  // 1. Rock Arches & Overhangs
  const archRecs: InstanceRecord[] = ROCK_ARCHES.map((a, i) => [
    a.x, a.y, a.z, a.span, a.yaw, a.height, a.thick, 0, i * 0.17, i * 1.3, 0, 0
  ]);
  const overhangRecs: InstanceRecord[] = ROCK_OVERHANGS.map((o, i) => [
    o.x, o.y, o.z, o.sx, o.yaw, o.sy, o.sz, 0, i * 0.21, i * 2.1, 0, 0
  ]);

  // 2. Floating Boulders (3 asymmetrical archetypes)
  const boulders = generateFloatingBoulders();
  const boulder0: InstanceRecord[] = [];
  const boulder1: InstanceRecord[] = [];
  const boulder2: InstanceRecord[] = [];
  for (const b of boulders) {
    const rec: InstanceRecord = [b.x, b.y, b.z, b.s, b.yaw, b.amp, b.phase, 1.0, 0.5, b.phase, 0, 0];
    if (b.kind === 0) boulder0.push(rec);
    else if (b.kind === 1) boulder1.push(rec);
    else boulder2.push(rec);
  }

  // 3. Towering Kelp Columns
  const kelpRecs: InstanceRecord[] = [];
  const kelpAnchors: [number, number, number, number][] = [];

  function tryAddKelp(x: number, z: number, hMin: number, hMax: number, radScaleMin = 0.85, radScaleMax = 1.38): boolean {
    if (inShipFootprint(x, z, 6.0, 6.0) || inWhaleCore(x, z, 15.8) || inPoseCameraKeepout(x, z)) return false;
    const y = sampleTerrainHeight(x, z);
    if (y > 22.0) return false;
    const maxAvail = Math.max(12.0, WATER_Y - y - 1.4);
    const h = Math.min(maxAvail, lerp(hMin, hMax, rng()));
    if (h < 15.0) return false;
    const radScale = lerp(radScaleMin, radScaleMax, rng());
    const yaw = rng() * Math.PI * 2;
    const phase = rng() * Math.PI * 2;
    kelpRecs.push([x, y - 0.6, z, radScale * h, yaw, 0, 0, h, rng(), phase, radScale, 1.0]);
    kelpAnchors.push([x, y, z, h]);
    return true;
  }

  const heroKelpGroves: readonly [number, number][] = [
    [-16, 36], [-21, 32], [-14, 28], [-25, 25], [-19, 21], [-24, 15],
    [-13, 39], [-27, 38], [-17, 43], [-29, 28], [-22, 10], [-28, 4],
    [-19, -2], [-26, -8], [-23, -16], [-30, -21], [-25, -28], [-32, -35],
    [14, 38], [20, 35], [16, 30], [25, 28], [18, 23], [27, 21],
    [13, 43], [22, 42], [29, 34], [15, 17], [24, 14], [32, 12],
    [12, 26], [30, 18], [36, 6], [39, -2],
    [-15, -36], [-28, -44], [-35, -52], [-30, -64], [-22, -73],
    [14, -36], [24, -44], [28, -54], [20, -66], [10, -75], [-6, -79],
    [-12, 8], [-11, 1], [-10, -6], [-13, 14], [11, 7], [12, -1], [13, -8], [-7, -14], [12, -15],
    [-18, 6], [-21, 18], [6, 20],
    [12, -84], [19, -88], [6, -92], [24, -82], [15, -96]
  ];
  for (const [gx, gz] of heroKelpGroves) {
    const cluster = 2 + (rng() > 0.45 ? 1 : 0);
    for (let c = 0; c < cluster; c++) {
      tryAddKelp(gx + (rng() - 0.5) * 4.8, gz + (rng() - 0.5) * 4.8, 42.0, 62.0, 0.88, 1.32);
    }
  }
  for (let i = 0; i < 480 && kelpRecs.length < 275; i++) {
    const z = lerp(-120, 85, rng());
    const cx = canyonCenterX(z);
    const side = rng() > 0.5 ? 1 : -1;
    const x = cx + side * lerp(10.5, 76.0, Math.pow(rng(), 0.85));
    tryAddKelp(x, z, 28.0, 54.0, 0.78, 1.28);
  }

  // 4. Non-overlapping Reef Flora, Magenta Cushions, Barrel Sponges & 3 Coral Species
  const occupied: [number, number, number][] = [];
  for (let i = 0; i < kelpAnchors.length; i++) {
    occupied.push([kelpAnchors[i][0], kelpAnchors[i][2], 2.2]);
  }
  function canPlaceSolid(x: number, z: number, rad: number): boolean {
    if (inShipFootprint(x, z, 2.2, 2.4) || inWhaleCore(x, z, 12.6)) return false;
    for (let i = 0; i < occupied.length; i++) {
      const o = occupied[i];
      if (Math.hypot(x - o[0], z - o[1]) < rad + o[2]) return false;
    }
    return true;
  }

  const frondRecs: InstanceRecord[] = [];
  const seaFanRecs: InstanceRecord[] = [];
  const magentaRecs: InstanceRecord[] = [];
  const spongeRecs: InstanceRecord[] = [];
  const staghornRecs: InstanceRecord[] = [];
  const tableCoralRecs: InstanceRecord[] = [];
  const brainCoralRecs: InstanceRecord[] = [];

  function placeReefProp(
    list: InstanceRecord[],
    x: number,
    z: number,
    scaleMin: number,
    scaleMax: number,
    maxSlope = 0.46,
    sink = 0.14,
    footprintRad = 0.9,
    maxY = 20.0,
    extraLean = 0.0
  ): boolean {
    if (inShipFootprint(x, z, 2.0, 2.2) || inWhaleCore(x, z, 12.6)) return false;
    const s = lerp(scaleMin, scaleMax, rng());
    const checkRad = Math.max(footprintRad, 0.72) * s;
    if (!canPlaceSolid(x, z, checkRad)) return false;
    const y = sampleTerrainHeight(x, z);
    if (y > maxY) return false;
    sampleTerrainNormal(norm, x, z);
    if (1 - norm[1] > maxSlope) return false;
    const yaw = rng() * Math.PI * 2;
    const [pitch0, roll0] = alignToNormal(norm[0], norm[1], norm[2], yaw);
    const pitch = pitch0 + (rng() - 0.5) * 2.0 * extraLean;
    const roll = roll0 + (rng() - 0.5) * 2.0 * extraLean;
    list.push([x, y - sink * s, z, s, yaw, pitch, roll, 1.0, rng(), rng() * Math.PI * 2, rng(), 0]);
    occupied.push([x, z, checkRad]);
    return true;
  }

  // Hero Garden A: Pose 6 Reef Floor Macro Shelf
  for (let i = 0; i < 45 && spongeRecs.length < 13; i++) {
    const a = rng() * Math.PI * 2;
    const r = 1.8 + rng() * 13.5;
    placeReefProp(spongeRecs, -8.5 + Math.cos(a) * r, 11.0 + Math.sin(a) * r, 0.72, 1.25, 0.14, 0.34, 1.75, -3.5, 0.12);
  }
  for (let i = 0; i < 95; i++) {
    const a = rng() * Math.PI * 2;
    const r = 1.5 + rng() * 15.0;
    placeReefProp(i % 3 !== 0 ? frondRecs : seaFanRecs, -8.5 + Math.cos(a) * r, 11.0 + Math.sin(a) * r, 0.85, 1.48, 0.44, 0.18, 1.05);
  }
  for (let i = 0; i < 55; i++) {
    const a = rng() * Math.PI * 2;
    const r = 1.4 + rng() * 15.5;
    placeReefProp(staghornRecs, -8.5 + Math.cos(a) * r, 11.0 + Math.sin(a) * r, 0.78, 1.42, 0.36, 0.22, 0.95);
  }
  for (let i = 0; i < 42; i++) {
    const a = rng() * Math.PI * 2;
    const r = 1.5 + rng() * 15.0;
    placeReefProp(tableCoralRecs, -8.5 + Math.cos(a) * r, 11.0 + Math.sin(a) * r, 0.75, 1.38, 0.38, 0.22, 1.15);
  }
  for (let i = 0; i < 36; i++) {
    const a = rng() * Math.PI * 2;
    const r = 1.2 + rng() * 14.5;
    placeReefProp(brainCoralRecs, -8.5 + Math.cos(a) * r, 11.0 + Math.sin(a) * r, 0.95, 1.48, 0.24, 0.26, 1.30, -3.5);
  }
  for (let i = 0; i < 95; i++) {
    const a = rng() * Math.PI * 2;
    const r = Math.pow(rng(), 0.65) * 18.0;
    placeReefProp(magentaRecs, -8.5 + Math.cos(a) * r, 11.0 + Math.sin(a) * r, 0.78, 1.35, 0.26, 0.16, 0.55, -3.5);
  }

  // Hero Garden B: Foreground Pose 1 Reef Flanks
  for (let i = 0; i < 45; i++) {
    const x = lerp(-22, 22, rng());
    const z = lerp(24, 42, rng());
    const isSponge = i % 4 === 0;
    const target = isSponge ? spongeRecs : i % 4 === 1 ? staghornRecs : i % 4 === 2 ? tableCoralRecs : brainCoralRecs;
    placeReefProp(target, x, z, 0.80, 1.45, isSponge ? 0.14 : 0.34, isSponge ? 0.34 : 0.22, isSponge ? 1.85 : 1.15, isSponge ? -4.0 : 12.0, isSponge ? 0.14 : 0.04);
  }
  for (let i = 0; i < 44; i++) {
    const x = lerp(-22, 22, rng());
    const z = lerp(24, 42, rng());
    if (Math.abs(x) < 3.5 && z > 38) continue;
    placeReefProp(i % 2 === 0 ? frondRecs : seaFanRecs, x, z, 0.85, 1.55, 0.44, 0.16, 0.92);
  }
  for (let i = 0; i < 85; i++) {
    placeReefProp(magentaRecs, lerp(-24, 24, rng()), lerp(24, 44, rng()), 0.80, 1.55, 0.44, 0.14, 0.40);
  }

  // Hero Garden C: Surrounding Sunken Shipwreck Perimeter
  for (let i = 0; i < 65; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(9.0, 23.0, rng());
    placeReefProp(spongeRecs, SHIP_ANCHOR.x + Math.cos(a) * r, SHIP_ANCHOR.z + Math.sin(a) * r, 0.78, 1.42, 0.13, 0.36, 1.75, -5.5, 0.13);
  }
  for (let i = 0; i < 85; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(8.5, 24.0, rng());
    const list = i % 3 === 0 ? staghornRecs : i % 3 === 1 ? tableCoralRecs : brainCoralRecs;
    placeReefProp(list, SHIP_ANCHOR.x + Math.cos(a) * r, SHIP_ANCHOR.z + Math.sin(a) * r, 0.78, 1.50, 0.30, 0.24, 1.15, -3.5);
  }
  for (let i = 0; i < 65; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(8.5, 23.5, rng());
    placeReefProp(i % 2 ? frondRecs : seaFanRecs, SHIP_ANCHOR.x + Math.cos(a) * r, SHIP_ANCHOR.z + Math.sin(a) * r, 0.85, 1.55, 0.20, 0.18, 0.92, -5.0);
  }
  for (let i = 0; i < 90; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(9.0, 25.0, rng());
    placeReefProp(magentaRecs, SHIP_ANCHOR.x + Math.cos(a) * r, SHIP_ANCHOR.z + Math.sin(a) * r, 0.80, 1.50, 0.22, 0.14, 0.42, -5.0);
  }

  // Hero Garden D: Framing the Whale-Fluke Sanctuary Plinth
  for (let i = 0; i < 65; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(13.2, 27.0, rng());
    const isSponge = i % 4 === 0;
    const list = isSponge ? spongeRecs : i % 4 === 1 ? staghornRecs : i % 4 === 2 ? tableCoralRecs : brainCoralRecs;
    placeReefProp(list, WHALE_ANCHOR.x + Math.cos(a) * r, WHALE_ANCHOR.z + Math.sin(a) * r, 0.82, 1.50, isSponge ? 0.14 : 0.34, isSponge ? 0.34 : 0.22, isSponge ? 1.75 : 1.15, isSponge ? -4.5 : 8.0, isSponge ? 0.12 : 0.0);
  }
  for (let i = 0; i < 54; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(13.2, 26.0, rng());
    placeReefProp(i % 2 ? frondRecs : seaFanRecs, WHALE_ANCHOR.x + Math.cos(a) * r, WHALE_ANCHOR.z + Math.sin(a) * r, 0.88, 1.65, 0.46, 0.16, 0.92);
  }
  for (let i = 0; i < 95; i++) {
    const a = rng() * Math.PI * 2;
    const r = lerp(13.2, 28.0, rng());
    placeReefProp(magentaRecs, WHALE_ANCHOR.x + Math.cos(a) * r, WHALE_ANCHOR.z + Math.sin(a) * r, 0.82, 1.55, 0.44, 0.14, 0.42);
  }

  // Broad Biome-Driven Canyon Floor Population
  for (let i = 0; i < 1400; i++) {
    const x = lerp(-96, 96, rng());
    const z = lerp(-102, 86, rng());
    if (inShipFootprint(x, z, 2.4, 2.6) || inWhaleCore(x, z, 13.0)) continue;
    const y = sampleTerrainHeight(x, z);
    if (y > 24.0) continue;
    sampleTerrainNormal(norm, x, z);
    sampleTerrainBiome(bio, x, z, y, norm[1]);

    if (magentaRecs.length < 850 && bio[2] > 0.22 && rng() < 0.62) {
      placeReefProp(magentaRecs, x, z, 0.82, 1.65, 0.22, 0.14, 0.5, -4.2);
    } else if (frondRecs.length < 250 && rng() < 0.22) {
      placeReefProp(frondRecs, x, z, 0.85, 1.60, 0.20, 0.18, 0.8, -4.5);
    } else if (seaFanRecs.length < 220 && rng() < 0.20) {
      placeReefProp(seaFanRecs, x, z, 0.85, 1.60, 0.22, 0.18, 0.8, -4.5);
    } else if (spongeRecs.length < 135 && rng() < 0.14) {
      placeReefProp(spongeRecs, x, z, 0.75, 1.42, 0.13, 0.36, 1.65, -4.8, 0.14);
    } else if (staghornRecs.length < 220 && rng() < 0.20) {
      placeReefProp(staghornRecs, x, z, 0.78, 1.55, 0.24, 0.22, 0.8, -4.2);
    } else if (tableCoralRecs.length < 165 && rng() < 0.16) {
      placeReefProp(tableCoralRecs, x, z, 0.78, 1.48, 0.24, 0.22, 0.9, -4.2);
    } else if (brainCoralRecs.length < 145 && rng() < 0.14) {
      placeReefProp(brainCoralRecs, x, z, 0.78, 1.50, 0.20, 0.26, 0.9, -4.5);
    }
  }

  // 5. Animated Manta Rays (15 gliding mantas)
  const mantaRecs: InstanceRecord[] = [
    [-1.0, 21.5, 4.0, 1.38, 21.0, 26.0, 3.0, 0.14, 0.45, 0.30, 0.1, 1.55],
    [7.0, 26.5, -4.0, 1.12, 19.0, 24.0, 2.6, 0.15, 1.15, 0.22, 0.4, 1.70],
    [-8.5, 31.0, 10.0, 1.45, 24.0, 22.0, 2.8, -0.12, 2.20, 0.18, 0.8, 1.42],
    [-11.0, 24.5, -52.0, 1.42, 21.0, 19.0, 2.6, 0.15, 0.25, 0.15, 0.2, 1.50],
    [-7.0, 29.0, -48.0, 1.15, 24.0, 20.0, 3.0, 0.13, 2.40, 0.26, 0.6, 1.66],
    [-16.0, 20.5, -45.0, 0.98, 18.0, 17.0, 2.0, -0.16, 4.10, 0.10, 0.9, 1.80],
    [22.0, 15.5, -8.0, 1.22, 15.0, 18.0, 2.2, 0.16, 0.85, 0.22, 0.3, 1.60],
    [28.0, 22.0, -14.0, 1.02, 17.0, 15.0, 2.4, -0.14, 3.55, 0.18, 0.7, 1.74],
    [4.5, 36.5, -4.0, 1.32, 16.0, 18.0, 1.8, 0.11, 3.35, 0.16, 0.5, 1.38],
    [9.0, 35.0, -22.0, 1.24, 20.0, 20.0, 2.0, 0.12, 4.60, 0.24, 0.85, 1.48],
    [-22.0, 18.5, -18.0, 1.30, 19.0, 22.0, 2.6, 0.14, 1.40, 0.30, 0.25, 1.56],
    [-16.0, 25.5, -28.0, 1.12, 22.0, 19.0, 2.8, -0.13, 3.10, 0.22, 0.65, 1.64],
    [0.0, 16.5, 26.0, 1.05, 17.0, 17.0, 2.2, 0.16, 5.10, 0.18, 0.45, 1.68],
    [14.0, 28.5, -34.0, 1.25, 21.0, 21.0, 2.4, 0.13, 2.80, 0.15, 0.75, 1.52],
    [-4.0, 34.0, -64.0, 1.38, 24.0, 19.0, 2.4, -0.12, 0.65, 0.22, 0.35, 1.45]
  ];

  // 6. Collision-Free Flowing Fish Schools (1,180 fish across 8 schools)
  const schools = [
    { cx: -5.5, cy: 11.5, cz: 14.0, rx: 8.5, rz: 7.2, va: 0.65, spd: 0.28, pal: 0.05, count: 165, spread: 2.3 },
    { cx: 17.5, cy: 11.5, cz: 7.5, rx: 5.2, rz: 5.4, va: 0.55, spd: -0.26, pal: 0.36, count: 145, spread: 1.8 },
    { cx: 5.0, cy: 10.2, cz: -38.5, rx: 4.4, rz: 3.8, va: 0.60, spd: 0.25, pal: 0.74, count: 155, spread: 1.7 },
    { cx: -5.5, cy: 18.0, cz: -31.5, rx: 6.0, rz: 5.8, va: 0.55, spd: -0.27, pal: 0.10, count: 150, spread: 1.8 },
    { cx: -1.8, cy: 0.8, cz: 4.2, rx: 3.8, rz: 3.6, va: 0.35, spd: 0.29, pal: 0.42, count: 135, spread: 1.5 },
    { cx: 2.5, cy: 36.5, cz: -1.0, rx: 8.5, rz: 8.5, va: 0.55, spd: 0.25, pal: 0.04, count: 155, spread: 2.1 },
    { cx: -6.5, cy: 17.5, cz: -14.0, rx: 5.8, rz: 6.5, va: 0.55, spd: -0.29, pal: 0.78, count: 140, spread: 1.8 },
    { cx: 2.5, cy: 13.8, cz: 21.0, rx: 4.0, rz: 4.4, va: 0.48, spd: 0.28, pal: 0.34, count: 135, spread: 1.6 }
  ] as const;

  const fishRecs: InstanceRecord[] = [];
  for (let si = 0; si < schools.length; si++) {
    const sc = schools[si];
    for (let i = 0; i < sc.count; i++) {
      const ribbonLag = (i / sc.count) * 2.15 + (rng() - 0.5) * 0.24;
      const radOff = (rng() - 0.5) * 2.0 * sc.spread;
      const vOff = (rng() - 0.5) * 1.15 * sc.spread;
      const fScale = lerp(0.52, 0.94, rng());
      const palJitter = clamp(sc.pal + (rng() - 0.5) * 0.12, 0, 1);
      fishRecs.push([
        sc.cx, sc.cy, sc.cz, fScale,
        sc.rx, sc.rz, sc.va, sc.spd,
        si * 0.9 + ribbonLag, radOff, vOff, palJitter
      ]);
    }
  }

  // 7. Rising Bubble Streams (2,200 bubbles)
  const bubbleVents: readonly [number, number][] = [
    [-9.5, 12.5], [-6.5, 10.5], [-11.5, 9.5], [-7.5, 14.5], [-3.0, 26.0], [4.5, 32.0], [-5.5, 36.0], [9.0, 22.0],
    [16.5, -5.5], [19.5, -8.5], [22.5, -10.5], [14.5, -2.5], [11.5, 2.5], [24.0, -6.5],
    [-10.5, -49.0], [-15.5, -55.0], [-5.5, -55.0], [-10.5, -61.0], [-3.0, -44.0], [-8.0, -39.0],
    [-3.5, -31.0], [-12.0, -22.0], [10.0, -24.0], [-1.5, 6.0], [3.5, -2.0], [-8.0, 2.0], [6.0, 10.0], [-2.0, 18.0]
  ];
  const bubbleRecs: InstanceRecord[] = [];
  for (let i = 0; i < 2200; i++) {
    const vent = bubbleVents[i % bubbleVents.length];
    const vx = vent[0] + (rng() - 0.5) * 3.4;
    const vz = vent[1] + (rng() - 0.5) * 3.4;
    const by = sampleTerrainHeight(vx, vz) + 0.35;
    const maxH = Math.max(12.0, WATER_Y - by - 0.6);
    const radius = lerp(0.042, 0.115, Math.pow(rng(), 2.0));
    const speed = lerp(1.5, 3.4, rng()) * (0.75 + radius * 2.5);
    bubbleRecs.push([vx, by, vz, radius, speed, maxH, rng(), lerp(0.32, 0.78, rng()), 0.0, rng(), 0, 0]);
  }

  // 8. Marine Snow & Sparkling Kelp Motes (6,600 particles)
  const moteRecs: InstanceRecord[] = [];
  for (let i = 0; i < 3600; i++) {
    const x = lerp(-85, 85, rng());
    const z = lerp(-95, 78, rng());
    const floorY = sampleTerrainHeight(x, z) + 0.5;
    const y = lerp(floorY, WATER_Y - 1.5, rng());
    const rad = lerp(0.032, 0.095, Math.pow(rng(), 1.5));
    moteRecs.push([x, y, z, rad, lerp(0.18, 0.52, rng()), lerp(0.8, 2.4, rng()), rng() * Math.PI * 2, 0, 1.0, rng(), 0, 0]);
  }
  for (let i = 0; i < 3000; i++) {
    const k = kelpAnchors[i % kelpAnchors.length];
    const ang = rng() * Math.PI * 2;
    const dist = 0.4 + Math.pow(rng(), 0.75) * 4.4;
    const x = k[0] + Math.cos(ang) * dist;
    const z = k[2] + Math.sin(ang) * dist;
    const y = Math.min(WATER_Y - 1.5, k[1] + lerp(1.8, k[3] * 0.98, rng()));
    const rad = lerp(0.045, 0.135, Math.pow(rng(), 1.5));
    moteRecs.push([x, y, z, rad, lerp(0.32, 0.88, rng()), lerp(0.5, 1.8, rng()), rng() * Math.PI * 2, rng() * Math.PI * 2, 2.0, rng(), 0, 0]);
  }

  const contactProps: ContactProp[] = [
    ...spongeRecs.map((r): ContactProp => ({ x: r[0], z: r[2], radius: r[3] * 1.55 })),
    ...tableCoralRecs.map((r): ContactProp => ({ x: r[0], z: r[2], radius: r[3] * 1.35 })),
    ...brainCoralRecs.map((r): ContactProp => ({ x: r[0], z: r[2], radius: r[3] * 1.25 })),
    ...staghornRecs.map((r): ContactProp => ({ x: r[0], z: r[2], radius: r[3] * 1.05 })),
    ...frondRecs.map((r): ContactProp => ({ x: r[0], z: r[2], radius: r[3] * 1.05 })),
    ...kelpAnchors.map((k): ContactProp => ({ x: k[0], z: k[2], radius: 1.75 }))
  ];

  const allParticles = bubbleRecs.concat(moteRecs);

  return {
    arches: packInstances(archRecs),
    archCount: archRecs.length,
    overhangs: packInstances(overhangRecs),
    overhangCount: overhangRecs.length,
    boulders0: packInstances(boulder0),
    boulder0Count: boulder0.length,
    boulders1: packInstances(boulder1),
    boulder1Count: boulder1.length,
    boulders2: packInstances(boulder2),
    boulder2Count: boulder2.length,
    kelp: packInstances(kelpRecs),
    kelpCount: kelpRecs.length,
    fronds: packInstances(frondRecs),
    frondCount: frondRecs.length,
    seaFans: packInstances(seaFanRecs),
    seaFanCount: seaFanRecs.length,
    magenta: packInstances(magentaRecs),
    magentaCount: magentaRecs.length,
    sponges: packInstances(spongeRecs),
    spongeCount: spongeRecs.length,
    staghorn: packInstances(staghornRecs),
    staghornCount: staghornRecs.length,
    tableCoral: packInstances(tableCoralRecs),
    tableCoralCount: tableCoralRecs.length,
    brainCoral: packInstances(brainCoralRecs),
    brainCoralCount: brainCoralRecs.length,
    mantas: packInstances(mantaRecs),
    mantaCount: mantaRecs.length,
    fish: packInstances(fishRecs),
    fishCount: fishRecs.length,
    particles: packInstances(allParticles),
    particleCount: allParticles.length,
    contactProps
  };
}
