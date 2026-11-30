import { describe, expect, it } from 'vitest';
import type { BufferGeometry } from 'three/webgpu';
import { evalClosedSpline } from '@/engine/math';
import {
  buildBarrelSpongeGeometry,
  buildBrainCoralGeometry,
  buildFishGeometry,
  buildIridescentFrondsGeometry,
  buildKelpColumnGeometry,
  buildMagentaGroundCoverGeometry,
  buildMantaRayGeometry,
  buildSeaFanGeometry,
  buildStaghornCoralGeometry,
  buildTableCoralGeometry
} from '@/engine/meshesLife';
import {
  buildFloatingBoulderGeometry,
  buildRockArchGeometry,
  buildRockOverhangGeometry,
  buildShipwreckGeometry,
  buildTerrainGeometry,
  buildWaterSurfaceGeometry,
  buildWhaleFlukeGeometry
} from '@/engine/meshesWorld';
import { buildAllPlacements } from '@/engine/placement';
import {
  CAMERA_POSES,
  NAV_RADIUS,
  SHIP_ANCHOR,
  TOUR_POS_KNOTS,
  WATER_Y,
  WHALE_ANCHOR,
  clampCameraPos,
  sampleTerrainBiome,
  sampleTerrainHeight,
  sampleTerrainNormal
} from '@/engine/world';
import type { Vec3Tuple, Vec4Tuple } from '@/engine/types';

function assertValidGeometry(geom: BufferGeometry, minVertices = 12): void {
  const pos = geom.getAttribute('position');
  const norm = geom.getAttribute('normal');
  const uv = geom.getAttribute('uv');
  const attr = geom.getAttribute('aAttr');
  const index = geom.getIndex();

  expect(pos).toBeDefined();
  expect(norm).toBeDefined();
  expect(uv).toBeDefined();
  expect(attr).toBeDefined();
  expect(index).not.toBeNull();
  expect(pos.count).toBeGreaterThanOrEqual(minVertices);
  expect(norm.count).toBe(pos.count);
  expect(uv.count).toBe(pos.count);
  expect(attr.count).toBe(pos.count);

  const posArr = pos.array;
  let badPos = 0;
  for (let i = 0; i < posArr.length; i++) {
    if (!Number.isFinite(posArr[i])) badPos++;
  }
  expect(badPos).toBe(0);

  const idxArr = index?.array ?? [];
  expect(idxArr.length % 3).toBe(0);
  expect(idxArr.length).toBeGreaterThan(0);
  let badIdx = 0;
  for (let i = 0; i < idxArr.length; i++) {
    const v = idxArr[i] ?? -1;
    if (v < 0 || v >= pos.count) badIdx++;
  }
  expect(badIdx).toBe(0);
  geom.dispose();
}

describe('Procedural underwater world invariants', () => {
  it('samples finite terrain heights, unit normals and normalized biome weights', () => {
    const normal: Vec3Tuple = [0, 1, 0];
    const biome: Vec4Tuple = [0, 0, 0, 0];
    for (let x = -120; x <= 120; x += 40) {
      for (let z = -120; z <= 120; z += 40) {
        const h = sampleTerrainHeight(x, z);
        expect(Number.isFinite(h)).toBe(true);
        expect(h).toBeLessThan(WATER_Y - 5.0);

        sampleTerrainNormal(normal, x, z);
        const len = Math.hypot(normal[0], normal[1], normal[2]);
        expect(len).toBeCloseTo(1.0, 4);
        expect(normal[1]).toBeGreaterThan(0);

        sampleTerrainBiome(biome, x, z, h, normal[1]);
        const sum = biome[0] + biome[1] + biome[2] + biome[3];
        expect(sum).toBeCloseTo(1.0, 2);
      }
    }
  });

  it('grounds the shipwreck hull in a sand berm and flattens the whale sanctuary basin', () => {
    const hullCenterH = sampleTerrainHeight(SHIP_ANCHOR.x, SHIP_ANCHOR.z);
    expect(hullCenterH).toBeGreaterThan(-10.5);
    expect(hullCenterH).toBeLessThan(-7.5);

    const whaleCenterH = sampleTerrainHeight(WHALE_ANCHOR.x, WHALE_ANCHOR.z);
    expect(whaleCenterH).toBeCloseTo(WHALE_ANCHOR.y, 1);
  });

  it('keeps all 6 camera poses and tour spline inside safe underwater bounds', () => {
    for (const pose of CAMERA_POSES) {
      const floorH = sampleTerrainHeight(pose.pos[0], pose.pos[2]);
      expect(pose.pos[1]).toBeGreaterThan(floorH + 1.5);
      expect(pose.pos[1]).toBeLessThan(WATER_Y - 2.0);
      expect(Math.hypot(pose.pos[0], pose.pos[2])).toBeLessThan(NAV_RADIUS);
    }

    const out = new Float32Array(3);
    for (let i = 0; i < 60; i++) {
      evalClosedSpline(out, TOUR_POS_KNOTS, i / 60);
      const x = out[0] ?? 0;
      const y = out[1] ?? 0;
      const z = out[2] ?? 0;
      const floorH = sampleTerrainHeight(x, z);
      expect(y).toBeGreaterThan(floorH + 1.0);
      expect(y).toBeLessThan(WATER_Y - 1.5);
    }
  });

  it('clamps free-fly camera safely above seafloor, below surface and inside world radius', () => {
    const p: Vec3Tuple = [500, -100, 500];
    clampCameraPos(p);
    expect(Math.hypot(p[0], p[2])).toBeLessThanOrEqual(NAV_RADIUS + 0.001);
    expect(p[1]).toBeGreaterThanOrEqual(sampleTerrainHeight(p[0], p[2]) + 1.8 - 0.001);

    const high: Vec3Tuple = [0, 120, 0];
    clampCameraPos(high);
    expect(high[1]).toBeLessThanOrEqual(WATER_Y - 1.6 + 0.001);
  });

  it('places reef life without cliff-perched barrel sponges or ship-hull clipping', () => {
    const placements = buildAllPlacements();
    expect(placements.archCount).toBe(6);
    expect(placements.overhangCount).toBe(8);
    expect(placements.kelpCount).toBeGreaterThan(150);
    expect(placements.spongeCount).toBeGreaterThanOrEqual(30);
    expect(placements.mantaCount).toBe(15);
    expect(placements.fishCount).toBeGreaterThan(900);
    expect(placements.particleCount).toBeGreaterThan(5000);

    // Every barrel sponge must sit on gentle reef floor (slope <= 0.145)
    const normal: Vec3Tuple = [0, 1, 0];
    for (let i = 0; i < placements.spongeCount; i++) {
      const x = placements.sponges[i * 12] ?? 0;
      const z = placements.sponges[i * 12 + 2] ?? 0;
      sampleTerrainNormal(normal, x, z);
      expect(1 - normal[1]).toBeLessThanOrEqual(0.15);
    }

    // No kelp stalk inside the immediate shipwreck deck/hull envelope
    const cosY = Math.cos(SHIP_ANCHOR.yaw);
    const sinY = Math.sin(SHIP_ANCHOR.yaw);
    for (let i = 0; i < placements.kelpCount; i++) {
      const dx = (placements.kelp[i * 12] ?? 0) - SHIP_ANCHOR.x;
      const dz = (placements.kelp[i * 12 + 2] ?? 0) - SHIP_ANCHOR.z;
      const lx = dx * cosY - dz * sinY;
      const lz = dx * sinY + dz * cosY;
      const insideHull = Math.abs(lx) < 5.5 && Math.abs(lz - 0.5) < 14.5;
      expect(insideHull).toBe(false);
    }
  });
});

describe('Procedural geometry builders', () => {
  it('generates valid world, landmark and marine life BufferGeometries', () => {
    const placements = buildAllPlacements();
    assertValidGeometry(buildTerrainGeometry(placements.contactProps), 1000);
    assertValidGeometry(buildRockArchGeometry(), 500);
    assertValidGeometry(buildRockOverhangGeometry(), 500);
    assertValidGeometry(buildFloatingBoulderGeometry(0), 200);
    assertValidGeometry(buildFloatingBoulderGeometry(1), 200);
    assertValidGeometry(buildFloatingBoulderGeometry(2), 200);
    assertValidGeometry(buildShipwreckGeometry(), 1000);
    assertValidGeometry(buildWhaleFlukeGeometry(), 1000);
    assertValidGeometry(buildWaterSurfaceGeometry(), 1000);

    assertValidGeometry(buildKelpColumnGeometry(), 300);
    assertValidGeometry(buildIridescentFrondsGeometry(), 300);
    assertValidGeometry(buildSeaFanGeometry(), 100);
    assertValidGeometry(buildMagentaGroundCoverGeometry(), 100);
    assertValidGeometry(buildBarrelSpongeGeometry(), 300);
    assertValidGeometry(buildStaghornCoralGeometry(), 200);
    assertValidGeometry(buildTableCoralGeometry(), 150);
    assertValidGeometry(buildBrainCoralGeometry(), 500);
    assertValidGeometry(buildMantaRayGeometry(), 300);
    assertValidGeometry(buildFishGeometry(), 100);
  });
});
