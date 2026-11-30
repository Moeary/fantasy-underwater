import type * as THREE from 'three/webgpu';
import { clamp, crag3, fbm3, lerp, mulberry32, noise3, smoothstep } from './math';
import { MeshBuilder, type TubePoint } from './meshBuilder';
import type { ContactProp, Vec3Tuple, Vec4Tuple } from './types';
import { sampleTerrainBiome, sampleTerrainHeight, sampleTerrainNormal, WATER_Y, WORLD_HALF } from './world';

function makeIcosphere(subdiv = 3): { verts: Vec3Tuple[]; tris: [number, number, number][] } {
  const phi = (1 + Math.sqrt(5)) * 0.5;
  const raw: Vec3Tuple[] = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]
  ];
  const verts: Vec3Tuple[] = raw.map((p) => {
    const l = Math.hypot(p[0], p[1], p[2]);
    return [p[0] / l, p[1] / l, p[2] / l];
  });
  let tris: [number, number, number][] = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
  ];
  const midCache = new Map<string, number>();
  const getMid = (a: number, b: number): number => {
    const key = a < b ? `${a}_${b}` : `${b}_${a}`;
    const cached = midCache.get(key);
    if (cached !== undefined) return cached;
    const va = verts[a];
    const vb = verts[b];
    const mx = va[0] + vb[0];
    const my = va[1] + vb[1];
    const mz = va[2] + vb[2];
    const l = Math.hypot(mx, my, mz) || 1;
    const id = verts.length;
    verts.push([mx / l, my / l, mz / l]);
    midCache.set(key, id);
    return id;
  };
  for (let iter = 0; iter < subdiv; iter++) {
    const next: [number, number, number][] = [];
    midCache.clear();
    for (const [a, b, c] of tris) {
      const ab = getMid(a, b);
      const bc = getMid(b, c);
      const ca = getMid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }
  return { verts, tris };
}

/** 1. Centrally-clustered 320x320 canyon terrain with baked omnidirectional contact AO */
export function buildTerrainGeometry(contactProps: readonly ContactProp[] = []): THREE.BufferGeometry {
  const N = 320;
  const mb = new MeshBuilder();
  const norm: Vec3Tuple = [0, 1, 0];
  const bio: Vec4Tuple = [0, 0, 0, 0];

  const mapCoord = (t01: number): number => {
    const u = t01 * 2 - 1;
    return Math.sign(u) * (Math.abs(u) * 0.52 + Math.pow(Math.abs(u), 2.4) * 0.48) * WORLD_HALF;
  };

  const cellSize = 12.0;
  const grid = new Map<number, ContactProp[]>();
  for (let i = 0; i < contactProps.length; i++) {
    const p = contactProps[i];
    const gx = Math.floor(p.x / cellSize);
    const gz = Math.floor(p.z / cellSize);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const key = (gx + dx + 512) * 1024 + (gz + dz + 512);
        let arr = grid.get(key);
        if (!arr) {
          arr = [];
          grid.set(key, arr);
        }
        arr.push(p);
      }
    }
  }

  for (let iz = 0; iz <= N; iz++) {
    const z = mapCoord(iz / N);
    const gz = Math.floor(z / cellSize);
    for (let ix = 0; ix <= N; ix++) {
      const x = mapCoord(ix / N);
      const y = sampleTerrainHeight(x, z);
      sampleTerrainNormal(norm, x, z);
      sampleTerrainBiome(bio, x, z, y, norm[1]);

      const avgNear = 0.25 * (
        sampleTerrainHeight(x + 3.5, z) + sampleTerrainHeight(x - 3.5, z) +
        sampleTerrainHeight(x, z + 3.5) + sampleTerrainHeight(x, z - 3.5)
      );
      const avgFar = 0.25 * (
        sampleTerrainHeight(x + 11.0, z) + sampleTerrainHeight(x - 11.0, z) +
        sampleTerrainHeight(x, z + 11.0) + sampleTerrainHeight(x, z - 11.0)
      );
      let ao = clamp(1.0 - Math.max(0, avgNear - y) * 0.14 - Math.max(0, avgFar - y) * 0.05, 0.22, 1.0);
      const gx = Math.floor(x / cellSize);
      const bucket = grid.get((gx + 512) * 1024 + (gz + 512));
      if (bucket) {
        for (let k = 0; k < bucket.length; k++) {
          const pr = bucket[k];
          const d = Math.hypot(x - pr.x, z - pr.z);
          if (d < pr.radius * 1.55) {
            ao *= lerp(0.16, 1.0, smoothstep(pr.radius * 0.30, pr.radius * 1.55, d));
          }
        }
      }
      const micro = noise3(x * 0.13, y * 0.13, z * 0.13);
      mb.addVert(x, y, z, norm[0], norm[1], norm[2], ao, micro, bio[0], bio[1], bio[2], bio[3]);
    }
  }

  const stride = N + 1;
  for (let iz = 0; iz < N; iz++) {
    for (let ix = 0; ix < N; ix++) {
      const a = iz * stride + ix;
      mb.addQuad(a, a + stride, a + stride + 1, a + 1);
    }
  }
  return mb.toBufferGeometry();
}

/** 2. Seam-welded 96x32 eroded geological rock arch */
export function buildRockArchGeometry(): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const rings = 96;
  const segs = 32;

  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const u = t * 2 - 1;
    const x = u * 0.52;
    const archCurve = Math.pow(Math.max(0, 1 - u * u), 0.72);
    const y = -0.36 + archCurve * 1.36;
    const z = Math.sin(u * Math.PI) * 0.04;

    const du = 0.015;
    const u1 = clamp(u - du, -1, 1);
    const u2 = clamp(u + du, -1, 1);
    const y1 = -0.36 + Math.pow(Math.max(0, 1 - u1 * u1), 0.72) * 1.36;
    const y2 = -0.36 + Math.pow(Math.max(0, 1 - u2 * u2), 0.72) * 1.36;
    let tx = (u2 - u1) * 0.52;
    let ty = y2 - y1;
    const tl = Math.hypot(tx, ty) || 1;
    tx /= tl;
    ty /= tl;
    const nx = -ty;
    const ny = tx;

    const thickMult = lerp(1.0, 2.25, Math.pow(Math.abs(u), 1.8));
    const widthMult = lerp(1.12, 2.40, Math.pow(Math.abs(u), 1.7));

    for (let s = 0; s < segs; s++) {
      const sv = s / segs;
      const ang = sv * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);

      const b1 = fbm3(x * 4.2 + ca * 1.2, y * 3.8 + sa * 1.2, sa * 1.6 + 3.1, 3);
      const c1 = crag3(x * 3.6 + ca * 1.0, y * 3.2 + sa * 1.0, sa * 1.4 - 1.7);
      const strata = Math.sin(y * 14.0 + b1 * 3.2) * 0.012;
      const topFlat = ny * ca > 0.35 ? 0.86 : 1.0;
      const cragShape = 0.78 + b1 * 0.28 + c1 * 0.22 + (ny * ca < -0.25 ? c1 * 0.12 : 0);

      const rInPlane = 0.080 * thickMult * topFlat * cragShape + strata;
      const rZ = 0.72 * widthMult * (0.80 + b1 * 0.26 + c1 * 0.18);

      const px = x + nx * ca * rInPlane;
      const py = y + ny * ca * rInPlane;
      const pz = z + sa * rZ;

      const ao = clamp(0.32 + 0.68 * smoothstep(-0.65, 0.75, ny * ca) * (0.68 + 0.32 * c1), 0.24, 1.0);
      const mossMask = smoothstep(0.35, 0.82, ny * ca) * smoothstep(-0.05, 0.55, y);
      mb.addVert(px, py, pz, nx * ca, ny * ca, sa, sv, t * 4, ao, 0.0, 0.0, mossMask);
    }
  }

  for (let i = 0; i < rings; i++) {
    const r0 = i * segs;
    const r1 = (i + 1) * segs;
    for (let s = 0; s < segs; s++) {
      const sn = (s + 1) % segs;
      mb.addQuad(r0 + s, r0 + sn, r1 + sn, r1 + s);
    }
  }
  mb.computeNormals();
  return mb.toBufferGeometry();
}

/** 3. Seam-welded 56x32 eroded cantilevered overhang */
export function buildRockOverhangGeometry(): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const rings = 56;
  const segs = 32;

  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const x = lerp(-0.55, 0.84, t);
    const cy = Math.sin(t * Math.PI * 0.85) * 0.14 - t * t * 0.12;
    const rx = lerp(1.05, 0.16, Math.pow(t, 1.35));
    const rz = lerp(1.08, 0.30, Math.pow(t, 1.25));

    for (let s = 0; s < segs; s++) {
      const sv = s / segs;
      const ang = sv * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);

      const b1 = fbm3(x * 3.0 + 4.1, ca * 2.0 + 1.2, sa * 2.2 - 2.3, 3);
      const c1 = crag3(x * 2.6 - 1.5, ca * 1.8, sa * 1.8 + 0.9);
      let dy = ca * rx * (ca > 0 ? 0.52 : 0.94);
      if (ca < -0.15) dy -= (1 - t) * 0.16 * c1;
      const dz = sa * rz * (0.78 + b1 * 0.26 + c1 * 0.20);
      const strata = Math.sin((dy * 7.5 + b1 * 2.4) * Math.PI) * 0.045;

      const px = x + strata;
      const py = cy + dy * (0.80 + b1 * 0.24 + c1 * 0.18);
      const pz = dz;
      const ao = clamp(0.28 + 0.72 * smoothstep(-0.7, 0.7, ca), 0.22, 1.0);
      mb.addVert(px, py, pz, 0, ca, sa, sv, t * 2, ao, 0.0, 0.0, smoothstep(0.3, 0.78, ca));
    }
  }

  for (let i = 0; i < rings; i++) {
    const r0 = i * segs;
    const r1 = (i + 1) * segs;
    for (let s = 0; s < segs; s++) {
      const sn = (s + 1) % segs;
      mb.addQuad(r0 + s, r0 + sn, r1 + sn, r1 + s);
    }
  }
  const tipStart = rings * segs;
  const tipC = mb.addVert(0.86, -0.02, 0, 1, 0, 0, 0.5, 2, 0.72, 0, 0, 0.2);
  for (let s = 0; s < segs; s++) mb.addTri(tipC, tipStart + s, tipStart + ((s + 1) % segs));
  mb.computeNormals();
  return mb.toBufferGeometry();
}

/** 4. Sculpted asymmetrical floating boulder variants + asymmetric orbiting rock chips + crystal cleft */
export function buildFloatingBoulderGeometry(seed = 11, variant: 0 | 1 | 2 = 0): THREE.BufferGeometry {
  const { verts, tris } = makeIcosphere(3);
  const mb = new MeshBuilder();
  const ox = seed * 3.7;
  const oy = seed * 5.1;
  const oz = seed * 2.3;

  for (let i = 0; i < verts.length; i++) {
    const [dx, dy, dz] = verts[i];
    const c1 = crag3(dx * 2.4 + ox, dy * 2.4 + oy, dz * 2.4 + oz);
    const n2 = fbm3(dx * 4.5 - oy, dy * 4.5 + oz, dz * 4.5 + ox, 3);

    let sx: number;
    let sy: number;
    let sz: number;
    let skewX = 0;
    let skewZ = 0;
    let lowerTaper = 1.0;
    let topFlat = 1.0;

    if (variant === 0) {
      sx = 0.88;
      sy = 1.52;
      sz = 0.96;
      skewX = dy * 0.28;
      skewZ = -dy * 0.16;
      lowerTaper = dy < 0 ? lerp(1.0, 0.55, Math.pow(-dy, 1.3)) : lerp(1.0, 0.72, Math.pow(dy, 1.4));
    } else if (variant === 1) {
      sx = 1.42;
      sy = 0.95;
      sz = 1.15;
      skewX = -dy * 0.22;
      topFlat = dy > 0.22 ? lerp(1.0, 0.62, smoothstep(0.22, 0.92, dy)) : 1.0;
      lowerTaper = dy < 0 ? lerp(1.0, 0.48, Math.pow(-dy, 1.15)) : 1.0;
    } else {
      sx = 1.16;
      sy = 1.26;
      sz = 0.88;
      skewZ = dy * 0.34;
      lowerTaper = dy < 0 ? lerp(1.0, 0.42, Math.pow(-dy, 1.4)) : 1.0;
    }

    const cleavage = Math.abs(dx * 0.62 + dy * 0.45 - dz * 0.64);
    const facet = 1.0 - smoothstep(0.55, 0.92, cleavage) * 0.24;
    const strata = Math.sin(dy * 9.5 + c1 * 4.0) * 0.075;
    const crag = (0.68 + c1 * 0.52 + (n2 - 0.5) * 0.18 + strata) * facet;

    const px = dx * sx * lowerTaper * crag + skewX;
    const py = dy * sy * topFlat * crag;
    const pz = dz * sz * lowerTaper * crag + skewZ;

    const ao = clamp(0.32 + 0.68 * smoothstep(-0.85, 0.65, dy), 0.24, 1.0);
    const u = Math.atan2(dz, dx) / (Math.PI * 2) + 0.5;
    const v = dy * 0.5 + 0.5;
    mb.addVert(px, py, pz, dx, dy, dz, u, v, ao, 0.0, 0, smoothstep(0.35, 0.78, dy));
  }
  for (const [a, b, c] of tris) mb.addTri(a, b, c);
  mb.computeNormals();

  const rng = mulberry32(seed * 97 + variant * 41 + 19);
  const { verts: sv, tris: st } = makeIcosphere(1);
  const satConfigs: readonly [number, number, number, number, number, number][] = [
    [0.5 + variant * 1.1, 1.28, -0.68, 0.24, 1.35, 0.65],
    [2.6 + variant * 0.9, 1.68, 0.34, 0.13, 0.85, 1.25],
    [4.2 + variant * 1.4, 1.15, -0.95, 0.11, 1.15, 0.72]
  ];
  for (let k = 0; k < satConfigs.length; k++) {
    const [ang, dist, cy, sc, ex, ey] = satConfigs[k];
    const cx = Math.cos(ang) * dist;
    const cz = Math.sin(ang) * dist;
    const vBase = mb.v.length / 12;
    const iBase = mb.idx.length;
    for (let i = 0; i < sv.length; i++) {
      const [dx, dy, dz] = sv[i];
      const r = 0.65 + crag3(dx * 2.5 + k * 7, dy * 2.5, dz * 2.5) * 0.62;
      mb.addVert(cx + dx * sc * r * ex, cy + dy * sc * r * ey, cz + dz * sc * r, dx, dy, dz, 0.5, 0.5, 0.68, 0.0, 0, 0.2);
    }
    for (const [a, b, c] of st) mb.addTri(vBase + a, vBase + b, vBase + c);
    mb.computeNormals(vBase, iBase);
  }

  for (let k = 0; k < 3; k++) {
    const ang = (k / 3) * Math.PI * 2 + rng() * 0.8;
    const r = 0.14 + rng() * 0.18;
    const bx = Math.cos(ang) * r;
    const bz = Math.sin(ang) * r;
    const len = 0.36 + rng() * 0.32;
    const pts: TubePoint[] = [
      [bx, -0.62, bz, 0.085],
      [bx * 1.15, -0.62 - len * 0.6, bz * 1.15, 0.062],
      [bx * 1.25, -0.62 - len, bz * 1.25, 0.01]
    ];
    mb.addTube(pts, 5, { matId: 0.95, aoBase: 1.0, glowMask: 1.0, capEnd: true });
  }

  return mb.toBufferGeometry();
}

/** 5. Hero Set Piece 1: Weathered Sunken Galleon Ship Hull */
export function buildShipwreckGeometry(): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const nZ = 44;
  const nU = 24;

  function hullPoint(tz: number, u: number, side: number): [number, number, number, number, number, number] {
    const z = lerp(-13.0, 15.0, tz);
    const bowTaper = smoothstep(1.0, 0.56, tz);
    const sternTaper = lerp(0.72, 1.0, smoothstep(0.0, 0.28, tz));
    const maxBeam = 4.35 * Math.pow(bowTaper, 0.82) * sternTaper;
    const sheer = 2.65
      + 3.05 * Math.pow(Math.max(0, 1 - tz * 2.4), 1.8)
      + 1.65 * Math.pow(Math.max(0, (tz - 0.55) / 0.45), 1.8);
    const keelY = -2.2 + 1.45 * Math.pow(Math.max(0, (tz - 0.72) / 0.28), 2.0)
      + 0.55 * Math.pow(Math.max(0, 1 - tz * 5.0), 1.6);
    const bilgeX = Math.sin(u * Math.PI * 0.62) / Math.sin(Math.PI * 0.62);
    const tumblehome = 1.0 - 0.14 * smoothstep(0.65, 1.0, u);
    const x = side * maxBeam * bilgeX * tumblehome;
    const y = lerp(keelY, sheer, Math.pow(u, 1.15));
    const strake = Math.sin(u * Math.PI * 18.0) * 0.045;
    return [x + side * strake, y, z, sheer, keelY, maxBeam];
  }

  for (const side of [-1, 1]) {
    for (const layer of [0, 1]) {
      const vStart = mb.v.length / 12;
      const iStart = mb.idx.length;
      const offset = layer === 0 ? 0 : -0.26;
      const matId = layer === 0 ? 0.0 : 0.36;

      for (let iz = 0; iz <= nZ; iz++) {
        const tz = iz / nZ;
        for (let iu = 0; iu <= nU; iu++) {
          const u = iu / nU;
          const [hx, hy, hz] = hullPoint(tz, u, side);
          const warp = (noise3(hx * 0.4, hy * 0.4, hz * 0.3) - 0.5) * 0.12;
          const px = hx + side * offset + warp * 0.45;
          const py = hy + warp * 0.30;
          const pz = hz;
          const ao = layer === 0 ? clamp(0.32 + u * 0.68, 0.25, 1.0) : clamp(0.14 + u * 0.34, 0.12, 0.52);
          const crust = smoothstep(0.55, 0.85, noise3(px * 0.35, py * 0.35, pz * 0.35)) * (1 - layer);
          mb.addVert(px, py, pz, side, 0.2, 0, tz * 6.0, u * 3.0, ao, matId, 0, crust);
        }
      }

      const stride = nU + 1;
      for (let iz = 0; iz < nZ; iz++) {
        for (let iu = 0; iu < nU; iu++) {
          const a = vStart + iz * stride + iu;
          const flip = (side < 0) !== (layer === 1);
          if (flip) mb.addQuad(a, a + stride, a + stride + 1, a + 1);
          else mb.addQuad(a, a + 1, a + stride + 1, a + stride);
        }
      }
      mb.computeNormals(vStart, iStart);
    }
  }

  // Deep shadowed cargo hold floor & crates/barrels
  for (let iz = 0; iz < 18; iz++) {
    const tz = lerp(0.10, 0.84, iz / 17);
    const [rx, , z, , ky] = hullPoint(tz, 0.36, 1);
    mb.addBox(0, ky + 0.55, z, rx * 1.32, 0.40, 1.35, 0, 0, 0, 0.38, 0.12);
  }
  mb.addTube([[-1.1, -0.4, 1.0, 0.58], [-1.1, 0.6, 1.0, 0.65], [-1.1, 1.4, 1.0, 0.55]], 10, { matId: 0.14, aoBase: 0.28, capEnd: true });
  mb.addTube([[0.9, -0.5, -1.5, 0.54], [0.9, 0.4, -1.5, 0.60], [0.9, 1.2, -1.5, 0.50]], 10, { matId: 0.14, aoBase: 0.26, capEnd: true });
  mb.addBox(0.7, 0.2, 2.5, 1.2, 1.0, 1.2, 0.14, 0.4, -0.10, 0.22, 0.30);
  mb.addBox(-0.6, 0.1, -0.8, 1.4, 0.9, 1.1, -0.10, -0.35, 0.12, 0.22, 0.28);
  mb.addBox(-0.2, 1.1, 1.2, 0.24, 0.24, 5.2, 0.18, 0.22, -0.14, 0.10, 0.34);

  // Keel, stempost & bowsprit
  const keelPts: TubePoint[] = [];
  for (let i = 0; i <= 20; i++) {
    const tz = i / 20;
    const [, , z, , ky] = hullPoint(tz, 0, 1);
    keelPts.push([0, ky - 0.22, z, 0.34]);
  }
  keelPts.push([0, 0.5, 15.6, 0.32], [0, 2.8, 16.5, 0.28], [0, 4.6, 17.2, 0.24]);
  mb.addTube(keelPts, 8, { matId: 0.05, aoBase: 0.52 });

  mb.addTube([
    [0, 3.2, 13.0, 0.30], [0, 4.6, 17.2, 0.26], [0, 6.2, 21.8, 0.20], [0, 7.6, 25.6, 0.12]
  ], 8, { matId: 0.12, aoBase: 0.88 });
  mb.addTube([[-3.5, 5.2, 20.6, 0.08], [0, 5.9, 21.2, 0.13], [3.6, 6.6, 21.7, 0.08]], 7, { matId: 0.12, aoBase: 0.90 });

  // 14 Inset oak frame ribs & solid gunwale caprails
  for (let r = 0; r < 14; r++) {
    const tz = lerp(0.14, 0.84, r / 13);
    for (const side of [-1, 1]) {
      const ribPts: TubePoint[] = [];
      const isSnapped = side < 0 && r >= 6 && r <= 8 && r % 2 === 0;
      const uMax = isSnapped ? 0.58 : 0.94;
      for (let s = 0; s <= 10; s++) {
        const u = (s / 10) * uMax;
        const [hx, hy, hz] = hullPoint(tz, u, side);
        ribPts.push([hx - side * 0.44, hy, hz, lerp(0.17, 0.11, u)]);
      }
      mb.addTube(ribPts, 6, { matId: 0.24, aoBase: (v) => clamp(0.28 + v * 0.55, 0.24, 0.85), capEnd: true });
    }
  }
  for (const side of [-1, 1]) {
    const railPts: TubePoint[] = [];
    for (let i = 0; i <= 24; i++) {
      const tz = i / 24;
      const [hx, hy, hz] = hullPoint(tz, 1.0, side);
      railPts.push([hx - side * 0.14, hy + 0.08, hz, 0.22]);
    }
    mb.addTube(railPts, 6, { matId: 0.06, aoBase: 0.82 });
  }

  // Quarterdeck planks + structural stern-castle bulkhead wall + broken midship deck
  const rng = mulberry32(8842);
  for (let p = -4; p <= 4; p++) {
    const px = p * 0.72;
    const tilt = (rng() - 0.5) * 0.05;
    const sag = (rng() - 0.5) * 0.08;
    mb.addBox(px, 4.35 + sag, -8.8, 0.66, 0.18, 7.6, -0.10 + tilt, 0, (rng() - 0.5) * 0.04, 0.22, 0.72);
  }
  mb.addBox(-2.15, 3.05, -5.15, 2.35, 2.30, 0.28, 0, 0, 0, 0.06, 0.52);
  mb.addBox(2.15, 3.05, -5.15, 2.35, 2.30, 0.28, 0, 0, 0, 0.06, 0.52);
  mb.addBox(0.0, 3.82, -5.15, 2.10, 0.78, 0.30, 0, 0, 0, 0.06, 0.50);
  mb.addBox(0.0, 2.85, -5.45, 2.00, 1.95, 0.16, 0, 0, 0, 0.38, 0.16);
  for (const sx of [-3.15, -1.02, 1.02, 3.15]) {
    mb.addBox(sx, 3.12, -5.02, 0.22, 2.45, 0.24, 0, 0, 0, 0.14, 0.62);
  }
  mb.addBox(0, 4.02, -5.00, 6.6, 0.26, 0.32, 0, 0, 0, 0.12, 0.66);

  for (let iz = 0; iz < 6; iz++) {
    const tz = lerp(0.70, 0.90, iz / 5);
    const [rx, , z] = hullPoint(tz, 0.74, 1);
    const deckY = 2.22 + Math.max(0, tz - 0.65) * 1.35;
    mb.addBox(0, deckY, z, rx * 1.48, 0.22, 1.25, 0, 0, 0, 0.22, 0.76);
  }
  for (let p = -4; p <= 4; p++) {
    const px = p * 0.80;
    const isBreachPlank = p >= -2 && p <= 2;
    if (!isBreachPlank) {
      mb.addBox(px, 2.18, 0.4, 0.74, 0.18, 11.4, 0, 0, 0, 0.22, 0.74);
    } else {
      const gapHalf = lerp(1.8, 3.3, rng());
      const fLen = Math.max(1.8, 5.4 - gapHalf);
      const rLen = Math.max(1.8, 5.4 - gapHalf);
      const sagF = lerp(0.10, 0.30, rng());
      const sagR = lerp(0.10, 0.28, rng());
      mb.addBox(px, 2.18 - sagF * 0.65, 6.2 - fLen * 0.5, 0.72, 0.16, fLen, -sagF, (rng() - 0.5) * 0.05, 0, 0.22, 0.66);
      mb.addBox(px, 2.18 - sagR * 0.65, -5.2 + rLen * 0.5, 0.72, 0.16, rLen, sagR, (rng() - 0.5) * 0.05, 0, 0.22, 0.66);
    }
  }
  for (let bz = -3.8; bz <= 4.4; bz += 1.65) {
    const bw = bz > 2.0 ? 4.8 : 5.8;
    mb.addBox(0, 1.94, bz, bw, 0.24, 0.26, 0, 0, 0.02, 0.12, 0.38);
  }
  mb.addBox(0, -0.45, 0.0, 4.4, 0.9, 8.2, 0.04, 0, -0.06, 0.38, 0.18);

  // Stern transom, gallery & glowing lantern windows
  mb.addBox(0, 2.2, -13.05, 5.8, 6.2, 0.45, -0.14, 0, 0, 0.02, 0.70);
  mb.addBox(0, 5.45, -13.45, 6.3, 0.42, 0.95, 0, 0, 0, 0.48, 0.85);
  mb.addBox(0, 3.25, -13.35, 6.1, 0.34, 0.82, 0, 0, 0, 0.48, 0.80);
  for (let w = -2; w <= 2; w++) {
    mb.addBox(w * 1.05, 4.35, -13.32, 0.68, 1.15, 0.24, -0.14, 0, 0, 0.95, 1.0, 0.88);
    mb.addBox(w * 1.05 + 0.52, 4.35, -13.42, 0.14, 1.45, 0.26, -0.14, 0, 0, 0.48, 0.82);
  }
  mb.addBox(0, -0.6, -13.75, 0.35, 4.4, 1.85, 0, 0.26, 0, 0.06, 0.60);
  for (const side of [-1, 1]) {
    mb.addBox(side * 3.10, 5.75, -10.8, 0.18, 0.16, 4.0, 0.09, 0.02, 0.04 * side, 0.14, 0.80);
    for (let p = 0; p < 6; p++) {
      if (side > 0 && p === 4) continue;
      const hP = p === 5 ? 0.55 : lerp(0.82, 1.05, rng());
      mb.addBox(side * 3.10, 4.95 + hP * 0.45 + p * 0.03, -12.6 + p * 1.12, 0.14, hP, 0.14, (rng() - 0.5) * 0.16, 0, (rng() - 0.5) * 0.16, 0.14, 0.76);
    }
  }

  // Banded timber mainmast, wooden-stave crow's nest, yardarm & snapped foremast
  mb.addTube([
    [0, -1.6, 0.8, 0.48], [0.05, 4.5, 0.9, 0.45], [0.12, 10.5, 1.05, 0.41], [0.22, 14.8, 1.16, 0.36]
  ], 12, { matId: 0.08, aoBase: 0.78, capEnd: true });
  mb.addBox(0.36, 15.5, 1.24, 0.18, 1.55, 0.18, 0.06, 0.2, -0.08, 0.22, 0.84);
  mb.addBox(0.10, 15.3, 1.06, 0.22, 1.15, 0.16, -0.05, -0.4, 0.07, 0.12, 0.78);
  mb.addBox(0.24, 15.1, 1.32, 0.16, 0.85, 0.16, 0.08, 0.7, 0.04, 0.22, 0.82);
  for (const hy of [4.2, 8.0, 13.2]) {
    mb.addTube([[0.08, hy - 0.14, 0.96, 0.48], [0.08, hy + 0.14, 0.96, 0.48]], 12, { matId: 0.50, aoBase: 0.70, capEnd: false });
  }

  const cnX = 0.12;
  const cnY = 10.8;
  const cnZ = 1.05;
  const cnR = 1.32;
  for (let p = -3; p <= 3; p++) {
    const off = p * 0.36;
    const chord = Math.sqrt(Math.max(0.1, cnR * cnR - off * off)) * 2.0;
    mb.addBox(cnX + off, cnY, cnZ, 0.33, 0.22, chord, 0, 0, 0, 0.12, 0.65);
  }
  for (let s = 0; s < 16; s++) {
    const a = (s / 16) * Math.PI * 2;
    const sx = cnX + Math.cos(a) * (cnR * 1.02);
    const sz = cnZ + Math.sin(a) * (cnR * 1.02);
    const hVar = 1.08 + (s % 3 === 0 ? -0.10 : 0.04);
    mb.addBox(sx, cnY + hVar * 0.5, sz, 0.16, hVar, 0.44, 0, -a, -0.09, 0.06, 0.74);
  }
  for (const ry of [cnY + 0.26, cnY + 0.94]) {
    const hPts: TubePoint[] = [];
    for (let s = 0; s <= 16; s++) {
      const a = (s / 16) * Math.PI * 2;
      const rr = cnR * (ry > cnY + 0.5 ? 1.12 : 1.06);
      hPts.push([cnX + Math.cos(a) * rr, ry, cnZ + Math.sin(a) * rr, 0.09]);
    }
    mb.addTube(hPts, 6, { matId: 0.50, aoBase: 0.72 });
  }
  for (let k = 0; k < 4; k++) {
    const a = (k / 4) * Math.PI * 2 + 0.4;
    mb.addTube([
      [cnX + Math.cos(a) * 0.35, cnY - 1.35, cnZ + Math.sin(a) * 0.35, 0.13],
      [cnX + Math.cos(a) * (cnR * 0.92), cnY - 0.06, cnZ + Math.sin(a) * (cnR * 0.92), 0.11]
    ], 6, { matId: 0.08, aoBase: 0.58 });
  }

  mb.addTube([[-7.2, 6.8, 2.1, 0.11], [0.12, 9.6, 1.45, 0.22], [7.0, 12.2, 0.8, 0.11]], 8, { matId: 0.10, aoBase: 0.82 });

  mb.addTube([[0, -1.0, 8.6, 0.40], [-0.22, 4.2, 9.1, 0.37], [-0.52, 8.4, 9.55, 0.31]], 10, { matId: 0.08, aoBase: 0.78, capEnd: true });
  mb.addBox(-0.62, 9.05, 9.62, 0.16, 1.25, 0.16, -0.06, 0.3, 0.09, 0.22, 0.82);
  mb.addBox(-0.44, 8.85, 9.50, 0.18, 0.85, 0.15, 0.05, -0.5, -0.06, 0.12, 0.76);
  for (const hy of [3.5, 6.6]) {
    mb.addTube([[-0.22, hy - 0.12, 9.08, 0.41], [-0.22, hy + 0.12, 9.08, 0.41]], 10, { matId: 0.50, aoBase: 0.68, capEnd: false });
  }

  function addCatenaryRope(pA: Vec3Tuple, pB: Vec3Tuple, sag: number, rad = 0.054): void {
    const pts: TubePoint[] = [];
    const steps = 28;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const drop = 4 * t * (1 - t) * sag;
      pts.push([lerp(pA[0], pB[0], t), lerp(pA[1], pB[1], t) - drop, lerp(pA[2], pB[2], t), rad]);
    }
    mb.addTube(pts, 6, { matId: 0.72, aoBase: 0.65, swayScale: (v) => Math.sin(v * Math.PI) * 0.42 });
  }
  addCatenaryRope([0.18, 13.8, 1.14], [-0.52, 8.3, 9.55], 1.35, 0.056);
  addCatenaryRope([-0.50, 8.2, 9.55], [0, 5.8, 20.6], 1.65, 0.052);
  addCatenaryRope([0.12, 11.4, 1.05], [-3.1, 5.8, -11.5], 2.1, 0.050);
  addCatenaryRope([0.12, 11.4, 1.05], [3.1, 5.8, -11.5], 1.9, 0.050);
  addCatenaryRope([-5.8, 7.3, 1.95], [-3.5, 2.7, 1.2], 0.9, 0.046);
  addCatenaryRope([5.8, 11.7, 0.95], [3.5, 2.7, 1.2], 1.2, 0.046);

  // Forged-iron anchor hung beside starboard bow
  mb.addTube([[2.75, 1.25, 11.4, 0.13], [2.45, 2.85, 11.0, 0.14], [2.25, 4.15, 10.6, 0.12]], 8, { matId: 0.50, aoBase: 0.74 });
  mb.addTube([[1.45, 1.65, 12.2, 0.08], [2.75, 1.25, 11.4, 0.16], [3.65, 1.75, 10.2, 0.08]], 8, { matId: 0.50, aoBase: 0.74 });
  mb.addBox(2.35, 3.85, 10.7, 1.85, 0.22, 0.22, 0, 0.55, 0.18, 0.15, 0.78);

  return mb.toBufferGeometry();
}

/** 6. Hero Set Piece 2: Monumental Carved Stone Whale-Fluke Sculpture & Temple Sanctuary Plinth */
export function buildWhaleFlukeGeometry(): THREE.BufferGeometry {
  const mb = new MeshBuilder();

  const tiers = [
    { r: 12.4, y0: -2.2, y1: 0.75, segs: 48 },
    { r: 9.3, y0: 0.65, y1: 1.85, segs: 44 },
    { r: 6.2, y0: 1.75, y1: 2.85, segs: 40 }
  ];
  for (let ti = 0; ti < tiers.length; ti++) {
    const tr = tiers[ti];
    const vStart = mb.v.length / 12;
    const iStart = mb.idx.length;
    const rows = 4;
    for (let r = 0; r <= rows; r++) {
      const rv = r / rows;
      const y = lerp(tr.y0, tr.y1, rv);
      const radScale = r === rows ? 0.94 : r === 0 ? 1.04 : 1.0;
      for (let s = 0; s <= tr.segs; s++) {
        const u = s / tr.segs;
        const ang = u * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const chisel = (crag3(ca * 3.5 + ti, y * 1.4, sa * 3.5) - 0.5) * 0.28;
        const rad = tr.r * radScale + chisel;
        const ao = clamp(0.32 + rv * 0.64, 0.28, 1.0);
        mb.addVert(ca * rad, y + (r === rows ? chisel * 0.18 : 0), sa * rad, ca, 0.2, sa, u * 6, rv, ao, 0.45, 0, 0.0);
      }
    }
    const stride = tr.segs + 1;
    for (let r = 0; r < rows; r++) {
      for (let s = 0; s < tr.segs; s++) {
        const a = vStart + r * stride + s;
        mb.addQuad(a, a + stride, a + stride + 1, a + 1);
      }
    }
    const topRing = vStart + rows * stride;
    const cIdx = mb.addVert(0, tr.y1 + 0.08, 0, 0, 1, 0, 0.5, 0.5, 0.88, 0.0, 0, 0.0);
    for (let s = 0; s < tr.segs; s++) mb.addTri(cIdx, topRing + s + 1, topRing + s);
    mb.computeNormals(vStart, iStart);
  }

  const pillarAngles = [-2.52, -1.92, -1.32, 1.32, 1.92, 2.52];
  for (let i = 0; i < pillarAngles.length; i++) {
    const a = pillarAngles[i];
    const r = 10.6;
    const h = 4.6 + (i % 3) * 2.2;
    const tilt = (i % 2 === 0 ? 1 : -1) * 0.07;
    const bx = Math.cos(a) * r;
    const bz = Math.sin(a) * r;

    mb.addBox(bx, 0.55, bz, 2.35, 0.90, 2.35, 0, -a, 0, 0.0, 0.52);
    mb.addBox(bx, 1.15, bz, 1.96, 0.36, 1.96, 0, -a, 0, 0.0, 0.68);
    mb.addTube([[bx, 1.28, bz, 0.98], [bx, 1.48, bz, 1.04], [bx, 1.66, bz, 0.90]], 18, { matId: 0.0, aoBase: 0.70, capEnd: false });

    const vStart = mb.v.length / 12;
    const iStart = mb.idx.length;
    const rows = 14;
    const segs = 24;
    for (let k = 0; k <= rows; k++) {
      const tk = k / rows;
      const radBase = lerp(0.86, 0.66, tk);
      const drumNotch = 1.0 - 0.05 * Math.exp(-Math.pow((tk * 3.0 - Math.round(tk * 3.0)) * 18.0, 2.0));
      for (let s = 0; s <= segs; s++) {
        const ang = (s / segs) * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const flute = 1.0 - 0.105 * Math.pow(Math.max(0, Math.sin(ang * 6.0)), 1.4);
        const chip = tk > 0.68 ? (crag3(ca * 3.5 + i, tk * 4.5, sa * 3.5) - 0.5) * 0.28 * (tk - 0.68) * 3.2 : 0;
        const slopeTop = tk * (ca * 0.55 + sa * 0.35) * (i % 2 ? 0.55 : -0.45);
        const rad = radBase * flute * drumNotch + chip;
        const px = bx + Math.cos(a) * tilt * tk * h + ca * rad;
        const py = 1.55 + tk * h + slopeTop * smoothstep(0.65, 1.0, tk);
        const pz = bz + Math.sin(a) * tilt * tk * h + sa * rad;
        const ao = clamp(0.38 + tk * 0.56, 0.32, 1.0);
        mb.addVert(px, py, pz, ca, 0.1, sa, s / segs, tk * 3, ao, 0.0, 0, 0);
      }
    }
    const stride = segs + 1;
    for (let k = 0; k < rows; k++) {
      for (let s = 0; s < segs; s++) {
        const idxA = vStart + k * stride + s;
        mb.addQuad(idxA, idxA + stride, idxA + stride + 1, idxA + 1);
      }
    }
    const topR = vStart + rows * stride;
    const tc = mb.addVert(bx + Math.cos(a) * tilt * h, 1.55 + h + 0.06, bz + Math.sin(a) * tilt * h, 0, 1, 0, 0.5, 0.5, 0.85, 0, 0, 0);
    for (let s = 0; s < segs; s++) mb.addTri(tc, topR + s + 1, topR + s);
    mb.computeNormals(vStart, iStart);
  }

  // Seamless arching peduncle sweeping inside dorsal fluke core
  const pedStations = 42;
  const pedSegs = 40;
  const pVStart = mb.v.length / 12;
  const pIStart = mb.idx.length;
  for (let i = 0; i <= pedStations; i++) {
    const t = i / pedStations;
    const cy = lerp(1.0, 18.6, t);
    const cz = Math.sin(t * Math.PI * 0.88) * 1.95 - t * 2.10;
    const cx = Math.sin(t * Math.PI * 0.85) * 0.32;
    const baseTaper = Math.pow(1 - t, 0.68);
    const flukeBlend = smoothstep(0.62, 1.0, t);
    const rx = lerp(1.42, 3.15, baseTaper) * (1.0 - flukeBlend * 0.55) + flukeBlend * 2.65 * (1.0 - smoothstep(0.84, 1.0, t) * 0.85);
    const rz = lerp(1.20, 3.55, baseTaper) * (1.0 - smoothstep(0.65, 1.0, t) * 0.92);

    for (let s = 0; s < pedSegs; s++) {
      const u = s / pedSegs;
      const ang = u * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const keel = Math.pow(Math.abs(sa), 3.0) * 0.36 * (1 - t * 0.72);
      const stone = (crag3(ca * 2.4 + t * 3.0, cy * 0.32, sa * 2.4) - 0.5) * 0.12;
      const px = cx + ca * rx + stone * 0.40;
      const py = cy + stone * 0.20;
      const pz = cz + sa * (rz + keel) + stone * 0.40;
      const ao = clamp(0.38 + 0.62 * smoothstep(0.0, 0.35, t), 0.30, 1.0);
      mb.addVert(px, py, pz, ca, 0.1, sa, u * 2.0, t * 4.0, ao, 0.45, 0, 0.0);
    }
  }
  for (let i = 0; i < pedStations; i++) {
    const r0 = pVStart + i * pedSegs;
    const r1 = r0 + pedSegs;
    for (let s = 0; s < pedSegs; s++) {
      const sn = (s + 1) % pedSegs;
      mb.addQuad(r0 + s, r1 + s, r1 + sn, r0 + sn);
    }
  }
  mb.computeNormals(pVStart, pIStart);

  // Sleek anatomical crescent stone flukes (112x36)
  {
    const fVStart = mb.v.length / 12;
    const fIStart = mb.idx.length;
    const spanSteps = 112;
    const chordSegs = 36;
    for (let i = 0; i <= spanSteps; i++) {
      const sx = (i / spanSteps) * 2 - 1;
      const s = Math.abs(sx);
      const tipLift = sx < 0 ? 1.04 : 0.96;
      const x = sx * 16.4;

      const leadY = 13.0 + Math.pow(s, 0.92) * 9.8 * tipLift - Math.sin(s * Math.PI) * 1.45;
      const notchDip = Math.exp(-s * s * 32.0) * 2.65;
      const scallop = Math.sin(s * Math.PI * 11.0) * 0.16 * Math.sin(s * Math.PI);
      const trailY = 20.8 + Math.sin(Math.pow(s, 0.68) * Math.PI) * 3.0 * tipLift
        - Math.pow(s, 2.2) * 0.4 - notchDip + scallop;

      const midY = 0.5 * (leadY + trailY);
      const halfSpanY = Math.max(0.18, 0.5 * (trailY - leadY));
      const sweepZ = -1.65 - Math.pow(s, 1.55) * 4.6 + Math.sin(s * Math.PI) * 1.25;
      const faceTilt = lerp(0.08, 0.22, s);
      const ct = Math.cos(faceTilt);
      const st = Math.sin(faceTilt);
      const centerCore = Math.exp(-s * s * 10.0) * 1.15;
      const thick = lerp(1.95, 0.30, Math.pow(s, 0.72)) + centerCore;

      for (let c = 0; c < chordSegs; c++) {
        const theta = (c / chordSegs) * Math.PI * 2;
        const uC = -Math.cos(theta);
        const t01 = uC * 0.5 + 0.5;
        const sideSign = Math.sin(theta);
        const spineRib = Math.exp(-Math.pow((t01 - 0.34) * 4.0, 2.0)) * (1.0 - s * 0.75) * 0.42;
        const foil = Math.sign(sideSign) * Math.pow(Math.abs(sideSign), 0.74) * (0.96 - 0.38 * t01) * (1.0 + spineRib);
        const chisel3D = (crag3(x * 0.24 + 2.1, (midY + uC * halfSpanY) * 0.24, sideSign * 1.5) - 0.5) * 0.22 * (0.45 + 0.55 * (1.0 - s * 0.6));

        const localY = uC * halfSpanY;
        const localZ = foil * thick + chisel3D;
        const wy = midY + localY * ct - localZ * st + chisel3D * 0.25;
        const wz = sweepZ + localY * st + localZ * ct;
        const ao = clamp(0.46 + 0.54 * smoothstep(-0.85, 0.65, sideSign), 0.32, 1.0);
        mb.addVert(x, wy, wz, 0, 0, sideSign, s * 3.0, t01 * 2.0, ao, 0.45, 0, 0.0);
      }
    }
    for (let i = 0; i < spanSteps; i++) {
      const r0 = fVStart + i * chordSegs;
      const r1 = r0 + chordSegs;
      for (let c = 0; c < chordSegs; c++) {
        const cn = (c + 1) % chordSegs;
        mb.addQuad(r0 + c, r1 + c, r1 + cn, r0 + cn);
      }
    }
    mb.computeNormals(fVStart, fIStart);
  }

  return mb.toBufferGeometry();
}

/** 7. Wavy water surface ceiling mesh (160x160 radially clustered) */
export function buildWaterSurfaceGeometry(): THREE.BufferGeometry {
  const N = 160;
  const mb = new MeshBuilder();
  const maxR = 460.0;
  for (let iz = 0; iz <= N; iz++) {
    const vz = (iz / N) * 2 - 1;
    const z = Math.sign(vz) * (Math.abs(vz) * 0.45 + Math.pow(Math.abs(vz), 2.3) * 0.55) * maxR;
    for (let ix = 0; ix <= N; ix++) {
      const vx = (ix / N) * 2 - 1;
      const x = Math.sign(vx) * (Math.abs(vx) * 0.45 + Math.pow(Math.abs(vx), 2.3) * 0.55) * maxR;
      mb.addVert(x, WATER_Y, z, 0, -1, 0, ix / N, iz / N, 1, 0, 0, 0);
    }
  }
  const stride = N + 1;
  for (let iz = 0; iz < N; iz++) {
    for (let ix = 0; ix < N; ix++) {
      const a = iz * stride + ix;
      mb.addQuad(a, a + 1, a + stride + 1, a + stride);
    }
  }
  return mb.toBufferGeometry();
}
