import type * as THREE from 'three/webgpu';
import { clamp, fbm3, lerp, mulberry32, smoothstep } from './math';
import { MeshBuilder, type TubePoint } from './meshBuilder';

/** 1. Towering Kelp Column Cluster (knotted holdfast roots + 14-seg silky fronds + teardrop bladders) */
export function buildKelpColumnGeometry(seed = 42): THREE.BufferGeometry {
  const rng = mulberry32(seed);
  const mb = new MeshBuilder();

  for (let h = 0; h < 8; h++) {
    const ha = (h / 8) * Math.PI * 2 + (rng() - 0.5) * 0.45;
    const rOut = 0.045 + rng() * 0.048;
    const hTop = 0.022 + rng() * 0.024;
    const ca = Math.cos(ha);
    const sa = Math.sin(ha);
    const tx = -sa;
    const tz = ca;
    const bend = (rng() - 0.5) * 0.022;
    mb.addTube([
      [ca * 0.008, hTop, sa * 0.008, 0.0085],
      [ca * rOut * 0.48 + tx * bend, hTop * 0.52, sa * rOut * 0.48 + tz * bend, 0.0095],
      [ca * rOut * 0.85, 0.004, sa * rOut * 0.85, 0.0072],
      [ca * rOut * 1.12, -0.018, sa * rOut * 1.12, 0.0038]
    ], 6, { matId: 0.0, aoBase: (v) => lerp(0.32, 0.10, v), swayScale: 0.0, glowMask: 0.0, capEnd: true });
  }

  const stipeCount = 3;
  for (let s = 0; s < stipeCount; s++) {
    const baseAng = (s / stipeCount) * Math.PI * 2 + rng() * 0.6;
    const helixRad = 0.015 + rng() * 0.012;
    const twistFreq = 2.4 + rng() * 1.4;
    const heightScale = s === 0 ? 1.0 : lerp(0.76, 0.95, rng());

    const stipeRings = 22;
    const pts: TubePoint[] = [];
    for (let i = 0; i <= stipeRings; i++) {
      const t = i / stipeRings;
      const y = t * heightScale;
      const ang = baseAng + t * twistFreq * Math.PI * 2;
      const rSpread = helixRad * (0.65 + t * 1.1);
      const radStipe = i === 0 ? 0.014 : lerp(0.010, 0.004, t);
      pts.push([Math.cos(ang) * rSpread, y, Math.sin(ang) * rSpread, radStipe]);
    }
    mb.addTube(pts, 7, {
      matId: 0.0,
      aoBase: (v) => clamp(0.22 + v * 0.72, 0.20, 1.0),
      swayScale: heightScale,
      glowMask: 0.15,
      capEnd: true
    });

    const bladeCount = s === 0 ? 40 : 32;
    for (let b = 0; b < bladeCount; b++) {
      const bt = lerp(0.04, 0.985, (b + rng() * 0.65) / bladeCount);
      const by = bt * heightScale;
      const stipeAng = baseAng + bt * twistFreq * Math.PI * 2;
      const rSpread = helixRad * (0.65 + bt * 1.1);
      const rootX = Math.cos(stipeAng) * rSpread;
      const rootZ = Math.sin(stipeAng) * rSpread;

      const az = b * 2.39996 + s * 2.1 + (rng() - 0.5) * 0.45;
      const ca = Math.cos(az);
      const sa = Math.sin(az);
      const tx = -sa;
      const tz = ca;

      const canopyProfile = smoothstep(0.03, 0.22, bt) * lerp(0.82, 1.22, smoothstep(0.35, 0.92, bt));
      const bLen = (0.105 + rng() * 0.068) * canopyProfile;
      const bWidth = (0.014 + rng() * 0.0085) * canopyProfile;
      const pitchUp = lerp(0.10, 0.34, bt) + (rng() - 0.5) * 0.20;
      const droop = 0.026 + rng() * 0.020;
      const rufflePhase = rng() * Math.PI * 2;
      const sparkleSeed = rng();

      if (b % 3 === 0) {
        mb.addTube([
          [rootX, by, rootZ, 0.0018],
          [rootX + ca * 0.006, by + 0.0012, rootZ + sa * 0.006, 0.0038],
          [rootX + ca * 0.013, by + 0.0024, rootZ + sa * 0.013, 0.0044],
          [rootX + ca * 0.019, by + 0.0032, rootZ + sa * 0.019, 0.0034],
          [rootX + ca * 0.025, by + 0.0038, rootZ + sa * 0.025, 0.0015]
        ], 10, { matId: 0.85, aoBase: 0.82, swayScale: () => by, capEnd: false });
      }

      const segs = 14;
      const across = 3;
      const vStart = mb.v.length / 12;
      const iStart = mb.idx.length;
      for (let k = 0; k <= segs; k++) {
        const u = k / segs;
        const wEnv = Math.sin(Math.pow(u, 0.65) * Math.PI) * (0.38 + 0.62 * Math.sin(u * Math.PI));
        const halfW = bWidth * Math.max(0.025, wEnv);

        const reach = 0.018 + u * bLen;
        const archY = Math.sin(u * Math.PI * 0.78) * bLen * pitchUp - Math.pow(u, 2.2) * droop;
        const sideSway = Math.sin(u * 3.8 + rufflePhase) * bWidth * 0.36 * u;

        const cx = rootX + ca * reach + tx * sideSway;
        const cy = by + archY;
        const cz = rootZ + sa * reach + tz * sideSway;

        const ao = clamp(0.45 + bt * 0.44 + u * 0.14, 0.38, 1.0);
        const swayW = clamp(by + u * 0.10, 0, 1.15);

        for (let w = 0; w <= across; w++) {
          const wf = (w / across) * 2 - 1;
          const arch = (1 - wf * wf) * halfW * 0.08;
          const wave = Math.sin(u * 6.2 + rufflePhase + wf * 1.1) * halfW * 0.14 * (wf * wf);
          mb.addVert(cx + tx * wf * halfW, cy + arch + wave, cz + tz * wf * halfW, 0, 1, 0, w / across, u, ao, 0.5, swayW, sparkleSeed);
        }
      }

      const rowStride = across + 1;
      for (let k = 0; k < segs; k++) {
        const row = vStart + k * rowStride;
        const next = row + rowStride;
        for (let w = 0; w < across; w++) mb.addQuad(row + w, row + w + 1, next + w + 1, next + w);
      }
      mb.computeNormals(vStart, iStart);
      const vEnd = mb.v.length / 12;
      for (let vi = vStart; vi < vEnd; vi++) {
        const o = vi * 12;
        const nx = mb.v[o + 3] * 0.65 + ca * 0.25;
        const ny = mb.v[o + 4] * 0.65 + 0.35;
        const nz = mb.v[o + 5] * 0.65 + sa * 0.25;
        const l = Math.hypot(nx, ny, nz) || 1;
        mb.v[o + 3] = nx / l;
        mb.v[o + 4] = ny / l;
        mb.v[o + 5] = nz / l;
      }
    }
  }
  return mb.toBufferGeometry();
}

/** 2A. Iridescent Purple/Pink Botanical Sea-Fern Plumes + Basal Holdfast */
export function buildIridescentFrondsGeometry(seed = 109): THREE.BufferGeometry {
  const rng = mulberry32(seed);
  const mb = new MeshBuilder();

  mb.addTube([[0, -0.18, 0, 0.44], [0, 0.04, 0, 0.36], [0, 0.16, 0, 0.14]], 12, {
    matId: 0.0,
    aoBase: (v) => lerp(0.10, 0.38, v),
    swayScale: 0,
    glowMask: 0,
    profileFn: (ang) => 1.0 + 0.16 * Math.sin(ang * 5.0 + seed),
    capEnd: true
  });

  const leafCount = 18;
  for (let i = 0; i < leafCount; i++) {
    const ring = i < 5 ? 0 : i < 11 ? 1 : 2;
    const az = (i / leafCount) * Math.PI * 2 + (rng() - 0.5) * 0.34;
    const ca = Math.cos(az);
    const sa = Math.sin(az);
    const tx = -sa;
    const tz = ca;

    const len = ring === 0 ? lerp(1.55, 2.05, rng()) : ring === 1 ? lerp(1.25, 1.78, rng()) : lerp(0.92, 1.38, rng());
    const maxW = lerp(0.11, 0.17, rng());
    const spread = ring === 0 ? lerp(0.58, 0.88, rng()) : ring === 1 ? lerp(0.95, 1.35, rng()) : lerp(1.25, 1.62, rng());
    const rufflePhase = rng() * Math.PI * 2;
    const sCurve = (rng() - 0.5) * 0.42;
    const droop = lerp(0.32, 0.62, rng());
    const colorVar = rng();

    const segs = 22;
    const across = 6;
    const vStart = mb.v.length / 12;
    const iStart = mb.idx.length;
    for (let k = 0; k <= segs; k++) {
      const u = k / segs;
      const wEnv = Math.sin(Math.pow(u, 0.72) * Math.PI) * (0.45 + 0.55 * Math.sin(u * Math.PI));
      const halfW = maxW * Math.max(0.015, wEnv);

      const radial = Math.pow(u, 1.08) * len * spread * 0.68;
      const y = -0.06 + Math.sin(u * Math.PI * 0.72) * len * lerp(0.84, 0.46, ring * 0.5) - Math.pow(u, 2.4) * droop * len * 0.34;
      const sideS = Math.sin(u * Math.PI * 1.65 + rufflePhase) * 0.18 * u + sCurve * u * u;
      const cx = ca * radial + tx * sideS;
      const cz = sa * radial + tz * sideS;

      const ao = clamp(0.14 + Math.pow(u, 0.70) * 0.86, 0.12, 1.0);
      const sway = Math.pow(u, 1.40);

      for (let w = 0; w <= across; w++) {
        const wf = (w / across) * 2 - 1;
        const edgeAmt = wf * wf;
        const ruffle = Math.sin(u * 12.5 + rufflePhase + wf * 1.1) * halfW * 0.24 * edgeAmt;
        const softArch = Math.cos(wf * Math.PI * 0.5) * halfW * 0.10;
        mb.addVert(cx + tx * wf * halfW, y + softArch + ruffle, cz + tz * wf * halfW, 0, 1, 0, w / across, u, ao, 0.0, sway, colorVar);
      }
    }
    const rowStride = across + 1;
    for (let k = 0; k < segs; k++) {
      const r = vStart + k * rowStride;
      const n = r + rowStride;
      for (let w = 0; w < across; w++) mb.addQuad(r + w, r + w + 1, n + w + 1, n + w);
    }
    mb.computeNormals(vStart, iStart);
    const vEnd = mb.v.length / 12;
    for (let vi = vStart; vi < vEnd; vi++) {
      const o = vi * 12;
      const nx = mb.v[o + 3] * 0.68 + ca * 0.22;
      const ny = mb.v[o + 4] * 0.68 + 0.34;
      const nz = mb.v[o + 5] * 0.68 + sa * 0.22;
      const l = Math.hypot(nx, ny, nz) || 1;
      mb.v[o + 3] = nx / l;
      mb.v[o + 4] = ny / l;
      mb.v[o + 5] = nz / l;
    }
  }
  return mb.toBufferGeometry();
}

/** 2B. Iridescent Branching Sea Fan */
export function buildSeaFanGeometry(seed = 211): THREE.BufferGeometry {
  const rng = mulberry32(seed);
  const mb = new MeshBuilder();

  function growBranch(ox: number, oy: number, oz: number, dirX: number, dirY: number, len: number, rad: number, depth: number): void {
    const steps = 5;
    const pts: TubePoint[] = [];
    let cx = ox;
    let cy = oy;
    let cz = oz;
    const zCurve = (rng() - 0.5) * 0.15;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const r = lerp(rad, rad * 0.60, t);
      const bend = Math.sin(t * Math.PI) * 0.08 * (depth % 2 ? 1 : -1);
      cx = ox + dirX * len * t + bend;
      cy = oy + dirY * len * t;
      cz = oz + zCurve * len * t * t;
      pts.push([cx, cy, cz, r]);
    }
    mb.addTube(pts, 6, {
      matId: 0.65,
      aoBase: () => clamp(0.24 + (cy / 3.2) * 0.76, 0.22, 1.0),
      swayScale: clamp(cy / 2.8, 0.08, 1.15),
      glowMask: (v) => clamp((cy / 3.0) * 0.85 + v * 0.22, 0, 1),
      capEnd: depth <= 1
    });

    if (depth > 0) {
      const children = depth === 3 ? 3 : 2;
      for (let c = 0; c < children; c++) {
        const spreadAng = children === 3 ? (c - 1) * 0.48 : c === 0 ? -0.36 : 0.36;
        const baseAng = Math.atan2(dirX, dirY) + spreadAng + (rng() - 0.5) * 0.22;
        growBranch(cx, cy, cz, Math.sin(baseAng), Math.cos(baseAng), len * lerp(0.68, 0.84, rng()), rad * 0.64, depth - 1);
      }
    }
  }

  mb.addTube([[0, -0.22, 0, 0.34], [0, 0.02, 0, 0.24], [0, 0.14, 0, 0.11]], 10, {
    matId: 0.65,
    aoBase: (v) => lerp(0.10, 0.36, v),
    swayScale: 0,
    glowMask: 0,
    profileFn: (ang) => 1.0 + 0.14 * Math.sin(ang * 6.0 + seed),
    capEnd: true
  });
  growBranch(0, -0.1, 0, 0, 1, 0.88, 0.095, 3);
  return mb.toBufferGeometry();
}

/** 3. Organic Velvety Magenta Coralline Moss Cushions */
export function buildMagentaGroundCoverGeometry(seed = 307): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const cushions: readonly [number, number, number, number, number][] = [
    [0.0, -0.04, 0.0, 0.42, 0.22],
    [0.34, -0.06, 0.18, 0.30, 0.17],
    [-0.32, -0.06, 0.22, 0.32, 0.18],
    [0.14, -0.06, -0.34, 0.28, 0.16],
    [-0.24, -0.07, -0.26, 0.26, 0.15],
    [0.44, -0.07, -0.16, 0.24, 0.14],
    [-0.42, -0.07, -0.04, 0.22, 0.13]
  ];
  for (let c = 0; c < cushions.length; c++) {
    const [cx, cy, cz, rx, ry] = cushions[c];
    const rings = 7;
    const segs = 14;
    const ph = seed + c * 3.1;
    const vStart = mb.v.length / 12;
    const iStart = mb.idx.length;
    for (let r = 0; r <= rings; r++) {
      const rv = r / rings;
      const phi = rv * Math.PI * 0.56;
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      for (let s = 0; s < segs; s++) {
        const u = s / segs;
        const ang = u * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const bump = 0.84 + 0.22 * fbm3(ca * 2.6 + ph, cosP * 2.6, sa * 2.6, 2) + 0.08 * Math.sin(ang * 5 + ph);
        const px = cx + ca * sinP * rx * bump;
        const py = cy + cosP * ry * bump;
        const pz = cz + sa * sinP * rx * bump;
        const ao = clamp(0.14 + cosP * 0.84, 0.12, 1.0);
        mb.addVert(px, py, pz, ca * sinP, cosP, sa * sinP, u * 2, rv, ao, 0.5, 0.0, smoothstep(0.25, 0.92, cosP));
      }
    }
    for (let r = 0; r < rings; r++) {
      const r0 = vStart + r * segs;
      const r1 = r0 + segs;
      for (let s = 0; s < segs; s++) {
        const sn = (s + 1) % segs;
        mb.addQuad(r0 + s, r0 + sn, r1 + sn, r1 + s);
      }
    }
    mb.computeNormals(vStart, iStart);
  }
  return mb.toBufferGeometry();
}

/** 4. Seam-welded 36-seg Giant Barrel Sponge with Rooted Holdfast Collar */
export function buildBarrelSpongeGeometry(seed = 401): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const vStart = mb.v.length / 12;
  const iStart = mb.idx.length;
  const segs = 36;
  const height = 2.25;
  const rad = 0.90;
  const tiltX = 0.03;
  const tiltZ = -0.02;
  const phase = seed * 0.7;

  const prof: readonly [number, number, number][] = [
    [1.36, -0.36, 0.04], [1.26, -0.10, 0.08], [1.10, 0.06, 0.22], [1.04, 0.20, 0.56], [1.08, 0.38, 0.80],
    [1.04, 0.56, 0.90], [0.96, 0.74, 0.96], [0.89, 0.88, 1.00], [0.84, 0.97, 1.00],
    [0.79, 1.01, 0.98], [0.71, 1.02, 0.90], [0.63, 0.97, 0.68],
    [0.57, 0.84, 0.38], [0.53, 0.64, 0.18], [0.45, 0.40, 0.10], [0.0, 0.16, 0.05]
  ];

  for (let r = 0; r < prof.length; r++) {
    const [pr, py01, aoBase] = prof[r];
    const isOuter = r >= 1 && r <= 9;
    const ribFade = isOuter ? smoothstep(1.02, 0.76, py01) : 0.0;
    const rootLobe = r <= 2 ? Math.sin(phase + r) * 0.04 : 0;
    for (let s = 0; s < segs; s++) {
      const u = s / segs;
      const ang = u * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);

      const ribs = (Math.sin(ang * 14.0 + phase) * 0.052 + Math.sin(ang * 5.0 - py01 * 3.8) * 0.048) * ribFade;
      const rootSpurs = r <= 2 ? Math.sin(ang * 7.0 + phase) * 0.11 + Math.cos(ang * 4.0) * 0.08 : 0;
      const rings = isOuter ? Math.sin(py01 * Math.PI * 11.0 + phase) * 0.028 * ribFade : 0;
      const rimWave = r >= 8 && r <= 12 ? Math.sin(ang * 3.0 + phase) * 0.042 + Math.cos(ang * 5.0 - phase) * 0.022 : 0;

      const rr = rad * pr * (1.0 + ribs + rings + rootSpurs + rootLobe);
      const ly = (py01 + rimWave) * height;
      const px = ca * rr + tiltX * ly;
      const py = ly;
      const pz = sa * rr + tiltZ * ly;
      const rimGlow = r >= 8 && r <= 11 ? 0.65 : 0.0;
      mb.addVert(px, py, pz, ca, 0.1, sa, u * 3, py01 * 2, aoBase, 0.0, 0, rimGlow);
    }
  }

  for (let r = 0; r < prof.length - 1; r++) {
    const r0 = vStart + r * segs;
    const r1 = r0 + segs;
    for (let s = 0; s < segs; s++) {
      const sn = (s + 1) % segs;
      mb.addQuad(r0 + s, r1 + s, r1 + sn, r0 + sn);
    }
  }
  mb.computeNormals(vStart, iStart);
  return mb.toBufferGeometry();
}

/** 5A. Curved Calcified Polyp Staghorn Coral */
export function buildStaghornCoralGeometry(seed = 503): THREE.BufferGeometry {
  const rng = mulberry32(seed);
  const mb = new MeshBuilder();

  function branch(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, len: number, rad: number, depth: number): void {
    const steps = 6;
    const pts: TubePoint[] = [];
    let cx = ox;
    let cy = oy;
    let cz = oz;
    const curveX = (rng() - 0.5) * 0.42;
    const curveZ = (rng() - 0.5) * 0.42;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const arcUp = Math.sin(t * Math.PI * 0.5) * 0.22;
      cx = ox + dx * len * t + curveX * t * t;
      cy = oy + (dy + arcUp) * len * t;
      cz = oz + dz * len * t + curveZ * t * t;
      let r = lerp(rad, rad * (depth === 0 ? 0.52 : 0.68), t);
      if (depth === 0 && i === steps) r = rad * 0.32;
      pts.push([cx, cy, cz, r]);
    }
    mb.addTube(pts, 8, {
      matId: 0.0,
      aoBase: () => clamp(0.18 + (cy / 2.2) * 0.82, 0.16, 1.0),
      glowMask: (v) => (depth === 0 ? smoothstep(0.45, 1.0, v) : 0.0),
      profileFn: (ang, vCoord) => 1.0 + 0.16 * Math.sin(ang * 5.0 + vCoord * 18.0) * Math.sin(vCoord * 24.0 + depth),
      capEnd: depth === 0
    });

    if (depth > 0) {
      for (let c = 0; c < 2; c++) {
        const phi = rng() * Math.PI * 2;
        const spread = 0.46 + rng() * 0.26;
        const ndx = dx + Math.cos(phi) * spread;
        const ndy = Math.max(0.38, dy + 0.24);
        const ndz = dz + Math.sin(phi) * spread;
        const l = Math.hypot(ndx, ndy, ndz) || 1;
        branch(cx, cy, cz, ndx / l, ndy / l, ndz / l, len * lerp(0.68, 0.84, rng()), rad * 0.66, depth - 1);
      }
    }
  }

  mb.addTube([[0, -0.26, 0, 0.52], [0, -0.02, 0, 0.42], [0, 0.14, 0, 0.24]], 12, {
    matId: 0.0,
    aoBase: (v) => lerp(0.12, 0.44, v),
    swayScale: 0,
    glowMask: 0,
    profileFn: (ang) => 1.0 + 0.18 * Math.sin(ang * 5.0 + seed) + 0.10 * Math.cos(ang * 3.0),
    capEnd: true
  });

  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + rng() * 0.5;
    const dx = Math.cos(a) * 0.48;
    const dy = 0.82;
    const dz = Math.sin(a) * 0.48;
    const l = Math.hypot(dx, dy, dz);
    branch(Math.cos(a) * 0.14, -0.14, Math.sin(a) * 0.14, dx / l, dy / l, dz / l, 0.82 + rng() * 0.25, 0.14, 2);
  }
  return mb.toBufferGeometry();
}

/** 5B. Ruffled Radial-Ribbed Table / Plate Coral */
export function buildTableCoralGeometry(seed = 613): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  mb.addTube([[0, -0.28, 0, 0.42], [0.05, 0.45, -0.04, 0.34], [0, 1.02, 0, 0.24]], 10, {
    matId: 0.35,
    aoBase: (v) => clamp(0.20 + v * 0.5, 0.18, 0.72)
  });

  const plates: readonly [number, number, number, number, number][] = [
    [0.0, 1.12, 0.0, 1.42, 0.13],
    [0.64, 0.80, 0.42, 1.08, 0.11],
    [-0.66, 0.66, 0.28, 1.02, 0.11],
    [0.12, 0.50, -0.70, 0.94, 0.10],
    [-0.24, 1.38, -0.18, 0.80, 0.09]
  ];
  for (let p = 0; p < plates.length; p++) {
    const [cx, cy, cz, rad, thick] = plates[p];
    const vStart = mb.v.length / 12;
    const iStart = mb.idx.length;
    const rings = 7;
    const segs = 32;
    const ph = seed + p * 2.3;

    for (let r = 0; r <= rings; r++) {
      const rv = r / rings;
      const isTop = rv <= 0.68;
      const radFrac = isTop ? rv / 0.68 : 1.0 - (rv - 0.68) / 0.32;
      for (let s = 0; s <= segs; s++) {
        const u = s / segs;
        const ang = u * Math.PI * 2;
        const scallop = 1.0 + 0.15 * Math.sin(ang * 8 + ph) + 0.08 * Math.cos(ang * 5 - ph) + 0.04 * Math.sin(ang * 15 + ph);
        const rr = rad * radFrac * scallop;
        const rimCurl = Math.pow(radFrac, 1.8) * 0.22 * (1.0 + 0.45 * Math.sin(ang * 7 + ph));
        const radialRidge = Math.sin(ang * 22 + ph) * 0.025 * radFrac;
        const yy = cy + (isTop ? thick * (1 - radFrac * 0.4) + rimCurl + radialRidge : -thick * 0.85 * (1 - radFrac * 0.3) + rimCurl * 0.5);
        const ao = isTop ? clamp(0.55 + radFrac * 0.45, 0.42, 1.0) : clamp(0.18 + radFrac * 0.35, 0.16, 0.65);
        mb.addVert(cx + Math.cos(ang) * rr, yy, cz + Math.sin(ang) * rr, 0, isTop ? 1 : -1, 0, u * 3, radFrac, ao, 0.35, 0, smoothstep(0.65, 1.0, radFrac));
      }
    }
    const stride = segs + 1;
    for (let r = 0; r < rings; r++) {
      for (let s = 0; s < segs; s++) {
        const a = vStart + r * stride + s;
        mb.addQuad(a, a + 1, a + stride + 1, a + stride);
      }
    }
    mb.computeNormals(vStart, iStart);
  }
  return mb.toBufferGeometry();
}

/** 5C. High-Res 3D Sculpted Labyrinth Brain Coral Cluster */
export function buildBrainCoralGeometry(seed = 709): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const domes: readonly [number, number, number, number, number][] = [
    [0, 0, 0, 1.04, 0.84],
    [0.82, -0.1, 0.42, 0.68, 0.56],
    [-0.62, -0.12, 0.54, 0.62, 0.50]
  ];
  for (let d = 0; d < domes.length; d++) {
    const [dx, dy, dz, rx, ry] = domes[d];
    const rings = 22;
    const segs = 42;
    const vStart = mb.v.length / 12;
    const iStart = mb.idx.length;
    for (let r = 0; r <= rings; r++) {
      const rv = r / rings;
      const phi = rv * Math.PI * 0.64;
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      for (let s = 0; s < segs; s++) {
        const u = s / segs;
        const ang = u * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const sx = ca * sinP;
        const sy = cosP;
        const sz = sa * sinP;
        const n = fbm3(sx * 2.4 + d * 3 + seed, sy * 2.4, sz * 2.4, 3);
        const warp1 = fbm3(sx * 4.2 + 1.3 + d, sy * 4.2 - 2.1, sz * 4.2 + 0.7, 3) * 4.8;
        const warp2 = fbm3(sx * 4.2 - 3.4, sy * 4.2 + 2.8 + d, sz * 4.2 - 1.9, 3) * 4.8;
        const maze = Math.sin(sx * 16.0 + warp1 + Math.sin(sz * 15.0 - warp2) * 1.45);
        const ridge3D = smoothstep(-0.35, 0.55, maze);
        const lobe = 0.86 + n * 0.16 + (ridge3D - 0.5) * 0.13 * smoothstep(0.05, 0.35, sinP + 0.2);
        const ao = clamp((0.18 + cosP * 0.74) * (0.48 + 0.52 * ridge3D), 0.12, 1.0);
        mb.addVert(dx + sx * rx * lobe, dy + sy * ry * lobe, dz + sz * rx * lobe, sx, sy, sz, u * 4, rv * 2, ao, 0.72, 0, ridge3D);
      }
    }
    for (let r = 0; r < rings; r++) {
      const r0 = vStart + r * segs;
      const r1 = r0 + segs;
      for (let s = 0; s < segs; s++) {
        const sn = (s + 1) % segs;
        mb.addQuad(r0 + s, r0 + sn, r1 + sn, r1 + s);
      }
    }
    mb.computeNormals(vStart, iStart);
  }
  return mb.toBufferGeometry();
}

/** 6. Sculpted Anatomical Giant Manta Ray */
export function buildMantaRayGeometry(): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const spanCols = 64;
  const chordRows = 28;
  const halfSpan = 3.7;
  const vStart = mb.v.length / 12;
  const iStart = mb.idx.length;

  for (let ix = 0; ix <= spanCols; ix++) {
    const sx = (ix / spanCols) * 2 - 1;
    const ax = Math.abs(sx);
    const x = sx * halfSpan;

    const leadZ = 1.68 - Math.pow(ax, 1.25) * 2.48 - Math.pow(ax, 2.8) * 0.42;
    const trailZ = -1.78 + Math.pow(ax, 0.82) * 0.92 + Math.sin(ax * Math.PI) * 0.28;

    const torsoThick = 0.54 * Math.exp(-ax * ax * 14.0);
    const wingThick = 0.22 * Math.pow(Math.max(0, 1 - ax), 1.05);
    const maxThick = torsoThick + wingThick;
    const baseY = Math.sin(ax * Math.PI * 0.85) * 0.12;

    for (let ic = 0; ic <= chordRows; ic++) {
      const theta = (ic / chordRows) * Math.PI * 2;
      const t01 = 0.5 - 0.5 * Math.cos(theta);
      const isDorsal = Math.sin(theta) >= 0;
      const foil = Math.sin(theta) * (1.0 - 0.44 * t01) * Math.pow(Math.max(0.02, 1.0 - t01 * 0.76), 0.36);
      const yScale = isDorsal ? 1.18 : 0.74;
      const py = baseY + foil * maxThick * yScale;
      const pz = lerp(leadZ, trailZ, t01);

      const wingWeight = Math.pow(ax, 1.50);
      const wavePhase = (1.68 - pz) * 0.45 + ax * 1.15;
      const bellyMask = isDorsal ? smoothstep(0.0, 0.18, -Math.sin(theta)) : smoothstep(0.0, 0.25, -Math.sin(theta));
      const ao = isDorsal ? 0.96 : 0.68;

      mb.addVert(x, py, pz, 0, isDorsal ? 1 : -1, 0, sx * 0.5 + 0.5, t01, ao, bellyMask, wingWeight, wavePhase);
    }
  }

  const stride = chordRows + 1;
  for (let ix = 0; ix < spanCols; ix++) {
    for (let ic = 0; ic < chordRows; ic++) {
      const a = vStart + ix * stride + ic;
      mb.addQuad(a, a + stride, a + stride + 1, a + 1);
    }
  }
  mb.computeNormals(vStart, iStart);

  for (const side of [-1, 1]) {
    mb.addTube([
      [side * 0.54, -0.02, 1.48, 0.16], [side * 0.50, -0.05, 1.90, 0.13],
      [side * 0.38, -0.06, 2.28, 0.085], [side * 0.24, -0.04, 2.52, 0.03]
    ], 8, { matId: 0.18, aoBase: 0.85, swayScale: 0.08, glowMask: 0.1, capEnd: true });
  }

  const d0 = mb.addVert(0, 0.18, -1.25, 1, 0.2, 0, 0.5, 0.8, 0.9, 0.0, 0.05, 1.2);
  const d1 = mb.addVert(0, 0.44, -1.58, 1, 0.2, 0, 0.5, 0.9, 0.95, 0.0, 0.08, 1.4);
  const d2 = mb.addVert(0, 0.10, -1.72, 1, 0.2, 0, 0.5, 0.95, 0.85, 0.0, 0.10, 1.5);
  mb.addTri(d0, d1, d2);
  mb.addTri(d0, d2, d1);

  const tailPts: TubePoint[] = [];
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;
    tailPts.push([0, -0.02 * t, lerp(-1.55, -5.6, t), lerp(0.11, 0.012, Math.pow(t, 0.72))]);
  }
  mb.addTube(tailPts, 7, { matId: 0.1, aoBase: 0.85, swayScale: 0.55, glowMask: (v) => 1.8 + v * 2.2, capEnd: true });

  return mb.toBufferGeometry();
}

/** 7. Sleek Curvy Reef Fish with Swept Pectoral Fins */
export function buildFishGeometry(): THREE.BufferGeometry {
  const mb = new MeshBuilder();
  const vStart = mb.v.length / 12;
  const iStart = mb.idx.length;
  const stations: readonly [number, number, number, number, number][] = [
    [0.56, 0.005, 0.008, 0.00, 0.00],
    [0.50, 0.044, 0.062, 0.00, 0.00],
    [0.40, 0.076, 0.112, 0.00, 0.00],
    [0.26, 0.094, 0.146, 0.02, 0.00],
    [0.10, 0.096, 0.154, 0.06, 0.01],
    [-0.06, 0.084, 0.142, 0.08, 0.04],
    [-0.22, 0.064, 0.114, 0.07, 0.05],
    [-0.36, 0.044, 0.078, 0.04, 0.03],
    [-0.48, 0.026, 0.048, 0.00, 0.00],
    [-0.56, 0.018, 0.044, 0.00, 0.00],
    [-0.65, 0.013, 0.095, 0.00, 0.00],
    [-0.74, 0.010, 0.155, 0.00, 0.00],
    [-0.84, 0.006, 0.195, 0.00, 0.00]
  ];
  const segs = 16;

  for (let i = 0; i < stations.length; i++) {
    const [z, rx, ry, dFin, vFin] = stations[i];
    const t = i / (stations.length - 1);
    const swimW = Math.pow(t, 1.75);
    for (let s = 0; s < segs; s++) {
      const ang = (s / segs) * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const dorsalBump = sa > 0 ? Math.pow(sa, 8.0) * dFin : 0;
      const ventralBump = sa < 0 ? Math.pow(-sa, 8.0) * vFin : 0;
      const finThin = 1.0 - 0.68 * Math.max(sa > 0 ? Math.pow(sa, 8.0) : 0, sa < 0 ? Math.pow(-sa, 8.0) : 0) * (dFin + vFin > 0.01 ? 1 : 0);

      const py = sa * ry + dorsalBump - ventralBump;
      let pz = z;
      if (i >= stations.length - 3) {
        const fork = i === stations.length - 1 ? 0.20 : i === stations.length - 2 ? 0.10 : 0.03;
        pz += Math.pow(1.0 - Math.abs(sa), 1.5) * fork;
      }
      const px = ca * rx * finThin;
      const belly = smoothstep(0.18, -0.62, sa);
      mb.addVert(px, py, pz, ca, sa, 0, t, s / segs, clamp(0.58 + sa * 0.38, 0.44, 1.0), belly, swimW, t * 4.2);
    }
  }
  for (let i = 0; i < stations.length - 1; i++) {
    const r0 = vStart + i * segs;
    const r1 = r0 + segs;
    for (let s = 0; s < segs; s++) {
      const sn = (s + 1) % segs;
      mb.addQuad(r0 + s, r1 + s, r1 + sn, r0 + sn);
    }
  }
  mb.computeNormals(vStart, iStart);

  for (const side of [-1, 1]) {
    const fStart = mb.v.length / 12;
    const fIStart = mb.idx.length;
    const p0 = mb.addVert(side * 0.072, -0.035, 0.26, 0, -1, 0, 0.28, 0.25, 0.72, 0.5, 0.18, 1.0);
    const p1 = mb.addVert(side * 0.068, -0.050, 0.08, 0, -1, 0, 0.44, 0.25, 0.68, 0.5, 0.28, 1.5);
    const p2 = mb.addVert(side * 0.215, -0.062, 0.02, 0, -1, 0, 0.48, 0.25, 0.80, 0.6, 0.35, 1.8);
    const p3 = mb.addVert(side * 0.250, -0.055, 0.15, 0, -1, 0, 0.36, 0.25, 0.85, 0.6, 0.24, 1.3);
    mb.addQuad(p0, p1, p2, p3);
    mb.addQuad(p0, p3, p2, p1);
    mb.computeNormals(fStart, fIStart);
  }
  return mb.toBufferGeometry();
}
