import * as THREE from 'three/webgpu';
import type { Vec3Tuple } from './types';

export type TubePoint = readonly [number, number, number, number];

export interface TubeOptions {
  matId?: number;
  aoBase?: number | ((vCoord: number, ang: number) => number);
  swayScale?: number | ((vCoord: number) => number);
  glowMask?: number | ((vCoord: number, ang: number) => number);
  capStart?: boolean;
  capEnd?: boolean;
  profileFn?: ((ang: number, vCoord: number, ringIdx: number) => number) | null;
  uScale?: number;
}

/**
 * Procedural mesh builder emitting native Three.js BufferGeometry with:
 * - position (vec3)
 * - normal   (vec3)
 * - uv       (vec2)
 * - aAttr    (vec4: x = AO, y = matId/mask, z = sway/weight, w = glow/detail)
 */
export class MeshBuilder {
  public readonly v: number[] = [];
  public readonly idx: number[] = [];

  public addVert(
    px: number,
    py: number,
    pz: number,
    nx = 0,
    ny = 1,
    nz = 0,
    u = 0,
    v = 0,
    a0 = 1,
    a1 = 0,
    a2 = 0,
    a3 = 0
  ): number {
    const id = this.v.length / 12;
    this.v.push(px, py, pz, nx, ny, nz, u, v, a0, a1, a2, a3);
    return id;
  }

  public addTri(a: number, b: number, c: number): void {
    this.idx.push(a, b, c);
  }

  public addQuad(a: number, b: number, c: number, d: number): void {
    this.idx.push(a, b, c, a, c, d);
  }

  public computeNormals(startVert = 0, startIdx = 0): void {
    const v = this.v;
    const idx = this.idx;
    const vCount = v.length / 12;
    for (let i = startVert; i < vCount; i++) {
      const o = i * 12;
      v[o + 3] = 0;
      v[o + 4] = 0;
      v[o + 5] = 0;
    }
    for (let i = startIdx; i < idx.length; i += 3) {
      const ia = idx[i] * 12;
      const ib = idx[i + 1] * 12;
      const ic = idx[i + 2] * 12;
      const ax = v[ia];
      const ay = v[ia + 1];
      const az = v[ia + 2];
      const e1x = v[ib] - ax;
      const e1y = v[ib + 1] - ay;
      const e1z = v[ib + 2] - az;
      const e2x = v[ic] - ax;
      const e2y = v[ic + 1] - ay;
      const e2z = v[ic + 2] - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      v[ia + 3] += nx;
      v[ia + 4] += ny;
      v[ia + 5] += nz;
      v[ib + 3] += nx;
      v[ib + 4] += ny;
      v[ib + 5] += nz;
      v[ic + 3] += nx;
      v[ic + 4] += ny;
      v[ic + 5] += nz;
    }
    for (let i = startVert; i < vCount; i++) {
      const o = i * 12;
      const nx = v[o + 3];
      const ny = v[o + 4];
      const nz = v[o + 5];
      const len = Math.hypot(nx, ny, nz) || 1;
      v[o + 3] = nx / len;
      v[o + 4] = ny / len;
      v[o + 5] = nz / len;
    }
  }

  public addTube(pts: readonly TubePoint[], segs = 10, opts: TubeOptions = {}): void {
    const {
      matId = 0,
      aoBase = 0.85,
      swayScale = 0,
      glowMask = 0,
      capStart = false,
      capEnd = true,
      profileFn = null,
      uScale = 1
    } = opts;
    const rings = pts.length;
    const startVert = this.v.length / 12;
    const startIdx = this.idx.length;
    let prevNx = 1;
    let prevNy = 0;
    let prevNz = 0;

    for (let i = 0; i < rings; i++) {
      const p = pts[i];
      const pPrev = pts[Math.max(0, i - 1)];
      const pNext = pts[Math.min(rings - 1, i + 1)];
      let tx = pNext[0] - pPrev[0];
      let ty = pNext[1] - pPrev[1];
      let tz = pNext[2] - pPrev[2];
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;

      if (i === 0) {
        if (Math.abs(tx) > 0.85) {
          prevNx = 0;
          prevNy = 1;
          prevNz = 0;
        } else {
          prevNx = 1;
          prevNy = 0;
          prevNz = 0;
        }
      }
      const dot = prevNx * tx + prevNy * ty + prevNz * tz;
      let nx = prevNx - tx * dot;
      let ny = prevNy - ty * dot;
      let nz = prevNz - tz * dot;
      const nLen = Math.hypot(nx, ny, nz) || 1;
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;
      prevNx = nx;
      prevNy = ny;
      prevNz = nz;

      const bx = ty * nz - tz * ny;
      const by = tz * nx - tx * nz;
      const bz = tx * ny - ty * nx;

      const vCoord = i / (rings - 1);
      const rBase = p[3];
      const sway = typeof swayScale === 'function' ? swayScale(vCoord) : vCoord * swayScale;

      for (let s = 0; s <= segs; s++) {
        const uCoord = s / segs;
        const ang = uCoord * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        let rad = rBase;
        if (profileFn) rad *= profileFn(ang, vCoord, i);
        const dx = nx * ca + bx * sa;
        const dy = ny * ca + by * sa;
        const dz = nz * ca + bz * sa;
        const px = p[0] + dx * rad;
        const py = p[1] + dy * rad;
        const pz = p[2] + dz * rad;
        const ao = typeof aoBase === 'function' ? aoBase(vCoord, ang) : aoBase;
        const gl = typeof glowMask === 'function' ? glowMask(vCoord, ang) : glowMask;
        this.addVert(px, py, pz, dx, dy, dz, uCoord * uScale, vCoord, ao, matId, sway, gl);
      }
    }

    const stride = segs + 1;
    for (let i = 0; i < rings - 1; i++) {
      for (let s = 0; s < segs; s++) {
        const a = startVert + i * stride + s;
        this.addQuad(a, a + 1, a + stride + 1, a + stride);
      }
    }
    if (capStart) {
      const p0 = pts[0];
      const ci = this.addVert(
        p0[0], p0[1], p0[2], 0, -1, 0, 0.5, 0,
        typeof aoBase === 'function' ? aoBase(0, 0) : aoBase, matId, 0, 0
      );
      for (let s = 0; s < segs; s++) this.addTri(ci, startVert + s + 1, startVert + s);
    }
    if (capEnd) {
      const pe = pts[rings - 1];
      const lastRow = startVert + (rings - 1) * stride;
      const swEnd = typeof swayScale === 'function' ? swayScale(1) : swayScale;
      const ci = this.addVert(
        pe[0], pe[1], pe[2], 0, 1, 0, 0.5, 1,
        typeof aoBase === 'function' ? aoBase(1, 0) : aoBase, matId, swEnd,
        typeof glowMask === 'function' ? glowMask(1, 0) : glowMask
      );
      for (let s = 0; s < segs; s++) this.addTri(ci, lastRow + s, lastRow + s + 1);
    }
    this.computeNormals(startVert, startIdx);
  }

  public addBox(
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    rx = 0,
    ry = 0,
    rz = 0,
    matId = 0,
    ao = 0.85,
    glow = 0
  ): void {
    const crx = Math.cos(rx);
    const srx = Math.sin(rx);
    const cry = Math.cos(ry);
    const sry = Math.sin(ry);
    const crz = Math.cos(rz);
    const srz = Math.sin(rz);
    const xform = (xIn: number, yIn: number, zIn: number): Vec3Tuple => {
      const x = xIn * sx;
      const y = yIn * sy;
      const z = zIn * sz;
      const x1 = x * crz - y * srz;
      const y1 = x * srz + y * crz;
      const z1 = z;
      const y2 = y1 * crx - z1 * srx;
      const z2 = y1 * srx + z1 * crx;
      const x2 = x1;
      const x3 = x2 * cry + z2 * sry;
      const z3 = -x2 * sry + z2 * cry;
      return [cx + x3, cy + y2, cz + z3];
    };
    const nform = (x: number, y: number, z: number): Vec3Tuple => {
      const x1 = x * crz - y * srz;
      const y1 = x * srz + y * crz;
      const z1 = z;
      const y2 = y1 * crx - z1 * srx;
      const z2 = y1 * srx + z1 * crx;
      const x2 = x1;
      const x3 = x2 * cry + z2 * sry;
      const z3 = -x2 * sry + z2 * cry;
      const l = Math.hypot(x3, y2, z3) || 1;
      return [x3 / l, y2 / l, z3 / l];
    };
    const faces: readonly { n: Vec3Tuple; c: readonly Vec3Tuple[] }[] = [
      { n: [0, 0, 1], c: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
      { n: [0, 0, -1], c: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
      { n: [1, 0, 0], c: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
      { n: [-1, 0, 0], c: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
      { n: [0, 1, 0], c: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
      { n: [0, -1, 0], c: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] }
    ];
    const uvs: readonly [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
    for (const f of faces) {
      const n = nform(f.n[0], f.n[1], f.n[2]);
      const base = this.v.length / 12;
      for (let i = 0; i < 4; i++) {
        const p = xform(f.c[i][0], f.c[i][1], f.c[i][2]);
        const fao = ao * (f.n[1] < 0 ? 0.55 : f.n[1] > 0 ? 1.0 : 0.85);
        this.addVert(p[0], p[1], p[2], n[0], n[1], n[2], uvs[i][0], uvs[i][1], fao, matId, 0, glow);
      }
      this.addQuad(base, base + 1, base + 2, base + 3);
    }
  }

  public toBufferGeometry(): THREE.BufferGeometry {
    const vCount = this.v.length / 12;
    const pos = new Float32Array(vCount * 3);
    const norm = new Float32Array(vCount * 3);
    const uv = new Float32Array(vCount * 2);
    const attr = new Float32Array(vCount * 4);

    for (let i = 0; i < vCount; i++) {
      const s = i * 12;
      const p = i * 3;
      const u = i * 2;
      const a = i * 4;
      pos[p] = this.v[s];
      pos[p + 1] = this.v[s + 1];
      pos[p + 2] = this.v[s + 2];
      norm[p] = this.v[s + 3];
      norm[p + 1] = this.v[s + 4];
      norm[p + 2] = this.v[s + 5];
      uv[u] = this.v[s + 6];
      uv[u + 1] = this.v[s + 7];
      attr[a] = this.v[s + 8];
      attr[a + 1] = this.v[s + 9];
      attr[a + 2] = this.v[s + 10];
      attr[a + 3] = this.v[s + 11];
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geom.setAttribute('aAttr', new THREE.BufferAttribute(attr, 4));
    geom.setIndex(new THREE.BufferAttribute(new Uint32Array(this.idx), 1));
    geom.computeBoundingSphere();
    return geom;
  }
}
