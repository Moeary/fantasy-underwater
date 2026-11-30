import {
  ACESFilmicToneMapping,
  BufferGeometry,
  DirectionalLight,
  Euler,
  Float32BufferAttribute,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  PCFSoftShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  Quaternion,
  RenderPipeline,
  Scene,
  SphereGeometry,
  Vector3,
  WebGPURenderer,
  type Material
} from 'three/webgpu';
import { pass } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { CameraController } from './cameraController';
import { mulberry32 } from './math';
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
} from './meshesLife';
import {
  buildFloatingBoulderGeometry,
  buildRockArchGeometry,
  buildRockOverhangGeometry,
  buildShipwreckGeometry,
  buildTerrainGeometry,
  buildWaterSurfaceGeometry,
  buildWhaleFlukeGeometry
} from './meshesWorld';
import { buildAllPlacements } from './placement';
import {
  createBackdropMaterial,
  createFishMaterial,
  createFloraMaterial,
  createGodRayMaterial,
  createHeroMaterial,
  createKelpMaterial,
  createMantaMaterial,
  createParticleMaterial,
  createRockMaterial,
  createSharedUniforms,
  createTerrainMaterial,
  createWaterSurfaceMaterial,
  type SharedUniforms
} from './tslMaterials';
import { CAMERA_POSES, SHIP_ANCHOR, SUN_DIR, WATER_Y, WHALE_ANCHOR } from './world';
import type { TelemetrySnapshot, Vec3Tuple } from './types';

export interface UnderwaterEngineOptions {
  readonly canvas: HTMLCanvasElement;
  readonly onTelemetry?: (snapshot: TelemetrySnapshot) => void;
  readonly onError?: (message: string) => void;
}

export interface UnderwaterDebugHandle {
  readonly setPose: (index: number) => void;
  readonly setTourActive: (active: boolean) => void;
  readonly setTourTime: (seconds: number) => void;
  readonly setSimTime: (seconds: number) => void;
  readonly getBackend: () => string;
  readonly getTelemetry: () => TelemetrySnapshot;
  readonly renderNow: () => void;
}

declare global {
  interface Window {
    __underwater?: UnderwaterDebugHandle;
  }
}

const IDENTITY_MATRIX = new Matrix4();
const TMP_POS = new Vector3();
const TMP_QUAT = new Quaternion();
const TMP_SCALE = new Vector3();
const TMP_EULER = new Euler();
const TMP_MAT = new Matrix4();

function buildQuadGeometry(): BufferGeometry {
  const geom = new BufferGeometry();
  const positions = new Float32Array([
    -1, -1, 0,
     1, -1, 0,
     1,  1, 0,
    -1, -1, 0,
     1,  1, 0,
    -1,  1, 0
  ]);
  geom.setAttribute('position', new Float32BufferAttribute(positions, 3));
  return geom;
}

function attachAnimatedAttributes(geom: BufferGeometry, data: Float32Array, count: number): void {
  const posScale = new Float32Array(count * 4);
  const rotExtra = new Float32Array(count * 4);
  const style = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const s = i * 12;
    const d = i * 4;
    posScale[d] = data[s] ?? 0;
    posScale[d + 1] = data[s + 1] ?? 0;
    posScale[d + 2] = data[s + 2] ?? 0;
    posScale[d + 3] = data[s + 3] ?? 1;

    rotExtra[d] = data[s + 4] ?? 0;
    rotExtra[d + 1] = data[s + 5] ?? 0;
    rotExtra[d + 2] = data[s + 6] ?? 0;
    rotExtra[d + 3] = data[s + 7] ?? 0;

    style[d] = data[s + 8] ?? 0;
    style[d + 1] = data[s + 9] ?? 0;
    style[d + 2] = data[s + 10] ?? 0;
    style[d + 3] = data[s + 11] ?? 0;
  }
  geom.setAttribute('aInstPosScale', new InstancedBufferAttribute(posScale, 4));
  geom.setAttribute('aInstRotExtra', new InstancedBufferAttribute(rotExtra, 4));
  geom.setAttribute('aInstStyle', new InstancedBufferAttribute(style, 4));
}

function createAnimatedInstancedMesh(
  geom: BufferGeometry,
  mat: Material,
  data: Float32Array,
  count: number
): InstancedMesh {
  attachAnimatedAttributes(geom, data, count);
  const mesh = new InstancedMesh(geom, mat, count);
  mesh.frustumCulled = false;
  for (let i = 0; i < count; i++) {
    mesh.setMatrixAt(i, IDENTITY_MATRIX);
  }
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

function createStaticInstancedMesh(
  geom: BufferGeometry,
  mat: Material,
  data: Float32Array,
  count: number,
  mode: 'rock' | 'sponge' | 'flora'
): InstancedMesh {
  const style = new Float32Array(count * 4);
  const mesh = new InstancedMesh(geom, mat, count);
  mesh.frustumCulled = false;

  for (let i = 0; i < count; i++) {
    const s = i * 12;
    const d = i * 4;
    const px = data[s] ?? 0;
    const py = data[s + 1] ?? 0;
    const pz = data[s + 2] ?? 0;
    const sc = data[s + 3] ?? 1;
    const r0 = data[s + 4] ?? 0;
    const r1 = data[s + 5] ?? 0;
    const r2 = data[s + 6] ?? 0;
    const st0 = data[s + 8] ?? 0;
    const st1 = data[s + 9] ?? 0;
    const st2 = data[s + 10] ?? 0;
    const st3 = data[s + 11] ?? 0;

    style[d] = st0;
    style[d + 1] = st1;
    style[d + 2] = st2;
    style[d + 3] = st3;

    TMP_POS.set(px, py, pz);
    if (mode === 'rock') {
      TMP_EULER.set(0, r0, 0, 'YXZ');
      TMP_SCALE.set(sc, r1, r2);
    } else if (mode === 'sponge') {
      TMP_EULER.set(r1, r0, r2, 'YXZ');
      const wMod = 0.76 + (1.24 - 0.76) * st2;
      const frac = st0 * 3.7 + st2 - Math.floor(st0 * 3.7 + st2);
      const hMod = 0.68 + (1.32 - 0.68) * frac;
      TMP_SCALE.set(sc * wMod, sc * hMod, sc * wMod);
    } else {
      TMP_EULER.set(r1, r0, r2, 'YXZ');
      TMP_SCALE.set(sc, sc, sc);
    }

    TMP_QUAT.setFromEuler(TMP_EULER);
    TMP_MAT.compose(TMP_POS, TMP_QUAT, TMP_SCALE);
    mesh.setMatrixAt(i, TMP_MAT);
  }

  geom.setAttribute('aInstStyle', new InstancedBufferAttribute(style, 4));
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

function buildGodRayInstancedMesh(mat: Material): InstancedMesh {
  const rand = mulberry32(42077);
  const geom = new PlaneGeometry(1, 1, 1, 1);
  // Build crossed volumetric light shafts tilted exactly along SUN_DIR across all 6 pose vistas
  const anchors: readonly (readonly [number, number, number, number])[] = [
    // [x, z, width, intensity]
    [-2, -4, 15, 0.16],
    [12, -10, 17, 0.17],
    [22, -16, 16, 0.16],
    [-14, -22, 16, 0.15],
    [4, -32, 18, 0.16],
    [-11, -54, 20, 0.18],
    [-22, -48, 15, 0.14],
    [8, -58, 17, 0.15],
    [-4, 12, 15, 0.15],
    [16, 10, 14, 0.14],
    [-18, 4, 16, 0.14],
    [0, -76, 20, 0.14],
    [-28, -14, 16, 0.13],
    [32, -26, 16, 0.13],
    [-6, -16, 14, 0.17],
    [6, 4, 14, 0.16],
    [-16, -68, 18, 0.14],
    [24, -44, 16, 0.14],
    [-26, 22, 16, 0.13],
    [18, 28, 16, 0.13],
    [0, 32, 18, 0.14],
    [-34, -36, 18, 0.12],
    [38, -2, 16, 0.12],
    [-8, -38, 15, 0.16]
  ];

  // Two crossed planes per anchor so shafts remain lush from every horizontal azimuth
  const count = anchors.length * 2;
  const style = new Float32Array(count * 4);
  const mesh = new InstancedMesh(geom, mat, count);
  mesh.frustumCulled = false;

  const sunVec = new Vector3(SUN_DIR[0], SUN_DIR[1], SUN_DIR[2]).normalize();
  const upAxis = new Vector3(0, 1, 0);
  const tiltQuat = new Quaternion().setFromUnitVectors(upAxis, sunVec);
  const spinQuat = new Quaternion();
  const height = 66.0;

  let idx = 0;
  for (const [ax, az, baseW, baseInt] of anchors) {
    const baseAngle = rand() * Math.PI;
    for (let p = 0; p < 2; p++) {
      const ang = baseAngle + p * (Math.PI * 0.5) + (rand() - 0.5) * 0.25;
      spinQuat.setFromAxisAngle(upAxis, ang);
      TMP_QUAT.copy(tiltQuat).multiply(spinQuat);

      const centerY = WATER_Y - height * 0.46;
      const offsetAlongSun = (WATER_Y - centerY) / Math.max(sunVec.y, 0.25);
      TMP_POS.set(ax - sunVec.x * offsetAlongSun * 0.5, centerY, az - sunVec.z * offsetAlongSun * 0.5);
      TMP_SCALE.set(baseW * (0.85 + rand() * 0.35), height, 1);
      TMP_MAT.compose(TMP_POS, TMP_QUAT, TMP_SCALE);
      mesh.setMatrixAt(idx, TMP_MAT);

      const d = idx * 4;
      style[d] = rand() * Math.PI * 2;
      style[d + 1] = baseInt * 1.45 * (0.88 + rand() * 0.26);
      style[d + 2] = 0.8 + rand() * 0.4;
      style[d + 3] = 0.75 + rand() * 0.5;
      idx++;
    }
  }

  geom.setAttribute('aInstStyle', new InstancedBufferAttribute(style, 4));
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

export class UnderwaterEngine {
  private readonly canvas: HTMLCanvasElement;
  private readonly onTelemetry?: (snapshot: TelemetrySnapshot) => void;
  private readonly onError?: (message: string) => void;

  private renderer: WebGPURenderer | null = null;
  private renderPipeline: RenderPipeline | null = null;
  private camera: PerspectiveCamera | null = null;
  private cameraController: CameraController | null = null;
  private uniforms: SharedUniforms | null = null;

  private readonly geometries: BufferGeometry[] = [];
  private readonly materials: Material[] = [];

  private rafId = 0;
  private disposed = false;
  private lastPerfMs = 0;
  private simTime = 0;
  private smoothedFrameMs = 16.67;
  private lastTelemetryEmitMs = 0;
  private backendLabel = 'Initializing...';
  private gpuLabel = 'Detecting GPU...';
  private backdropMesh: Mesh | null = null;

  private readonly handleResizeBound: () => void;

  public constructor(options: UnderwaterEngineOptions) {
    this.canvas = options.canvas;
    this.onTelemetry = options.onTelemetry;
    this.onError = options.onError;
    this.handleResizeBound = () => this.resize();
  }

  public async init(): Promise<void> {
    try {
      const renderer = new WebGPURenderer({
        canvas: this.canvas,
        antialias: true,
        powerPreference: 'high-performance'
      });
      renderer.toneMapping = ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.22;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = PCFSoftShadowMap;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

      await renderer.init();
      if (this.disposed) {
        renderer.dispose();
        return;
      }

      this.renderer = renderer;
      const backendObj = renderer.backend as { readonly isWebGPUBackend?: boolean; readonly device?: GPUDevice };
      const isWebGPU = backendObj.isWebGPUBackend === true;
      this.backendLabel = isWebGPU ? 'Three.js WebGPU' : 'Three.js WebGL2 Fallback';
      this.gpuLabel = await this.detectGpuLabel(isWebGPU);

      const scene = new Scene();

      const width = Math.max(1, this.canvas.clientWidth || window.innerWidth);
      const height = Math.max(1, this.canvas.clientHeight || window.innerHeight);
      renderer.setSize(width, height, false);

      const camera = new PerspectiveCamera(58, width / height, 0.4, 340);
      this.camera = camera;

      // Shadow-casting sun directional light (static geometry baked once on frame 1 -> 0 ms/frame runtime cost)
      const sunLight = new DirectionalLight(0xd8f8ff, 2.4);
      sunLight.position.set(SUN_DIR[0] * 125, SUN_DIR[1] * 125, -20 + SUN_DIR[2] * 125);
      sunLight.target.position.set(0, -4, -20);
      sunLight.castShadow = true;
      sunLight.shadow.mapSize.set(2048, 2048);
      sunLight.shadow.camera.left = -112;
      sunLight.shadow.camera.right = 112;
      sunLight.shadow.camera.top = 112;
      sunLight.shadow.camera.bottom = -112;
      sunLight.shadow.camera.near = 10;
      sunLight.shadow.camera.far = 265;
      sunLight.shadow.bias = -0.00045;
      sunLight.shadow.normalBias = 0.14;
      sunLight.shadow.radius = 2.4;
      sunLight.shadow.autoUpdate = false;
      sunLight.shadow.needsUpdate = true;
      scene.add(sunLight);
      scene.add(sunLight.target);

      const uniforms = createSharedUniforms(sunLight);
      this.uniforms = uniforms;

      this.buildScene(scene, uniforms);

      // Three.js r183 native RenderPipeline with subtle HDR bloom on sparkles, runes & solar glints
      const renderPipeline = new RenderPipeline(renderer);
      const scenePass = pass(scene, camera);
      const scenePassColor = scenePass.getTextureNode('output');
      const bloomPass = bloom(scenePassColor, 0.22, 0.42, 0.96);
      renderPipeline.outputNode = scenePassColor.add(bloomPass);
      this.renderPipeline = renderPipeline;

      const controller = new CameraController(this.canvas, () => {
        this.emitTelemetryNow();
      });
      this.cameraController = controller;
      controller.update(0, camera);

      window.addEventListener('resize', this.handleResizeBound);
      this.installDebugHandle();

      // Initial render + kick off zero-allocation rAF loop
      this.lastPerfMs = performance.now();
      this.renderFrame();
      this.emitTelemetryNow();
      this.rafId = window.requestAnimationFrame(this.tick);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.backendLabel = 'Init Failed';
      this.onError?.(msg);
      throw err;
    }
  }

  public setPose(index: number): void {
    this.cameraController?.setPose(index);
  }

  public toggleTour(): void {
    this.cameraController?.toggleTour();
  }

  public requestPointerLock(): void {
    this.cameraController?.requestPointerLock();
  }

  public resize(): void {
    if (!this.renderer || !this.camera) return;
    const width = Math.max(1, this.canvas.clientWidth || window.innerWidth);
    const height = Math.max(1, this.canvas.clientHeight || window.innerHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  public dispose(): void {
    this.disposed = true;
    if (this.rafId !== 0) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    window.removeEventListener('resize', this.handleResizeBound);
    if (window.__underwater) {
      delete window.__underwater;
    }
    this.cameraController?.dispose();
    this.cameraController = null;
    this.renderPipeline?.dispose();
    this.renderPipeline = null;
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.geometries.length = 0;
    this.materials.length = 0;
    this.renderer?.dispose();
    this.renderer = null;
  }

  private trackGeom<T extends BufferGeometry>(geom: T): T {
    this.geometries.push(geom);
    return geom;
  }

  private trackMat<T extends Material>(mat: T): T {
    this.materials.push(mat);
    return mat;
  }

  private buildScene(scene: Scene, u: SharedUniforms): void {
    const placements = buildAllPlacements();

    // 0. Underwater sky/abyss dome following camera
    const backdropGeom = this.trackGeom(new SphereGeometry(290, 32, 20));
    const backdropMat = this.trackMat(createBackdropMaterial());
    const backdropMesh = new Mesh(backdropGeom, backdropMat);
    backdropMesh.frustumCulled = false;
    backdropMesh.renderOrder = -100;
    scene.add(backdropMesh);
    this.backdropMesh = backdropMesh;

    // 1. Sculpted Canyon Terrain
    const terrainGeom = this.trackGeom(buildTerrainGeometry(placements.contactProps));
    const terrainMat = this.trackMat(createTerrainMaterial(u));
    const terrainMesh = new Mesh(terrainGeom, terrainMat);
    terrainMesh.castShadow = true;
    terrainMesh.receiveShadow = true;
    scene.add(terrainMesh);

    // 2. Rock Arches, Overhangs & 3 Asymmetrical Floating Boulder Archetypes
    const archGeom = this.trackGeom(buildRockArchGeometry());
    const archMat = this.trackMat(createRockMaterial(u, 0));
    const archesMesh = createStaticInstancedMesh(archGeom, archMat, placements.arches, placements.archCount, 'rock');
    archesMesh.castShadow = true;
    archesMesh.receiveShadow = true;
    scene.add(archesMesh);

    const overhangGeom = this.trackGeom(buildRockOverhangGeometry());
    const overhangMat = this.trackMat(createRockMaterial(u, 1));
    const overhangsMesh = createStaticInstancedMesh(
      overhangGeom,
      overhangMat,
      placements.overhangs,
      placements.overhangCount,
      'rock'
    );
    overhangsMesh.castShadow = true;
    overhangsMesh.receiveShadow = true;
    scene.add(overhangsMesh);

    const boulderMat = this.trackMat(createRockMaterial(u, 2));
    const boulderSets: readonly (readonly [0 | 1 | 2, Float32Array, number])[] = [
      [0, placements.boulders0, placements.boulder0Count],
      [1, placements.boulders1, placements.boulder1Count],
      [2, placements.boulders2, placements.boulder2Count]
    ];
    for (const [variant, data, count] of boulderSets) {
      if (count <= 0) continue;
      const g = this.trackGeom(buildFloatingBoulderGeometry(variant));
      const m = createAnimatedInstancedMesh(g, boulderMat, data, count);
      scene.add(m);
    }

    // 3. Hero Set Pieces: Sunken Shipwreck & Monumental Carved Stone Whale-Fluke
    const shipGeom = this.trackGeom(buildShipwreckGeometry());
    const shipMat = this.trackMat(createHeroMaterial(u, 0));
    const shipMesh = new Mesh(shipGeom, shipMat);
    shipMesh.position.set(SHIP_ANCHOR.x, SHIP_ANCHOR.y, SHIP_ANCHOR.z);
    shipMesh.rotation.set(SHIP_ANCHOR.pitch, SHIP_ANCHOR.yaw, SHIP_ANCHOR.roll, 'YXZ');
    shipMesh.castShadow = true;
    shipMesh.receiveShadow = true;
    scene.add(shipMesh);

    const whaleGeom = this.trackGeom(buildWhaleFlukeGeometry());
    const whaleMat = this.trackMat(createHeroMaterial(u, 1));
    const whaleMesh = new Mesh(whaleGeom, whaleMat);
    whaleMesh.position.set(WHALE_ANCHOR.x, WHALE_ANCHOR.y, WHALE_ANCHOR.z);
    whaleMesh.rotation.set(0, WHALE_ANCHOR.yaw, 0, 'YXZ');
    whaleMesh.castShadow = true;
    whaleMesh.receiveShadow = true;
    scene.add(whaleMesh);

    // 4. Towering Swaying Kelp Forest with Sparkling Green/Gold Micro-Glints
    const kelpGeom = this.trackGeom(buildKelpColumnGeometry());
    const kelpMat = this.trackMat(createKelpMaterial(u));
    const kelpMesh = createAnimatedInstancedMesh(kelpGeom, kelpMat, placements.kelp, placements.kelpCount);
    scene.add(kelpMesh);

    // 5. Reef Flora, Magenta Ground Cover, Barrel Sponges & Corals
    const frondsGeom = this.trackGeom(buildIridescentFrondsGeometry());
    const frondsMat = this.trackMat(createFloraMaterial(u, 0));
    scene.add(createAnimatedInstancedMesh(frondsGeom, frondsMat, placements.fronds, placements.frondCount));

    const fansGeom = this.trackGeom(buildSeaFanGeometry());
    const fansMat = this.trackMat(createFloraMaterial(u, 1));
    scene.add(createAnimatedInstancedMesh(fansGeom, fansMat, placements.seaFans, placements.seaFanCount));

    const magGeom = this.trackGeom(buildMagentaGroundCoverGeometry());
    const magMat = this.trackMat(createFloraMaterial(u, 2));
    const magMesh = createStaticInstancedMesh(magGeom, magMat, placements.magenta, placements.magentaCount, 'flora');
    magMesh.receiveShadow = true;
    scene.add(magMesh);

    const spongeGeom = this.trackGeom(buildBarrelSpongeGeometry());
    const spongeMat = this.trackMat(createFloraMaterial(u, 3));
    const spongeMesh = createStaticInstancedMesh(
      spongeGeom,
      spongeMat,
      placements.sponges,
      placements.spongeCount,
      'sponge'
    );
    spongeMesh.castShadow = true;
    spongeMesh.receiveShadow = true;
    scene.add(spongeMesh);

    const stagGeom = this.trackGeom(buildStaghornCoralGeometry());
    const stagMat = this.trackMat(createFloraMaterial(u, 4));
    const stagMesh = createStaticInstancedMesh(stagGeom, stagMat, placements.staghorn, placements.staghornCount, 'flora');
    stagMesh.castShadow = true;
    stagMesh.receiveShadow = true;
    scene.add(stagMesh);

    const tableGeom = this.trackGeom(buildTableCoralGeometry());
    const tableMat = this.trackMat(createFloraMaterial(u, 5));
    const tableMesh = createStaticInstancedMesh(
      tableGeom,
      tableMat,
      placements.tableCoral,
      placements.tableCoralCount,
      'flora'
    );
    tableMesh.castShadow = true;
    tableMesh.receiveShadow = true;
    scene.add(tableMesh);

    const brainGeom = this.trackGeom(buildBrainCoralGeometry());
    const brainMat = this.trackMat(createFloraMaterial(u, 6));
    const brainMesh = createStaticInstancedMesh(
      brainGeom,
      brainMat,
      placements.brainCoral,
      placements.brainCoralCount,
      'flora'
    );
    brainMesh.castShadow = true;
    brainMesh.receiveShadow = true;
    scene.add(brainMesh);

    // 6. Animated Marine Life: Gliding Manta Rays & Reef Fish Schools
    const mantaGeom = this.trackGeom(buildMantaRayGeometry());
    const mantaMat = this.trackMat(createMantaMaterial(u));
    scene.add(createAnimatedInstancedMesh(mantaGeom, mantaMat, placements.mantas, placements.mantaCount));

    const fishGeom = this.trackGeom(buildFishGeometry());
    const fishMat = this.trackMat(createFishMaterial(u));
    scene.add(createAnimatedInstancedMesh(fishGeom, fishMat, placements.fish, placements.fishCount));

    // 7. Wavy Overhead Water Surface with Physical Snell's Window & TIR Swells
    const waterGeom = this.trackGeom(buildWaterSurfaceGeometry());
    const waterMat = this.trackMat(createWaterSurfaceMaterial(u));
    const waterMesh = new Mesh(waterGeom, waterMat);
    waterMesh.frustumCulled = false;
    scene.add(waterMesh);

    // 8. Volumetric Cathedral God Ray Light Shafts
    const godRayMat = this.trackMat(createGodRayMaterial(u));
    const godRayMesh = buildGodRayInstancedMesh(godRayMat);
    this.geometries.push(godRayMesh.geometry);
    godRayMesh.renderOrder = 10;
    scene.add(godRayMesh);

    // 9. Rising Bubbles, Drifting Marine Snow & Sparkling Kelp Motes
    const quadGeom = this.trackGeom(buildQuadGeometry());
    const particleMat = this.trackMat(createParticleMaterial(u));
    const particleMesh = createAnimatedInstancedMesh(
      quadGeom,
      particleMat,
      placements.particles,
      placements.particleCount
    );
    particleMesh.renderOrder = 20;
    scene.add(particleMesh);
  }

  private readonly tick = (nowMs: number): void => {
    if (this.disposed) return;
    const rawDtMs = Math.max(0.1, Math.min(nowMs - this.lastPerfMs, 100));
    this.lastPerfMs = nowMs;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.9 + rawDtMs * 0.1;

    const dt = rawDtMs * 0.001;
    this.simTime += dt;
    if (this.uniforms) {
      this.uniforms.time.value = this.simTime;
    }
    if (this.cameraController && this.camera) {
      this.cameraController.update(dt, this.camera);
    }
    this.renderFrame();

    if (nowMs - this.lastTelemetryEmitMs >= 250) {
      this.lastTelemetryEmitMs = nowMs;
      this.emitTelemetryNow();
    }

    this.rafId = window.requestAnimationFrame(this.tick);
  };

  private renderFrame(): void {
    if (!this.renderPipeline || !this.camera) return;
    if (this.backdropMesh) {
      this.backdropMesh.position.copy(this.camera.position);
    }
    this.renderPipeline.render();
  }

  private getTelemetrySnapshot(): TelemetrySnapshot {
    const cam = this.cameraController;
    const pos: Vec3Tuple = cam
      ? [cam.position[0] ?? 0, cam.position[1] ?? 0, cam.position[2] ?? 0]
      : [0, 0, 0];
    return {
      fps: Math.round(1000 / Math.max(this.smoothedFrameMs, 0.1)),
      frameMs: Number(this.smoothedFrameMs.toFixed(1)),
      backend: this.backendLabel,
      gpuLabel: this.gpuLabel,
      tourActive: cam?.tourActive ?? false,
      activePose: cam?.activePose ?? null,
      camPos: pos,
      depthBelowSurface: cam ? Math.round(cam.getDepthBelowSurface()) : 0,
      pointerLocked: cam?.pointerLocked ?? false
    };
  }

  private emitTelemetryNow(): void {
    if (!this.onTelemetry) return;
    this.onTelemetry(this.getTelemetrySnapshot());
  }

  private async detectGpuLabel(isWebGPU: boolean): Promise<string> {
    if (!isWebGPU || typeof navigator === 'undefined' || !('gpu' in navigator)) {
      return 'WebGL2 Hardware';
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      const info = adapter?.info;
      if (info) {
        const desc = [info.vendor, info.architecture, info.description].filter((s) => s.length > 0).join(' ');
        if (desc.length > 0) return desc;
      }
    } catch {
      // Fallback label below
    }
    return 'WebGPU GPU';
  }

  private installDebugHandle(): void {
    window.__underwater = {
      setPose: (index: number) => {
        if (index >= 0 && index < CAMERA_POSES.length) {
          this.cameraController?.setPose(index);
          if (this.camera && this.cameraController) {
            this.cameraController.update(0, this.camera);
          }
          this.renderFrame();
        }
      },
      setTourActive: (active: boolean) => {
        this.cameraController?.setTourActive(active);
      },
      setTourTime: (seconds: number) => {
        this.cameraController?.setTourTime(seconds);
        if (this.camera && this.cameraController) {
          this.cameraController.update(0, this.camera);
        }
        this.renderFrame();
      },
      setSimTime: (seconds: number) => {
        this.simTime = seconds;
        if (this.uniforms) {
          this.uniforms.time.value = seconds;
        }
        this.renderFrame();
      },
      getBackend: () => this.backendLabel,
      getTelemetry: () => this.getTelemetrySnapshot(),
      renderNow: () => this.renderFrame()
    };
  }
}
