export type Vec3Tuple = [number, number, number];
export type Vec4Tuple = [number, number, number, number];

export interface ShipAnchor {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly yaw: number;
  readonly pitch: number;
  readonly roll: number;
}

export interface WhaleAnchor {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly yaw: number;
}

export interface RockArchSpec {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly yaw: number;
  readonly span: number;
  readonly height: number;
  readonly thick: number;
  readonly kind: number;
}

export interface RockOverhangSpec {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly yaw: number;
  readonly sx: number;
  readonly sy: number;
  readonly sz: number;
}

export interface FloatingBoulderSpec {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly s: number;
  readonly yaw: number;
  readonly phase: number;
  readonly amp: number;
  readonly kind: 0 | 1 | 2;
}

export interface CameraPose {
  readonly name: string;
  readonly pos: Vec3Tuple;
  readonly target: Vec3Tuple;
}

export interface ContactProp {
  readonly x: number;
  readonly z: number;
  readonly radius: number;
}

/**
 * Packed 12-float instance record:
 * [0..3]  posScale (x, y, z, scale)
 * [4..7]  rotExtra (yaw/rx, pitch/rz, roll/va, extra/spd)
 * [8..11] style    (varA/phase, phase/radOff, varB/vOff, aux/pal)
 */
export type InstanceRecord = readonly [
  number, number, number, number,
  number, number, number, number,
  number, number, number, number
];

export interface WorldPlacements {
  readonly arches: Float32Array;
  readonly archCount: number;
  readonly overhangs: Float32Array;
  readonly overhangCount: number;
  readonly boulders0: Float32Array;
  readonly boulder0Count: number;
  readonly boulders1: Float32Array;
  readonly boulder1Count: number;
  readonly boulders2: Float32Array;
  readonly boulder2Count: number;
  readonly kelp: Float32Array;
  readonly kelpCount: number;
  readonly fronds: Float32Array;
  readonly frondCount: number;
  readonly seaFans: Float32Array;
  readonly seaFanCount: number;
  readonly magenta: Float32Array;
  readonly magentaCount: number;
  readonly sponges: Float32Array;
  readonly spongeCount: number;
  readonly staghorn: Float32Array;
  readonly staghornCount: number;
  readonly tableCoral: Float32Array;
  readonly tableCoralCount: number;
  readonly brainCoral: Float32Array;
  readonly brainCoralCount: number;
  readonly mantas: Float32Array;
  readonly mantaCount: number;
  readonly fish: Float32Array;
  readonly fishCount: number;
  readonly particles: Float32Array;
  readonly particleCount: number;
  readonly contactProps: readonly ContactProp[];
}

export interface TelemetrySnapshot {
  readonly fps: number;
  readonly frameMs: number;
  readonly backend: string;
  readonly gpuLabel: string;
  readonly tourActive: boolean;
  readonly activePose: number | null;
  readonly camPos: Vec3Tuple;
  readonly depthBelowSurface: number;
  readonly pointerLocked: boolean;
}
