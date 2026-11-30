import { Vector3, type PerspectiveCamera } from 'three/webgpu';
import { clamp, evalClosedSpline } from './math';
import { CAMERA_POSES, TOUR_POS_KNOTS, TOUR_TGT_KNOTS, WATER_Y, clampCameraPos } from './world';
import type { Vec3Tuple } from './types';

export const TOUR_DURATION_SECONDS = 60.0;

export class CameraController {
  public readonly position = new Float32Array(3);
  public readonly forward = new Float32Array(3);
  public yaw = 0;
  public pitch = 0;
  public tourActive = false;
  public tourTime = 0;
  public activePose: number | null = 0;
  public pointerLocked = false;

  private readonly keys = new Set<string>();
  private readonly right = new Float32Array(3);
  private readonly tmpPos = new Float32Array(3);
  private readonly tmpTgt = new Float32Array(3);
  private readonly tmpClamp: Vec3Tuple = [0, 0, 0];
  private readonly lookTarget = new Vector3();
  private dragging = false;
  private lastMouseX = 0;
  private lastMouseY = 0;
  private readonly canvas: HTMLCanvasElement;
  private readonly onPoseOrTourChange?: () => void;

  private readonly handleKeyDown: (e: KeyboardEvent) => void;
  private readonly handleKeyUp: (e: KeyboardEvent) => void;
  private readonly handleBlur: () => void;
  private readonly handlePointerLockChange: () => void;
  private readonly handleMouseDown: (e: MouseEvent) => void;
  private readonly handleMouseUp: () => void;
  private readonly handleMouseMove: (e: MouseEvent) => void;

  public constructor(canvas: HTMLCanvasElement, onPoseOrTourChange?: () => void) {
    this.canvas = canvas;
    this.onPoseOrTourChange = onPoseOrTourChange;

    this.handleKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return;
      }
      this.keys.add(e.code);
      if (e.code === 'KeyT') {
        this.toggleTour();
      } else if (e.code.startsWith('Digit')) {
        const idx = Number.parseInt(e.code.slice(5), 10) - 1;
        if (idx >= 0 && idx < CAMERA_POSES.length) {
          this.setPose(idx);
        }
      }
    };

    this.handleKeyUp = (e: KeyboardEvent) => {
      this.keys.delete(e.code);
    };

    this.handleBlur = () => {
      this.keys.clear();
      this.dragging = false;
    };

    this.handlePointerLockChange = () => {
      this.pointerLocked = document.pointerLockElement === this.canvas;
      this.onPoseOrTourChange?.();
    };

    this.handleMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      this.dragging = true;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
    };

    this.handleMouseUp = () => {
      this.dragging = false;
    };

    this.handleMouseMove = (e: MouseEvent) => {
      if (this.pointerLocked) {
        this.applyLookDelta(e.movementX, e.movementY);
      } else if (this.dragging) {
        const dx = e.clientX - this.lastMouseX;
        const dy = e.clientY - this.lastMouseY;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
        this.applyLookDelta(dx, dy);
      }
    };

    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
    document.addEventListener('pointerlockchange', this.handlePointerLockChange);
    this.canvas.addEventListener('mousedown', this.handleMouseDown);
    window.addEventListener('mouseup', this.handleMouseUp);
    window.addEventListener('mousemove', this.handleMouseMove);

    this.setPose(0);
  }

  public requestPointerLock(): void {
    if (document.pointerLockElement !== this.canvas && typeof this.canvas.requestPointerLock === 'function') {
      void Promise.resolve(this.canvas.requestPointerLock()).catch(() => {
        // Ignore user-gesture rejection in automated or restricted contexts
      });
    }
  }

  public setPose(index: number): void {
    const pose = CAMERA_POSES[clamp(index, 0, CAMERA_POSES.length - 1)];
    if (!pose) return;
    this.tourActive = false;
    this.activePose = clamp(index, 0, CAMERA_POSES.length - 1);
    this.setLookAt(pose.pos[0], pose.pos[1], pose.pos[2], pose.target[0], pose.target[1], pose.target[2]);
    this.onPoseOrTourChange?.();
  }

  public toggleTour(): void {
    this.setTourActive(!this.tourActive);
  }

  public setTourActive(active: boolean): void {
    this.tourActive = active;
    if (active) {
      this.activePose = null;
    }
    this.onPoseOrTourChange?.();
  }

  public setTourTime(seconds: number): void {
    this.tourActive = true;
    this.activePose = null;
    this.tourTime = ((seconds % TOUR_DURATION_SECONDS) + TOUR_DURATION_SECONDS) % TOUR_DURATION_SECONDS;
    this.evaluateTourAt(this.tourTime);
  }

  public setLookAt(px: number, py: number, pz: number, tx: number, ty: number, tz: number): void {
    this.position[0] = px;
    this.position[1] = py;
    this.position[2] = pz;
    const dx = tx - px;
    const dy = ty - py;
    const dz = tz - pz;
    const horiz = Math.hypot(dx, dz) || 1e-5;
    this.yaw = Math.atan2(dx, dz);
    this.pitch = clamp(Math.atan2(dy, horiz), -1.42, 1.42);
    this.updateBasis();
  }

  public update(dt: number, camera: PerspectiveCamera): void {
    if (this.tourActive) {
      this.tourTime = (this.tourTime + dt) % TOUR_DURATION_SECONDS;
      this.evaluateTourAt(this.tourTime);
    } else {
      const moveForward =
        (this.keys.has('KeyW') || this.keys.has('ArrowUp') ? 1 : 0) -
        (this.keys.has('KeyS') || this.keys.has('ArrowDown') ? 1 : 0);
      const moveRight =
        (this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0) -
        (this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0);
      const moveUp =
        (this.keys.has('KeyE') || this.keys.has('Space') ? 1 : 0) -
        (this.keys.has('KeyQ') || this.keys.has('KeyC') ? 1 : 0);

      if (moveForward !== 0 || moveRight !== 0 || moveUp !== 0) {
        this.activePose = null;
        const speed = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 28.0 : 12.5;
        let vx = this.forward[0] * moveForward + this.right[0] * moveRight;
        let vy = this.forward[1] * moveForward + moveUp;
        let vz = this.forward[2] * moveForward + this.right[2] * moveRight;
        const len = Math.hypot(vx, vy, vz);
        if (len > 1e-4) {
          const stepDist = (speed * dt) / len;
          vx *= stepDist;
          vy *= stepDist;
          vz *= stepDist;
          this.tmpClamp[0] = this.position[0] + vx;
          this.tmpClamp[1] = this.position[1] + vy;
          this.tmpClamp[2] = this.position[2] + vz;
          clampCameraPos(this.tmpClamp);
          this.position[0] = this.tmpClamp[0];
          this.position[1] = this.tmpClamp[1];
          this.position[2] = this.tmpClamp[2];
        }
      }
      this.updateBasis();
    }

    camera.position.set(this.position[0], this.position[1], this.position[2]);
    this.lookTarget.set(
      this.position[0] + this.forward[0] * 10.0,
      this.position[1] + this.forward[1] * 10.0,
      this.position[2] + this.forward[2] * 10.0
    );
    camera.lookAt(this.lookTarget);
  }

  public getDepthBelowSurface(): number {
    return Math.max(0, WATER_Y - this.position[1]);
  }

  public dispose(): void {
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
    document.removeEventListener('pointerlockchange', this.handlePointerLockChange);
    this.canvas.removeEventListener('mousedown', this.handleMouseDown);
    window.removeEventListener('mouseup', this.handleMouseUp);
    window.removeEventListener('mousemove', this.handleMouseMove);
    this.keys.clear();
  }

  private applyLookDelta(dx: number, dy: number): void {
    if (dx === 0 && dy === 0) return;
    if (this.tourActive) {
      this.tourActive = false;
      this.onPoseOrTourChange?.();
    }
    this.activePose = null;
    this.yaw -= dx * 0.0024;
    this.pitch = clamp(this.pitch - dy * 0.0024, -1.42, 1.42);
    this.updateBasis();
  }

  private evaluateTourAt(seconds: number): void {
    const u01 = seconds / TOUR_DURATION_SECONDS;
    evalClosedSpline(this.tmpPos, TOUR_POS_KNOTS, u01);
    evalClosedSpline(this.tmpTgt, TOUR_TGT_KNOTS, u01);
    this.tmpClamp[0] = this.tmpPos[0];
    this.tmpClamp[1] = this.tmpPos[1];
    this.tmpClamp[2] = this.tmpPos[2];
    clampCameraPos(this.tmpClamp);
    this.setLookAt(
      this.tmpClamp[0],
      this.tmpClamp[1],
      this.tmpClamp[2],
      this.tmpTgt[0],
      this.tmpTgt[1],
      this.tmpTgt[2]
    );
  }

  private updateBasis(): void {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);
    this.forward[0] = sy * cp;
    this.forward[1] = sp;
    this.forward[2] = cy * cp;
    // Right = normalize(cross(forward, up(0,1,0))) = (-forward.z, 0, forward.x)
    const rx = -this.forward[2];
    const rz = this.forward[0];
    const rl = Math.hypot(rx, rz) || 1;
    this.right[0] = rx / rl;
    this.right[1] = 0;
    this.right[2] = rz / rl;
  }
}
