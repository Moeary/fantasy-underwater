import { CAMERA_POSES } from '@/engine/world';
import type { TelemetrySnapshot } from '@/engine/types';

export interface HudOverlayProps {
  readonly telemetry: TelemetrySnapshot;
  readonly visible: boolean;
  readonly onToggleVisible: () => void;
  readonly onSelectPose: (index: number) => void;
  readonly onToggleTour: () => void;
  readonly onRequestPointerLock: () => void;
}

export function HudOverlay({
  telemetry,
  visible,
  onToggleVisible,
  onSelectPose,
  onToggleTour,
  onRequestPointerLock
}: HudOverlayProps) {
  if (!visible) {
    return (
      <button
        type="button"
        className="hud-restore-btn"
        onClick={onToggleVisible}
        title="Show HUD (H)"
      >
        Show HUD (H)
      </button>
    );
  }

  return (
    <div className="hud-root">
      <header className="hud-topbar">
        <div className="hud-brand">
          <div className="hud-title">Abyssal Sanctuary</div>
          <div className="hud-subtitle">Procedural Fantasy Underwater · Three.js WebGPU + TSL</div>
        </div>

        <div className="hud-telemetry">
          <span className="hud-pill hud-pill-accent">{telemetry.backend}</span>
          <span className="hud-pill">{telemetry.fps} FPS</span>
          <span className="hud-pill">{telemetry.frameMs.toFixed(1)} ms</span>
          <span className="hud-pill">Depth {telemetry.depthBelowSurface} m</span>
          <button
            type="button"
            className="hud-icon-btn"
            onClick={onToggleVisible}
            title="Hide HUD (H)"
          >
            Hide (H)
          </button>
        </div>
      </header>

      <footer className="hud-bottom">
        <div className="hud-controls-card">
          <div className="hud-controls-row">
            <span><kbd>WASD</kbd> Move</span>
            <span><kbd>Q</kbd>/<kbd>E</kbd> Down/Up</span>
            <span><kbd>Shift</kbd> Sprint</span>
            <span><kbd>Drag</kbd> Look</span>
            <span><kbd>1-6</kbd> Poses</span>
            <span><kbd>T</kbd> Tour</span>
          </div>
          <div className="hud-controls-actions">
            <button
              type="button"
              className={`hud-btn ${telemetry.pointerLocked ? 'hud-btn-active' : ''}`}
              onClick={onRequestPointerLock}
            >
              {telemetry.pointerLocked ? 'Pointer Locked (Esc to release)' : 'Mouse Look Lock'}
            </button>
            <button
              type="button"
              className={`hud-btn ${telemetry.tourActive ? 'hud-btn-active' : ''}`}
              onClick={onToggleTour}
            >
              {telemetry.tourActive ? 'Stop 60s Tour (T)' : 'Start 60s Tour (T)'}
            </button>
          </div>
        </div>

        <nav className="hud-poses" aria-label="Camera Poses">
          {CAMERA_POSES.map((pose, index) => {
            const active = !telemetry.tourActive && telemetry.activePose === index;
            return (
              <button
                key={pose.name}
                type="button"
                className={`hud-pose-btn ${active ? 'hud-pose-btn-active' : ''}`}
                onClick={() => onSelectPose(index)}
                title={pose.name}
              >
                <span className="hud-pose-num">{index + 1}</span>
                <span className="hud-pose-label">{pose.name}</span>
              </button>
            );
          })}
        </nav>
      </footer>
    </div>
  );
}
