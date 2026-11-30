import { useCallback, useEffect, useRef, useState } from 'react';
import { HudOverlay } from '@/components/HudOverlay';
import { UnderwaterCanvas } from '@/components/UnderwaterCanvas';
import type { UnderwaterEngine } from '@/engine/underwaterEngine';
import type { TelemetrySnapshot } from '@/engine/types';

const INITIAL_TELEMETRY: TelemetrySnapshot = {
  fps: 0,
  frameMs: 0,
  backend: 'Initializing WebGPU...',
  gpuLabel: '',
  tourActive: false,
  activePose: 0,
  camPos: [0, 0, 0],
  depthBelowSurface: 40,
  pointerLocked: false
};

export function App() {
  const engineRef = useRef<UnderwaterEngine | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(INITIAL_TELEMETRY);
  const [hudVisible, setHudVisible] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const handleEngineReady = useCallback((engine: UnderwaterEngine | null) => {
    engineRef.current = engine;
  }, []);

  const handleTelemetry = useCallback((snapshot: TelemetrySnapshot) => {
    setTelemetry(snapshot);
  }, []);

  const handleError = useCallback((message: string) => {
    setErrorMessage(message);
  }, []);

  const handleToggleHud = useCallback(() => {
    setHudVisible((prev) => !prev);
  }, []);

  const handleSelectPose = useCallback((index: number) => {
    engineRef.current?.setPose(index);
  }, []);

  const handleToggleTour = useCallback(() => {
    engineRef.current?.toggleTour();
  }, []);

  const handleRequestPointerLock = useCallback(() => {
    engineRef.current?.requestPointerLock();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return;
      }
      if (e.code === 'KeyH') {
        setHudVisible((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  return (
    <main className="app-shell">
      <UnderwaterCanvas
        onEngineReady={handleEngineReady}
        onTelemetry={handleTelemetry}
        onError={handleError}
      />

      {errorMessage ? (
        <div className="error-banner" role="alert">
          <div className="error-card">
            <h1>WebGPU Renderer Unavailable</h1>
            <p>{errorMessage}</p>
          </div>
        </div>
      ) : (
        <HudOverlay
          telemetry={telemetry}
          visible={hudVisible}
          onToggleVisible={handleToggleHud}
          onSelectPose={handleSelectPose}
          onToggleTour={handleToggleTour}
          onRequestPointerLock={handleRequestPointerLock}
        />
      )}
    </main>
  );
}
