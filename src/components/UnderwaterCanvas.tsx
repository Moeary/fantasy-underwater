import { useEffect, useRef } from 'react';
import { UnderwaterEngine } from '@/engine/underwaterEngine';
import type { TelemetrySnapshot } from '@/engine/types';

export interface UnderwaterCanvasProps {
  readonly onEngineReady: (engine: UnderwaterEngine | null) => void;
  readonly onTelemetry: (snapshot: TelemetrySnapshot) => void;
  readonly onError: (message: string) => void;
}

export function UnderwaterCanvas({
  onEngineReady,
  onTelemetry,
  onError
}: UnderwaterCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const onEngineReadyRef = useRef(onEngineReady);
  const onTelemetryRef = useRef(onTelemetry);
  const onErrorRef = useRef(onError);

  useEffect(() => {
    onEngineReadyRef.current = onEngineReady;
    onTelemetryRef.current = onTelemetry;
    onErrorRef.current = onError;
  }, [onEngineReady, onTelemetry, onError]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let cancelled = false;
    const engine = new UnderwaterEngine({
      canvas,
      onTelemetry: (snap) => {
        if (!cancelled) onTelemetryRef.current(snap);
      },
      onError: (msg) => {
        if (!cancelled) onErrorRef.current(msg);
      }
    });

    onEngineReadyRef.current(engine);
    void engine.init().catch(() => {
      // Error surfaced via onError callback
    });

    return () => {
      cancelled = true;
      onEngineReadyRef.current(null);
      engine.dispose();
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="underwater-canvas"
      aria-label="Fantasy underwater procedural WebGPU scene"
    />
  );
}
