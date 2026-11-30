# Abyssal Sanctuary — Fantasy Underwater

A real-time, 100% procedural fantasy underwater scene rendered with **Three.js WebGPU + TSL**, **React 19**, **TypeScript**, **Vite 7**, and **Pixi + pnpm**. Zero external textures or 3D model files—all terrain, architecture, flora, marine life, caustics, water optics, and particles are generated procedurally.

## Features

- **WebGPU + TSL Rendering (`three/webgpu` & `three/tsl`)**: Native `WebGPURenderer` with `RenderPipeline` (`pass` + HDR `bloom`), 2048×2048 static sun shadows, and automatic WebGL2 fallback.
- **Underwater Optics & Atmosphere**: Beer-Lambert depth absorption (luminous cyan surface to deep oceanic sapphire), animated domain-warped chromatic caustics, volumetric cathedral god rays, and a 3D Gerstner + capillary ocean surface viewed from below with physical Snell's Window & Total Internal Reflection.
- **Procedural World & Landmarks**: Sculpted canyon floor and arches, floating boulders with crystal clefts, a weathered sunken galleon hull nestled in a drifted sand berm, and a carved limestone whale-fluke sanctuary with glowing runes.
- **Living Reef Ecosystem**: Towering swaying kelp columns with sparkling green/gold micro-glints, iridescent purple/pink fronds & sea fans, magenta coralline ground cover, porous barrel sponges, staghorn/table/3D-labyrinth brain corals, gliding manta rays, schooling reef fish, rising refractive bubbles, marine snow, and kelp motes.
- **Zero-Allocation Free-Fly Camera**: Smooth 60 FPS+ free-fly controller and 60-second closed-spline tour.

## Controls

| Input | Action |
| --- | --- |
| `W` `A` `S` `D` / Arrow keys | Move |
| `Q` / `E` (or `C` / `Space`) | Dive down / rise up |
| `Shift` | Sprint |
| Left-click drag / **Mouse Look Lock** | Look around |
| `1` – `6` | Jump to fixed camera poses |
| `T` | Toggle 60s closed-spline fly-through tour |
| `H` | Toggle HUD visibility |

## Development

Managed with [Pixi](https://pixi.sh/) and `pnpm`:

```bash
pixi install
pixi run pnpm install
pixi run dev      # Start Vite dev server (http://127.0.0.1:5189)
pixi run check    # Run typecheck, strict lint, Vitest unit tests, and production build
pixi run build    # Build production bundle into dist/
pixi run preview  # Preview dist/ locally
```
