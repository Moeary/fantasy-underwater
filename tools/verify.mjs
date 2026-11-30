import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const distDir = path.join(root, 'dist');
if (!fs.existsSync(path.join(distDir, 'index.html'))) {
  console.error('dist/index.html not found. Run `pixi run build` first.');
  process.exit(1);
}

const outArg = process.argv.find((a) => a.startsWith('--out='))?.split('=')[1];
const outDir = outArg ? path.resolve(outArg) : path.join(root, 'renders', 'three-webgpu');
fs.mkdirSync(outDir, { recursive: true });

const mimeTypes = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml'
};

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
  const filePath = path.join(distDir, rel);
  if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
    const ext = path.extname(filePath);
    res.writeHead(200, { 'Content-Type': mimeTypes[ext] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  } else {
    res.writeHead(404);
    res.end('Not found');
  }
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const httpPort = server.address().port;
const cdpPort = 9250 + Math.floor(Math.random() * 40);
const userDataDir = path.join(os.tmpdir(), 'chrome-three-underwater-' + Date.now());
fs.mkdirSync(userDataDir, { recursive: true });

const chromePath = process.env.CHROME_PATH || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const chrome = spawn(
  chromePath,
  [
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${userDataDir}`,
    '--headless=new',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--disable-gpu-vsync',
    '--use-angle=d3d11',
    '--window-size=1920,1080',
    '--force-device-scale-factor=1',
    '--no-first-run',
    '--no-default-browser-check',
    `http://localhost:${httpPort}/`
  ],
  { stdio: ['ignore', 'pipe', 'pipe'] }
);
chrome.stderr.on('data', (d) => {
  const s = String(d).trim();
  if (s.includes('ERROR') || s.includes('FATAL') || s.includes('DevTools')) {
    console.log('[chrome]', s.slice(0, 300));
  }
});

async function waitForDevTools(retries = 60) {
  for (let i = 0; i < retries; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${cdpPort}/json/list`);
      if (res.ok) {
        const list = await res.json();
        const page = list.find((t) => t.type === 'page' && t.url.includes(`localhost:${httpPort}`));
        if (page) return page;
      }
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error('Chrome DevTools page not ready');
}

const consoleErrors = [];
const consoleWarnings = [];

try {
  const page = await waitForDevTools();
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve);
    ws.addEventListener('error', reject);
  });

  let nextId = 1;
  const pending = new Map();
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    } else if (msg.method === 'Runtime.consoleAPICalled') {
      const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
      if (msg.params.type === 'error') {
        consoleErrors.push(text);
        console.log('[console.error]', text);
      } else if (msg.params.type === 'warning') {
        consoleWarnings.push(text);
      }
    } else if (msg.method === 'Runtime.exceptionThrown') {
      const ex = msg.params.exceptionDetails;
      const errText = ex?.exception?.description || ex?.text || 'Uncaught exception';
      consoleErrors.push(errText);
      console.log('[exception]', errText);
    }
  });

  const cdp = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });

  await cdp('Page.enable');
  await cdp('Runtime.enable');
  await cdp('Emulation.setDeviceMetricsOverride', {
    width: 1920,
    height: 1080,
    deviceScaleFactor: 1,
    mobile: false
  });

  // Wait for window.__underwater to initialize
  let ready = false;
  for (let i = 0; i < 40; i++) {
    const res = await cdp('Runtime.evaluate', {
      expression: 'Boolean(window.__underwater && window.__underwater.getBackend() !== "Initializing...")',
      returnByValue: true
    });
    if (res?.result?.value === true) {
      ready = true;
      break;
    }
    await new Promise((r) => setTimeout(r, 250));
  }

  if (!ready) {
    throw new Error('Underwater engine did not initialize within timeout. Errors: ' + consoleErrors.join(' | '));
  }

  // Let a few frames render for telemetry warmup
  await new Promise((r) => setTimeout(r, 900));

  const infoRes = await cdp('Runtime.evaluate', {
    expression: 'JSON.stringify({ backend: window.__underwater.getBackend(), telemetry: window.__underwater.getTelemetry() })',
    returnByValue: true
  });
  console.log('Engine status:', infoRes?.result?.value);

  // Capture Pose 1 with HUD visible, then poses 1..6 cleanly
  const shotHud = await cdp('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(path.join(outDir, 'pose_1_hud.png'), Buffer.from(shotHud.data, 'base64'));

  // Hide HUD via key 'H' for clean scene captures
  await cdp('Runtime.evaluate', {
    expression: 'window.dispatchEvent(new KeyboardEvent("keydown", { code: "KeyH" }))'
  });

  for (const poseIdx of [0, 1, 2, 3, 5]) {
    await cdp('Runtime.evaluate', {
      expression: `window.__underwater.setSimTime(4.0); window.__underwater.setPose(${poseIdx});`
    });
    await new Promise((r) => setTimeout(r, 250));
    const shot = await cdp('Page.captureScreenshot', { format: 'png' });
    const file = path.join(outDir, `pose_${poseIdx + 1}.png`);
    fs.writeFileSync(file, Buffer.from(shot.data, 'base64'));
    console.log('Saved', file);
  }

  console.log('Console errors:', consoleErrors.length);
  if (consoleErrors.length > 0) {
    console.error(consoleErrors.join('\n'));
  }
  console.log('Console warnings:', consoleWarnings.length);
  if (consoleWarnings.length > 0) {
    console.log(consoleWarnings.slice(0, 10).join('\n'));
  }

  ws.close();
  if (consoleErrors.length > 0) {
    process.exitCode = 1;
  }
} finally {
  chrome.kill();
  server.closeAllConnections?.();
  server.close();
  try {
    fs.rmSync(userDataDir, { recursive: true, force: true });
  } catch {
    // ignore locked temp file on Windows
  }
}
