import * as THREE from 'three';
import type { MaterialFinish } from '../types/studio';

interface TexturePair {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
}

const cache = new Map<string, TexturePair>();

function createNoiseCanvas(size: number, drawFn: (ctx: CanvasRenderingContext2D, s: number) => void): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    drawFn(ctx, size);
  }
  return canvas;
}

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

export function getFinishTexturePair(
  finish: MaterialFinish,
  maxAnisotropy = 4,
): TexturePair {
  const cached = cache.get(finish);
  if (cached) return cached;

  const size = finish === 'snakeskin' || finish === 'butterfly_leather' ? 512 : 256;
  const rand = seededRandom(finish.split('').reduce((a, c) => a + c.charCodeAt(0) * 31, 17));

  const colorCanvas = createNoiseCanvas(size, (ctx, s) => {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, s, s);

    if (finish === 'wood') {
      for (let y = 0; y < s; y++) {
        const wave = Math.sin(y * 0.14 + Math.sin(y * 0.03) * 3) * 16;
        const v = Math.max(185, Math.min(255, Math.round(225 + wave + (rand() - 0.5) * 14)));
        ctx.fillStyle = `rgb(${v}, ${Math.round(v * 0.96)}, ${Math.round(v * 0.92)})`;
        ctx.fillRect(0, y, s, 1);
      }
      ctx.strokeStyle = 'rgba(90, 60, 35, 0.12)';
      for (let i = 0; i < 24; i++) {
        const y0 = rand() * s;
        ctx.beginPath();
        ctx.moveTo(0, y0);
        ctx.bezierCurveTo(s * 0.33, y0 + (rand() - 0.5) * 14, s * 0.66, y0 + (rand() - 0.5) * 14, s, y0);
        ctx.stroke();
      }
    } else if (finish === 'metal') {
      for (let y = 0; y < s; y++) {
        const v = Math.round(230 + (rand() - 0.5) * 26);
        ctx.fillStyle = `rgb(${v},${v},${v})`;
        ctx.fillRect(0, y, s, 1);
      }
      ctx.fillStyle = 'rgba(255,255,255,0.12)';
      for (let i = 0; i < 180; i++) {
        ctx.fillRect(rand() * s, rand() * s, 20 + rand() * 50, 1);
      }
    } else if (finish === 'fabric') {
      ctx.fillStyle = '#efefef';
      ctx.fillRect(0, 0, s, s);
      for (let y = 0; y < s; y += 4) {
        for (let x = 0; x < s; x += 4) {
          const alt = ((x + y) / 4) % 2 === 0;
          const v = alt ? 242 : 216;
          ctx.fillStyle = `rgb(${v},${v},${v})`;
          ctx.fillRect(x, y, 3, 3);
        }
      }
    } else if (finish === 'leather') {
      ctx.fillStyle = '#e8e8e8';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 900; i++) {
        const v = Math.round(200 + rand() * 50);
        ctx.fillStyle = `rgb(${v},${v},${v})`;
        ctx.beginPath();
        ctx.arc(rand() * s, rand() * s, 1.5 + rand() * 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (finish === 'snakeskin') {
      // High-contrast silver-grey python diamond scales (Urban Reign Brad Hawk jacket)
      ctx.fillStyle = '#c8ccd2';
      ctx.fillRect(0, 0, s, s);
      const cols = 16;
      const rows = 22;
      const cw = s / cols;
      const ch = s / rows;
      for (let r = -1; r <= rows; r++) {
        const offsetX = (r % 2 === 0 ? 0 : cw * 0.5);
        for (let c = -1; c <= cols; c++) {
          const cx = c * cw + offsetX;
          const cy = r * ch;
          const patchWave =
            Math.sin(cx * 0.032 + Math.cos(cy * 0.025) * 1.4) *
            Math.cos(cy * 0.028);
          const isDarkPatch = patchWave > 0.22;
          const baseV = isDarkPatch
            ? Math.round(62 + rand() * 48)
            : Math.round(188 + rand() * 56);

          ctx.beginPath();
          ctx.moveTo(cx, cy - ch * 0.54);
          ctx.lineTo(cx + cw * 0.52, cy);
          ctx.lineTo(cx, cy + ch * 0.54);
          ctx.lineTo(cx - cw * 0.52, cy);
          ctx.closePath();

          const grad = ctx.createRadialGradient(cx, cy - ch * 0.12, 1, cx, cy, cw * 0.58);
          const hi = Math.min(252, baseV + 34);
          const lo = Math.max(24, baseV - 42);
          grad.addColorStop(0, `rgb(${hi},${hi},${hi})`);
          grad.addColorStop(0.75, `rgb(${baseV},${baseV},${baseV})`);
          grad.addColorStop(1, `rgb(${lo},${lo},${lo})`);
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.strokeStyle = 'rgba(20, 22, 28, 0.72)';
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      }
    } else if (finish === 'butterfly_leather') {
      // Sleek charcoal-black leather with silver-grey ornate butterfly thigh filigree (Shun Ying Lee pants)
      ctx.fillStyle = '#262a34';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 1600; i++) {
        const v = Math.round(30 + rand() * 24);
        ctx.fillStyle = `rgba(${v},${v + 2},${v + 6},0.5)`;
        ctx.beginPath();
        ctx.arc(rand() * s, rand() * s, 1 + rand() * 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      // Draw stylized silver butterfly motif repeated cleanly
      const drawButterfly = (bx: number, by: number, scale: number, rot: number) => {
        ctx.save();
        ctx.translate(bx, by);
        ctx.rotate(rot);
        ctx.scale(scale, scale);
        ctx.strokeStyle = 'rgba(222, 228, 238, 0.92)';
        ctx.fillStyle = 'rgba(186, 194, 206, 0.34)';
        ctx.lineWidth = 4;

        for (const side of [-1, 1]) {
          // Upper wing
          ctx.beginPath();
          ctx.moveTo(0, -6);
          ctx.bezierCurveTo(side * 36, -64, side * 96, -54, side * 88, -6);
          ctx.bezierCurveTo(side * 80, 18, side * 34, 18, 0, 4);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          // Upper wing inner filigree loop
          ctx.beginPath();
          ctx.ellipse(side * 48, -22, 20, 11, side * -0.35, 0, Math.PI * 2);
          ctx.stroke();

          // Lower wing
          ctx.beginPath();
          ctx.moveTo(0, 6);
          ctx.bezierCurveTo(side * 44, 16, side * 72, 52, side * 46, 76);
          ctx.bezierCurveTo(side * 24, 92, side * 8, 56, 0, 26);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          // Lower wing teardrop cutout
          ctx.beginPath();
          ctx.ellipse(side * 34, 46, 12, 16, side * 0.45, 0, Math.PI * 2);
          ctx.stroke();
        }
        // Body & antennae
        ctx.fillStyle = 'rgba(235, 240, 248, 0.95)';
        ctx.beginPath();
        ctx.ellipse(0, 8, 5, 30, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      };
      drawButterfly(s * 0.5, s * 0.5, 1.35, -0.18);
      drawButterfly(s * 0.14, s * 0.18, 0.55, 0.25);
      drawButterfly(s * 0.86, s * 0.82, 0.55, -0.3);
    } else if (finish === 'stone') {
      ctx.fillStyle = '#e5e5e5';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 1400; i++) {
        const v = Math.round(170 + rand() * 80);
        ctx.fillStyle = `rgba(${v},${v},${v},0.45)`;
        ctx.fillRect(rand() * s, rand() * s, 2 + rand() * 4, 2 + rand() * 4);
      }
    } else if (finish === 'skin') {
      ctx.fillStyle = '#faf7f5';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 500; i++) {
        const v = Math.round(238 + rand() * 17);
        ctx.fillStyle = `rgba(${v},${v - 4},${v - 6},0.4)`;
        ctx.fillRect(rand() * s, rand() * s, 2, 2);
      }
    } else {
      for (let i = 0; i < 350; i++) {
        const v = Math.round(240 + rand() * 15);
        ctx.fillStyle = `rgba(${v},${v},${v},0.35)`;
        ctx.fillRect(rand() * s, rand() * s, 3, 3);
      }
    }
  });

  const bumpCanvas = createNoiseCanvas(size, (ctx, s) => {
    ctx.drawImage(colorCanvas, 0, 0, s, s);
  });

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = maxAnisotropy;
  map.needsUpdate = true;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.colorSpace = THREE.NoColorSpace;
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.anisotropy = maxAnisotropy;
  bumpMap.needsUpdate = true;

  const pair = { map, bumpMap };
  cache.set(finish, pair);
  return pair;
}

export function drawSmartUvMap(
  canvas: HTMLCanvasElement,
  partNames: string[],
  mode: 'atlas' | 'checker',
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Dark studio UV background
  ctx.fillStyle = '#12151c';
  ctx.fillRect(0, 0, w, h);

  const cells = 8;
  const cellW = w / cells;
  const cellH = h / cells;

  if (mode === 'checker') {
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        const dark = (x + y) % 2 === 0;
        ctx.fillStyle = dark ? '#1d222e' : '#2a3242';
        ctx.fillRect(x * cellW, y * cellH, cellW, cellH);
      }
    }
  } else {
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= cells; i++) {
      ctx.beginPath();
      ctx.moveTo(i * cellW, 0);
      ctx.lineTo(i * cellW, h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i * cellH);
      ctx.lineTo(w, i * cellH);
      ctx.stroke();
    }
  }

  // Pack UV islands cleanly in grid
  const count = Math.max(1, Math.min(partNames.length, 16));
  const cols = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / cols);
  const pad = 6;
  const islandW = (w - pad * (cols + 1)) / cols;
  const islandH = (h - pad * (rows + 1)) / rows;

  for (let i = 0; i < count; i++) {
    const c = i % cols;
    const r = Math.floor(i / cols);
    const x = pad + c * (islandW + pad);
    const y = pad + r * (islandH + pad);

    ctx.fillStyle = 'rgba(20, 184, 166, 0.14)';
    ctx.strokeStyle = 'rgba(45, 212, 191, 0.65)';
    ctx.lineWidth = 1.25;
    ctx.fillRect(x, y, islandW, islandH);
    ctx.strokeRect(x, y, islandW, islandH);

    // Sub-wire UV grid inside island
    ctx.strokeStyle = 'rgba(45, 212, 191, 0.25)';
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(x + islandW * 0.5, y);
    ctx.lineTo(x + islandW * 0.5, y + islandH);
    ctx.moveTo(x, y + islandH * 0.5);
    ctx.lineTo(x + islandW, y + islandH * 0.5);
    ctx.stroke();

    const label = (partNames[i] || `Island ${i + 1}`).slice(0, 12);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillText(label, x + 5, y + 14);
  }
}
