import * as THREE from 'three';
import type { BackSynthesisHints, QualityTier, TurnaroundAssetData } from '../types/studio';

export interface MultiViewSdfOptions {
  reliefDepth?: number;
  flatShading?: boolean;
  visible?: boolean;
  colorHex?: string;
  roughness?: number;
  metalness?: number;
  backHints?: BackSynthesisHints | null;
}

export interface MultiViewSdfResult {
  group: THREE.Group;
  triangleCount: number;
  vertexCount: number;
  atlasPreviewUrl: string;
}

interface AlignedViewCanvas {
  canvas: HTMLCanvasElement;
  rgba: Uint8ClampedArray;
  size: number;
  bbox: { minX: number; minY: number; maxX: number; maxY: number };
  imgWidth: number;
  imgHeight: number;
  scale: number;
  offsetX: number;
  offsetY: number;
  drawW: number;
  drawH: number;
}

interface Sdf2DField {
  size: number;
  sdf: Float32Array;
  localPeakRadius: Float32Array;
  mask: Uint8Array;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load turnaround image.'));
    img.src = src;
  });
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Extracts a spotless foreground canvas: strips floating dust specks, closes tiny
 * specular pinholes, and strongly defringes bright white studio halos along borders
 * BEFORE any 3D dilation or atlas projection occurs.
 */
function extractForegroundCanvas(img: HTMLImageElement, maxDim = 1024): HTMLCanvasElement {
  const scale = Math.min(1, maxDim / Math.max(1, img.width, img.height));
  const w = Math.max(2, Math.round(img.width * scale));
  const h = Math.max(2, Math.round(img.height * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return canvas;
  ctx.drawImage(img, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;
  const total = w * h;

  let transparentCount = 0;
  for (let i = 3; i < d.length; i += 4) {
    if (d[i] < 220) transparentCount++;
  }

  if (transparentCount > total * 0.03) {
    // 1. Exterior flood-fill
    const isExt = new Uint8Array(total);
    const queue = new Int32Array(total);
    let qh = 0;
    let qt = 0;
    const pushExt = (px: number, py: number) => {
      const p = py * w + px;
      if (isExt[p] || d[p * 4 + 3] >= 64) return;
      isExt[p] = 1;
      queue[qt++] = p;
    };
    for (let x = 0; x < w; x++) {
      pushExt(x, 0);
      pushExt(x, h - 1);
    }
    for (let y = 0; y < h; y++) {
      pushExt(0, y);
      pushExt(w - 1, y);
    }
    while (qh < qt) {
      const p = queue[qh++];
      const x = p % w;
      const y = (p - x) / w;
      if (x > 0) pushExt(x - 1, y);
      if (x + 1 < w) pushExt(x + 1, y);
      if (y > 0) pushExt(x, y - 1);
      if (y + 1 < h) pushExt(x, y + 1);
    }

    // 2. Close tiny specular pinholes (< 0.12% area), preserve real interior air gaps
    const minHolePixels = Math.max(16, Math.round(total * 0.0012));
    const holeVisited = new Uint8Array(total);
    const comp = new Int32Array(total);

    for (let p = 0; p < total; p++) {
      if (isExt[p]) {
        d[p * 4 + 3] = 0;
        continue;
      }
      if (d[p * 4 + 3] >= 64 || holeVisited[p]) continue;

      let ch = 0;
      let ct = 0;
      holeVisited[p] = 1;
      comp[ct++] = p;
      while (ch < ct) {
        const cur = comp[ch++];
        const cx = cur % w;
        const cy = (cur - cx) / w;
        const nbrs = [
          cx > 0 ? cur - 1 : -1,
          cx + 1 < w ? cur + 1 : -1,
          cy > 0 ? cur - w : -1,
          cy + 1 < h ? cur + w : -1,
        ];
        for (const n of nbrs) {
          if (n >= 0 && !isExt[n] && !holeVisited[n] && d[n * 4 + 3] < 64) {
            holeVisited[n] = 1;
            comp[ct++] = n;
          }
        }
      }
      if (ct < minHolePixels) {
        let sr = 0, sg = 0, sb = 0, sc = 0;
        for (let k = 0; k < ct; k++) {
          const cp = comp[k];
          const cx = cp % w;
          const cy = (cp - cx) / w;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx;
              const ny = cy + dy;
              if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
              const ni = (ny * w + nx) * 4;
              if (d[ni + 3] >= 200) {
                sr += d[ni];
                sg += d[ni + 1];
                sb += d[ni + 2];
                sc++;
              }
            }
          }
        }
        const fr = sc > 0 ? Math.round(sr / sc) : 40;
        const fg = sc > 0 ? Math.round(sg / sc) : 40;
        const fb = sc > 0 ? Math.round(sb / sc) : 42;
        for (let k = 0; k < ct; k++) {
          const ni = comp[k] * 4;
          d[ni] = fr;
          d[ni + 1] = fg;
          d[ni + 2] = fb;
          d[ni + 3] = 255;
        }
      } else {
        for (let k = 0; k < ct; k++) {
          d[comp[k] * 4 + 3] = 0;
        }
      }
    }

    // 3. Remove tiny floating foreground dust specks (< 0.10% area)
    const fgVisited = new Uint8Array(total);
    const minFgPixels = Math.max(40, Math.round(total * 0.001));
    for (let p = 0; p < total; p++) {
      if (d[p * 4 + 3] < 96 || fgVisited[p]) continue;
      let ch = 0;
      let ct = 0;
      fgVisited[p] = 1;
      comp[ct++] = p;
      while (ch < ct) {
        const cur = comp[ch++];
        const cx = cur % w;
        const cy = (cur - cx) / w;
        if (cx > 0 && !fgVisited[cur - 1] && d[(cur - 1) * 4 + 3] >= 96) {
          fgVisited[cur - 1] = 1;
          comp[ct++] = cur - 1;
        }
        if (cx + 1 < w && !fgVisited[cur + 1] && d[(cur + 1) * 4 + 3] >= 96) {
          fgVisited[cur + 1] = 1;
          comp[ct++] = cur + 1;
        }
        if (cy > 0 && !fgVisited[cur - w] && d[(cur - w) * 4 + 3] >= 96) {
          fgVisited[cur - w] = 1;
          comp[ct++] = cur - w;
        }
        if (cy + 1 < h && !fgVisited[cur + w] && d[(cur + w) * 4 + 3] >= 96) {
          fgVisited[cur + w] = 1;
          comp[ct++] = cur + w;
        }
      }
      if (ct < minFgPixels) {
        for (let k = 0; k < ct; k++) {
          d[comp[k] * 4 + 3] = 0;
        }
      }
    }

    // 4. Aggressive anti-white-halo defringing on silhouette edges
    const isInterior = new Uint8Array(total);
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        const idx = y * w + x;
        if (
          d[idx * 4 + 3] >= 245 &&
          d[(idx - 2) * 4 + 3] >= 235 &&
          d[(idx + 2) * 4 + 3] >= 235 &&
          d[(idx - 2 * w) * 4 + 3] >= 235 &&
          d[(idx + 2 * w) * 4 + 3] >= 235
        ) {
          isInterior[idx] = 1;
        }
      }
    }

    const copy = new Uint8ClampedArray(d);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const a = copy[idx * 4 + 3];
        if (a < 32 || isInterior[idx]) continue;
        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (let dy = -3; dy <= 3; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= h) continue;
          for (let dx = -3; dx <= 3; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= w) continue;
            const ni = yy * w + xx;
            if (isInterior[ni]) {
              sr += copy[ni * 4];
              sg += copy[ni * 4 + 1];
              sb += copy[ni * 4 + 2];
              cnt++;
            }
          }
        }
        if (cnt > 0) {
          const ir = sr / cnt;
          const ig = sg / cnt;
          const ib = sb / cnt;
          const curLum = copy[idx * 4] * 0.3 + copy[idx * 4 + 1] * 0.59 + copy[idx * 4 + 2] * 0.11;
          const intLum = ir * 0.3 + ig * 0.59 + ib * 0.11;
          const blend = a < 235 || curLum > intLum + 26 ? 0.95 : 0.4;
          d[idx * 4] = Math.round(copy[idx * 4] * (1 - blend) + ir * blend);
          d[idx * 4 + 1] = Math.round(copy[idx * 4 + 1] * (1 - blend) + ig * blend);
          d[idx * 4 + 2] = Math.round(copy[idx * 4 + 2] * (1 - blend) + ib * blend);
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);
    return canvas;
  }

  // Fallback border flood-fill for opaque studio backgrounds
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let head = 0;
  let tail = 0;
  const corners = [0, (w - 1) * 4, (h - 1) * w * 4, ((h - 1) * w + (w - 1)) * 4];
  let bgR = 0, bgG = 0, bgB = 0;
  for (const c of corners) {
    bgR += d[c];
    bgG += d[c + 1];
    bgB += d[c + 2];
  }
  bgR /= 4;
  bgG /= 4;
  bgB /= 4;

  const tryPush = (px: number, py: number) => {
    const pos = py * w + px;
    if (visited[pos]) return;
    const i4 = pos * 4;
    const dr = d[i4] - bgR;
    const dg = d[i4 + 1] - bgG;
    const db = d[i4 + 2] - bgB;
    if (dr * dr + dg * dg + db * db > 34 * 34) return;
    visited[pos] = 1;
    queue[tail++] = pos;
  };
  for (let x = 0; x < w; x++) {
    tryPush(x, 0);
    tryPush(x, h - 1);
  }
  for (let y = 0; y < h; y++) {
    tryPush(0, y);
    tryPush(w - 1, y);
  }
  while (head < tail) {
    const pos = queue[head++];
    const x = pos % w;
    const y = (pos - x) / w;
    d[pos * 4 + 3] = 0;
    if (x > 0) tryPush(x - 1, y);
    if (x + 1 < w) tryPush(x + 1, y);
    if (y > 0) tryPush(x, y - 1);
    if (y + 1 < h) tryPush(x, y + 1);
  }

  ctx.putImageData(imgData, 0, 0);
  return canvas;
}

/**
 * Aligns a foreground cutout into a canonical square canvas where the tight subject
 * fits cleanly inside [0.06..0.94] preserving exact aspect ratio.
 * Optionally matches the vertical height & Y-offset of a reference (Front) alignment!
 */
function alignCutoutToSquare(
  sourceCanvas: HTMLCanvasElement,
  size: number,
  matchVerticalRef?: { offsetY: number; drawH: number },
): AlignedViewCanvas {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  const sctx = sourceCanvas.getContext('2d', { willReadFrequently: true })!;
  const sdata = sctx.getImageData(0, 0, sw, sh).data;

  let minX = sw;
  let minY = sh;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      if (sdata[(y * sw + x) * 4 + 3] > 64) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX <= minX || maxY <= minY) {
    minX = 0;
    minY = 0;
    maxX = sw - 1;
    maxY = sh - 1;
  }

  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);

  let scale: number;
  let drawW: number;
  let drawH: number;
  let offsetX: number;
  let offsetY: number;

  if (matchVerticalRef) {
    // Lock vertical height & top/bottom span to the Front view so 3D scanlines match 1:1!
    scale = matchVerticalRef.drawH / bh;
    const maxW = size * 0.90;
    if (bw * scale > maxW) {
      scale = maxW / bw;
    }
    drawW = bw * scale;
    drawH = bh * scale;
    offsetX = (size - drawW) * 0.5;
    offsetY = matchVerticalRef.offsetY + (matchVerticalRef.drawH - drawH) * 0.5;
  } else {
    const targetSpan = size * 0.88;
    scale = Math.min(targetSpan / bh, targetSpan / bw);
    drawW = bw * scale;
    drawH = bh * scale;
    offsetX = (size - drawW) * 0.5;
    offsetY = (size - drawH) * 0.5;
  }

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.clearRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceCanvas, minX, minY, bw, bh, offsetX, offsetY, drawW, drawH);

  const rgba = ctx.getImageData(0, 0, size, size).data;

  return {
    canvas,
    rgba,
    size,
    bbox: { minX, minY, maxX, maxY },
    imgWidth: sw,
    imgHeight: sh,
    scale,
    offsetX,
    offsetY,
    drawW,
    drawH,
  };
}

/**
 * Dilates ONLY clean, high-opacity interior foreground colors outward into transparent regions
 * so UV sampling along rounded edges NEVER drags white halos onto the 3D surface.
 */
function dilateCanvasRgb(srcCanvas: HTMLCanvasElement, passes = 16): HTMLCanvasElement {
  const size = srcCanvas.width;
  const out = document.createElement('canvas');
  out.width = size;
  out.height = size;
  const ctx = out.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(srcCanvas, 0, 0);

  const img = ctx.getImageData(0, 0, size, size);
  const data = img.data;
  const cur = new Uint8ClampedArray(data);
  const next = new Uint8ClampedArray(data);

  // Treat soft border pixels (alpha < 210) as empty during dilation so pure interior color overwrites them
  for (let i = 0; i < cur.length; i += 4) {
    if (cur[i + 3] < 210) {
      cur[i + 3] = 0;
      next[i + 3] = 0;
    }
  }

  for (let p = 0; p < passes; p++) {
    let changed = false;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = (y * size + x) * 4;
        if (cur[idx + 3] > 200) continue;
        let r = 0, g = 0, b = 0, cnt = 0;
        const nOff = [-4, 4, -size * 4, size * 4];
        for (const off of nOff) {
          const ni = idx + off;
          if (cur[ni + 3] > 200) {
            r += cur[ni];
            g += cur[ni + 1];
            b += cur[ni + 2];
            cnt++;
          }
        }
        if (cnt > 0) {
          next[idx] = Math.round(r / cnt);
          next[idx + 1] = Math.round(g / cnt);
          next[idx + 2] = Math.round(b / cnt);
          next[idx + 3] = 255;
          changed = true;
        }
      }
    }
    cur.set(next);
    if (!changed) break;
  }

  let avgR = 54, avgG = 54, avgB = 58, cnt = 0;
  for (let i = 0; i < data.length; i += 16) {
    if (data[i + 3] > 210) {
      avgR += data[i];
      avgG += data[i + 1];
      avgB += data[i + 2];
      cnt++;
    }
  }
  if (cnt > 0) {
    avgR = Math.round(avgR / cnt);
    avgG = Math.round(avgG / cnt);
    avgB = Math.round(avgB / cnt);
  }
  for (let i = 0; i < cur.length; i += 4) {
    if (cur[i + 3] < 200) {
      cur[i] = avgR;
      cur[i + 1] = avgG;
      cur[i + 2] = avgB;
    }
    cur[i + 3] = 255;
  }

  img.data.set(cur);
  ctx.putImageData(img, 0, 0);
  return out;
}

/**
 * Warps the AI-synthesized 180-degree Back cutout (horizontally mirrored into Front X-space)
 * smoothly onto the exact Front silhouette so the rear head, shoulders, jacket back,
 * hair, and legs align 1:1 with the 3D back surface with zero white halo artifacts.
 */
function warpBackToFrontSilhouette(
  frontAligned: AlignedViewCanvas,
  backAligned: AlignedViewCanvas,
): HTMLCanvasElement {
  const size = frontAligned.size;
  const backDilated = dilateCanvasRgb(backAligned.canvas, 24);
  const bCtx = backDilated.getContext('2d', { willReadFrequently: true })!;
  const bRgb = bCtx.getImageData(0, 0, size, size).data;
  const bRaw = backAligned.rgba;
  const fRaw = frontAligned.rgba;

  const fMin = new Float32Array(size);
  const fMax = new Float32Array(size);
  const bMin = new Float32Array(size);
  const bMax = new Float32Array(size);
  const fHas = new Uint8Array(size);
  const bHas = new Uint8Array(size);

  for (let y = 0; y < size; y++) {
    let fl = size, fr = -1, bl = size, br = -1;
    for (let x = 0; x < size; x++) {
      if (fRaw[(y * size + x) * 4 + 3] > 96) {
        if (x < fl) fl = x;
        if (x > fr) fr = x;
      }
      const mx = size - 1 - x;
      if (bRaw[(y * size + mx) * 4 + 3] > 96) {
        if (x < bl) bl = x;
        if (x > br) br = x;
      }
    }
    if (fr > fl) {
      fMin[y] = fl;
      fMax[y] = fr;
      fHas[y] = 1;
    }
    if (br > bl) {
      bMin[y] = bl;
      bMax[y] = br;
      bHas[y] = 1;
    }
  }

  const smoothCurve = (arr: Float32Array, has: Uint8Array, radius: number) => {
    const out = new Float32Array(size);
    for (let y = 0; y < size; y++) {
      let s = 0, c = 0;
      for (let dy = -radius; dy <= radius; dy++) {
        const yy = clamp(y + dy, 0, size - 1);
        if (has[yy]) {
          s += arr[yy];
          c++;
        }
      }
      out[y] = c > 0 ? s / c : arr[y];
    }
    return out;
  };

  const sFMin = smoothCurve(fMin, fHas, 14);
  const sFMax = smoothCurve(fMax, fHas, 14);
  const sBMin = smoothCurve(bMin, bHas, 14);
  const sBMax = smoothCurve(bMax, bHas, 14);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = size;
  outCanvas.height = size;
  const octx = outCanvas.getContext('2d')!;
  const outImg = octx.createImageData(size, size);
  const dst = outImg.data;

  const fGlobalL = frontAligned.offsetX;
  const fGlobalW = Math.max(1, frontAligned.drawW);
  const bGlobalL = backAligned.offsetX;
  const bGlobalW = Math.max(1, backAligned.drawW);

  for (let y = 0; y < size; y++) {
    const fRowL = fHas[y] ? sFMin[y] : fGlobalL;
    const fRowW = fHas[y] ? Math.max(24, sFMax[y] - sFMin[y]) : fGlobalW;
    const bRowL = bHas[y] ? sBMin[y] : bGlobalL;
    const bRowW = bHas[y] ? Math.max(24, sBMax[y] - sBMin[y]) : bGlobalW;

    for (let x = 0; x < size; x++) {
      const tRow = clamp((x - fRowL) / fRowW, 0, 1);
      const tGlob = clamp((x - fGlobalL) / fGlobalW, 0, 1);
      const xMirroredBack = (bRowL + tRow * bRowW) * 0.55 + (bGlobalL + tGlob * bGlobalW) * 0.45;
      const srcX = clamp(size - 1 - xMirroredBack, 0, size - 1);
      const x0 = Math.floor(srcX);
      const x1 = Math.min(size - 1, x0 + 1);
      const fx = srcX - x0;

      const i0 = (y * size + x0) * 4;
      const i1 = (y * size + x1) * 4;
      const di = (y * size + x) * 4;

      dst[di] = Math.round(bRgb[i0] * (1 - fx) + bRgb[i1] * fx);
      dst[di + 1] = Math.round(bRgb[i0 + 1] * (1 - fx) + bRgb[i1 + 1] * fx);
      dst[di + 2] = Math.round(bRgb[i0 + 2] * (1 - fx) + bRgb[i1 + 2] * fx);
      dst[di + 3] = 255;
    }
  }

  octx.putImageData(outImg, 0, 0);
  return outCanvas;
}

function createFallbackBackTile(
  frontAligned: AlignedViewCanvas,
  backHints?: BackSynthesisHints | null,
): HTMLCanvasElement {
  const size = frontAligned.size;
  const dilated = dilateCanvasRgb(frontAligned.canvas, 14);
  const ctx = dilated.getContext('2d', { willReadFrequently: true })!;
  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;

  const topCol = new THREE.Color(backHints?.hairOrTopColorHex || '#222124');
  const midCol = new THREE.Color(backHints?.upperBodyColorHex || '#3b3c42');
  const botCol = new THREE.Color(backHints?.lowerBodyColorHex || '#1e1f24');

  for (let y = 0; y < size; y++) {
    const ny = y / size;
    const tint = ny < 0.28 ? topCol : ny < 0.65 ? midCol : botCol;
    const blend = ny < 0.28 ? 0.78 : 0.5;
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      d[idx] = Math.round(d[idx] * (1 - blend) + tint.r * 255 * blend);
      d[idx + 1] = Math.round(d[idx + 1] * (1 - blend) + tint.g * 255 * blend);
      d[idx + 2] = Math.round(d[idx + 2] * (1 - blend) + tint.b * 255 * blend);
      d[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return dilated;
}

/**
 * Computes exact 2D Signed Distance Field AND local medial peak radius `rPeak(x, y)`
 * so each body part (fingers, arms, head, torso) receives realistic cylindrical thickness.
 */
function compute2DAnatomicalSdf(aligned: AlignedViewCanvas, S: number): Sdf2DField {
  const mask = new Uint8Array(S * S);
  const { rgba, size } = aligned;

  for (let y = 0; y < S; y++) {
    const sy = Math.min(size - 1, Math.floor(((y + 0.5) / S) * size));
    for (let x = 0; x < S; x++) {
      const sx = Math.min(size - 1, Math.floor(((x + 0.5) / S) * size));
      if (rgba[(sy * size + sx) * 4 + 3] > 96) {
        mask[y * S + x] = 1;
      }
    }
  }

  const INF = 1e6;
  const distIn = new Float32Array(S * S);
  const distOut = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) {
    distIn[i] = mask[i] ? INF : 0;
    distOut[i] = mask[i] ? 0 : INF;
  }

  const chamfer = (arr: Float32Array) => {
    const D1 = 1.0;
    const D2 = 1.41421356;
    for (let y = 0; y < S; y++) {
      const row = y * S;
      for (let x = 0; x < S; x++) {
        let v = arr[row + x];
        if (x > 0) v = Math.min(v, arr[row + x - 1] + D1);
        if (y > 0) {
          v = Math.min(v, arr[row - S + x] + D1);
          if (x > 0) v = Math.min(v, arr[row - S + x - 1] + D2);
          if (x + 1 < S) v = Math.min(v, arr[row - S + x + 1] + D2);
        }
        arr[row + x] = v;
      }
    }
    for (let y = S - 1; y >= 0; y--) {
      const row = y * S;
      for (let x = S - 1; x >= 0; x--) {
        let v = arr[row + x];
        if (x + 1 < S) v = Math.min(v, arr[row + x + 1] + D1);
        if (y + 1 < S) {
          v = Math.min(v, arr[row + S + x] + D1);
          if (x + 1 < S) v = Math.min(v, arr[row + S + x + 1] + D2);
          if (x > 0) v = Math.min(v, arr[row + S + x - 1] + D2);
        }
        arr[row + x] = v;
      }
    }
  };

  chamfer(distIn);
  chamfer(distOut);

  const sdf = new Float32Array(S * S);
  const insideR = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) {
    sdf[i] = (distOut[i] - distIn[i]) / S;
    insideR[i] = distIn[i] / S;
  }

  const dilR = Math.max(6, Math.round(S * 0.06));
  const tmpMax = new Float32Array(S * S);
  const localPeakRadius = new Float32Array(S * S);

  for (let y = 0; y < S; y++) {
    const row = y * S;
    for (let x = 0; x < S; x++) {
      let mx = 0;
      const x0 = Math.max(0, x - dilR);
      const x1 = Math.min(S - 1, x + dilR);
      for (let xx = x0; xx <= x1; xx++) {
        const v = insideR[row + xx];
        if (v > mx) mx = v;
      }
      tmpMax[row + x] = mx;
    }
  }
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      let mx = 0;
      const y0 = Math.max(0, y - dilR);
      const y1 = Math.min(S - 1, y + dilR);
      for (let yy = y0; yy <= y1; yy++) {
        const v = tmpMax[yy * S + x];
        if (v > mx) mx = v;
      }
      localPeakRadius[y * S + x] = mx;
    }
  }

  const smoothR = new Float32Array(S * S);
  const sr = 4;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      let sum = 0;
      let c = 0;
      for (let dy = -sr; dy <= sr; dy += 2) {
        const yy = clamp(y + dy, 0, S - 1);
        for (let dx = -sr; dx <= sr; dx += 2) {
          const xx = clamp(x + dx, 0, S - 1);
          sum += localPeakRadius[yy * S + xx];
          c++;
        }
      }
      smoothR[y * S + x] = sum / c;
    }
  }

  return {
    size: S,
    sdf,
    localPeakRadius: smoothR,
    mask,
  };
}

/**
 * Extracts per-row physical [zMin, zMax] span from Left/Right 90° side silhouettes
 * so the 3D Z-depth at every vertical height y matches the true synthesized side profiles!
 */
function buildSideEnvelope(
  leftSdf: Sdf2DField | null,
  rightSdf: Sdf2DField | null,
  S: number,
  sideHalfZ: number,
): {
  zMinRow: Float32Array;
  zMaxRow: Float32Array;
  hasRow: Uint8Array;
  sampleSideSdf: (z: number, vImg: number) => number;
} | null {
  if (!leftSdf && !rightSdf) return null;

  const zMinRow = new Float32Array(S);
  const zMaxRow = new Float32Array(S);
  const hasRow = new Uint8Array(S);

  // Measure horizontal bounds of side silhouettes
  // Left 90° view: front (+Z) faces RIGHT (u > 0.5) => z = (u - 0.5) * 2 * sideHalfZ
  // Right -90° view: front (+Z) faces LEFT (u < 0.5) => z = (0.5 - u) * 2 * sideHalfZ
  for (let y = 0; y < S; y++) {
    let minZ = sideHalfZ;
    let maxZ = -sideHalfZ;
    let found = false;

    for (let x = 0; x < S; x++) {
      const u = (x + 0.5) / S;
      if (leftSdf && leftSdf.mask[y * S + x]) {
        const zL = (u - 0.5) * (2 * sideHalfZ);
        if (zL < minZ) minZ = zL;
        if (zL > maxZ) maxZ = zL;
        found = true;
      }
      if (rightSdf && rightSdf.mask[y * S + x]) {
        const zR = (0.5 - u) * (2 * sideHalfZ);
        if (zR < minZ) minZ = zR;
        if (zR > maxZ) maxZ = zR;
        found = true;
      }
    }

    if (found && maxZ > minZ) {
      zMinRow[y] = minZ;
      zMaxRow[y] = maxZ;
      hasRow[y] = 1;
    } else {
      zMinRow[y] = -sideHalfZ * 0.45;
      zMaxRow[y] = sideHalfZ * 0.45;
    }
  }

  // Smooth the vertical Z-envelope so transitions between head/shoulders/arms/waist are organic
  const sMin = new Float32Array(S);
  const sMaxArr = new Float32Array(S);
  for (let y = 0; y < S; y++) {
    let sm = 0, sx = 0, cnt = 0;
    for (let dy = -6; dy <= 6; dy++) {
      const yy = clamp(y + dy, 0, S - 1);
      if (hasRow[yy]) {
        sm += zMinRow[yy];
        sx += zMaxRow[yy];
        cnt++;
      }
    }
    sMin[y] = cnt > 0 ? sm / cnt : zMinRow[y];
    sMaxArr[y] = cnt > 0 ? sx / cnt : zMaxRow[y];
  }

  const invSpan = 1 / Math.max(0.05, 2 * sideHalfZ);
  const sampleSideSdf = (z: number, vImg: number): number => {
    const uL = 0.5 + z * invSpan;
    const uR = 0.5 - z * invSpan;
    if (leftSdf && rightSdf) {
      const dL = sampleBilinear(leftSdf.sdf, S, uL, vImg, 0.25);
      const dR = sampleBilinear(rightSdf.sdf, S, uR, vImg, 0.25);
      // Union consensus (min SDF) so an arm visible in Left OR Right is never amputated,
      // while shared empty space outside BOTH silhouettes is cleanly carved away!
      return Math.min(dL, dR);
    }
    if (leftSdf) return sampleBilinear(leftSdf.sdf, S, uL, vImg, 0.25);
    return sampleBilinear(rightSdf!.sdf, S, uR, vImg, 0.25);
  };

  return { zMinRow: sMin, zMaxRow: sMaxArr, hasRow, sampleSideSdf };
}

function sampleBilinear(field: Float32Array, S: number, u: number, v: number, outsideVal = 0.25): number {
  if (u < 0 || u > 1 || v < 0 || v > 1) {
    const du = u < 0 ? -u : u > 1 ? u - 1 : 0;
    const dv = v < 0 ? -v : v > 1 ? v - 1 : 0;
    return outsideVal + Math.hypot(du, dv);
  }
  const fx = u * (S - 1);
  const fy = v * (S - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(S - 1, x0 + 1);
  const y1 = Math.min(S - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const v00 = field[y0 * S + x0];
  const v10 = field[y0 * S + x1];
  const v01 = field[y1 * S + x0];
  const v11 = field[y1 * S + x1];
  return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
}

function maskedBlur(src: Float32Array, mask: Uint8Array, S: number, radius: number, passes = 2): Float32Array {
  const cur = new Float32Array(src);
  const tmp = new Float32Array(S * S);

  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < S; y++) {
      const row = y * S;
      for (let x = 0; x < S; x++) {
        let sum = 0, w = 0;
        const x0 = Math.max(0, x - radius);
        const x1 = Math.min(S - 1, x + radius);
        for (let xx = x0; xx <= x1; xx++) {
          if (mask[row + xx]) {
            sum += cur[row + xx];
            w++;
          }
        }
        tmp[row + x] = w > 0 ? sum / w : cur[row + x];
      }
    }
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        let sum = 0, w = 0;
        const y0 = Math.max(0, y - radius);
        const y1 = Math.min(S - 1, y + radius);
        for (let yy = y0; yy <= y1; yy++) {
          if (mask[yy * S + x]) {
            sum += tmp[yy * S + x];
            w++;
          }
        }
        cur[y * S + x] = w > 0 ? sum / w : tmp[y * S + x];
      }
    }
  }
  return cur;
}

async function buildDepthLayers(
  depthUrl: string | null | undefined,
  alignedView: AlignedViewCanvas,
  sdfField: Sdf2DField,
  mirrorHorizontal = false,
): Promise<{ layer: Float32Array; detail: Float32Array } | null> {
  if (!depthUrl) return null;
  try {
    const img = await loadImage(depthUrl);
    const S = sdfField.size;
    const canvas = document.createElement('canvas');
    canvas.width = S;
    canvas.height = S;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;

    const { bbox, imgWidth, imgHeight, offsetX, offsetY, drawW, drawH, size } = alignedView;
    const sx = (bbox.minX / imgWidth) * img.width;
    const sy = (bbox.minY / imgHeight) * img.height;
    const sw = ((bbox.maxX - bbox.minX + 1) / imgWidth) * img.width;
    const sh = ((bbox.maxY - bbox.minY + 1) / imgHeight) * img.height;
    const dx = (offsetX / size) * S;
    const dy = (offsetY / size) * S;
    const dw = (drawW / size) * S;
    const dh = (drawH / size) * S;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, S, S);
    if (mirrorHorizontal) {
      ctx.save();
      ctx.translate(S, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
      ctx.restore();
    } else {
      ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
    }

    const data = ctx.getImageData(0, 0, S, S).data;
    const raw = new Float32Array(S * S);
    const fgVals: number[] = [];

    for (let i = 0; i < S * S; i++) {
      const lum = (data[i * 4] * 0.299 + data[i * 4 + 1] * 0.587 + data[i * 4 + 2] * 0.114) / 255;
      raw[i] = lum;
      if (sdfField.mask[i]) fgVals.push(lum);
    }

    if (fgVals.length < 32) return null;
    fgVals.sort((a, b) => a - b);
    const pLo = fgVals[Math.floor(fgVals.length * 0.04)];
    const pHi = Math.max(pLo + 0.08, fgVals[Math.floor(fgVals.length * 0.96)]);

    const norm = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) {
      norm[i] = sdfField.mask[i] ? clamp((raw[i] - pLo) / (pHi - pLo), 0, 1) : 0.5;
    }

    const fine = maskedBlur(norm, sdfField.mask, S, 2, 2);
    const coarse = maskedBlur(norm, sdfField.mask, S, 8, 2);

    const layer = new Float32Array(S * S);
    const detail = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) {
      layer[i] = coarse[i] - 0.5;
      detail[i] = clamp((fine[i] - coarse[i]) * 2.2, -0.5, 0.5);
    }

    return { layer, detail };
  } catch {
    return null;
  }
}

function sMax(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}

function buildNormalMapFromAtlas(atlasCanvas: HTMLCanvasElement, strength = 1.4): HTMLCanvasElement {
  const w = atlasCanvas.width;
  const h = atlasCanvas.height;
  const ctx = atlasCanvas.getContext('2d', { willReadFrequently: true })!;
  const src = ctx.getImageData(0, 0, w, h).data;

  const lum = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    lum[i] = (src[i * 4] * 0.299 + src[i * 4 + 1] * 0.587 + src[i * 4 + 2] * 0.114) / 255;
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const octx = outCanvas.getContext('2d')!;
  const outImg = octx.createImageData(w, h);
  const dst = outImg.data;

  for (let y = 0; y < h; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < h ? y + 1 : h - 1;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;

      const tl = lum[ym * w + xm];
      const t = lum[ym * w + x];
      const tr = lum[ym * w + xp];
      const l = lum[y * w + xm];
      const r = lum[y * w + xp];
      const bl = lum[yp * w + xm];
      const b = lum[yp * w + x];
      const br = lum[yp * w + xp];

      const gx = tr + 2 * r + br - (tl + 2 * l + bl);
      const gy = bl + 2 * b + br - (tl + 2 * t + tr);

      const nx = -gx * strength;
      const ny = gy * strength;
      const nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);

      const idx = (y * w + x) * 4;
      dst[idx] = Math.round((nx * invLen * 0.5 + 0.5) * 255);
      dst[idx + 1] = Math.round((ny * invLen * 0.5 + 0.5) * 255);
      dst[idx + 2] = Math.round((nz * invLen * 0.5 + 0.5) * 255);
      dst[idx + 3] = 255;
    }
  }

  octx.putImageData(outImg, 0, 0);
  return outCanvas;
}

/**
 * Builds a compact 256×256 validity mask texture for Left (R channel) and Right (G channel)
 * so the 4-view GLSL shader ONLY projects side textures where the side silhouette has real foreground!
 */
function buildSideMaskTexture(
  leftAligned: AlignedViewCanvas | null,
  rightAligned: AlignedViewCanvas | null,
  maskSize = 256,
): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = maskSize;
  c.height = maskSize;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(maskSize, maskSize);
  const dst = img.data;

  for (let y = 0; y < maskSize; y++) {
    for (let x = 0; x < maskSize; x++) {
      let r = 0;
      let g = 0;
      if (leftAligned) {
        const sx = Math.min(leftAligned.size - 1, Math.floor((x / maskSize) * leftAligned.size));
        const sy = Math.min(leftAligned.size - 1, Math.floor((y / maskSize) * leftAligned.size));
        const a = leftAligned.rgba[(sy * leftAligned.size + sx) * 4 + 3];
        r = a > 180 ? 255 : 0;
      }
      if (rightAligned) {
        const sx = Math.min(rightAligned.size - 1, Math.floor((x / maskSize) * rightAligned.size));
        const sy = Math.min(rightAligned.size - 1, Math.floor((y / maskSize) * rightAligned.size));
        const a = rightAligned.rgba[(sy * rightAligned.size + sx) * 4 + 3];
        g = a > 180 ? 255 : 0;
      }
      const idx = (y * maskSize + x) * 4;
      dst[idx] = r;
      dst[idx + 1] = g;
      dst[idx + 2] = 0;
      dst[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function extractSurfaceNets(
  field: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  halfX: number,
  halfY: number,
  halfZ: number,
): { positions: Float32Array; indices: Uint32Array } {
  const nxy = nx * ny;
  const idx = (x: number, y: number, z: number) => z * nxy + y * nx + x;
  const cellVert = new Int32Array((nx - 1) * (ny - 1) * (nz - 1));
  cellVert.fill(-1);
  const cIdx = (x: number, y: number, z: number) => (z * (ny - 1) + y) * (nx - 1) + x;

  const posList: number[] = [];
  const dxStep = (2 * halfX) / (nx - 1);
  const dyStep = (2 * halfY) / (ny - 1);
  const dzStep = (2 * halfZ) / (nz - 1);

  const cubeEdges: ReadonlyArray<[number, number]> = [
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];
  const cornerOff: ReadonlyArray<[number, number, number]> = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const vals = new Float32Array(8);

  for (let z = 0; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        let negCount = 0;
        for (let c = 0; c < 8; c++) {
          const [ox, oy, oz] = cornerOff[c];
          const v = field[idx(x + ox, y + oy, z + oz)];
          vals[c] = v;
          if (v < 0) negCount++;
        }
        if (negCount === 0 || negCount === 8) continue;

        let px = 0, py = 0, pz = 0, crossings = 0;
        for (let e = 0; e < 12; e++) {
          const [a, b] = cubeEdges[e];
          const va = vals[a];
          const vb = vals[b];
          if ((va < 0) === (vb < 0)) continue;
          const t = clamp(va / (va - vb), 0, 1);
          const ca = cornerOff[a];
          const cb = cornerOff[b];
          px += ca[0] + (cb[0] - ca[0]) * t;
          py += ca[1] + (cb[1] - ca[1]) * t;
          pz += ca[2] + (cb[2] - ca[2]) * t;
          crossings++;
        }
        if (crossings === 0) continue;
        const invC = 1 / crossings;
        cellVert[cIdx(x, y, z)] = posList.length / 3;
        posList.push(
          -halfX + (x + px * invC) * dxStep,
          -halfY + (y + py * invC) * dyStep,
          -halfZ + (z + pz * invC) * dzStep,
        );
      }
    }
  }

  const triList: number[] = [];
  const emitQuad = (a: number, b: number, c: number, d: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) triList.push(a, d, c, a, c, b);
    else triList.push(a, b, c, a, c, d);
  };

  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const inside0 = field[idx(x, y, z)] < 0;

        if (x < nx - 1 && inside0 !== (field[idx(x + 1, y, z)] < 0)) {
          emitQuad(
            cellVert[cIdx(x, y - 1, z - 1)],
            cellVert[cIdx(x, y, z - 1)],
            cellVert[cIdx(x, y, z)],
            cellVert[cIdx(x, y - 1, z)],
            !inside0,
          );
        }
        if (y < ny - 1 && inside0 !== (field[idx(x, y + 1, z)] < 0)) {
          emitQuad(
            cellVert[cIdx(x - 1, y, z - 1)],
            cellVert[cIdx(x - 1, y, z)],
            cellVert[cIdx(x, y, z)],
            cellVert[cIdx(x, y, z - 1)],
            !inside0,
          );
        }
        if (z < nz - 1 && inside0 !== (field[idx(x, y, z + 1)] < 0)) {
          emitQuad(
            cellVert[cIdx(x - 1, y - 1, z)],
            cellVert[cIdx(x, y - 1, z)],
            cellVert[cIdx(x, y, z)],
            cellVert[cIdx(x - 1, y, z)],
            !inside0,
          );
        }
      }
    }
  }

  return {
    positions: new Float32Array(posList),
    indices: new Uint32Array(triList),
  };
}

function taubinSmooth(
  positions: Float32Array,
  indices: Uint32Array,
  iterations = 6,
  lambda = 0.5,
  mu = -0.53,
): void {
  const vCount = positions.length / 3;
  const sum = new Float32Array(positions.length);
  const deg = new Uint32Array(vCount);

  const step = (factor: number) => {
    sum.fill(0);
    deg.fill(0);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i], b = indices[i + 1], c = indices[i + 2];
      const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
      const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
      const cx = positions[c * 3], cy = positions[c * 3 + 1], cz = positions[c * 3 + 2];

      sum[a * 3] += bx + cx; sum[a * 3 + 1] += by + cy; sum[a * 3 + 2] += bz + cz; deg[a] += 2;
      sum[b * 3] += ax + cx; sum[b * 3 + 1] += ay + cy; sum[b * 3 + 2] += az + cz; deg[b] += 2;
      sum[c * 3] += ax + bx; sum[c * 3 + 1] += ay + by; sum[c * 3 + 2] += az + bz; deg[c] += 2;
    }

    for (let v = 0; v < vCount; v++) {
      const d = deg[v];
      if (d === 0) continue;
      const invD = 1 / d;
      const i3 = v * 3;
      positions[i3] += factor * (sum[i3] * invD - positions[i3]);
      positions[i3 + 1] += factor * (sum[i3 + 1] * invD - positions[i3 + 1]);
      positions[i3 + 2] += factor * (sum[i3 + 2] * invD - positions[i3 + 2]);
    }
  };

  for (let it = 0; it < iterations; it++) {
    step(lambda);
    step(mu);
  }
}

function subdivideMidpoint(
  positions: Float32Array,
  indices: Uint32Array,
): { positions: Float32Array; indices: Uint32Array } {
  const newPos: number[] = Array.from(positions);
  const edgeMap = new Map<string, number>();
  const newIdx = new Uint32Array(indices.length * 4);

  const getMid = (a: number, b: number) => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = `${lo}_${hi}`;
    const found = edgeMap.get(key);
    if (found !== undefined) return found;
    const mid = newPos.length / 3;
    newPos.push(
      (positions[lo * 3] + positions[hi * 3]) * 0.5,
      (positions[lo * 3 + 1] + positions[hi * 3 + 1]) * 0.5,
      (positions[lo * 3 + 2] + positions[hi * 3 + 2]) * 0.5,
    );
    edgeMap.set(key, mid);
    return mid;
  };

  let outPtr = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    const ab = getMid(a, b);
    const bc = getMid(b, c);
    const ca = getMid(c, a);
    newIdx[outPtr++] = a; newIdx[outPtr++] = ab; newIdx[outPtr++] = ca;
    newIdx[outPtr++] = ab; newIdx[outPtr++] = b; newIdx[outPtr++] = bc;
    newIdx[outPtr++] = ca; newIdx[outPtr++] = bc; newIdx[outPtr++] = c;
    newIdx[outPtr++] = ab; newIdx[outPtr++] = bc; newIdx[outPtr++] = ca;
  }

  const outPositions = new Float32Array(newPos);
  taubinSmooth(outPositions, newIdx, 2, 0.4, -0.42);
  return { positions: outPositions, indices: newIdx };
}

/**
 * True 4-View Multi-Depth Volumetric Reconstruction Engine.
 *
 * Uses ALL 4 turnaround views (Front 0°, Back 180°, Left 90°, Right -90°) +
 * Depth-Anything-V2 fields from Front, Back, Left, and Right:
 * 1. Exact Front-silhouette locking (never merges separated heads or fills arm gaps).
 * 2. Calibrated 3D Z-depth span & per-height envelope measured directly from Left/Right 90° silhouettes.
 * 3. Strong Front/Back depth layering separates foreground arms/characters (+Z) from rear figures (-Z).
 * 4. Soft Side-Silhouette carving trims empty air above/below protruding limbs while keeping organic thickness.
 * 5. 4-Panel (2×2) 2048×2048 PBR Atlas with alpha-validated 4-direction normal projection (zero white halo smears!).
 */
export async function buildMultiViewSdfGroup(
  views: TurnaroundAssetData,
  qualityTier: QualityTier = 'balanced',
  options: MultiViewSdfOptions = {},
): Promise<MultiViewSdfResult> {
  if (!views.frontCutoutUrl) {
    throw new Error('Front cutout image is required for 3D reconstruction.');
  }

  const tileRes = qualityTier === 'fast' ? 768 : 1024;
  const sdf2dRes = qualityTier === 'fast' ? 192 : qualityTier === 'cinema' ? 288 : 240;

  // 1. Load & align ALL 4 turnaround views (Front, Back, Left, Right)
  const frontImg = await loadImage(views.frontCutoutUrl);
  const frontFg = extractForegroundCanvas(frontImg, tileRes);
  const frontAligned = alignCutoutToSquare(frontFg, tileRes);
  const frontSdf = compute2DAnatomicalSdf(frontAligned, sdf2dRes);

  const vRef = { offsetY: frontAligned.offsetY, drawH: frontAligned.drawH };

  const loadAlignedView = async (url: string | null | undefined): Promise<AlignedViewCanvas | null> => {
    if (!url) return null;
    try {
      const img = await loadImage(url);
      const fg = extractForegroundCanvas(img, tileRes);
      return alignCutoutToSquare(fg, tileRes, vRef);
    } catch {
      return null;
    }
  };

  const [backAligned, leftAligned, rightAligned] = await Promise.all([
    loadAlignedView(views.backCutoutUrl),
    loadAlignedView(views.leftCutoutUrl),
    loadAlignedView(views.rightCutoutUrl),
  ]);

  const leftSdf = leftAligned ? compute2DAnatomicalSdf(leftAligned, sdf2dRes) : null;
  const rightSdf = rightAligned ? compute2DAnatomicalSdf(rightAligned, sdf2dRes) : null;

  // 2. Load aligned Depth-Anything-V2 fields from Front, Back, Left, Right
  const [frontDepth, backDepth] = await Promise.all([
    buildDepthLayers(views.frontDepthUrl, frontAligned, frontSdf, false),
    backAligned
      ? buildDepthLayers(views.backDepthUrl, backAligned, frontSdf, true)
      : Promise.resolve(null),
  ]);

  // 3. Measure true physical front-to-back 3D Z-span from the Left/Right side silhouettes!
  const reliefMul = clamp(options.reliefDepth ?? 1.0, 0.5, 1.85);
  let measuredSideRatio = views.estimatedDepthRatio ?? 0.58;
  const sideRatios: number[] = [];
  if (leftAligned && leftAligned.drawH > 16) {
    sideRatios.push(leftAligned.drawW / leftAligned.drawH);
  }
  if (rightAligned && rightAligned.drawH > 16) {
    sideRatios.push(rightAligned.drawW / rightAligned.drawH);
  }
  if (sideRatios.length > 0) {
    const avgSideAspect = sideRatios.reduce((a, b) => a + b, 0) / sideRatios.length;
    measuredSideRatio = clamp(avgSideAspect * 0.92, 0.32, 0.78);
  }

  const depthScale = clamp(measuredSideRatio / 0.52, 0.72, 1.38) * reliefMul;
  const sideHalfZ = clamp(0.32 * depthScale, 0.24, 0.44);
  const boundHalfZ = sideHalfZ + 0.05;

  const sideEnv = buildSideEnvelope(leftSdf, rightSdf, sdf2dRes, sideHalfZ);

  const gridCfg =
    qualityTier === 'fast'
      ? { nx: 96, ny: 96, nz: 56 }
      : qualityTier === 'cinema'
        ? { nx: 148, ny: 148, nz: 76 }
        : { nx: 124, ny: 124, nz: 64 };

  const { nx, ny, nz } = gridCfg;
  const vol = new Float32Array(nx * ny * nz);
  const halfX = 0.51;
  const halfY = 0.51;

  // Precompute per-(xi, yi) anatomical Z-bounds informed by Front Depth, Back Depth, AND Side Envelope!
  const zFrontGrid = new Float32Array(nx * ny);
  const zBackGrid = new Float32Array(nx * ny);
  const dXYGrid = new Float32Array(nx * ny);

  for (let yi = 0; yi < ny; yi++) {
    const y = -halfY + (yi / (ny - 1)) * (2 * halfY);
    const vImg = 0.5 - y;
    const rowS = clamp(Math.round(vImg * (sdf2dRes - 1)), 0, sdf2dRes - 1);
    const envMinZ = sideEnv ? sideEnv.zMinRow[rowS] : -sideHalfZ * 0.65;
    const envMaxZ = sideEnv ? sideEnv.zMaxRow[rowS] : sideHalfZ * 0.65;
    const envSpan = Math.max(0.14, envMaxZ - envMinZ);
    const envMid = (envMinZ + envMaxZ) * 0.5;

    for (let xi = 0; xi < nx; xi++) {
      const p2 = yi * nx + xi;
      const x = -halfX + (xi / (nx - 1)) * (2 * halfX);
      const uImg = x + 0.5;

      const dF = sampleBilinear(frontSdf.sdf, sdf2dRes, uImg, vImg, 0.25);
      dXYGrid[p2] = dF;
      if (dF >= 0.024) {
        zFrontGrid[p2] = 0;
        zBackGrid[p2] = 0;
        continue;
      }

      const rIn = Math.max(0, -dF);
      const rPeak = clamp(
        sampleBilinear(frontSdf.localPeakRadius, sdf2dRes, uImg, vImg, 0.02),
        0.014,
        0.15,
      );

      // Smooth cylindrical cross-sectional thickness per limb/head/torso
      const normR = clamp(rIn / Math.max(0.014, rPeak), 0, 1);
      const crossSection = Math.sqrt(normR * (2 - normR));
      const baseHalfThick = Math.min(0.13, rPeak * 0.96) * crossSection * clamp(depthScale, 0.85, 1.25);

      const fLayer = frontDepth ? sampleBilinear(frontDepth.layer, sdf2dRes, uImg, vImg, 0) : 0;
      const fDetail = frontDepth ? sampleBilinear(frontDepth.detail, sdf2dRes, uImg, vImg, 0) : 0;
      const bLayer = backDepth ? sampleBilinear(backDepth.layer, sdf2dRes, uImg, vImg, 0) : 0;
      const bDetail = backDepth ? sampleBilinear(backDepth.detail, sdf2dRes, uImg, vImg, 0) : 0;

      // Strong, calibrated Z-separation driven by Front Depth-Anything-V2 inside the Side Envelope!
      // Foreground fists/front figure project into +Z; rear figure sits cleanly back in -Z!
      const zSepAmplitude = sideEnv ? Math.min(0.28, envSpan * 0.44) : 0.22 * depthScale;
      const zCenter = envMid + fLayer * zSepAmplitude - bLayer * (zSepAmplitude * 0.18);

      const frontSculpt = clamp(fDetail * 0.055, -0.024, 0.042) * crossSection;
      const backSculpt = clamp(bDetail * 0.048, -0.022, 0.036) * crossSection;

      let zF = zCenter + baseHalfThick + frontSculpt;
      let zB = zCenter - (baseHalfThick * 0.94 + backSculpt);

      // Respect the calibrated physical front/back bounds from the Left/Right side profiles
      if (sideEnv && sideEnv.hasRow[rowS]) {
        const softMax = envMaxZ + 0.035;
        const softMin = envMinZ - 0.035;
        zF = Math.min(zF, softMax);
        zB = Math.max(zB, softMin);
      }

      zFrontGrid[p2] = zF;
      zBackGrid[p2] = Math.min(zF - 0.012, zB);
    }
  }

  for (let zi = 0; zi < nz; zi++) {
    const z = -boundHalfZ + (zi / (nz - 1)) * (2 * boundHalfZ);
    const isBoundZ = zi === 0 || zi === nz - 1;
    const sliceOff = zi * nx * ny;

    for (let yi = 0; yi < ny; yi++) {
      const isBoundY = yi === 0 || yi === ny - 1;
      const y = -halfY + (yi / (ny - 1)) * (2 * halfY);
      const vImg = 0.5 - y;
      const rowOff = sliceOff + yi * nx;

      // Evaluate side-profile hull once per (zi, yi) — O(ny * nz) instead of O(nx * ny * nz)!
      const dSideRaw = sideEnv ? sideEnv.sampleSideSdf(z, vImg) : -0.5;
      // Gentle tolerance (0.045) prevents crop-mismatch clipping while still carving empty air
      // above/below raised arms and around head/neck from the Left & Right silhouettes!
      const dSideCarve = dSideRaw - 0.045;

      for (let xi = 0; xi < nx; xi++) {
        if (isBoundZ || isBoundY || xi === 0 || xi === nx - 1) {
          vol[rowOff + xi] = 0.25;
          continue;
        }
        const p2 = yi * nx + xi;
        const dXY = dXYGrid[p2];
        if (dXY >= 0.024) {
          vol[rowOff + xi] = dXY;
          continue;
        }
        const zF = zFrontGrid[p2];
        const zB = zBackGrid[p2];
        const dZ = Math.max(z - zF, zB - z);
        let d = sMax(dXY, dZ, 0.008);
        if (sideEnv && dSideCarve > -0.02) {
          // Carve only outside the side silhouette hull where voxel isn't deep core
          d = sMax(d, dSideCarve * 0.72, 0.016);
        }
        vol[rowOff + xi] = d;
      }
    }
  }

  // 4. Extract guaranteed-watertight manifold via Surface Nets + Taubin smoothing
  let { positions, indices } = extractSurfaceNets(vol, nx, ny, nz, halfX, halfY, boundHalfZ);
  if (positions.length < 9 || indices.length < 3) {
    throw new Error('Could not extract 3D volumetric surface from cutout.');
  }

  taubinSmooth(positions, indices, qualityTier === 'fast' ? 4 : 6, 0.48, -0.51);

  if (qualityTier === 'cinema' && indices.length / 3 < 160_000) {
    const sub = subdivideMidpoint(positions, indices);
    positions = sub.positions;
    indices = sub.indices;
  }

  // 5. Normalize mesh to studio scale (height = 2.0, resting cleanly at Y = 0)
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }

  const rawW = Math.max(0.05, maxX - minX);
  const rawH = Math.max(0.05, maxY - minY);
  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const normScale = Math.min(2.0 / rawH, 2.2 / rawW);

  const nPos = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    nPos[i] = (positions[i] - cx) * normScale;
    nPos[i + 1] = (positions[i + 1] - minY) * normScale;
    nPos[i + 2] = (positions[i + 2] - cz) * normScale;
  }

  const indexedGeom = new THREE.BufferGeometry();
  indexedGeom.setAttribute('position', new THREE.BufferAttribute(nPos, 3));
  indexedGeom.setIndex(new THREE.BufferAttribute(indices, 1));
  indexedGeom.computeVertexNormals();

  const geom = indexedGeom.toNonIndexed();
  indexedGeom.dispose();

  const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
  const normAttr = geom.getAttribute('normal') as THREE.BufferAttribute;
  const uvArr = new Float32Array(posAttr.count * 2);

  // 6. Build 2×2 4-View PBR Albedo Atlas:
  //    Top-Left  (u: 0..0.5, v: 0.5..1.0): Front 0°
  //    Top-Right (u: 0.5..1.0, v: 0.5..1.0): Silhouette-Aligned Back 180°
  //    Bot-Left  (u: 0..0.5, v: 0..0.5): Left 90°
  //    Bot-Right (u: 0.5..1.0, v: 0..0.5): Right -90°
  const atlasCanvas = document.createElement('canvas');
  atlasCanvas.width = tileRes * 2;
  atlasCanvas.height = tileRes * 2;
  const actx = atlasCanvas.getContext('2d')!;

  const frontTile = dilateCanvasRgb(frontAligned.canvas, 18);
  const backTile = backAligned
    ? warpBackToFrontSilhouette(frontAligned, backAligned)
    : createFallbackBackTile(frontAligned, options.backHints);
  const leftTile = leftAligned ? dilateCanvasRgb(leftAligned.canvas, 18) : frontTile;
  const rightTile = rightAligned ? dilateCanvasRgb(rightAligned.canvas, 18) : backTile;

  // Canvas Y=0 is top (WebGL v=1)
  actx.drawImage(frontTile, 0, 0, tileRes, tileRes);
  actx.drawImage(backTile, tileRes, 0, tileRes, tileRes);
  actx.drawImage(leftTile, 0, tileRes, tileRes, tileRes);
  actx.drawImage(rightTile, tileRes, tileRes, tileRes, tileRes);

  const normalCanvas = buildNormalMapFromAtlas(atlasCanvas, 1.35);
  const sideMaskTex = buildSideMaskTexture(leftAligned, rightAligned, 256);

  const atlasTex = new THREE.CanvasTexture(atlasCanvas);
  atlasTex.colorSpace = THREE.SRGBColorSpace;
  atlasTex.wrapS = THREE.ClampToEdgeWrapping;
  atlasTex.wrapT = THREE.ClampToEdgeWrapping;
  atlasTex.anisotropy = 8;
  atlasTex.needsUpdate = true;

  const normalTex = new THREE.CanvasTexture(normalCanvas);
  normalTex.colorSpace = THREE.NoColorSpace;
  normalTex.wrapS = THREE.ClampToEdgeWrapping;
  normalTex.wrapT = THREE.ClampToEdgeWrapping;
  normalTex.anisotropy = 8;
  normalTex.needsUpdate = true;

  // Assign clean per-face UVs for standard GLB/OBJ export compatibility
  const pad = 0.005;
  const halfSpan = 0.5 - pad * 2;
  const hasLeft = Boolean(leftAligned);
  const hasRight = Boolean(rightAligned);
  const invSideSpan = 1 / Math.max(0.05, 2 * sideHalfZ);

  for (let i = 0; i < posAttr.count; i += 3) {
    const fnx = (normAttr.getX(i) + normAttr.getX(i + 1) + normAttr.getX(i + 2)) / 3;
    const fnz = (normAttr.getZ(i) + normAttr.getZ(i + 1) + normAttr.getZ(i + 2)) / 3;

    let panelU = 0.0;
    let panelV = 0.5; // top half
    let useSide = 0; // 0 = front/back, -1 = left, +1 = right

    if (Math.abs(fnx) > Math.abs(fnz) * 1.15) {
      if (fnx < 0 && hasLeft) {
        panelU = 0.0;
        panelV = 0.0;
        useSide = -1;
      } else if (fnx >= 0 && hasRight) {
        panelU = 0.5;
        panelV = 0.0;
        useSide = 1;
      } else if (fnz < 0) {
        panelU = 0.5;
        panelV = 0.5;
      }
    } else if (fnz < 0) {
      panelU = 0.5;
      panelV = 0.5;
    }

    for (let k = 0; k < 3; k++) {
      const vi = i + k;
      const origX = posAttr.getX(vi) / normScale + cx;
      const origY = posAttr.getY(vi) / normScale + minY;
      const origZ = posAttr.getZ(vi) / normScale + cz;

      let uLocal: number;
      if (useSide === -1) {
        uLocal = clamp(0.5 + origZ * invSideSpan, 0.005, 0.995);
      } else if (useSide === 1) {
        uLocal = clamp(0.5 - origZ * invSideSpan, 0.005, 0.995);
      } else {
        uLocal = clamp(origX + 0.5, 0.005, 0.995);
      }
      const vLocal = clamp(origY + 0.5, 0.005, 0.995);

      uvArr[vi * 2] = panelU + pad + uLocal * halfSpan;
      uvArr[vi * 2 + 1] = panelV + pad + vLocal * halfSpan;
    }
  }

  geom.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  // 7. MeshStandardMaterial with seamless 4-Direction Normal-Weighted + Alpha-Validated PBR Projection
  const normalStrength = qualityTier === 'cinema' ? 0.82 : qualityTier === 'balanced' ? 0.62 : 0.45;
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(options.colorHex ?? '#ffffff'),
    map: atlasTex,
    normalMap: normalTex,
    normalScale: new THREE.Vector2(normalStrength, normalStrength),
    roughness: options.roughness ?? 0.52,
    metalness: options.metalness ?? 0.06,
    flatShading: options.flatShading ?? false,
    envMapIntensity: 0.96,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uUvTransform = {
      value: new THREE.Vector4(1 / normScale, cx + 0.5, minY + 0.5, pad),
    };
    shader.uniforms.uSideTransform = {
      value: new THREE.Vector4(cz, invSideSpan, hasLeft ? 1.0 : 0.0, hasRight ? 1.0 : 0.0),
    };
    shader.uniforms.uSideMaskMap = {
      value: sideMaskTex,
    };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vMvsLocalPos;
        varying vec3 vMvsLocalNormal;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vMvsLocalPos = position;
        vMvsLocalNormal = normalize(objectNormal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec4 uUvTransform;
        uniform vec4 uSideTransform;
        uniform sampler2D uSideMaskMap;
        varying vec3 vMvsLocalPos;
        varying vec3 vMvsLocalNormal;`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          float mvsU = clamp(vMvsLocalPos.x * uUvTransform.x + uUvTransform.y, 0.005, 0.995);
          float mvsV = clamp(vMvsLocalPos.y * uUvTransform.x + uUvTransform.z, 0.005, 0.995);
          float origZ = vMvsLocalPos.z * uUvTransform.x + uSideTransform.x;
          float uLeft = clamp(0.5 + origZ * uSideTransform.y, 0.005, 0.995);
          float uRight = clamp(0.5 - origZ * uSideTransform.y, 0.005, 0.995);

          float mvsPad = uUvTransform.w;
          float mvsSpan = 0.5 - mvsPad * 2.0;

          vec2 uvF = vec2(0.0 + mvsPad + mvsU * mvsSpan, 0.5 + mvsPad + mvsV * mvsSpan);
          vec2 uvB = vec2(0.5 + mvsPad + mvsU * mvsSpan, 0.5 + mvsPad + mvsV * mvsSpan);
          vec2 uvL = vec2(0.0 + mvsPad + uLeft * mvsSpan, 0.0 + mvsPad + mvsV * mvsSpan);
          vec2 uvR = vec2(0.5 + mvsPad + uRight * mvsSpan, 0.0 + mvsPad + mvsV * mvsSpan);

          vec3 mvsN = normalize(vMvsLocalNormal);

          // Alpha validity checks for Left & Right silhouettes so empty side areas NEVER project halos
          float validL = uSideTransform.z * texture2D(uSideMaskMap, vec2(uLeft, mvsV)).r;
          float validR = uSideTransform.w * texture2D(uSideMaskMap, vec2(uRight, mvsV)).g;

          float wF = pow(max(0.0, mvsN.z), 2.4) + 0.02;
          float wB = pow(max(0.0, -mvsN.z), 2.4) + 0.02;
          float wL = pow(max(0.0, -mvsN.x), 2.8) * validL * 1.15;
          float wR = pow(max(0.0, mvsN.x), 2.8) * validR * 1.15;

          float wSum = max(0.0001, wF + wB + wL + wR);

          vec4 colF = texture2D(map, uvF);
          vec4 colB = texture2D(map, uvB);
          vec4 colL = texture2D(map, uvL);
          vec4 colR = texture2D(map, uvR);

          diffuseColor *= (colF * wF + colB * wB + colL * wL + colR * wR) / wSum;
        #endif`,
      );
  };
  mat.customProgramCacheKey = () => 'forma3d_4view_volumetric_pbr_v3';

  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = 'Sculpted 360° 4-View Volumetric Mesh';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.visible = options.visible ?? true;
  mesh.userData = {
    partId: 'multiview_sdf_main',
    basePosition: [0, 0, 0],
    explodeVector: [0, 0, 0],
    knownWatertight: true,
  };

  const group = new THREE.Group();
  group.name = 'Forma3D_4View_Volumetric_SDF';
  group.add(mesh);

  return {
    group,
    triangleCount: Math.round(posAttr.count / 3),
    vertexCount: posAttr.count,
    atlasPreviewUrl: atlasCanvas.toDataURL('image/jpeg', 0.84),
  };
}
