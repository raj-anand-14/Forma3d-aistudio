import * as THREE from 'three';
import type {
  CropRect,
  DepthLayerRegion,
  DepthProfile,
  DetailLevel,
  ForegroundPolygon,
  ImagePreprocessSettings,
} from '../types/studio';

export interface PhotoSculptResult {
  group: THREE.Group;
  editedImageUrl: string;
  cutoutPreviewUrl: string;
  triangleCount: number;
}

export interface PhotoSculptMeshOptions {
  flatShading?: boolean;
  visible?: boolean;
  colorHex?: string;
  roughness?: number;
  metalness?: number;
}

let cachedSoftwareWebGL: boolean | null = null;
function isSoftwareWebGL(): boolean {
  if (cachedSoftwareWebGL !== null) return cachedSoftwareWebGL;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) {
      cachedSoftwareWebGL = true;
      return true;
    }
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    cachedSoftwareWebGL = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    cachedSoftwareWebGL = true;
  }
  return cachedSoftwareWebGL;
}

export function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load image for 3D reconstruction.'));
    img.src = src;
  });
}

function clampCropRect(rect?: CropRect): CropRect {
  const left = Math.max(0, Math.min(0.88, rect?.left ?? 0));
  const top = Math.max(0, Math.min(0.88, rect?.top ?? 0));
  const right = Math.max(left + 0.1, Math.min(1, rect?.right ?? 1));
  const bottom = Math.max(top + 0.1, Math.min(1, rect?.bottom ?? 1));
  return { left, top, right, bottom };
}

/**
 * Maps a normalized [0..1, 0..1] coordinate from the original unedited photo
 * through rotation, horizontal flip, cropRect, and cropZoom into [0..1, 0..1]
 * of the final cropped/edited canvas.
 */
function mapOriginalNormToCropped(
  nx: number,
  ny: number,
  settings: ImagePreprocessSettings,
): [number, number] {
  let u = nx;
  let v = ny;
  if (settings.rotationDeg === 90) {
    u = 1 - ny;
    v = nx;
  } else if (settings.rotationDeg === 180) {
    u = 1 - nx;
    v = 1 - ny;
  } else if (settings.rotationDeg === 270) {
    u = ny;
    v = 1 - nx;
  }

  if (settings.flipH) {
    u = 1 - u;
  }

  const crop = clampCropRect(settings.cropRect);
  const cw = Math.max(0.1, crop.right - crop.left);
  const ch = Math.max(0.1, crop.bottom - crop.top);
  const cu = (u - crop.left) / cw;
  const cv = (v - crop.top) / ch;

  const zoom = Math.max(1, settings.cropZoom || 1);
  const zu = (cu - 0.5) * zoom + 0.5;
  const zv = (cv - 0.5) * zoom + 0.5;
  return [zu, zv];
}

function parseHexRgb(hex: string): [number, number, number] | null {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Applies rotate, flip, cropRect, cropZoom, and brightness/contrast/saturation adjustments
 * onto a clean HTMLCanvasElement.
 */
export async function renderEditedPhotoCanvas(
  imageUrl: string,
  settings: ImagePreprocessSettings,
  maxEdge = 1024,
): Promise<HTMLCanvasElement> {
  const img = await loadHtmlImage(imageUrl);
  const rotated = settings.rotationDeg === 90 || settings.rotationDeg === 270;
  const rotW = rotated ? img.height : img.width;
  const rotH = rotated ? img.width : img.height;

  // Step 1: Rotate + flip + color adjustments at working resolution
  const workScale = Math.min(1, 1400 / Math.max(rotW, rotH));
  const workW = Math.max(1, Math.round(rotW * workScale));
  const workH = Math.max(1, Math.round(rotH * workScale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = workW;
  workCanvas.height = workH;
  const wCtx = workCanvas.getContext('2d');
  if (wCtx) {
    wCtx.save();
    wCtx.filter = `brightness(${settings.brightness}%) contrast(${settings.contrast}%) saturate(${settings.saturation}%)`;
    wCtx.translate(workW * 0.5, workH * 0.5);
    wCtx.scale(settings.flipH ? -1 : 1, 1);
    wCtx.rotate((settings.rotationDeg * Math.PI) / 180);
    const drawW = img.width * workScale;
    const drawH = img.height * workScale;
    wCtx.drawImage(img, -drawW * 0.5, -drawH * 0.5, drawW, drawH);
    wCtx.restore();
  }

  // Step 2: Apply cropRect + cropZoom onto output canvas
  const crop = clampCropRect(settings.cropRect);
  const cwPx = Math.max(8, (crop.right - crop.left) * workW);
  const chPx = Math.max(8, (crop.bottom - crop.top) * workH);
  const zoom = Math.max(1, settings.cropZoom || 1);
  const zoomedW = cwPx / zoom;
  const zoomedH = chPx / zoom;
  const srcX = crop.left * workW + (cwPx - zoomedW) * 0.5;
  const srcY = crop.top * workH + (chPx - zoomedH) * 0.5;

  const outScale = Math.min(1, maxEdge / Math.max(zoomedW, zoomedH));
  const outW = Math.max(1, Math.round(zoomedW * outScale));
  const outH = Math.max(1, Math.round(zoomedH * outScale));

  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const oCtx = outCanvas.getContext('2d');
  if (oCtx) {
    oCtx.drawImage(workCanvas, srcX, srcY, zoomedW, zoomedH, 0, 0, outW, outH);
  }
  return outCanvas;
}

export async function renderEditedPhotoDataUrl(
  imageUrl: string,
  settings: ImagePreprocessSettings,
  maxEdge = 768,
): Promise<string> {
  const canvas = await renderEditedPhotoCanvas(imageUrl, settings, maxEdge);
  return canvas.toDataURL('image/jpeg', 0.92);
}

/**
 * Computes a refined foreground mask (0 or 255 alpha + de-fringed RGB) on a cropped pixel grid.
 * Uses AI foregroundPolygons + color-edge matting when available, or border-variance flood-fill.
 */
function computeForegroundMaskOnRgba(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  settings: ImagePreprocessSettings,
  box?: { x0: number; y0: number; x1: number; y1: number },
): Uint8Array {
  const total = w * h;
  const mask = new Uint8Array(total);

  const sX0 = box ? box.x0 : 0;
  const sY0 = box ? box.y0 : 0;
  const sX1 = box ? box.x1 : w - 1;
  const sY1 = box ? box.y1 : h - 1;
  const boxW = Math.max(1, sX1 - sX0 + 1);
  const boxH = Math.max(1, sY1 - sY0 + 1);

  const inDrawBox = (x: number, y: number) =>
    x >= sX0 && x <= sX1 && y >= sY0 && y <= sY1 && data[(y * w + x) * 4 + 3] >= 32;

  const aiRec = settings.aiRecognition;
  const hasAiPolys = Boolean(aiRec?.foregroundPolygons && aiRec.foregroundPolygons.length > 0);
  const effectiveMode =
    settings.maskMode === 'ai_foreground' && !hasAiPolys ? 'auto_flood' : settings.maskMode;

  if (effectiveMode === 'full_relief') {
    for (let y = sY0; y <= sY1; y++) {
      for (let x = sX0; x <= sX1; x++) {
        mask[y * w + x] = inDrawBox(x, y) ? 1 : 0;
      }
    }
    return mask;
  }

  if (effectiveMode === 'oval_vignette') {
    const cx = (sX0 + sX1) * 0.5;
    const cy = (sY0 + sY1) * 0.5;
    const rx = Math.max(4, (sX1 - sX0) * 0.44);
    const ry = Math.max(4, (sY1 - sY0) * 0.47);
    for (let y = sY0; y <= sY1; y++) {
      for (let x = sX0; x <= sX1; x++) {
        if (!inDrawBox(x, y)) continue;
        const norm = Math.pow((x - cx) / rx, 2) + Math.pow((y - cy) / ry, 2);
        const isFg = norm <= 1.0;
        mask[y * w + x] = settings.invertMask ? (isFg ? 0 : 1) : isFg ? 1 : 0;
      }
    }
    return mask;
  }

  if (effectiveMode === 'ai_foreground' && aiRec && hasAiPolys) {
    // Rasterize AI polygons in the drawn box coordinate space
    const polyCanvas = document.createElement('canvas');
    polyCanvas.width = w;
    polyCanvas.height = h;
    const pCtx = polyCanvas.getContext('2d', { willReadFrequently: true });
    if (pCtx) {
      pCtx.clearRect(0, 0, w, h);
      const outerPolys = aiRec.foregroundPolygons.filter((p) => !p.isHole && p.points?.length >= 3);
      const holePolys = aiRec.foregroundPolygons.filter((p) => p.isHole && p.points?.length >= 3);

      const drawPoly = (poly: ForegroundPolygon, fill: string) => {
        pCtx.fillStyle = fill;
        pCtx.beginPath();
        poly.points.forEach(([px, py], idx) => {
          const [cx, cy] = mapOriginalNormToCropped(px / 1000, py / 1000, settings);
          const x = sX0 + cx * boxW;
          const y = sY0 + cy * boxH;
          if (idx === 0) pCtx.moveTo(x, y);
          else pCtx.lineTo(x, y);
        });
        pCtx.closePath();
        pCtx.fill();
      };

      for (const poly of outerPolys) drawPoly(poly, '#ffffff');
      if (holePolys.length > 0) {
        pCtx.globalCompositeOperation = 'destination-out';
        for (const hole of holePolys) drawPoly(hole, '#ffffff');
        pCtx.globalCompositeOperation = 'source-over';
      }

      const polyData = pCtx.getImageData(0, 0, w, h).data;

      // Build background & foreground color priors (AI hints + pixel samples)
      const bgColors: Array<[number, number, number]> = [];
      const fgColors: Array<[number, number, number]> = [];

      for (const hex of aiRec.bgHintColors ?? []) {
        const rgb = parseHexRgb(hex);
        if (rgb) bgColors.push(rgb);
      }
      for (const hex of aiRec.fgHintColors ?? []) {
        const rgb = parseHexRgb(hex);
        if (rgb) fgColors.push(rgb);
      }

      // Sample actual pixels strictly outside and strictly inside polygon
      const step = Math.max(2, Math.floor(Math.min(boxW, boxH) / 48));
      for (let y = sY0; y <= sY1; y += step) {
        for (let x = sX0; x <= sX1; x += step) {
          const i = y * w + x;
          if (!inDrawBox(x, y)) continue;
          const p = i * 4;
          const rgb: [number, number, number] = [data[p], data[p + 1], data[p + 2]];
          if (polyData[p + 3] < 20) {
            if (bgColors.length < 32) bgColors.push(rgb);
          } else if (polyData[p + 3] > 230) {
            if (fgColors.length < 32) fgColors.push(rgb);
          }
        }
      }

      // Measure polygon interior vs exterior edge zone using dilated & eroded polygon masks
      const bandRadius = Math.max(3, Math.round(Math.min(boxW, boxH) * 0.045));
      const baseAlpha = new Uint8Array(total);
      for (let i = 0; i < total; i++) {
        baseAlpha[i] = polyData[i * 4 + 3] >= 128 ? 1 : 0;
      }

      // Distance-to-polygon-boundary approximation for edge-snapping refinement
      const minDistColor = (r: number, g: number, b: number, palette: Array<[number, number, number]>) => {
        let best = 1e9;
        for (let k = 0; k < palette.length; k++) {
          const pr = palette[k][0];
          const pg = palette[k][1];
          const pb = palette[k][2];
          // Weight chroma difference slightly higher to separate red/colored BGs from neutral skin/clothes
          const dr = r - pr;
          const dg = g - pg;
          const db = b - pb;
          const chroma1 = Math.max(r, g, b) - Math.min(r, g, b);
          const chroma2 = Math.max(pr, pg, pb) - Math.min(pr, pg, pb);
          const dChroma = Math.abs(chroma1 - chroma2);
          const d = Math.sqrt(dr * dr + dg * dg + db * db) + dChroma * 0.45;
          if (d < best) best = d;
        }
        return best;
      };

      const threshBias = (settings.bgThreshold - 36) * 0.7;

      for (let y = sY0; y <= sY1; y++) {
        for (let x = sX0; x <= sX1; x++) {
          const i = y * w + x;
          if (!inDrawBox(x, y)) continue;
          const inside = baseAlpha[i] === 1;

          // Check if near boundary of polygon
          let nearBoundary = false;
          for (let dy = -bandRadius; dy <= bandRadius && !nearBoundary; dy += Math.max(1, Math.floor(bandRadius / 2))) {
            const yy = Math.min(sY1, Math.max(sY0, y + dy));
            for (let dx = -bandRadius; dx <= bandRadius; dx += Math.max(1, Math.floor(bandRadius / 2))) {
              const xx = Math.min(sX1, Math.max(sX0, x + dx));
              if (baseAlpha[yy * w + xx] !== (inside ? 1 : 0)) {
                nearBoundary = true;
                break;
              }
            }
          }

          const p = i * 4;
          const dBg = minDistColor(data[p], data[p + 1], data[p + 2], bgColors);
          const dFg = minDistColor(data[p], data[p + 1], data[p + 2], fgColors);

          if (!inside) {
            // Outside polygon: only recover pixel if it is tightly near the polygon AND unmistakably foreground
            if (nearBoundary && dFg + 18 + threshBias < dBg) {
              mask[i] = 1;
            } else {
              mask[i] = 0;
            }
          } else if (nearBoundary) {
            // Inside boundary band: strip pixels that match background color much closer than foreground
            mask[i] = dBg + 6 - threshBias < dFg ? 0 : 1;
          } else {
            // Deep interior: keep, unless pixel strongly matches a saturated/pure background hint color
            const isVeryBg = dBg < Math.max(20, settings.bgThreshold * 0.75) && dBg * 1.45 < dFg;
            mask[i] = isVeryBg ? 0 : 1;
          }
        }
      }

      if (settings.invertMask) {
        for (let y = sY0; y <= sY1; y++) {
          for (let x = sX0; x <= sX1; x++) {
            const i = y * w + x;
            if (inDrawBox(x, y)) mask[i] = mask[i] ? 0 : 1;
          }
        }
      }
      return mask;
    }
  }

  // Default: auto_flood (BFS flood-fill from image-box perimeter with border variance guard)
  for (let y = sY0; y <= sY1; y++) {
    for (let x = sX0; x <= sX1; x++) {
      mask[y * w + x] = inDrawBox(x, y) ? 1 : 0;
    }
  }

  const borderIndices: number[] = [];
  let borderR = 0;
  let borderG = 0;
  let borderB = 0;

  for (let y = sY0; y <= sY1; y++) {
    for (let x = sX0; x <= sX1; x++) {
      if (x > sX0 + 1 && x < sX1 - 1 && y > sY0 + 1 && y < sY1 - 1) continue;
      const i = y * w + x;
      if (mask[i] === 0) continue;
      const p = i * 4;
      borderR += data[p];
      borderG += data[p + 1];
      borderB += data[p + 2];
      borderIndices.push(i);
    }
  }

  const borderCount = borderIndices.length;
  const avgR = borderCount > 0 ? borderR / borderCount : 210;
  const avgG = borderCount > 0 ? borderG / borderCount : 210;
  const avgB = borderCount > 0 ? borderB / borderCount : 210;

  let varSum = 0;
  for (const bi of borderIndices) {
    const p = bi * 4;
    const dr = data[p] - avgR;
    const dg = data[p + 1] - avgG;
    const db = data[p + 2] - avgB;
    varSum += dr * dr + dg * dg + db * db;
  }
  const borderStd = borderCount > 0 ? Math.sqrt(varSum / borderCount) : 0;

  const visited = new Uint8Array(total);
  const seedPixel = new Int32Array(total).fill(-1);
  const queue = new Int32Array(total);
  let head = 0;
  let tail = 0;

  const busyScene = borderStd >= 44;
  const thresh = settings.bgThreshold;
  const stepThresh = busyScene ? Math.max(6, thresh * 0.28) : Math.max(10, thresh * 0.55);
  const globalThresh = busyScene ? Math.max(14, thresh * 0.6) : thresh * 1.45;

  for (const bi of borderIndices) {
    if (busyScene) {
      const p = bi * 4;
      const bx = bi % w;
      const by = Math.floor(bi / w);
      const isBlackMargin = data[p] < 18 && data[p + 1] < 18 && data[p + 2] < 18;
      const isWhiteMargin = data[p] > 240 && data[p + 1] > 240 && data[p + 2] > 240;
      // Never seed black-margin flood from the bottom center where dark pants/boots touch the crop edge
      const onBottomCenter = by >= sY1 - 2 && bx > sX0 + boxW * 0.12 && bx < sX1 - boxW * 0.12;
      if ((!isBlackMargin && !isWhiteMargin) || (isBlackMargin && onBottomCenter)) continue;
    }
    visited[bi] = 1;
    mask[bi] = 0;
    seedPixel[bi] = bi;
    queue[tail++] = bi;
  }

  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % w;
    const cy = Math.floor(cur / w);
    const cp = cur * 4;
    const sp = (seedPixel[cur] >= 0 ? seedPixel[cur] : cur) * 4;

    for (let d = 0; d < 4; d++) {
      const nx = cx + (d === 0 ? -1 : d === 1 ? 1 : 0);
      const ny = cy + (d === 2 ? -1 : d === 3 ? 1 : 0);
      if (nx < sX0 || nx > sX1 || ny < sY0 || ny > sY1) continue;
      const ni = ny * w + nx;
      if (visited[ni] || mask[ni] === 0) continue;

      const np = ni * 4;
      const localDiff = Math.hypot(
        data[np] - data[cp],
        data[np + 1] - data[cp + 1],
        data[np + 2] - data[cp + 2],
      );
      const refR = busyScene ? data[sp] : avgR;
      const refG = busyScene ? data[sp + 1] : avgG;
      const refB = busyScene ? data[sp + 2] : avgB;
      const borderDiff = Math.hypot(
        data[np] - refR,
        data[np + 1] - refG,
        data[np + 2] - refB,
      );

      if (localDiff <= stepThresh && borderDiff <= globalThresh) {
        visited[ni] = 1;
        mask[ni] = 0;
        seedPixel[ni] = seedPixel[cur];
        queue[tail++] = ni;
      }
    }
  }

  if (settings.invertMask) {
    for (let y = sY0; y <= sY1; y++) {
      for (let x = sX0; x <= sX1; x++) {
        const i = y * w + x;
        if (inDrawBox(x, y)) mask[i] = mask[i] ? 0 : 1;
      }
    }
  }

  return mask;
}

function cleanMaskSpeckles(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      let n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          n += mask[(y + dy) * w + (x + dx)];
        }
      }
      if (mask[i] === 1 && n >= 2) out[i] = 1;
      else if (mask[i] === 0 && n >= 6) out[i] = 1;
    }
  }
  return out;
}

/**
 * Produces a transparent cutout PNG DataURL (matching the clean subject extraction
 * shown in the user's reference 2nd image) + cropped edited DataURL for AI/3D generation.
 */
export async function generatePreparedImageSet(
  imageUrl: string,
  settings: ImagePreprocessSettings,
  maxEdge = 768,
): Promise<{ editedUrl: string; cutoutUrl: string; preparedFor3DUrl: string }> {
  const editedCanvas = await renderEditedPhotoCanvas(imageUrl, settings, maxEdge);
  const w = editedCanvas.width;
  const h = editedCanvas.height;
  const editedUrl = editedCanvas.toDataURL('image/jpeg', 0.92);

  // If pixel-accurate neural RMBG cutout exists and bgRemoved is active, crop/transform it directly!
  if (settings.bgRemoved && settings.neuralCutoutUrl) {
    try {
      const neuralCutCanvas = await renderEditedPhotoCanvas(
        settings.neuralCutoutUrl,
        settings,
        maxEdge,
      );
      const cutoutUrl = neuralCutCanvas.toDataURL('image/png');
      const whiteCanvas = document.createElement('canvas');
      whiteCanvas.width = neuralCutCanvas.width;
      whiteCanvas.height = neuralCutCanvas.height;
      const wCtx = whiteCanvas.getContext('2d');
      if (wCtx) {
        wCtx.fillStyle = '#ffffff';
        wCtx.fillRect(0, 0, whiteCanvas.width, whiteCanvas.height);
        wCtx.drawImage(neuralCutCanvas, 0, 0);
      }
      const preparedFor3DUrl = whiteCanvas.toDataURL('image/jpeg', 0.93);
      return { editedUrl, cutoutUrl, preparedFor3DUrl };
    } catch {
      // Fallback below if neural cutout canvas fails
    }
  }

  const ctx = editedCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    return { editedUrl, cutoutUrl: editedUrl, preparedFor3DUrl: editedUrl };
  }

  const imgData = ctx.getImageData(0, 0, w, h);
  const rawMask = computeForegroundMaskOnRgba(imgData.data, w, h, settings);
  const cleaned = cleanMaskSpeckles(rawMask, w, h);

  let fgCount = 0;
  for (let i = 0; i < cleaned.length; i++) fgCount += cleaned[i];
  if (fgCount < 24) cleaned.fill(1);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const oCtx = outCanvas.getContext('2d');
  if (oCtx) {
    const outData = oCtx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      outData.data[p] = imgData.data[p];
      outData.data[p + 1] = imgData.data[p + 1];
      outData.data[p + 2] = imgData.data[p + 2];
      outData.data[p + 3] = cleaned[i] ? 255 : 0;
    }
    oCtx.putImageData(outData, 0, 0);
  }
  const cutoutUrl = outCanvas.toDataURL('image/png');

  if (!settings.bgRemoved) {
    return { editedUrl, cutoutUrl, preparedFor3DUrl: editedUrl };
  }

  // Composite clean cutout onto neutral white backdrop for clean AI 3D reconstruction
  const whiteCanvas = document.createElement('canvas');
  whiteCanvas.width = w;
  whiteCanvas.height = h;
  const wCtx = whiteCanvas.getContext('2d');
  if (wCtx) {
    wCtx.fillStyle = '#ffffff';
    wCtx.fillRect(0, 0, w, h);
    wCtx.drawImage(outCanvas, 0, 0);
  }
  const preparedFor3DUrl = whiteCanvas.toDataURL('image/jpeg', 0.93);
  return { editedUrl, cutoutUrl, preparedFor3DUrl };
}

/**
 * Fast separable masked 2D box blur on a Float32Array field inside `mask`.
 */
function smoothMaskedField(
  src: Float32Array,
  mask: Uint8Array,
  w: number,
  h: number,
  radius: number,
  passes: number,
  edgeThreshold = 1e9,
): Float32Array {
  let cur = new Float32Array(src);
  let next = new Float32Array(src.length);
  const r = Math.max(1, radius);

  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const i = rowOff + x;
        if (!mask[i]) {
          next[i] = 0;
          continue;
        }
        const centerVal = cur[i];
        let sum = centerVal;
        let cnt = 1;
        const x0 = Math.max(0, x - r);
        const x1 = Math.min(w - 1, x + r);
        for (let xx = x0; xx <= x1; xx++) {
          if (xx === x) continue;
          const ni = rowOff + xx;
          if (!mask[ni]) continue;
          const nv = cur[ni];
          if (Math.abs(nv - centerVal) <= edgeThreshold) {
            sum += nv;
            cnt++;
          }
        }
        next[i] = sum / cnt;
      }
    }
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - r);
      const y1 = Math.min(h - 1, y + r);
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!mask[i]) {
          cur[i] = 0;
          continue;
        }
        const centerVal = next[i];
        let sum = centerVal;
        let cnt = 1;
        for (let yy = y0; yy <= y1; yy++) {
          if (yy === y) continue;
          const ni = yy * w + x;
          if (!mask[ni]) continue;
          const nv = next[ni];
          if (Math.abs(nv - centerVal) <= edgeThreshold) {
            sum += nv;
            cnt++;
          }
        }
        cur[i] = sum / cnt;
      }
    }
  }
  return cur;
}

/**
 * Indexed high-density volumetric H3.5 Photo-Sculpt mesh generator.
 * Combines neural RMBG-1.4 alpha segmentation, Depth-Anything-V2 monocular depth surface,
 * isotropic smooth anatomical cross-sections, 5M+ cinema triangle density,
 * Sobel micro-relief Normal Map, and 2-panel back-texture synthesis.
 */
export async function buildPhotoSculptGroup(
  imageUrl: string,
  settings: ImagePreprocessSettings,
  detail: DetailLevel,
  depthProfile?: DepthProfile,
  meshOptions?: PhotoSculptMeshOptions,
  extraDepthLayers?: DepthLayerRegion[],
): Promise<PhotoSculptResult> {
  const activeSrc =
    settings.bgRemoved && settings.neuralCutoutUrl ? settings.neuralCutoutUrl : imageUrl;
  const maxCanvasEdge = detail === 'cinema' ? 1600 : detail === 'ultra' ? 1200 : 1024;
  const editedCanvas = await renderEditedPhotoCanvas(activeSrc, settings, maxCanvasEdge);
  const editedImageUrl = editedCanvas.toDataURL('image/jpeg', 0.92);

  const hasNeuralCutout = Boolean(settings.bgRemoved && settings.neuralCutoutUrl);
  const aspect = editedCanvas.width / Math.max(1, editedCanvas.height);

  // Measure foreground fill ratio at fast 256x256 resolution so 1M+/5M+ triangle counts hit target accurately
  let fillRatio = 0.45;
  const probeRes = 256;
  const probeCanvas = document.createElement('canvas');
  probeCanvas.width = probeRes;
  probeCanvas.height = probeRes;
  const probeCtx = probeCanvas.getContext('2d', { willReadFrequently: true });
  if (probeCtx) {
    const pPad = Math.round(probeRes * 0.04);
    const pAvail = probeRes - pPad * 2;
    let pw = pAvail;
    let ph = pAvail;
    if (aspect > 1) ph = pAvail / aspect;
    else pw = pAvail * aspect;
    probeCtx.clearRect(0, 0, probeRes, probeRes);
    probeCtx.drawImage(editedCanvas, (probeRes - pw) * 0.5, (probeRes - ph) * 0.5, pw, ph);
    const pd = probeCtx.getImageData(0, 0, probeRes, probeRes).data;
    let cnt = 0;
    for (let i = 0; i < probeRes * probeRes; i++) {
      if (pd[i * 4 + 3] >= 96) cnt++;
    }
    if (cnt > 40) {
      fillRatio = Math.max(0.18, Math.min(0.92, cnt / (probeRes * probeRes)));
    }
  }

  const softGl = isSoftwareWebGL();
  const gridRes =
    detail === 'cinema'
      ? softGl
        ? 400
        : Math.min(1980, Math.max(1420, Math.round(Math.sqrt(5_250_000 / (4 * fillRatio)))))
      : detail === 'ultra'
        ? softGl
          ? 340
          : Math.min(1100, Math.max(720, Math.round(Math.sqrt(1_200_000 / (4 * fillRatio)))))
        : detail === 'high'
          ? softGl
            ? 220
            : 520
          : detail === 'draft'
            ? 140
            : 280;

  const canvas = document.createElement('canvas');
  canvas.width = gridRes;
  canvas.height = gridRes;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2D canvas unavailable.');

  ctx.clearRect(0, 0, gridRes, gridRes);
  const pad = Math.round(gridRes * 0.04);
  const avail = gridRes - pad * 2;
  let drawW = avail;
  let drawH = avail;
  if (aspect > 1) drawH = avail / aspect;
  else drawW = avail * aspect;

  const ox = (gridRes - drawW) * 0.5;
  const oy = (gridRes - drawH) * 0.5;
  ctx.drawImage(editedCanvas, ox, oy, drawW, drawH);

  const imgData = ctx.getImageData(0, 0, gridRes, gridRes);
  const data = imgData.data;

  const sX0 = Math.max(0, Math.floor(ox));
  const sY0 = Math.max(0, Math.floor(oy));
  const sX1 = Math.min(gridRes - 1, Math.ceil(ox + drawW) - 1);
  const sY1 = Math.min(gridRes - 1, Math.ceil(oy + drawH) - 1);

  const total = gridRes * gridRes;

  let rawMask: Uint8Array;
  if (hasNeuralCutout) {
    // Pixel-accurate RMBG-1.4 alpha channel directly drives the silhouette
    rawMask = new Uint8Array(total);
    for (let y = sY0; y <= sY1; y++) {
      for (let x = sX0; x <= sX1; x++) {
        const i = y * gridRes + x;
        rawMask[i] = data[i * 4 + 3] >= 96 ? 1 : 0;
      }
    }
  } else {
    const effectiveSettings: ImagePreprocessSettings =
      !settings.bgRemoved && settings.maskMode === 'ai_foreground'
        ? { ...settings, maskMode: 'full_relief' }
        : settings;
    rawMask = computeForegroundMaskOnRgba(data, gridRes, gridRes, effectiveSettings, {
      x0: sX0,
      y0: sY0,
      x1: sX1,
      y1: sY1,
    });
  }

  const cleaned = cleanMaskSpeckles(rawMask, gridRes, gridRes);

  let fgCount = 0;
  for (let i = 0; i < total; i++) fgCount += cleaned[i];
  if (fgCount < 24) {
    for (let y = sY0 + 1; y < sY1; y++) {
      for (let x = sX0 + 1; x < sX1; x++) {
        cleaned[y * gridRes + x] = 1;
      }
    }
  }

  // Build crisp 512px cutout preview so UI stays instant even in 5M+ cinema mode
  const previewScale = Math.min(1, 512 / gridRes);
  const prevW = Math.max(64, Math.round(gridRes * previewScale));
  const prevH = Math.max(64, Math.round(gridRes * previewScale));
  const previewCanvas = document.createElement('canvas');
  previewCanvas.width = prevW;
  previewCanvas.height = prevH;
  const pCtx = previewCanvas.getContext('2d');
  if (pCtx) {
    const fullCutCanvas = document.createElement('canvas');
    fullCutCanvas.width = gridRes;
    fullCutCanvas.height = gridRes;
    const fcCtx = fullCutCanvas.getContext('2d');
    if (fcCtx) {
      const pData = fcCtx.createImageData(gridRes, gridRes);
      for (let i = 0; i < total; i++) {
        const p = i * 4;
        pData.data[p] = data[p];
        pData.data[p + 1] = data[p + 1];
        pData.data[p + 2] = data[p + 2];
        pData.data[p + 3] = cleaned[i] ? 255 : 0;
      }
      fcCtx.putImageData(pData, 0, 0);
      pCtx.drawImage(fullCutCanvas, 0, 0, prevW, prevH);
    }
  }
  const cutoutPreviewUrl = previewCanvas.toDataURL('image/png');

  // Load real Depth-Anything-V2 neural depth map if provided (aligned 1:1 to cropped frame)
  let neuralDepthRaw: Float32Array | null = null;
  if (settings.neuralDepthUrl) {
    try {
      const depthImg = await loadHtmlImage(settings.neuralDepthUrl);
      const dCanvas = document.createElement('canvas');
      dCanvas.width = gridRes;
      dCanvas.height = gridRes;
      const dCtx = dCanvas.getContext('2d', { willReadFrequently: true });
      if (dCtx) {
        dCtx.fillStyle = '#000000';
        dCtx.fillRect(0, 0, gridRes, gridRes);
        dCtx.drawImage(depthImg, ox, oy, drawW, drawH);
        const dd = dCtx.getImageData(0, 0, gridRes, gridRes).data;
        neuralDepthRaw = new Float32Array(total);
        for (let i = 0; i < total; i++) {
          neuralDepthRaw[i] = cleaned[i] ? dd[i * 4] / 255 : 0;
        }
      }
    } catch {
      neuralDepthRaw = null;
    }
  }

  // 2-Pass Chamfer Distance Transform (strictly isotropic organic edge rounding)
  const distField = new Float32Array(total);
  const INF = 1e6;
  for (let i = 0; i < total; i++) {
    distField[i] = cleaned[i] ? INF : 0;
  }
  for (let y = 1; y < gridRes - 1; y++) {
    for (let x = 1; x < gridRes - 1; x++) {
      const i = y * gridRes + x;
      if (distField[i] === 0) continue;
      let d = distField[i];
      d = Math.min(d, distField[i - 1] + 1);
      d = Math.min(d, distField[i - gridRes] + 1);
      d = Math.min(d, distField[i - gridRes - 1] + 1.414);
      d = Math.min(d, distField[i - gridRes + 1] + 1.414);
      distField[i] = d;
    }
  }
  let maxDist = 1;
  for (let y = gridRes - 2; y >= 1; y--) {
    for (let x = gridRes - 2; x >= 1; x--) {
      const i = y * gridRes + x;
      if (distField[i] === 0) continue;
      let d = distField[i];
      d = Math.min(d, distField[i + 1] + 1);
      d = Math.min(d, distField[i + gridRes] + 1);
      d = Math.min(d, distField[i + gridRes + 1] + 1.414);
      d = Math.min(d, distField[i + gridRes - 1] + 1.414);
      distField[i] = d;
      if (d < INF && d > maxDist) maxDist = d;
    }
  }

  // Isotropically smooth distance field so limbs & torsos taper without any horizontal scanline fins
  const smoothDist = smoothMaskedField(
    distField,
    cleaned,
    gridRes,
    gridRes,
    Math.max(2, Math.round(gridRes * 0.008)),
    2,
  );

  // Edge-preserving bilateral smooth on Depth-Anything-V2 map
  const smoothNeuralDepth = neuralDepthRaw
    ? smoothMaskedField(
        neuralDepthRaw,
        cleaned,
        gridRes,
        gridRes,
        Math.max(2, Math.round(gridRes * 0.009)),
        2,
        0.1,
      )
    : null;

  // Project AI depthLayers into cropped grid space for semantic zones & subtle z-layering
  const depthBoostGrid = new Float32Array(total).fill(1.0);
  const zOffsetGrid = new Float32Array(total).fill(0.0);
  // Zone codes: 0=default, 1=head_hair/face, 2=torso, 3=arms/weapon/accessory, 4=legs
  const zoneGrid = new Uint8Array(total);
  const activeDepthLayers = extraDepthLayers ?? settings.aiRecognition?.depthLayers ?? [];
  const boxW = Math.max(1, sX1 - sX0 + 1);
  const boxH = Math.max(1, sY1 - sY0 + 1);

  if (activeDepthLayers.length > 0) {
    for (const layer of activeDepthLayers) {
      if (!layer.bbox || layer.bbox.length < 4) continue;
      const [ymin, xmin, ymax, xmax] = layer.bbox;
      const [cx0, cy0] = mapOriginalNormToCropped(xmin / 1000, ymin / 1000, settings);
      const [cx1, cy1] = mapOriginalNormToCropped(xmax / 1000, ymax / 1000, settings);
      const gx0 = Math.max(sX0, Math.floor(sX0 + Math.min(cx0, cx1) * boxW));
      const gx1 = Math.min(sX1, Math.ceil(sX0 + Math.max(cx0, cx1) * boxW));
      const gy0 = Math.max(sY0, Math.floor(sY0 + Math.min(cy0, cy1) * boxH));
      const gy1 = Math.min(sY1, Math.ceil(sY0 + Math.max(cy0, cy1) * boxH));
      const boost = Math.max(0.65, Math.min(1.5, layer.depthBoost || 1));
      const zOff = Math.max(-0.4, Math.min(0.4, layer.zOffset ?? (boost - 1.0) * 0.45));
      const zoneStr = layer.zone || '';
      const zoneCode =
        zoneStr === 'face' || zoneStr === 'head_hair' || /head|face|hair/i.test(layer.label)
          ? 1
          : zoneStr === 'torso' || /torso|jacket|chest|shirt|body/i.test(layer.label)
            ? 2
            : zoneStr === 'arms' || zoneStr === 'weapon' || /arm|hand|fist|bow|weapon/i.test(layer.label)
              ? 3
              : zoneStr === 'legs' || /leg|pant|shoe/i.test(layer.label)
                ? 4
                : 0;
      const midX = (gx0 + gx1) * 0.5;
      const midY = (gy0 + gy1) * 0.5;
      const rx = Math.max(1, (gx1 - gx0) * 0.5);
      const ry = Math.max(1, (gy1 - gy0) * 0.5);
      for (let y = gy0; y <= gy1; y++) {
        for (let x = gx0; x <= gx1; x++) {
          const r2 = Math.pow((x - midX) / rx, 2) + Math.pow((y - midY) / ry, 2);
          if (r2 <= 1.15) {
            const falloff = Math.max(0, 1 - r2 / 1.15);
            const idx = y * gridRes + x;
            const blended = 1.0 + (boost - 1.0) * falloff;
            depthBoostGrid[idx] = Math.max(depthBoostGrid[idx], blended);
            if (Math.abs(zOff * falloff) > Math.abs(zOffsetGrid[idx])) {
              zOffsetGrid[idx] = zOff * falloff;
            }
            if (zoneCode > 0) zoneGrid[idx] = zoneCode;
          }
        }
      }
    }
  }

  const smoothZOffset = smoothMaskedField(
    zOffsetGrid,
    cleaned,
    gridRes,
    gridRes,
    Math.max(3, Math.round(gridRes * 0.014)),
    2,
  );

  // Build smooth 360-degree volumetric Front & Back Z surfaces anchored around neural Depth-Anything-V2 Z planes
  const depthScale = (depthProfile?.frontBulge ?? 1.05) * settings.reliefDepth;
  const reliefRange = 0.78 * depthScale;
  const zFrontField = new Float32Array(total);
  const zBackField = new Float32Array(total);

  for (let y = 1; y < gridRes - 1; y++) {
    for (let x = 1; x < gridRes - 1; x++) {
      const i = y * gridRes + x;
      if (!cleaned[i]) continue;
      const normD = Math.min(1, smoothDist[i] / Math.max(4, maxDist * 0.62));
      const dome = Math.sqrt(Math.max(0, 1 - Math.pow(1 - normD, 2)));

      const neuralD = smoothNeuralDepth ? smoothNeuralDepth[i] : dome * 0.7;
      // Place pixel at its true 3D depth plane (raises fists, separates front figure from rear figure)
      const zCenter = (neuralD - 0.45) * reliefRange + smoothZOffset[i] * depthScale * 0.3;

      // Smooth rounded local cross-section half-thickness tapering cleanly to 0 at silhouette edges
      const halfThick = Math.max(
        0.016,
        (0.02 + dome * 0.24) * depthScale * (0.55 + depthBoostGrid[i] * 0.45),
      );
      zFrontField[i] = zCenter + halfThick;
      zBackField[i] = zCenter - halfThick * (settings.mirrorBack ? 0.94 : 0.26);
    }
  }

  const polishedFront = smoothMaskedField(
    zFrontField,
    cleaned,
    gridRes,
    gridRes,
    Math.max(1, Math.round(gridRes * 0.004)),
    2,
    0.09,
  );
  const polishedBack = smoothMaskedField(
    zBackField,
    cleaned,
    gridRes,
    gridRes,
    Math.max(1, Math.round(gridRes * 0.004)),
    2,
    0.09,
  );
  zFrontField.set(polishedFront);
  zBackField.set(polishedBack);

  // Build watertight INDEXED BufferGeometry with 2-panel UV Atlas (Front: u=[0..0.5], Back: u=[0.5..1.0])
  const stride = gridRes + 1;
  const frontVIdx = new Int32Array(stride * stride).fill(-1);
  const backVIdx = new Int32Array(stride * stride).fill(-1);

  const worldSize = 1.9;
  const cellZAtCorner = (field: Float32Array, gx: number, gy: number): number => {
    let sum = 0;
    let cnt = 0;
    for (let dy = -1; dy <= 0; dy++) {
      for (let dx = -1; dx <= 0; dx++) {
        const cx = gx + dx;
        const cy = gy + dy;
        if (cx >= 0 && cx < gridRes && cy >= 0 && cy < gridRes) {
          const idx = cy * gridRes + cx;
          if (cleaned[idx]) {
            sum += field[idx];
            cnt++;
          }
        }
      }
    }
    return cnt > 0 ? sum / cnt : 0;
  };

  // Count active corners first so we can allocate exact TypedArrays without GC churn
  let cornerCount = 0;
  for (let gy = 1; gy < gridRes; gy++) {
    for (let gx = 1; gx < gridRes; gx++) {
      const c00 = cleaned[(gy - 1) * gridRes + (gx - 1)];
      const c10 = cleaned[(gy - 1) * gridRes + gx];
      const c01 = cleaned[gy * gridRes + (gx - 1)];
      const c11 = cleaned[gy * gridRes + gx];
      if (c00 || c10 || c01 || c11) {
        frontVIdx[gy * stride + gx] = cornerCount;
        cornerCount++;
      }
    }
  }

  const totalVerts = cornerCount * 2;
  const posArr = new Float32Array(totalVerts * 3);
  const uvArr = new Float32Array(totalVerts * 2);

  for (let gy = 1; gy < gridRes; gy++) {
    for (let gx = 1; gx < gridRes; gx++) {
      const vi = frontVIdx[gy * stride + gx];
      if (vi < 0) continue;
      const bvi = cornerCount + vi;
      backVIdx[gy * stride + gx] = bvi;

      const wx = (gx / gridRes - 0.5) * worldSize;
      const wy = (1 - gy / gridRes) * worldSize;
      const uNorm = gx / gridRes;
      const v = 1 - gy / gridRes;
      const zf = cellZAtCorner(zFrontField, gx, gy);
      const zb = cellZAtCorner(zBackField, gx, gy);

      const p3 = vi * 3;
      posArr[p3] = wx;
      posArr[p3 + 1] = wy;
      posArr[p3 + 2] = zf;

      const bp3 = bvi * 3;
      posArr[bp3] = wx;
      posArr[bp3 + 1] = wy;
      posArr[bp3 + 2] = zb;

      // Front maps to Left Half [0.005 .. 0.495], Back maps to Right Half [0.505 .. 0.995]
      const p2 = vi * 2;
      uvArr[p2] = uNorm * 0.495 + 0.0025;
      uvArr[p2 + 1] = v;

      const bp2 = bvi * 2;
      uvArr[bp2] = 0.5025 + uNorm * 0.495;
      uvArr[bp2 + 1] = v;
    }
  }

  // Count triangles for exact Uint32Array index allocation
  let activeCells = 0;
  let boundaryEdges = 0;
  for (let y = 1; y < gridRes - 1; y++) {
    for (let x = 1; x < gridRes - 1; x++) {
      const i = y * gridRes + x;
      if (!cleaned[i]) continue;
      activeCells++;
      if (!cleaned[i - gridRes]) boundaryEdges++;
      if (!cleaned[i + gridRes]) boundaryEdges++;
      if (!cleaned[i - 1]) boundaryEdges++;
      if (!cleaned[i + 1]) boundaryEdges++;
    }
  }

  const triangleCount = activeCells * 4 + boundaryEdges * 2;
  const indices = new Uint32Array(triangleCount * 3);
  let idxPtr = 0;

  for (let y = 1; y < gridRes - 1; y++) {
    for (let x = 1; x < gridRes - 1; x++) {
      const i = y * gridRes + x;
      if (!cleaned[i]) continue;

      const f00 = frontVIdx[y * stride + x];
      const f10 = frontVIdx[y * stride + (x + 1)];
      const f01 = frontVIdx[(y + 1) * stride + x];
      const f11 = frontVIdx[(y + 1) * stride + (x + 1)];

      const b00 = backVIdx[y * stride + x];
      const b10 = backVIdx[y * stride + (x + 1)];
      const b01 = backVIdx[(y + 1) * stride + x];
      const b11 = backVIdx[(y + 1) * stride + (x + 1)];

      // Front face (+Z)
      indices[idxPtr++] = f00;
      indices[idxPtr++] = f01;
      indices[idxPtr++] = f11;
      indices[idxPtr++] = f00;
      indices[idxPtr++] = f11;
      indices[idxPtr++] = f10;

      // Back face (-Z)
      indices[idxPtr++] = b00;
      indices[idxPtr++] = b11;
      indices[idxPtr++] = b01;
      indices[idxPtr++] = b00;
      indices[idxPtr++] = b10;
      indices[idxPtr++] = b11;

      // Perimeter closing walls
      if (!cleaned[i - gridRes]) {
        indices[idxPtr++] = f00;
        indices[idxPtr++] = f10;
        indices[idxPtr++] = b10;
        indices[idxPtr++] = f00;
        indices[idxPtr++] = b10;
        indices[idxPtr++] = b00;
      }
      if (!cleaned[i + gridRes]) {
        indices[idxPtr++] = f01;
        indices[idxPtr++] = b11;
        indices[idxPtr++] = f11;
        indices[idxPtr++] = f01;
        indices[idxPtr++] = b01;
        indices[idxPtr++] = b11;
      }
      if (!cleaned[i - 1]) {
        indices[idxPtr++] = f00;
        indices[idxPtr++] = b00;
        indices[idxPtr++] = b01;
        indices[idxPtr++] = f00;
        indices[idxPtr++] = b01;
        indices[idxPtr++] = f01;
      }
      if (!cleaned[i + 1]) {
        indices[idxPtr++] = f10;
        indices[idxPtr++] = b11;
        indices[idxPtr++] = b10;
        indices[idxPtr++] = f10;
        indices[idxPtr++] = f11;
        indices[idxPtr++] = b11;
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();

  if (geometry.boundingBox) {
    const center = new THREE.Vector3();
    geometry.boundingBox.getCenter(center);
    const minY = geometry.boundingBox.min.y;
    geometry.translate(-center.x, -minY, -center.z);
  }

  // Synthesize 2048x1024 Dual-Panel PBR Atlas:
  // Left Panel (0..1024): Crisp Front Texture + edge dilation
  // Right Panel (1024..2048): Semantic Back-View Synthesis (hair on back of head, continuous jacket/material on back)
  const panelRes = 1024;
  const texW = panelRes * 2;
  const texH = panelRes;
  const texCanvas = document.createElement('canvas');
  texCanvas.width = texW;
  texCanvas.height = texH;
  const tCtx = texCanvas.getContext('2d', { willReadFrequently: true });
  let normalTexture: THREE.CanvasTexture | undefined;
  let roughnessTexture: THREE.CanvasTexture | undefined;

  if (tCtx) {
    tCtx.fillStyle = '#242832';
    tCtx.fillRect(0, 0, texW, texH);
    const tPad = Math.round(panelRes * 0.04);
    const tAvail = panelRes - tPad * 2;
    let tw = tAvail;
    let th = tAvail;
    if (aspect > 1) th = tAvail / aspect;
    else tw = tAvail * aspect;
    const tx = (panelRes - tw) * 0.5;
    const ty = (panelRes - th) * 0.5;

    // Build foreground-only canvas so edge pixels dilate cleanly with zero background halo
    const fgCanvas = document.createElement('canvas');
    fgCanvas.width = editedCanvas.width;
    fgCanvas.height = editedCanvas.height;
    const fgCtx = fgCanvas.getContext('2d');
    if (fgCtx && settings.bgRemoved) {
      const fullMaskCanvas = document.createElement('canvas');
      fullMaskCanvas.width = gridRes;
      fullMaskCanvas.height = gridRes;
      const fmCtx = fullMaskCanvas.getContext('2d');
      if (fmCtx) {
        const mImg = fmCtx.createImageData(gridRes, gridRes);
        for (let i = 0; i < total; i++) {
          const a = cleaned[i] ? 255 : 0;
          mImg.data[i * 4] = 255;
          mImg.data[i * 4 + 1] = 255;
          mImg.data[i * 4 + 2] = 255;
          mImg.data[i * 4 + 3] = a;
        }
        fmCtx.putImageData(mImg, 0, 0);
      }
      fgCtx.drawImage(editedCanvas, 0, 0);
      fgCtx.globalCompositeOperation = 'destination-in';
      fgCtx.drawImage(
        fullMaskCanvas,
        sX0,
        sY0,
        Math.max(1, sX1 - sX0 + 1),
        Math.max(1, sY1 - sY0 + 1),
        0,
        0,
        editedCanvas.width,
        editedCanvas.height,
      );
      fgCtx.globalCompositeOperation = 'source-over';
      const offsets = [
        [-3, 0],
        [3, 0],
        [0, -3],
        [0, 3],
        [-2, -2],
        [2, 2],
      ];
      for (const [dx, dy] of offsets) {
        tCtx.drawImage(fgCanvas, tx + dx, ty + dy, tw, th);
      }
      tCtx.drawImage(fgCanvas, tx, ty, tw, th);
    } else {
      tCtx.drawImage(editedCanvas, tx, ty, tw, th);
    }

    // Back-View Texture Synthesis onto Right Panel (1024..2048)
    // First draw base front panel to right panel, then transform semantic zones (hair/crown & jacket/clothing wrap)
    const backBuf = document.createElement('canvas');
    backBuf.width = panelRes;
    backBuf.height = panelRes;
    const bCtx = backBuf.getContext('2d', { willReadFrequently: true });
    if (bCtx) {
      bCtx.drawImage(texCanvas, 0, 0, panelRes, panelRes, 0, 0, panelRes, panelRes);
      const backImg = bCtx.getImageData(0, 0, panelRes, panelRes);
      const bd = backImg.data;
      const frontSnap = new Uint8ClampedArray(bd);

      // Rasterize zoneGrid + cleaned mask onto panelRes x panelRes for pixel-accurate back synthesis
      const maskMap = new Uint8Array(panelRes * panelRes);
      const zoneMap = new Uint8Array(panelRes * panelRes);
      for (let py = 0; py < panelRes; py++) {
        const gy = Math.min(gridRes - 1, Math.max(0, Math.floor((py / panelRes) * gridRes)));
        for (let px = 0; px < panelRes; px++) {
          const gx = Math.min(gridRes - 1, Math.max(0, Math.floor((px / panelRes) * gridRes)));
          const gi = gy * gridRes + gx;
          maskMap[py * panelRes + px] = cleaned[gi];
          zoneMap[py * panelRes + px] = zoneGrid[gi];
        }
      }

      const backHints = settings.aiRecognition?.backHints;
      const hairRgb = backHints?.hairOrTopColorHex ? parseHexRgb(backHints.hairOrTopColorHex) : null;
      const upperRgb = backHints?.upperBodyColorHex ? parseHexRgb(backHints.upperBodyColorHex) : null;
      const lowerRgb = backHints?.lowerBodyColorHex ? parseHexRgb(backHints.lowerBodyColorHex) : null;

      // Sample crown/top-of-head pixel rows to use when synthesizing hair on the back of heads
      const headTopRowSamples: Array<[number, number, number]> = [];
      for (let py = 0; py < Math.floor(panelRes * 0.42); py++) {
        for (let px = 0; px < panelRes; px++) {
          const i = py * panelRes + px;
          if (maskMap[i] && zoneMap[i] === 1) {
            const p = i * 4;
            headTopRowSamples.push([frontSnap[p], frontSnap[p + 1], frontSnap[p + 2]]);
          }
          if (headTopRowSamples.length >= 400) break;
        }
        if (headTopRowSamples.length >= 400) break;
      }

      const isHumanOrGroup =
        settings.aiRecognition?.category === 'person' ||
        settings.aiRecognition?.category === 'group';

      for (let py = 0; py < panelRes; py++) {
        // Compute active span left..right on this row to identify outer edges vs center face/chest
        let rowMinX = panelRes;
        let rowMaxX = -1;
        for (let px = 0; px < panelRes; px++) {
          if (maskMap[py * panelRes + px]) {
            if (px < rowMinX) rowMinX = px;
            if (px > rowMaxX) rowMaxX = px;
          }
        }
        const rowSpan = Math.max(1, rowMaxX - rowMinX);
        const relY = (py - (sY0 / gridRes) * panelRes) / Math.max(1, ((sY1 - sY0) / gridRes) * panelRes);

        for (let px = 0; px < panelRes; px++) {
          const idx = py * panelRes + px;
          if (!maskMap[idx]) continue;
          const p = idx * 4;
          const z = zoneMap[idx];
          const inHeadZone = z === 1 || (isHumanOrGroup && z === 0 && relY >= 0 && relY <= 0.28);
          const inTorsoZone = z === 2 || (isHumanOrGroup && z === 0 && relY > 0.28 && relY <= 0.7);

          if (inHeadZone) {
            // Back of head: synthesize continuous hair / crown color + fine strand micro-variation
            const crownSample =
              headTopRowSamples.length > 0
                ? headTopRowSamples[(px * 7 + py * 13) % headTopRowSamples.length]
                : null;
            const baseR = hairRgb ? hairRgb[0] : crownSample ? crownSample[0] : 42;
            const baseG = hairRgb ? hairRgb[1] : crownSample ? crownSample[1] : 42;
            const baseB = hairRgb ? hairRgb[2] : crownSample ? crownSample[2] : 44;
            // Subtle vertical hair strand & crown shading so back of head looks sculpted, never flat
            const strandNoise =
              (Math.sin(px * 0.45 + Math.cos(py * 0.08) * 2.0) * 0.5 +
                Math.sin(px * 1.15 + py * 0.05) * 0.5) *
              9;
            const rowCenterDist = Math.abs((px - (rowMinX + rowMaxX) * 0.5) / Math.max(8, rowSpan * 0.5));
            const crownShade = 0.88 + 0.16 * (1 - rowCenterDist * 0.65);
            // Blend 86% synthesized hair with 14% crown texture detail
            const sr = frontSnap[p];
            const sg = frontSnap[p + 1];
            const sb = frontSnap[p + 2];
            const lumS = 0.299 * sr + 0.587 * sg + 0.114 * sb;
            const detailFactor = Math.max(0.75, Math.min(1.18, lumS / 128)) * 0.22 + 0.78;
            bd[p] = Math.max(0, Math.min(255, Math.round(baseR * crownShade * detailFactor + strandNoise)));
            bd[p + 1] = Math.max(0, Math.min(255, Math.round(baseG * crownShade * detailFactor + strandNoise)));
            bd[p + 2] = Math.max(0, Math.min(255, Math.round(baseB * crownShade * detailFactor + strandNoise)));
          } else if (inTorsoZone) {
            // Back of torso/jacket: sample outer left/right sleeve/shoulder pattern inward across chest/shirt gap
            const normAcross = (px - rowMinX) / rowSpan;
            const edgeDist = Math.min(normAcross, 1 - normAcross);
            if (edgeDist < 0.28) {
              // Keep outer shoulder/jacket pattern intact with gentle shadow softening
              bd[p] = Math.round(frontSnap[p] * 0.94);
              bd[p + 1] = Math.round(frontSnap[p + 1] * 0.94);
              bd[p + 2] = Math.round(frontSnap[p + 2] * 0.94);
            } else {
              // Fold outer sleeve/jacket texture seamlessly across the center back
              const foldRatio = (edgeDist - 0.28) / 0.22;
              const sampleFromLeft = normAcross < 0.5;
              const srcX = sampleFromLeft
                ? Math.min(panelRes - 1, Math.max(0, Math.round(rowMinX + ((0.06 + foldRatio * 0.22) * rowSpan))))
                : Math.min(panelRes - 1, Math.max(0, Math.round(rowMaxX - ((0.06 + foldRatio * 0.22) * rowSpan))));
              const sp = (py * panelRes + srcX) * 4;
              const seamShade = 0.92 - Math.max(0, 1 - Math.abs(normAcross - 0.5) * 8) * 0.08;
              if (upperRgb && frontSnap[sp] < 25 && frontSnap[sp + 1] < 25 && frontSnap[sp + 2] < 25) {
                bd[p] = Math.round((frontSnap[sp] * 0.5 + upperRgb[0] * 0.5) * seamShade);
                bd[p + 1] = Math.round((frontSnap[sp + 1] * 0.5 + upperRgb[1] * 0.5) * seamShade);
                bd[p + 2] = Math.round((frontSnap[sp + 2] * 0.5 + upperRgb[2] * 0.5) * seamShade);
              } else {
                bd[p] = Math.round(frontSnap[sp] * seamShade);
                bd[p + 1] = Math.round(frontSnap[sp + 1] * seamShade);
                bd[p + 2] = Math.round(frontSnap[sp + 2] * seamShade);
              }
            }
          } else {
            // Limbs / Lower body / Objects: clean rear occlusion shading + subtle lower-color anchor
            const shade = 0.9;
            if (lowerRgb && z === 4) {
              bd[p] = Math.round((frontSnap[p] * 0.72 + lowerRgb[0] * 0.28) * shade);
              bd[p + 1] = Math.round((frontSnap[p + 1] * 0.72 + lowerRgb[1] * 0.28) * shade);
              bd[p + 2] = Math.round((frontSnap[p + 2] * 0.72 + lowerRgb[2] * 0.28) * shade);
            } else {
              bd[p] = Math.round(frontSnap[p] * shade);
              bd[p + 1] = Math.round(frontSnap[p + 1] * shade);
              bd[p + 2] = Math.round(frontSnap[p + 2] * shade);
            }
          }
        }
      }

      bCtx.putImageData(backImg, 0, 0);
      tCtx.drawImage(backBuf, panelRes, 0);
    }

    // 2:1 Sobel Normal Map + Roughness Map (1024x512 matching Dual-Panel UV Atlas)
    const nmW = 1024;
    const nmH = 512;
    const nmSrc = document.createElement('canvas');
    nmSrc.width = nmW;
    nmSrc.height = nmH;
    const nmSrcCtx = nmSrc.getContext('2d', { willReadFrequently: true });
    if (nmSrcCtx) {
      nmSrcCtx.drawImage(texCanvas, 0, 0, nmW, nmH);
      const srcImg = nmSrcCtx.getImageData(0, 0, nmW, nmH);
      const sd = srcImg.data;
      const lum = new Float32Array(nmW * nmH);
      for (let i = 0; i < lum.length; i++) {
        const p = i * 4;
        lum[i] = (0.299 * sd[p] + 0.587 * sd[p + 1] + 0.114 * sd[p + 2]) / 255;
      }

      const normCanvas = document.createElement('canvas');
      normCanvas.width = nmW;
      normCanvas.height = nmH;
      const nCtx = normCanvas.getContext('2d');

      const roughCanvas = document.createElement('canvas');
      roughCanvas.width = nmW;
      roughCanvas.height = nmH;
      const rCtx = roughCanvas.getContext('2d');

      if (nCtx && rCtx) {
        const nImg = nCtx.createImageData(nmW, nmH);
        const rImg = rCtx.createImageData(nmW, nmH);
        const strength = 2.8;

        for (let y = 1; y < nmH - 1; y++) {
          for (let x = 1; x < nmW - 1; x++) {
            const idx = y * nmW + x;
            const tl = lum[idx - nmW - 1];
            const t = lum[idx - nmW];
            const tr = lum[idx - nmW + 1];
            const l = lum[idx - 1];
            const r = lum[idx + 1];
            const bl = lum[idx + nmW - 1];
            const b = lum[idx + nmW];
            const br = lum[idx + nmW + 1];

            const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
            const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
            const dz = 1.0;
            const len = Math.hypot(dx, dy, dz);

            const p = idx * 4;
            nImg.data[p] = Math.round(((-dx / len) * 0.5 + 0.5) * 255);
            nImg.data[p + 1] = Math.round(((-dy / len) * 0.5 + 0.5) * 255);
            nImg.data[p + 2] = Math.round(((dz / len) * 0.5 + 0.5) * 255);
            nImg.data[p + 3] = 255;

            const roughVal = Math.round(Math.max(70, Math.min(230, (1 - lum[idx] * 0.45) * 210)));
            rImg.data[p] = roughVal;
            rImg.data[p + 1] = roughVal;
            rImg.data[p + 2] = roughVal;
            rImg.data[p + 3] = 255;
          }
        }
        nCtx.putImageData(nImg, 0, 0);
        rCtx.putImageData(rImg, 0, 0);

        normalTexture = new THREE.CanvasTexture(normCanvas);
        normalTexture.needsUpdate = true;
        roughnessTexture = new THREE.CanvasTexture(roughCanvas);
        roughnessTexture.needsUpdate = true;
      }
    }
  }

  const photoTexture = new THREE.CanvasTexture(texCanvas);
  photoTexture.colorSpace = THREE.SRGBColorSpace;
  photoTexture.needsUpdate = true;

  const material = new THREE.MeshStandardMaterial({
    map: photoTexture,
    normalMap: normalTexture,
    normalScale: new THREE.Vector2(0.78, 0.78),
    roughnessMap: roughnessTexture,
    color: new THREE.Color(meshOptions?.colorHex ?? '#ffffff'),
    roughness: meshOptions?.roughness ?? 0.62,
    metalness: meshOptions?.metalness ?? 0.08,
    flatShading: Boolean(meshOptions?.flatShading),
    side: THREE.FrontSide,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'Photo-Sculpt Volume';
  mesh.visible = meshOptions?.visible ?? true;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData = {
    partId: 'photosculpt_main',
    partName: 'Photo-Sculpt Volume',
    groupLabel: 'Subject',
    finish: 'plastic',
    knownWatertight: true,
    baseColorHex: meshOptions?.colorHex ?? '#ffffff',
    baseRoughness: meshOptions?.roughness ?? 0.62,
    baseMetalness: meshOptions?.metalness ?? 0.08,
    basePosition: [0, 0, 0],
    explodeVector: [0, 0, 0],
  };

  const group = new THREE.Group();
  group.name = 'PhotoSculptAssembly';
  group.add(mesh);

  return { group, editedImageUrl, cutoutPreviewUrl, triangleCount };
}
