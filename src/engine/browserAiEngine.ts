import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import type { CropRect, DepthLayerRegion, DetectedSceneSubject, ImageRecognitionResult, QualityTier } from '../types/studio';

const LOCAL_CLIP_MODEL = 'Xenova/clip-vit-base-patch32';
const LOCAL_DEPTH_MODEL = 'onnx-community/depth-anything-v2-small';
const BROWSER_HF_TOKEN_KEY = 'forma3d_browser_hf_token';
const BROWSER_GEMINI_KEY = 'forma3d_browser_gemini_key';
const BROWSER_WORKER_URL_KEY = 'forma3d_gpu_worker_url';
const BROWSER_WORKER_TOKEN_KEY = 'forma3d_gpu_worker_token';

export function getBrowserWorkerUrl(): string {
  try {
    return (localStorage.getItem(BROWSER_WORKER_URL_KEY) || '').trim().replace(/\/+$/, '');
  } catch {
    return '';
  }
}

export function setBrowserWorkerUrl(url: string | null): void {
  try {
    const clean = (url || '').trim().replace(/\/+$/, '');
    if (!clean) localStorage.removeItem(BROWSER_WORKER_URL_KEY);
    else localStorage.setItem(BROWSER_WORKER_URL_KEY, clean);
  } catch {
    // ignore
  }
}

export function getBrowserWorkerToken(): string {
  try {
    return (localStorage.getItem(BROWSER_WORKER_TOKEN_KEY) || '').trim();
  } catch {
    return '';
  }
}

export function setBrowserWorkerToken(token: string | null): void {
  try {
    if (!token || !token.trim()) localStorage.removeItem(BROWSER_WORKER_TOKEN_KEY);
    else localStorage.setItem(BROWSER_WORKER_TOKEN_KEY, token.trim());
  } catch {
    // ignore
  }
}

export interface GpuWorkerHealth {
  ok: boolean;
  gpu?: string;
  hasPbrPaint?: boolean;
  idleSecondsRemaining?: number;
  totalJobs?: number;
  error?: string;
}

export async function checkBrowserWorkerHealth(
  overrideUrl?: string,
  overrideToken?: string,
): Promise<GpuWorkerHealth> {
  const base = (overrideUrl ?? getBrowserWorkerUrl()).trim().replace(/\/+$/, '');
  if (!base) return { ok: false, error: 'No Colab/Kaggle Worker URL configured.' };
  const tok = (overrideToken ?? getBrowserWorkerToken()).trim();
  const headers: Record<string, string> = tok ? { Authorization: `Bearer ${tok}` } : {};
  try {
    const res = await fetch(`${base}/health`, { headers, signal: AbortSignal.timeout(8000) });
    if (!res.ok) return { ok: false, error: `Worker returned HTTP ${res.status}` };
    const data = (await res.json()) as GpuWorkerHealth;
    return { ...data, ok: Boolean(data?.ok) };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : 'Could not reach GPU worker.' };
  }
}

export async function shutdownBrowserWorker(overrideUrl?: string, overrideToken?: string): Promise<boolean> {
  const base = (overrideUrl ?? getBrowserWorkerUrl()).trim().replace(/\/+$/, '');
  if (!base) return false;
  const tok = (overrideToken ?? getBrowserWorkerToken()).trim();
  const headers: Record<string, string> = tok ? { Authorization: `Bearer ${tok}` } : {};
  try {
    const res = await fetch(`${base}/shutdown`, { method: 'POST', headers, signal: AbortSignal.timeout(8000) });
    return res.ok;
  } catch {
    return false;
  }
}

export async function runBrowserWorkerIsolateCharacters(
  imageDataUrl: string,
  subjects: DetectedSceneSubject[],
  seed = 42,
): Promise<Array<{ subj: DetectedSceneSubject; cutoutUrl: string }>> {
  const base = getBrowserWorkerUrl();
  if (!base || subjects.length < 2) return [];
  const tok = getBrowserWorkerToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(tok ? { Authorization: `Bearer ${tok}` } : {}),
  };

  const res = await fetch(`${base}/isolate-characters`, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      imageDataUrl,
      subjects: subjects.slice(0, 3).map((s) => `${s.name}${s.role ? ` (${s.role})` : ''}`),
      seed: Number.isFinite(seed) ? seed : 42,
    }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`Worker isolate-characters (${res.status}): ${errText.slice(0, 160)}`);
  }
  const data = (await res.json()) as {
    characters?: Array<{ index?: number; cutoutUrl?: string }>;
  };
  const chars = data?.characters ?? [];
  const out: Array<{ subj: DetectedSceneSubject; cutoutUrl: string }> = [];
  for (let i = 0; i < Math.min(subjects.length, chars.length); i++) {
    const url = chars[i]?.cutoutUrl;
    if (url) out.push({ subj: subjects[i], cutoutUrl: url });
  }
  return out;
}

async function runSingleWorkerSynthesizeCall(
  base: string,
  headers: Record<string, string>,
  params: {
    frontDataUrl: string;
    angles: Array<'back' | 'left' | 'right'>;
    prompt: string;
    backDescription: string;
    sideDescription: string;
    seed: number;
  },
): Promise<{ views: Partial<Record<'back' | 'left' | 'right', string>>; modelUsed: string }> {
  const res = await fetch(`${base}/synthesize-views`, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      frontDataUrl: params.frontDataUrl,
      angles: params.angles,
      prompt: params.prompt,
      backDescription: params.backDescription,
      sideDescription: params.sideDescription,
      seed: params.seed,
    }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`Worker synthesize-views (${res.status}): ${errText.slice(0, 160)}`);
  }
  const data = (await res.json()) as {
    views?: Record<string, { cutoutDataUrl?: string; rawDataUrl?: string; modelUsed?: string }>;
  };
  const views: Partial<Record<'back' | 'left' | 'right', string>> = {};
  let modelUsed = 'Qwen-Image-Edit (Colab Pro GPU)';
  for (const ang of params.angles) {
    const item = data?.views?.[ang];
    const url = item?.cutoutDataUrl || item?.rawDataUrl;
    if (url) {
      views[ang] = url;
      if (item?.modelUsed) modelUsed = item.modelUsed;
    }
  }
  if (Object.keys(views).length === 0) throw new Error('Colab Qwen-Image-Edit returned no views.');
  return { views, modelUsed };
}

export async function runBrowserWorkerSynthesizeViews(params: {
  frontDataUrl: string;
  angles: Array<'back' | 'left' | 'right'>;
  recognition?: ImageRecognitionResult | null;
  prompt?: string;
  seed?: number;
  preIsolatedSubjects?: Array<{ subj: DetectedSceneSubject; cutoutUrl: string }>;
}): Promise<{
  views: Partial<Record<'back' | 'left' | 'right', string>>;
  source: 'ai_synthesized';
  modelUsed: string;
}> {
  const base = getBrowserWorkerUrl();
  if (!base) throw new Error('Colab/Kaggle GPU Worker URL not configured.');
  const tok = getBrowserWorkerToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(tok ? { Authorization: `Bearer ${tok}` } : {}),
  };
  const seed = Number.isFinite(params.seed) ? Number(params.seed) : 42;
  const subjects = params.recognition?.detectedSubjects ?? [];

  if (subjects.length >= 2 || (params.preIsolatedSubjects?.length ?? 0) >= 2) {
    try {
      const isolated =
        (params.preIsolatedSubjects?.length ?? 0) >= 2
          ? params.preIsolatedSubjects!
          : await runBrowserWorkerIsolateCharacters(params.frontDataUrl, subjects, seed);
      if (isolated.length >= 2) {
        const perChar: Array<Partial<Record<'back' | 'left' | 'right', string>>> = [];
        let modelUsed = 'Qwen-Image-Edit (Colab Pro Isolated)';
        for (const item of isolated) {
          const single = await runSingleWorkerSynthesizeCall(base, headers, {
            frontDataUrl: item.cutoutUrl,
            angles: params.angles,
            prompt: `${item.subj.name} (${item.subj.role})`,
            backDescription: params.recognition?.backViewDescription || '',
            sideDescription: params.recognition?.sideProfileDescription || '',
            seed,
          });
          perChar.push(single.views);
          modelUsed = `${single.modelUsed} · Isolated`;
        }
        const views: Partial<Record<'back' | 'left' | 'right', string>> = {};
        for (const ang of params.angles) {
          const imgs = perChar.map((c) => c[ang]).filter((u): u is string => Boolean(u));
          if (imgs.length === isolated.length) {
            views[ang] = await compositeSideBySideCutouts(imgs, 768);
          } else if (imgs.length > 0) {
            views[ang] = imgs[0];
          }
        }
        if (Object.keys(views).length > 0) {
          return { views, source: 'ai_synthesized', modelUsed };
        }
      }
    } catch {
      // Fall back to direct synthesize-views if /isolate-characters is unavailable
    }
  }

  const single = await runSingleWorkerSynthesizeCall(base, headers, {
    frontDataUrl: params.frontDataUrl,
    angles: params.angles,
    prompt: params.recognition?.subjectName || params.prompt || '',
    backDescription: params.recognition?.backViewDescription || '',
    sideDescription: params.recognition?.sideProfileDescription || '',
    seed,
  });
  return { views: single.views, source: 'ai_synthesized', modelUsed: single.modelUsed };
}

export async function runBrowserWorker3D(params: {
  frontDataUrl: string;
  backDataUrl?: string;
  leftDataUrl?: string;
  rightDataUrl?: string;
  qualityTier: QualityTier;
  seed: number;
  onProgress?: (pct: number, stage: string) => void;
}): Promise<{ glbBlobUrl: string; providerLabel: string }> {
  const base = getBrowserWorkerUrl();
  if (!base) throw new Error('Colab/Kaggle GPU Worker URL not configured.');
  if (!/^https?:\/\//i.test(base) || /kaggle\.com\/code|colab\.research\.google\.com/i.test(base)) {
    throw new Error(
      'Worker URL must be the https://xxxx.trycloudflare.com tunnel URL printed by the notebook (not the Colab/Kaggle page URL).',
    );
  }
  const tok = getBrowserWorkerToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(tok ? { Authorization: `Bearer ${tok}` } : {}),
  };

  params.onProgress?.(25, 'Stage 2/4 · Sending clean cutout to your Colab/Kaggle Hunyuan3D-2 GPU...');
  const res = await fetch(`${base}/generate-3d`, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      frontDataUrl: params.frontDataUrl,
      backDataUrl: params.backDataUrl ?? null,
      leftDataUrl: params.leftDataUrl ?? null,
      rightDataUrl: params.rightDataUrl ?? null,
      seed: Number.isFinite(params.seed) ? params.seed : 42,
      qualityTier: params.qualityTier,
    }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`Colab/Kaggle GPU Worker error (${res.status}): ${errText.slice(0, 180)}`);
  }
  params.onProgress?.(94, 'Stage 4/4 · Finalizing Hunyuan3D-2 PBR .GLB from your GPU...');
  const blob = await res.blob();
  if (!blob || blob.size < 100) {
    throw new Error('Colab/Kaggle GPU Worker returned an empty .GLB file.');
  }
  return {
    glbBlobUrl: URL.createObjectURL(blob),
    providerLabel: 'Colab / Kaggle Hunyuan3D-2 GPU',
  };
}

/**
 * Splits a clean multi-subject transparent cutout into individual per-character crops
 * using detected subject depth/X ordering so each character can be generated as its own .GLB.
 */
export async function isolateBrowserSubjects(
  cutoutDataUrl: string,
  subjects: DetectedSceneSubject[],
): Promise<Array<{ subj: DetectedSceneSubject; cutoutUrl: string }>> {
  if (subjects.length < 2) return [];
  if (getBrowserWorkerUrl()) {
    try {
      const workerChars = await runBrowserWorkerIsolateCharacters(cutoutDataUrl, subjects);
      if (workerChars.length >= 2) return workerChars;
    } catch {
      // Fall back to local depth+texture isolation if worker is unavailable or on T4
    }
  }
  const img = await loadImageElement(cutoutDataUrl);
  const w = img.width;
  const h = img.height;
  const cv = document.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, w, h).data;

  // Find overall foreground bounds
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (px[(y * w + x) * 4 + 3] >= 60) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) return [];

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;

  // Compute Depth-Anything-V2 depth map for resolving overlapping bounding boxes
  let depthGrid: Uint8Array | null = null;
  let dw = 0, dh = 0;
  try {
    const dOut = await runBrowserDepthMap(cutoutDataUrl);
    depthGrid = dOut.depthGrid;
    dw = dOut.width;
    dh = dOut.height;
  } catch {
    depthGrid = null;
  }

  const sorted = [...subjects]
    .slice(0, 3)
    .sort((a, b) => (a.xOffset ?? 0) - (b.xOffset ?? 0));
  const n = sorted.length;

  // Convert each detected subject's [ymin, xmin, ymax, xmax] bbox (0..1000 or 0..1) into pixel rects
  const rects = sorted.map((subj, idx) => {
    const b = subj.bbox;
    if (Array.isArray(b) && b.length === 4 && b[2] > b[0] && b[3] > b[1]) {
      const scale = Math.max(b[0], b[1], b[2], b[3]) > 1.5 ? 1000 : 1;
      const y0 = Math.max(0, Math.floor((b[0] / scale) * h));
      const x0 = Math.max(0, Math.floor((b[1] / scale) * w));
      const y1 = Math.min(h - 1, Math.ceil((b[2] / scale) * h));
      const x1 = Math.min(w - 1, Math.ceil((b[3] / scale) * w));
      if (x1 - x0 >= 24 && y1 - y0 >= 24) {
        return { x0, y0, x1, y1 };
      }
    }
    const x0 = Math.max(0, Math.round(minX + (idx / n) * bw - (idx > 0 ? bw * 0.06 : bw * 0.02)));
    const x1 = Math.min(w - 1, Math.round(minX + ((idx + 1) / n) * bw + (idx < n - 1 ? bw * 0.06 : bw * 0.02)));
    return { x0, y0: minY, x1, y1: maxY };
  });

  // Estimate each subject's mean depth from its non-overlapping core pixels
  const meanDepths = rects.map((r, idx) => {
    if (!depthGrid || dw <= 0 || dh <= 0) return 128;
    let sum = 0, cnt = 0;
    for (let y = r.y0; y <= r.y1; y += 2) {
      const dy = Math.min(dh - 1, Math.floor((y / h) * dh));
      for (let x = r.x0; x <= r.x1; x += 2) {
        if (px[(y * w + x) * 4 + 3] < 120) continue;
        const inOther = rects.some((o, oi) => oi !== idx && x >= o.x0 && x <= o.x1 && y >= o.y0 && y <= o.y1);
        if (inOther) continue;
        const dx = Math.min(dw - 1, Math.floor((x / w) * dw));
        sum += depthGrid[dy * dw + dx];
        cnt++;
      }
    }
    return cnt > 20 ? sum / cnt : 128;
  });

  return sorted.map((subj, idx) => {
    const r = rects[idx];
    const sw = Math.max(32, r.x1 - r.x0 + 1);
    const sh = Math.max(32, r.y1 - r.y0 + 1);

    const charCanvas = document.createElement('canvas');
    charCanvas.width = sw;
    charCanvas.height = sh;
    const cctx = charCanvas.getContext('2d', { willReadFrequently: true })!;
    cctx.drawImage(cv, r.x0, r.y0, sw, sh, 0, 0, sw, sh);

    if (depthGrid && dw > 0 && dh > 0 && n >= 2) {
      const cImg = cctx.getImageData(0, 0, sw, sh);
      const cd = cImg.data;
      const myDepth = meanDepths[idx];

      for (let yy = 0; yy < sh; yy++) {
        const sy = r.y0 + yy;
        const dy = Math.min(dh - 1, Math.floor((sy / h) * dh));
        for (let xx = 0; xx < sw; xx++) {
          const p = (yy * sw + xx) * 4;
          if (cd[p + 3] < 40) continue;
          const sx = r.x0 + xx;
          const otherIdx = rects.findIndex((o, oi) => oi !== idx && sx >= o.x0 && sx <= o.x1 && sy >= o.y0 && sy <= o.y1);
          if (otherIdx < 0) continue;

          const dx = Math.min(dw - 1, Math.floor((sx / w) * dw));
          const dVal = depthGrid[dy * dw + dx];
          const otherDepth = meanDepths[otherIdx];
          const midDepth = (myDepth + otherDepth) * 0.5;
          const iAmCloser =
            subj.depthLayer === 'foreground' ||
            (sorted[otherIdx].depthLayer !== 'foreground' && myDepth > otherDepth);

          if (iAmCloser) {
            // Protect foreground limbs/elbows: only drop pixels clearly at the background subject's depth
            if (dVal < otherDepth + 8) cd[p + 3] = 0;
          } else {
            // Protect background subject's head/face (top 28%) and lower legs (bottom 25%) inside their own bbox
            const relY = yy / Math.max(1, sh);
            const inTorsoOverlap = relY >= 0.25 && relY <= 0.72;
            if (inTorsoOverlap && dVal >= midDepth + 4) cd[p + 3] = 0;
          }
        }
      }

      // Remove small disconnected islands (< 15% of largest component)
      const visited = new Uint8Array(sw * sh);
      let bestLen = 0;
      const comps: number[][] = [];
      for (let i = 0; i < sw * sh; i++) {
        if (visited[i] || cd[i * 4 + 3] < 80) continue;
        const comp: number[] = [];
        const q: number[] = [i];
        visited[i] = 1;
        for (let qh = 0; qh < q.length; qh++) {
          const cur = q[qh];
          comp.push(cur);
          const cx = cur % sw, cy = (cur - cx) / sw;
          const nbs = [
            cx > 0 ? cur - 1 : -1,
            cx + 1 < sw ? cur + 1 : -1,
            cy > 0 ? cur - sw : -1,
            cy + 1 < sh ? cur + sw : -1,
          ];
          for (const nb of nbs) {
            if (nb >= 0 && !visited[nb] && cd[nb * 4 + 3] >= 80) {
              visited[nb] = 1;
              q.push(nb);
            }
          }
        }
        comps.push(comp);
        if (comp.length > bestLen) bestLen = comp.length;
      }
      const keep = new Uint8Array(sw * sh);
      for (const c of comps) {
        if (c.length >= bestLen * 0.15) {
          for (const pixelIdx of c) keep[pixelIdx] = 1;
        }
      }
      for (let i = 0; i < sw * sh; i++) {
        if (!keep[i]) {
          cd[i * 4] = 0; cd[i * 4 + 1] = 0; cd[i * 4 + 2] = 0; cd[i * 4 + 3] = 0;
        }
      }
      cctx.putImageData(cImg, 0, 0);
    }

    // Tightly trim and center inside 768x768 output canvas
    const cImg2 = cctx.getImageData(0, 0, sw, sh).data;
    let tMinX = sw, tMinY = sh, tMaxX = -1, tMaxY = -1;
    for (let yy = 0; yy < sh; yy++) {
      for (let xx = 0; xx < sw; xx++) {
        if (cImg2[(yy * sw + xx) * 4 + 3] >= 60) {
          if (xx < tMinX) tMinX = xx;
          if (xx > tMaxX) tMaxX = xx;
          if (yy < tMinY) tMinY = yy;
          if (yy > tMaxY) tMaxY = yy;
        }
      }
    }
    const cw = tMaxX >= tMinX ? tMaxX - tMinX + 1 : sw;
    const ch = tMaxY >= tMinY ? tMaxY - tMinY + 1 : sh;
    const sx0 = tMaxX >= tMinX ? tMinX : 0;
    const sy0 = tMaxY >= tMinY ? tMinY : 0;

    const outSize = 768;
    const outCv = document.createElement('canvas');
    outCv.width = outSize;
    outCv.height = outSize;
    const octx = outCv.getContext('2d')!;
    const pad = Math.round(outSize * 0.08);
    const avail = outSize - pad * 2;
    const scale = Math.min(avail / cw, avail / ch);
    const dwOut = Math.round(cw * scale);
    const dhOut = Math.round(ch * scale);
    octx.drawImage(
      charCanvas,
      sx0,
      sy0,
      cw,
      ch,
      Math.round((outSize - dwOut) / 2),
      Math.round((outSize - dhOut) / 2),
      dwOut,
      dhOut,
    );
    return { subj, cutoutUrl: outCv.toDataURL('image/png') };
  });
}

export interface PersonAssignmentMap {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  labels: Uint8Array;
  subjects: DetectedSceneSubject[];
}

export async function computePersonAssignmentMap(
  cutoutDataUrl: string,
  detectedSubjects: DetectedSceneSubject[] = [],
): Promise<PersonAssignmentMap> {
  const img = await loadImageElement(cutoutDataUrl);
  const w = img.width;
  const h = img.height;
  const cv = document.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  const rgba = ctx.getImageData(0, 0, w, h).data;

  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (rgba[(y * w + x) * 4 + 3] >= 60) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) {
    minX = 0; minY = 0; maxX = w - 1; maxY = h - 1;
  }
  const bw = maxX - minX + 1;

  const subjects: DetectedSceneSubject[] =
    detectedSubjects.length >= 2
      ? [...detectedSubjects].slice(0, 3).sort((a, b) => (a.xOffset ?? 0) - (b.xOffset ?? 0))
      : [
          {
            id: 'person_1',
            name: 'Person 1',
            role: 'foreground subject',
            depthLayer: 'foreground',
            bbox: [0, Math.round((minX / w) * 1000), 1000, Math.round(((minX + bw * 0.55) / w) * 1000)],
            xOffset: -0.25,
            zOffset: 0.1,
            relativeScale: 1,
          },
          {
            id: 'person_2',
            name: 'Person 2',
            role: 'midground subject',
            depthLayer: 'midground',
            bbox: [0, Math.round(((minX + bw * 0.45) / w) * 1000), 1000, Math.round((maxX / w) * 1000)],
            xOffset: 0.25,
            zOffset: -0.1,
            relativeScale: 1,
          },
        ];

  let depthGrid: Uint8Array | null = null;
  let dw = 0, dh = 0;
  try {
    const whiteCv = document.createElement('canvas');
    whiteCv.width = w;
    whiteCv.height = h;
    const wctx = whiteCv.getContext('2d')!;
    wctx.fillStyle = '#ffffff';
    wctx.fillRect(0, 0, w, h);
    wctx.drawImage(cv, 0, 0);
    const dOut = await runBrowserDepthMap(whiteCv.toDataURL('image/png'));
    depthGrid = dOut.depthGrid;
    dw = dOut.width;
    dh = dOut.height;
  } catch {
    depthGrid = null;
  }

  const padX = Math.round(bw * 0.08);
  const rects = subjects.map((subj, idx) => {
    const b = subj.bbox;
    if (Array.isArray(b) && b.length === 4 && b[2] > b[0] && b[3] > b[1]) {
      const scale = Math.max(b[0], b[1], b[2], b[3]) > 1.5 ? 1000 : 1;
      const y0 = Math.max(0, Math.floor((b[0] / scale) * h));
      const x0 = Math.max(0, Math.floor((b[1] / scale) * w) - (idx > 0 ? padX : 0));
      const y1 = Math.min(h - 1, Math.ceil((b[2] / scale) * h));
      const x1 = Math.min(w - 1, Math.ceil((b[3] / scale) * w) + (idx < subjects.length - 1 ? padX : 0));
      if (x1 - x0 >= 24 && y1 - y0 >= 24) return { x0, y0, x1, y1 };
    }
    const n = subjects.length;
    const x0 = Math.max(0, Math.round(minX + (idx / n) * bw));
    const x1 = Math.min(w - 1, Math.round(minX + ((idx + 1) / n) * bw));
    return { x0, y0: minY, x1, y1: maxY };
  });

  const meanDepths = rects.map((r, idx) => {
    if (!depthGrid || dw <= 0 || dh <= 0) return 128;
    let sum = 0, cnt = 0;
    for (let y = r.y0; y <= r.y1; y += 2) {
      const dy = Math.min(dh - 1, Math.floor((y / h) * dh));
      for (let x = r.x0; x <= r.x1; x += 2) {
        if (rgba[(y * w + x) * 4 + 3] < 120) continue;
        const inOther = rects.some((o, oi) => oi !== idx && x >= o.x0 && x <= o.x1 && y >= o.y0 && y <= o.y1);
        if (inOther) continue;
        const dx = Math.min(dw - 1, Math.floor((x / w) * dw));
        sum += depthGrid[dy * dw + dx];
        cnt++;
      }
    }
    return cnt > 20 ? sum / cnt : 128;
  });

  const labels = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const dy = depthGrid && dh > 0 ? Math.min(dh - 1, Math.floor((y / h) * dh)) : 0;
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (rgba[idx * 4 + 3] < 40) continue;
      const candidates: number[] = [];
      for (let s = 0; s < rects.length; s++) {
        const r = rects[s];
        if (x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1) candidates.push(s);
      }
      if (candidates.length === 1) {
        labels[idx] = candidates[0] + 1;
      } else if (candidates.length > 1) {
        const dVal = depthGrid && dw > 0 ? depthGrid[dy * dw + Math.min(dw - 1, Math.floor((x / w) * dw))] : 128;
        // Identify foreground vs background candidate in this overlap
        let fgS = candidates[0];
        let bgS = candidates[1];
        if (subjects[bgS].depthLayer === 'foreground' || (subjects[fgS].depthLayer !== 'foreground' && meanDepths[bgS] > meanDepths[fgS])) {
          fgS = candidates[1];
          bgS = candidates[0];
        }
        // Compute local 5x5 texture range to keep high-contrast foreground sleeves (e.g. snakeskin) with foreground
        let minL = 255, maxL = 0;
        for (let oy = -2; oy <= 2; oy++) {
          const ny = y + oy;
          if (ny < 0 || ny >= h) continue;
          for (let ox = -2; ox <= 2; ox++) {
            const nx = x + ox;
            if (nx < 0 || nx >= w) continue;
            const np = (ny * w + nx) * 4;
            if (rgba[np + 3] < 40) continue;
            const l = (rgba[np] + rgba[np + 1] + rgba[np + 2]) / 3;
            if (l < minL) minL = l;
            if (l > maxL) maxL = l;
          }
        }
        const tex = maxL - minL;
        const p4 = idx * 4;
        const lum = (rgba[p4] + rgba[p4 + 1] + rgba[p4 + 2]) / 3;
        const bgDepth = meanDepths[bgS];
        const fgDepth = meanDepths[fgS];
        const midDepth = (bgDepth + fgDepth) * 0.5;
        const relY = (y - minY) / Math.max(1, maxY - minY);
        const relX = (x - minX) / Math.max(1, bw);
        const inFgShoulderCollar =
          relY >= 0.22 && relY <= 0.42 && (fgS > bgS ? relX >= 0.44 : relX <= 0.56);
        const belongsToFg =
          relY > 0.75
            ? dVal >= midDepth + 10 || (fgS > bgS ? x >= minX + bw * 0.46 : x <= minX + bw * 0.54)
            : relY > 0.60
              ? (tex > 18 && lum > 44 && dVal >= bgDepth - 6) ||
                dVal >= midDepth + 6 ||
                (fgS > bgS ? x >= minX + bw * 0.48 : x <= minX + bw * 0.52)
              : dVal >= bgDepth + 8 ||
                (tex > 22 && lum > 46 && dVal >= bgDepth - 10) ||
                (inFgShoulderCollar && dVal >= bgDepth - 4);
        labels[idx] = (belongsToFg ? fgS : bgS) + 1;
      } else {
        // Nearest subject center fallback for stray edge pixels
        let bestS = 0;
        let bestD2 = Infinity;
        for (let s = 0; s < rects.length; s++) {
          const r = rects[s];
          const cx = (r.x0 + r.x1) * 0.5;
          const cy = (r.y0 + r.y1) * 0.5;
          const d2 = (x - cx) ** 2 + (y - cy) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestS = s;
          }
        }
        labels[idx] = bestS + 1;
      }
    }
  }

  // 2 passes of 9x9 spatial majority smoothing over opaque foreground pixels
  for (let pass = 0; pass < 2; pass++) {
    const next = new Uint8Array(labels);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (labels[i] === 0) continue;
        const counts = [0, 0, 0, 0];
        for (let dy = -4; dy <= 4; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          for (let dx = -4; dx <= 4; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= w) continue;
            const l = labels[ny * w + nx];
            if (l > 0) counts[l]++;
          }
        }
        let bestL = labels[i];
        let bestC = 0;
        for (let l = 1; l <= 3; l++) {
          if (counts[l] > bestC) {
            bestC = counts[l];
            bestL = l;
          }
        }
        next[i] = bestL;
      }
    }
    labels.set(next);
  }

  // Smooth out disconnected label islands (< 20% of that person's main component)
  for (let lbl = 1; lbl <= subjects.length; lbl++) {
    const visited = new Uint8Array(w * h);
    const comps: number[][] = [];
    let maxLen = 0;
    for (let i = 0; i < w * h; i++) {
      if (visited[i] || labels[i] !== lbl) continue;
      const comp: number[] = [];
      const q: number[] = [i];
      visited[i] = 1;
      for (let qh = 0; qh < q.length; qh++) {
        const cur = q[qh];
        comp.push(cur);
        const cx = cur % w, cy = (cur - cx) / w;
        const nbs = [
          cx > 0 ? cur - 1 : -1,
          cx + 1 < w ? cur + 1 : -1,
          cy > 0 ? cur - w : -1,
          cy + 1 < h ? cur + w : -1,
        ];
        for (const nb of nbs) {
          if (nb >= 0 && !visited[nb] && labels[nb] === lbl) {
            visited[nb] = 1;
            q.push(nb);
          }
        }
      }
      comps.push(comp);
      if (comp.length > maxLen) maxLen = comp.length;
    }
    const otherLbl = lbl === 1 ? 2 : 1;
    for (const c of comps) {
      if (c.length < maxLen * 0.2) {
        for (const idx of c) labels[idx] = otherLbl;
      }
    }
  }

  return { width: w, height: h, rgba, labels, subjects };
}

export function buildCutoutsFromPersonMap(
  map: PersonAssignmentMap,
): Array<{ subj: DetectedSceneSubject; cutoutUrl: string }> {
  const { width: w, height: h, rgba, labels, subjects } = map;
  return subjects
    .map((subj, idx) => {
      const targetLabel = idx + 1;
      let tMinX = w, tMinY = h, tMaxX = -1, tMaxY = -1;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (labels[i] === targetLabel && rgba[i * 4 + 3] >= 40) {
            if (x < tMinX) tMinX = x;
            if (x > tMaxX) tMaxX = x;
            if (y < tMinY) tMinY = y;
            if (y > tMaxY) tMaxY = y;
          }
        }
      }
      if (tMaxX < tMinX || tMaxY < tMinY) return null;

      const cw = tMaxX - tMinX + 1;
      const ch = tMaxY - tMinY + 1;
      const tmp = document.createElement('canvas');
      tmp.width = cw;
      tmp.height = ch;
      const tctx = tmp.getContext('2d')!;
      const imgData = tctx.createImageData(cw, ch);
      const dst = imgData.data;
      for (let yy = 0; yy < ch; yy++) {
        const sy = tMinY + yy;
        for (let xx = 0; xx < cw; xx++) {
          const sx = tMinX + xx;
          const si = sy * w + sx;
          const dp = (yy * cw + xx) * 4;
          if (labels[si] === targetLabel && rgba[si * 4 + 3] >= 40) {
            dst[dp] = rgba[si * 4];
            dst[dp + 1] = rgba[si * 4 + 1];
            dst[dp + 2] = rgba[si * 4 + 2];
            dst[dp + 3] = rgba[si * 4 + 3];
          }
        }
      }
      tctx.putImageData(imgData, 0, 0);

      const outSize = 768;
      const outCv = document.createElement('canvas');
      outCv.width = outSize;
      outCv.height = outSize;
      const octx = outCv.getContext('2d')!;
      const pad = Math.round(outSize * 0.08);
      const avail = outSize - pad * 2;
      const scale = Math.min(avail / cw, avail / ch);
      const dwOut = Math.round(cw * scale);
      const dhOut = Math.round(ch * scale);
      octx.drawImage(
        tmp,
        0,
        0,
        cw,
        ch,
        Math.round((outSize - dwOut) / 2),
        Math.round((outSize - dhOut) / 2),
        dwOut,
        dhOut,
      );
      return { subj, cutoutUrl: outCv.toDataURL('image/png') };
    })
    .filter((x): x is { subj: DetectedSceneSubject; cutoutUrl: string } => Boolean(x));
}

export function getBrowserHfToken(): string {
  try {
    return (localStorage.getItem(BROWSER_HF_TOKEN_KEY) || '').trim();
  } catch {
    return '';
  }
}

export function setBrowserHfToken(token: string | null): void {
  try {
    if (!token || !token.trim()) localStorage.removeItem(BROWSER_HF_TOKEN_KEY);
    else localStorage.setItem(BROWSER_HF_TOKEN_KEY, token.trim());
  } catch {
    // ignore
  }
}

export function getBrowserGeminiKey(): string {
  try {
    return (localStorage.getItem(BROWSER_GEMINI_KEY) || '').trim();
  } catch {
    return '';
  }
}

export function setBrowserGeminiKey(key: string | null): void {
  try {
    if (!key || !key.trim()) localStorage.removeItem(BROWSER_GEMINI_KEY);
    else localStorage.setItem(BROWSER_GEMINI_KEY, key.trim());
  } catch {
    // ignore
  }
}

type TransformersModule = typeof import('@huggingface/transformers');
let transformersModPromise: Promise<TransformersModule> | null = null;
async function getTransformers(): Promise<TransformersModule> {
  if (!transformersModPromise) {
    transformersModPromise = import('@huggingface/transformers').then((mod) => {
      mod.env.allowLocalModels = false;
      mod.env.useBrowserCache = true;
      return mod;
    });
  }
  return transformersModPromise;
}

let browserRmbgPromise: Promise<{ model: any; processor: any }> | null = null;
async function getBrowserRmbgPipeline() {
  if (!browserRmbgPromise) {
    browserRmbgPromise = (async () => {
      const { AutoModel, AutoProcessor } = await getTransformers();
      const model = await AutoModel.from_pretrained('briaai/RMBG-1.4', {
        config: { model_type: 'custom' } as never,
        dtype: 'q8',
      });
      const processor = await AutoProcessor.from_pretrained('briaai/RMBG-1.4', {
        config: {
          do_normalize: true,
          do_pad: false,
          do_rescale: true,
          do_resize: true,
          image_mean: [0.5, 0.5, 0.5],
          feature_extractor_type: 'ImageFeatureExtractor',
          image_std: [1, 1, 1],
          resample: 2,
          rescale_factor: 0.00392156862745098,
          size: { width: 1024, height: 1024 },
        } as never,
      });
      return { model, processor };
    })().catch((err) => {
      browserRmbgPromise = null;
      throw err;
    });
  }
  return browserRmbgPromise;
}

let browserClipPromise: Promise<any> | null = null;
async function getBrowserClipPipeline() {
  if (!browserClipPromise) {
    browserClipPromise = (async () => {
      const { pipeline } = await getTransformers();
      return pipeline('zero-shot-image-classification', LOCAL_CLIP_MODEL, {
        dtype: 'q8',
      });
    })().catch((err) => {
      browserClipPromise = null;
      throw err;
    });
  }
  return browserClipPromise;
}

let browserDepthPromise: Promise<any> | null = null;
async function getBrowserDepthPipeline() {
  if (!browserDepthPromise) {
    browserDepthPromise = (async () => {
      const { pipeline } = await getTransformers();
      return pipeline('depth-estimation', LOCAL_DEPTH_MODEL, {
        dtype: 'q8',
      });
    })().catch((err) => {
      browserDepthPromise = null;
      throw err;
    });
  }
  return browserDepthPromise;
}

function rgbaToPngDataUrl(rgba: Uint8ClampedArray, w: number, h: number): string {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  const imgData = ctx.createImageData(w, h);
  imgData.data.set(rgba);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL('image/png');
}

async function dataUrlToBlob(dataUrl: string): Promise<Blob> {
  const res = await fetch(dataUrl);
  return res.blob();
}

async function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Could not load image element.'));
    el.src = src;
  });
}

function rgbToHex(r: number, g: number, b: number): string {
  const c = (v: number) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  return `#${c(r)}${c(g)}${c(b)}`;
}

/**
 * Removes solid studio backdrop (white from Zero123++ or uniform neutral-gray #7F7F7F from MV-Adapter)
 * using border-connected flood-fill + anti-halo edge defringing so interior clothing & highlights stay 100% solid.
 */
function stripWhiteStudioBg(rgba: Uint8ClampedArray, w: number, h: number, colorTol = 44): void {
  const total = w * h;
  const isBg = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qh = 0;
  let qt = 0;

  // Estimate border background tone from the 4 corners (inset 2px to avoid single-pixel border noise)
  const inset = Math.min(2, Math.floor(Math.min(w, h) / 4));
  const corners = [
    inset * w + inset,
    inset * w + (w - 1 - inset),
    (h - 1 - inset) * w + inset,
    (h - 1 - inset) * w + (w - 1 - inset),
  ];
  let br = 0, bg = 0, bb = 0;
  for (const ci of corners) {
    br += rgba[ci * 4];
    bg += rgba[ci * 4 + 1];
    bb += rgba[ci * 4 + 2];
  }
  br /= 4; bg /= 4; bb /= 4;

  const isNearBg = (idx: number) => {
    const p = idx * 4;
    if (rgba[p + 3] < 40) return true;
    const dr = rgba[p] - br;
    const dg = rgba[p + 1] - bg;
    const db = rgba[p + 2] - bb;
    const dist = Math.sqrt(dr * dr + dg * dg + db * db);
    const sat = Math.max(rgba[p], rgba[p + 1], rgba[p + 2]) - Math.min(rgba[p], rgba[p + 1], rgba[p + 2]);
    return dist < colorTol && sat < 26;
  };

  const push = (x: number, y: number) => {
    const idx = y * w + x;
    if (isBg[idx] || !isNearBg(idx)) return;
    isBg[idx] = 1;
    queue[qt++] = idx;
  };

  for (let x = 0; x < w; x++) {
    push(x, 0);
    push(x, h - 1);
  }
  for (let y = 0; y < h; y++) {
    push(0, y);
    push(w - 1, y);
  }
  while (qh < qt) {
    const idx = queue[qh++];
    const x = idx % w;
    const y = (idx - x) / w;
    if (x > 0) push(x - 1, y);
    if (x + 1 < w) push(x + 1, y);
    if (y > 0) push(x, y - 1);
    if (y + 1 < h) push(x, y + 1);
  }

  for (let i = 0; i < total; i++) {
    if (isBg[i]) rgba[i * 4 + 3] = 0;
  }

  // 1px anti-halo edge feathering along pixels touching removed studio background
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      if (isBg[idx]) continue;
      const touchesBg =
        isBg[idx - 1] || isBg[idx + 1] || isBg[idx - w] || isBg[idx + w];
      if (!touchesBg) continue;
      const p = idx * 4;
      const dist = Math.hypot(rgba[p] - br, rgba[p + 1] - bg, rgba[p + 2] - bb);
      if (dist < colorTol * 1.45) {
        const keep = Math.max(0.15, Math.min(1, (dist - colorTol * 0.55) / (colorTol * 0.9)));
        rgba[p + 3] = Math.round(rgba[p + 3] * keep);
      }
    }
  }
}

/**
 * Runs real neural briaai/RMBG-1.4 foreground segmentation directly inside the browser.
 */
export async function runBrowserRmbg(
  imageDataUrl: string,
): Promise<{ cutoutDataUrl: string; autoCropRect: CropRect; width: number; height: number }> {
  const { RawImage } = await getTransformers();
  const rawImg = await RawImage.fromURL(imageDataUrl);
  const rgbImg = rawImg.channels === 3 ? rawImg : rawImg.rgb();
  const { model, processor } = await getBrowserRmbgPipeline();

  const { pixel_values } = await processor(rgbImg);
  const { output } = await model({ input: pixel_values });
  const maskTensor = output[0].mul(255).to('uint8');
  const maskImg = await RawImage.fromTensor(maskTensor).resize(rgbImg.width, rgbImg.height);

  const w = rgbImg.width;
  const h = rgbImg.height;
  const total = w * h;
  const rgba = new Uint8ClampedArray(total * 4);
  const maskData = maskImg.data;
  const srcData = rgbImg.data;

  const isBg = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qHead = 0;
  let qTail = 0;
  const tryBg = (px: number, py: number) => {
    const idx = py * w + px;
    if (isBg[idx] || maskData[idx] >= 120) return;
    isBg[idx] = 1;
    queue[qTail++] = idx;
  };
  for (let x = 0; x < w; x++) {
    tryBg(x, 0);
    tryBg(x, h - 1);
  }
  for (let y = 0; y < h; y++) {
    tryBg(0, y);
    tryBg(w - 1, y);
  }
  while (qHead < qTail) {
    const idx = queue[qHead++];
    const x = idx % w;
    const y = (idx - x) / w;
    if (x > 0) tryBg(x - 1, y);
    if (x + 1 < w) tryBg(x + 1, y);
    if (y > 0) tryBg(x, y - 1);
    if (y + 1 < h) tryBg(x, y + 1);
  }

  for (let i = 0; i < total; i++) {
    const a = maskData[i];
    let cleanA: number;
    if (isBg[i]) {
      cleanA = a < 96 ? 0 : Math.round(((a - 96) / 104) * 255);
    } else if (a < 24) {
      cleanA = 0;
    } else {
      cleanA = a > 165 ? 255 : Math.max(225, a);
    }
    rgba[i * 4] = srcData[i * 3];
    rgba[i * 4 + 1] = srcData[i * 3 + 1];
    rgba[i * 4 + 2] = srcData[i * 3 + 2];
    rgba[i * 4 + 3] = cleanA;
  }

  // Strip floating dust & sidebar text specks
  const fgVisited = new Uint8Array(total);
  const fgComp = new Int32Array(total);
  const minFgPixels = Math.max(180, Math.round(total * 0.0055));
  const components: Int32Array[] = [];
  let maxCompSize = 0;

  for (let i = 0; i < total; i++) {
    if (rgba[i * 4 + 3] < 120 || fgVisited[i]) continue;
    let ch = 0;
    let ct = 0;
    fgVisited[i] = 1;
    fgComp[ct++] = i;
    while (ch < ct) {
      const cur = fgComp[ch++];
      const cx = cur % w;
      const cy = (cur - cx) / w;
      if (cx > 0 && !fgVisited[cur - 1] && rgba[(cur - 1) * 4 + 3] >= 120) {
        fgVisited[cur - 1] = 1;
        fgComp[ct++] = cur - 1;
      }
      if (cx + 1 < w && !fgVisited[cur + 1] && rgba[(cur + 1) * 4 + 3] >= 120) {
        fgVisited[cur + 1] = 1;
        fgComp[ct++] = cur + 1;
      }
      if (cy > 0 && !fgVisited[cur - w] && rgba[(cur - w) * 4 + 3] >= 120) {
        fgVisited[cur - w] = 1;
        fgComp[ct++] = cur - w;
      }
      if (cy + 1 < h && !fgVisited[cur + w] && rgba[(cur + w) * 4 + 3] >= 120) {
        fgVisited[cur + w] = 1;
        fgComp[ct++] = cur + w;
      }
    }
    if (ct > maxCompSize) maxCompSize = ct;
    components.push(fgComp.slice(0, ct));
  }

  const relativeMinPixels = Math.max(minFgPixels, Math.round(maxCompSize * 0.025));
  for (const comp of components) {
    if (comp.length < relativeMinPixels && comp.length < maxCompSize) {
      for (let k = 0; k < comp.length; k++) {
        rgba[comp[k] * 4 + 3] = 0;
      }
    }
  }

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  const isDeepInterior = new Uint8Array(total);
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const idx = y * w + x;
      if (
        rgba[idx * 4 + 3] >= 245 &&
        rgba[(idx - 2) * 4 + 3] >= 240 &&
        rgba[(idx + 2) * 4 + 3] >= 240 &&
        rgba[(idx - 2 * w) * 4 + 3] >= 240 &&
        rgba[(idx + 2 * w) * 4 + 3] >= 240
      ) {
        isDeepInterior[idx] = 1;
      }
    }
  }

  for (let i = 0; i < total; i++) {
    if (rgba[i * 4 + 3] >= 160) {
      const x = i % w;
      const y = Math.floor(i / w);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  const defringed = new Uint8ClampedArray(rgba);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const a = rgba[idx * 4 + 3];
      if (a === 0 || isDeepInterior[idx]) continue;
      let sumR = 0, sumG = 0, sumB = 0, cnt = 0;
      for (let dy = -3; dy <= 3; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -3; dx <= 3; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const ni = yy * w + xx;
          if (isDeepInterior[ni]) {
            sumR += rgba[ni * 4];
            sumG += rgba[ni * 4 + 1];
            sumB += rgba[ni * 4 + 2];
            cnt++;
          }
        }
      }
      if (cnt > 0) {
        const ir = sumR / cnt;
        const ig = sumG / cnt;
        const ib = sumB / cnt;
        const blend = a < 235 ? 0.9 : 0.45;
        defringed[idx * 4] = Math.round(rgba[idx * 4] * (1 - blend) + ir * blend);
        defringed[idx * 4 + 1] = Math.round(rgba[idx * 4 + 1] * (1 - blend) + ig * blend);
        defringed[idx * 4 + 2] = Math.round(rgba[idx * 4 + 2] * (1 - blend) + ib * blend);
      }
    }
  }

  const cutoutDataUrl = rgbaToPngDataUrl(defringed, w, h);
  const pad = 0.02;
  const autoCropRect: CropRect =
    maxX > minX && maxY > minY
      ? {
          left: Math.max(0, Number((minX / w - pad).toFixed(4))),
          top: Math.max(0, Number((minY / h - pad).toFixed(4))),
          right: Math.min(1, Number((maxX / w + pad).toFixed(4))),
          bottom: Math.min(1, Number((maxY / h + pad).toFixed(4))),
        }
      : { left: 0, top: 0, right: 1, bottom: 1 };

  return { cutoutDataUrl, autoCropRect, width: w, height: h };
}

/**
 * Runs real neural onnx-community/depth-anything-v2-small in-browser for depth analysis & 3D relief.
 */
export async function runBrowserDepthMap(
  imageDataUrl: string,
): Promise<{ depthMapDataUrl: string; depthGrid: Uint8Array; width: number; height: number }> {
  const depthEst = await getBrowserDepthPipeline();
  const out = await depthEst(imageDataUrl);
  const depthRaw = out.depth;
  const dw: number = depthRaw.width;
  const dh: number = depthRaw.height;
  const dData: Uint8Array | Uint8ClampedArray = depthRaw.data;

  // Mask depth strictly within opaque foreground pixels if input has alpha
  const img = await loadImageElement(imageDataUrl);
  const alphaCanvas = document.createElement('canvas');
  alphaCanvas.width = dw;
  alphaCanvas.height = dh;
  const actx = alphaCanvas.getContext('2d', { willReadFrequently: true })!;
  actx.drawImage(img, 0, 0, dw, dh);
  const aPx = actx.getImageData(0, 0, dw, dh).data;

  let hasAlpha = false;
  for (let i = 3; i < aPx.length; i += 28) {
    if (aPx[i] < 220) {
      hasAlpha = true;
      break;
    }
  }

  let minD = 255;
  let maxD = 0;
  for (let i = 0; i < dw * dh; i++) {
    if (hasAlpha && aPx[i * 4 + 3] < 120) continue;
    const v = dData[i];
    if (v < minD) minD = v;
    if (v > maxD) maxD = v;
  }
  if (maxD <= minD + 4) {
    minD = 0;
    maxD = 255;
  }

  const span = Math.max(1, maxD - minD);
  const depthGrid = new Uint8Array(dw * dh);
  const rgba = new Uint8ClampedArray(dw * dh * 4);
  for (let i = 0; i < dw * dh; i++) {
    const fg = !hasAlpha || aPx[i * 4 + 3] >= 96;
    const norm = fg ? Math.max(0, Math.min(255, Math.round(((dData[i] - minD) / span) * 255))) : 0;
    depthGrid[i] = norm;
    rgba[i * 4] = norm;
    rgba[i * 4 + 1] = norm;
    rgba[i * 4 + 2] = norm;
    rgba[i * 4 + 3] = 255;
  }

  return {
    depthMapDataUrl: rgbaToPngDataUrl(rgba, dw, dh),
    depthGrid,
    width: dw,
    height: dh,
  };
}

/**
 * Direct-from-browser Gemini Vision Recognition (works on GitHub Pages via CORS!)
 * Identifies exact characters, anime/game titles, foreground/background depth separation, and materials.
 */
async function runBrowserGeminiRecognition(imageDataUrl: string, apiKey: string): Promise<ImageRecognitionResult> {
  const match = /^data:([^;]+);base64,(.+)$/.exec(imageDataUrl);
  if (!match) throw new Error('Invalid image data URL.');
  const mimeType = match[1];
  const base64Data = match[2];

  const models = ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-3.1-flash-lite', 'gemini-flash-latest'];
  const promptText = `Analyze this image in depth for 360-degree 3D character/object reconstruction (identifying exact video game characters, anime characters, real people, toys, animals, weapons, furniture, vehicles, materials, or objects).
Return ONLY valid JSON with these exact fields:
{
  "subjectName": "Exact recognized character/subject name(s), e.g. 'Urban Reign — Brad Hawk & Shun Ying Lee' or 'Goku Super Saiyan'",
  "category": "one of: anime, game_character, person, animal, weapon, furniture, toy, vehicle, material, object, group",
  "subjectClass": "Specific taxonomy e.g. 'Video Game Characters Duo' or 'Anime Figurine'",
  "roomContext": "Spatial foreground vs background depth layout of every person/object in the scene",
  "detectedSubjects": [
    {
      "id": "subj_1",
      "name": "Character/object name",
      "role": "Exact appearance, pose, clothing",
      "bodyBuild": "Physique proportions",
      "hairDescription": "Exact hairstyle",
      "depthLayer": "foreground | midground | background",
      "bbox": [ymin, xmin, ymax, xmax],
      "xOffset": 0.0,
      "zOffset": 0.2,
      "relativeScale": 1.0
    }
  ],
  "recognizedElements": ["3-6 key visual traits, characters, clothing, materials"],
  "foregroundDescription": "Concise visual material & pose breakdown",
  "anatomyAndStructure": "Detailed 3D structural breakdown",
  "backViewDescription": "Exact 180-degree rear view description (never copying front face)",
  "sideProfileDescription": "Exact 90-degree left/right side profile description",
  "materialPalette": ["3-5 surface materials"],
  "estimatedDepthRatio": 0.58,
  "hasBusyBackground": true,
  "subjectBbox": [ymin, xmin, ymax, xmax],
  "foregroundPolygons": [],
  "depthLayers": [
    {"label": "Foreground Head/Torso", "bbox": [ymin, xmin, ymax, xmax], "depthBoost": 1.25, "zOffset": 0.2, "zone": "torso"}
  ],
  "bgHintColors": ["#000000"],
  "fgHintColors": ["#ffffff"],
  "backHints": {"hairOrTopColorHex": "#222222", "upperBodyColorHex": "#444444", "lowerBodyColorHex": "#1a1a1a", "backDescription": "Rear view summary"}
}`;

  let lastErr = 'Gemini Vision failed';
  for (const model of models) {
    const res = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': apiKey,
        },
        body: JSON.stringify({
          contents: [
            {
              parts: [
                { inlineData: { mimeType, data: base64Data } },
                { text: promptText },
              ],
            },
          ],
          generationConfig: {
            responseMimeType: 'application/json',
          },
        }),
      },
    );
    const json = await res.json().catch(() => ({}));
    if (!res.ok) {
      lastErr = String(json?.error?.message || `Gemini HTTP ${res.status}`);
      if (res.status === 400 && /API key not valid/i.test(lastErr)) throw new Error(lastErr);
      continue;
    }
    const text = String(json?.candidates?.[0]?.content?.parts?.[0]?.text || '').trim();
    if (!text) continue;
    const parsed = JSON.parse(text) as ImageRecognitionResult;
    return {
      ...parsed,
      recognizedElements: Array.isArray(parsed.recognizedElements) ? parsed.recognizedElements : [],
      foregroundPolygons: Array.isArray(parsed.foregroundPolygons) ? parsed.foregroundPolygons : [],
      depthLayers: Array.isArray(parsed.depthLayers) ? parsed.depthLayers : [],
      bgHintColors: Array.isArray(parsed.bgHintColors) ? parsed.bgHintColors : ['#ffffff'],
      fgHintColors: Array.isArray(parsed.fgHintColors) ? parsed.fgHintColors : ['#333333'],
      recognitionSource: 'gemini_vision',
      modelUsed: model,
    };
  }
  throw new Error(lastErr);
}

const BROWSER_CLIP_CATEGORIES = [
  { label: 'two fighters, a duo of video game characters, or multiple people standing together in foreground and background', category: 'group' as const, subjectClass: 'Multi-Character Group', defaultName: 'Multi-Character Duo / Group', depthRatio: 0.68 },
  { label: 'an anime character, manga character, or Japanese cel-shaded anime illustration', category: 'anime' as const, subjectClass: 'Anime Character', defaultName: 'Anime Character Figure', depthRatio: 0.48 },
  { label: 'a video game character, 3D game fighter, CGI hero, or game character render', category: 'game_character' as const, subjectClass: 'Game Character', defaultName: 'Video Game Character', depthRatio: 0.54 },
  { label: 'a real human person, portrait photograph, or full-body photo of a person', category: 'person' as const, subjectClass: 'Real Person', defaultName: 'Human Figure', depthRatio: 0.46 },
  { label: 'a toy, action figure, collectible figurine, lego minifigure, or plush doll', category: 'toy' as const, subjectClass: 'Toy / Figurine', defaultName: 'Collectible Toy Figure', depthRatio: 0.62 },
  { label: 'an animal, pet, wildlife creature, or fantasy monster', category: 'animal' as const, subjectClass: 'Animal / Creature', defaultName: 'Animal / Creature Model', depthRatio: 0.72 },
  { label: 'a weapon, sword, archery bow, firearm, shield, or fantasy prop', category: 'weapon' as const, subjectClass: 'Weapon / Prop', defaultName: '3D Weapon / Prop', depthRatio: 0.28 },
  { label: 'a piece of furniture such as a chair, armchair, sofa, table, or lamp', category: 'furniture' as const, subjectClass: 'Furniture', defaultName: '3D Furniture Piece', depthRatio: 0.78 },
  { label: 'a vehicle, car, motorcycle, robot mech, tank, or spaceship', category: 'vehicle' as const, subjectClass: 'Vehicle / Mech', defaultName: '3D Vehicle / Mech', depthRatio: 0.82 },
  { label: 'a raw material surface, texture swatch, mineral rock, crystal, or wood block', category: 'material' as const, subjectClass: 'Material / Surface', defaultName: 'Sculpted Material Object', depthRatio: 0.55 },
  { label: 'an everyday 3D product, gadget, camera, bottle, sneaker, or sculptural object', category: 'object' as const, subjectClass: '3D Object / Product', defaultName: '3D Product Object', depthRatio: 0.62 },
];

const BROWSER_CLIP_MATERIALS = [
  { label: 'glossy metallic chrome, brushed steel, or armor metal', name: 'Brushed Metal' },
  { label: 'leather jacket, snakeskin leather, or glossy dark vinyl', name: 'Textured Leather' },
  { label: 'matte fabric, cloth clothing, cotton, or denim', name: 'Matte Fabric' },
  { label: 'smooth painted plastic, vinyl toy, or glossy resin', name: 'Painted Plastic' },
  { label: 'natural wood grain, carved hardwood, or bamboo', name: 'Natural Wood' },
  { label: 'human skin, stylized hair, fur, or organic surface', name: 'Organic Skin / Hair' },
  { label: 'stone, marble, ceramic, porcelain, or clay', name: 'Ceramic / Stone' },
  { label: 'translucent glass, crystal, or glowing sci-fi surface', name: 'Glass / Crystal' },
];

/**
 * Smart in-browser recognition:
 * 1. If user saved a free GEMINI_API_KEY in browser Settings, calls Gemini Vision (gemini-3.5-flash-lite) directly via CORS for exact character/scene identification!
 * 2. Otherwise runs BOTH Xenova/clip-vit-base-patch32 AND Depth-Anything-V2 depth-layer segmentation to detect foreground/background subjects and 3D depth structure!
 */
export async function runBrowserClipRecognition(imageDataUrl: string): Promise<ImageRecognitionResult> {
  const geminiKey = getBrowserGeminiKey();
  if (geminiKey) {
    try {
      return await runBrowserGeminiRecognition(imageDataUrl, geminiKey);
    } catch (err) {
      console.warn('[Browser Gemini Vision] Falling back to CLIP + Depth-Anything-V2:', err);
    }
  }

  const classifier = await getBrowserClipPipeline();
  const [catScores, matScores, depthInfo] = await Promise.all([
    classifier(
      imageDataUrl,
      BROWSER_CLIP_CATEGORIES.map((c) => c.label),
    ) as Promise<Array<{ label: string; score: number }>>,
    classifier(
      imageDataUrl,
      BROWSER_CLIP_MATERIALS.map((m) => m.label),
    ) as Promise<Array<{ label: string; score: number }>>,
    runBrowserDepthMap(imageDataUrl).catch(() => null),
  ]);

  const top =
    BROWSER_CLIP_CATEGORIES.find((c) => c.label === catScores?.[0]?.label) ??
    BROWSER_CLIP_CATEGORIES[BROWSER_CLIP_CATEGORIES.length - 1];
  const confidence = Number((catScores?.[0]?.score ?? 0.5).toFixed(3));
  const materials = (matScores ?? [])
    .slice(0, 3)
    .map((m) => BROWSER_CLIP_MATERIALS.find((x) => x.label === m.label)?.name)
    .filter((x): x is string => Boolean(x));

  // Analyze Depth-Anything-V2 field to separate foreground vs background subjects & depth layers!
  const depthLayers: DepthLayerRegion[] = [];
  const detectedSubjects: DetectedSceneSubject[] = [];
  let roomContext = 'Single centered 3D subject analyzed with Depth-Anything-V2.';
  let estimatedDepthRatio = top.depthRatio;
  let fgCountNote = '';

  if (depthInfo) {
    const { depthGrid, width: dw, height: dh } = depthInfo;
    let leftDepthSum = 0, leftCnt = 0;
    let rightDepthSum = 0, rightCnt = 0;
    let fgMinX = dw, fgMaxX = 0, fgMinY = dh, fgMaxY = 0, fgCnt = 0;
    let bgMinX = dw, bgMaxX = 0, bgMinY = dh, bgMaxY = 0, bgCnt = 0;

    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        const d = depthGrid[y * dw + x];
        if (d < 16) continue;
        if (x < dw * 0.48) {
          leftDepthSum += d;
          leftCnt++;
        } else {
          rightDepthSum += d;
          rightCnt++;
        }
        if (d >= 150) {
          if (x < fgMinX) fgMinX = x;
          if (x > fgMaxX) fgMaxX = x;
          if (y < fgMinY) fgMinY = y;
          if (y > fgMaxY) fgMaxY = y;
          fgCnt++;
        } else if (d >= 45 && d < 135) {
          if (x < bgMinX) bgMinX = x;
          if (x > bgMaxX) bgMaxX = x;
          if (y < bgMinY) bgMinY = y;
          if (y > bgMaxY) bgMaxY = y;
          bgCnt++;
        }
      }
    }

    const leftAvg = leftCnt > 0 ? leftDepthSum / leftCnt : 0;
    const rightAvg = rightCnt > 0 ? rightDepthSum / rightCnt : 0;
    const depthSplit = Math.abs(leftAvg - rightAvg);
    const hasTwoDepthPlanes = depthSplit > 26 && fgCnt > dw * dh * 0.04 && bgCnt > dw * dh * 0.04;

    if (fgCnt > 0) {
      depthLayers.push({
        label: 'Foreground Hero Plane',
        bbox: [
          Math.round((fgMinY / dh) * 1000),
          Math.round((fgMinX / dw) * 1000),
          Math.round((fgMaxY / dh) * 1000),
          Math.round((fgMaxX / dw) * 1000),
        ],
        depthBoost: 1.32,
        zOffset: 0.24,
        zone: 'torso',
      });
    }
    if (bgCnt > 0) {
      depthLayers.push({
        label: 'Mid/Rear Depth Plane',
        bbox: [
          Math.round((bgMinY / dh) * 1000),
          Math.round((bgMinX / dw) * 1000),
          Math.round((bgMaxY / dh) * 1000),
          Math.round((bgMaxX / dw) * 1000),
        ],
        depthBoost: 0.92,
        zOffset: -0.22,
        zone: 'frame',
      });
    }

    if (hasTwoDepthPlanes) {
      const fgSide = rightAvg > leftAvg ? 'right' : 'left';
      const bgSide = fgSide === 'right' ? 'left' : 'right';
      estimatedDepthRatio = Math.max(estimatedDepthRatio, 0.72);
      fgCountNote = ` · 2 Depth Planes (${fgSide} foreground / ${bgSide} rear)`;
      roomContext = `Depth-Anything-V2 detected 2 distinct depth planes: foreground subject on ${fgSide} (+Z) and secondary figure/volume behind on ${bgSide} (-Z).`;
      detectedSubjects.push(
        {
          id: 'depth_fg_1',
          name: `Foreground ${top.subjectClass}`,
          role: `Primary foreground subject positioned on the ${fgSide} closest to camera`,
          depthLayer: 'foreground',
          bbox: fgSide === 'right' ? [0, 310, 1000, 990] : [0, 10, 1000, 690],
          xOffset: fgSide === 'right' ? 0.22 : -0.22,
          zOffset: 0.26,
          relativeScale: 1.0,
        },
        {
          id: 'depth_bg_2',
          name: `Background ${top.subjectClass}`,
          role: `Secondary subject recessed behind on the ${bgSide}`,
          depthLayer: 'background',
          bbox: bgSide === 'left' ? [50, 10, 1000, 500] : [50, 500, 1000, 990],
          xOffset: bgSide === 'left' ? -0.26 : 0.26,
          zOffset: -0.28,
          relativeScale: 0.9,
        },
      );
    }
  }

  // Sample real top/mid/bot colors for backHints
  const img = await loadImageElement(imageDataUrl);
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0, 128, 128);
  const px = ctx.getImageData(0, 0, 128, 128).data;
  let tr = 0, tg = 0, tb = 0, tn = 0;
  let mr = 0, mg = 0, mb = 0, mn = 0;
  let br = 0, bg = 0, bb = 0, bn = 0;
  for (let y = 0; y < 128; y++) {
    for (let x = 0; x < 128; x++) {
      const i = (y * 128 + x) * 4;
      if (px[i + 3] < 120) continue;
      if (y < 36) { tr += px[i]; tg += px[i + 1]; tb += px[i + 2]; tn++; }
      else if (y < 86) { mr += px[i]; mg += px[i + 1]; mb += px[i + 2]; mn++; }
      else { br += px[i]; bg += px[i + 1]; bb += px[i + 2]; bn++; }
    }
  }
  const topHex = tn ? rgbToHex(tr / tn, tg / tn, tb / tn) : '#2a2a30';
  const midHex = mn ? rgbToHex(mr / mn, mg / mn, mb / mn) : '#4b5563';
  const botHex = bn ? rgbToHex(br / bn, bg / bn, bb / bn) : '#1f2937';

  return {
    subjectName: detectedSubjects.length >= 2 ? `${top.defaultName} (2 Depth Planes)` : top.defaultName,
    category: detectedSubjects.length >= 2 ? 'group' : top.category,
    subjectClass: `${top.subjectClass}${fgCountNote}`,
    roomContext,
    detectedSubjects: detectedSubjects.length > 0 ? detectedSubjects : undefined,
    recognitionSource: 'local_clip',
    modelUsed: `${LOCAL_CLIP_MODEL} + Depth-Anything-V2`,
    confidence,
    recognizedElements: [
      top.subjectClass,
      ...(detectedSubjects.length >= 2 ? ['2-Subject Depth Split'] : []),
      ...materials.slice(0, 2),
    ],
    foregroundDescription: `Identified by CLIP + Depth-Anything-V2 (${Math.round(confidence * 100)}%) as ${top.subjectClass}. ${roomContext}`,
    anatomyAndStructure: `360° ${top.subjectClass} with ${materials.join(', ').toLowerCase() || 'PBR'} materials and ${depthLayers.length || 1} neural depth layer(s). Add your free Gemini API key in Settings for exact character names.`,
    backViewDescription: `Rear 180° silhouette and continuous outfit/surface matching the front ${top.subjectClass}.`,
    sideProfileDescription: `90° orthographic profile calibrated to depth ratio ${estimatedDepthRatio.toFixed(2)}.`,
    materialPalette: materials.length > 0 ? materials : ['PBR Textured'],
    estimatedDepthRatio,
    hasBusyBackground: true,
    subjectBbox: [40, 40, 960, 960],
    foregroundPolygons: [],
    depthLayers,
    bgHintColors: ['#ffffff'],
    fgHintColors: [topHex, midHex, botHex],
    backHints: {
      hairOrTopColorHex: topHex,
      upperBodyColorHex: midHex,
      lowerBodyColorHex: botHex,
      backDescription: `Rear 180° view of ${top.subjectClass}.`,
    },
  };
}

type GradioFileRef = {
  path: string;
  url: string;
  orig_name: string;
  meta: { _type: 'gradio.FileData' };
};

function normalizeGradioUrl(base: string, prefix: string, raw: string): string {
  const s = raw.trim();
  if (!s) return '';
  if (/^https?:\/\//i.test(s)) return s;
  if (s.startsWith('/gradio_api/file=') || s.startsWith('/file=')) return `${base}${s}`;
  if (s.startsWith('gradio_api/file=') || s.startsWith('file=')) return `${base}/${s}`;
  return `${base}${prefix}/file=${s}`;
}

function extractMediaUrl(base: string, prefix: string, node: unknown, extRe: RegExp, depth = 0): string {
  if (depth > 5 || node == null) return '';
  if (typeof node === 'string') {
    const t = node.trim();
    if (extRe.test(t) && !t.includes('<')) return normalizeGradioUrl(base, prefix, t);
    const m = t.match(/(?:src|href)=["']([^"']+)["']/i);
    if (m?.[1] && extRe.test(m[1])) return normalizeGradioUrl(base, prefix, m[1]);
    return '';
  }
  if (Array.isArray(node)) {
    for (const el of node) {
      const hit = extractMediaUrl(base, prefix, el, extRe, depth + 1);
      if (hit) return hit;
    }
    return '';
  }
  if (typeof node === 'object') {
    const obj = node as Record<string, unknown>;
    if (typeof obj.url === 'string' && obj.url.trim()) return normalizeGradioUrl(base, prefix, obj.url);
    if (typeof obj.path === 'string' && obj.path.trim()) return normalizeGradioUrl(base, prefix, obj.path);
    if ('value' in obj && obj.value != null) {
      const hit = extractMediaUrl(base, prefix, obj.value, extRe, depth + 1);
      if (hit) return hit;
    }
  }
  return '';
}

function extractGlbUrl(base: string, prefix: string, node: unknown): string {
  return extractMediaUrl(base, prefix, node, /\.(glb|gltf)(\?|$)/i, 0);
}

async function runSpaceGradioStep(
  base: string,
  prefix: string,
  fnIndex: number,
  data: unknown[],
  sessionHash: string,
  headers: Record<string, string>,
  label: string,
  onProgress?: (pct: number, stage: string) => void,
): Promise<unknown[]> {
  const jRes = await fetch(`${base}${prefix}/queue/join`, {
    method: 'POST',
    headers: { ...headers, 'Content-Type': 'application/json' },
    body: JSON.stringify({ data, fn_index: fnIndex, session_hash: sessionHash }),
  });
  if (!jRes.ok) throw new Error(`${label} queue join failed (${jRes.status})`);

  const sseRes = await fetch(`${base}${prefix}/queue/data?session_hash=${sessionHash}`, { headers });
  if (!sseRes.ok || !sseRes.body) throw new Error(`${label} stream failed (${sseRes.status})`);

  const reader = sseRes.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed.startsWith('data:')) continue;
      const jsonStr = trimmed.slice(5).trim();
      if (!jsonStr) continue;
      try {
        const ev = JSON.parse(jsonStr) as {
          msg?: string;
          success?: boolean;
          output?: { data?: unknown[]; error?: string };
          progress_data?: Array<{ progress?: number }>;
        };
        if (ev.msg === 'process_starts') {
          onProgress?.(42, `${label} sculpting 3D structure & PBR detail...`);
        } else if (ev.msg === 'progress' && ev.progress_data?.[0]?.progress != null) {
          const p = Math.min(92, Math.round(42 + ev.progress_data[0].progress * 50));
          onProgress?.(p, `${label} diffusing (${p}%)...`);
        } else if (ev.msg === 'process_completed') {
          if (ev.success && Array.isArray(ev.output?.data)) return ev.output.data;
          throw new Error(String(ev.output?.error || `${label} execution failed`).replace(/^'+|'+$/g, ''));
        }
      } catch (err) {
        if (err instanceof SyntaxError) continue;
        throw err;
      }
    }
  }
  throw new Error(`${label} stream ended before completing`);
}

/**
 * Composites a transparent cutout cleanly onto a centered 768×768 white studio square
 * for neural multi-view generators like VAST-AI/MV-Adapter-I2MV-SDXL.
 */
async function prepareWhiteSquareForMultiView(cutoutDataUrl: string, size = 768): Promise<Blob> {
  const img = await loadImageElement(cutoutDataUrl);
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, size, size);
  const pad = Math.round(size * 0.06);
  const avail = size - pad * 2;
  const scale = Math.min(avail / Math.max(1, img.width), avail / Math.max(1, img.height));
  const dw = Math.max(1, Math.round(img.width * scale));
  const dh = Math.max(1, Math.round(img.height * scale));
  ctx.drawImage(img, Math.round((size - dw) / 2), Math.round((size - dh) / 2), dw, dh);
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Failed to encode PNG blob'))), 'image/png');
  });
}

function hexToRgb(hex?: string | null): [number, number, number] | null {
  if (!hex) return null;
  const clean = hex.replace(/^#/, '').trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return null;
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

/**
 * Returns header attempts for Hugging Face ZeroGPU Spaces:
 * if an HF_TOKEN is configured, tries authenticated first and automatically falls back to
 * anonymous public ZeroGPU (separate quota pool!) if the account's free daily quota hit 0s.
 */
function getHfHeaderAttempts(): Array<{ label: string; headers: Record<string, string> }> {
  const tok = getBrowserHfToken();
  if (!tok) return [{ label: 'public', headers: {} }];
  return [
    { label: 'token', headers: { Authorization: `Bearer ${tok}` } },
    { label: 'public', headers: {} },
  ];
}

async function runSingleMvAdapterCall(
  cutoutDataUrl: string,
  angles: Array<'back' | 'left' | 'right'>,
  mvPrompt: string,
  seed: number,
): Promise<Partial<Record<'back' | 'left' | 'right', string>>> {
  const base = 'https://vast-ai-mv-adapter-i2mv-sdxl.hf.space';
  const squareBlob = await prepareWhiteSquareForMultiView(cutoutDataUrl, 768);
  let lastErr: unknown = new Error('MV-Adapter failed');

  for (const attempt of getHfHeaderAttempts()) {
    const { headers } = attempt;
    try {
      const cfg = (await fetch(`${base}/config`, { headers }).then((r) => r.json())) as {
        api_prefix?: string;
      };
      const prefix = cfg.api_prefix || '/gradio_api';

      const form = new FormData();
      form.append('files', squareBlob, 'front.png');
      const upRes = await fetch(`${base}${prefix}/upload`, { method: 'POST', headers, body: form });
      if (!upRes.ok) throw new Error(`MV-Adapter upload failed (${upRes.status})`);
      const paths = (await upRes.json()) as string[];
      const remotePath = paths?.[0];
      if (!remotePath) throw new Error('MV-Adapter upload returned empty path');

      const fileRef: GradioFileRef = {
        path: remotePath,
        url: `${base}${prefix}/file=${remotePath}`,
        orig_name: 'front.png',
        meta: { _type: 'gradio.FileData' },
      };

      const postRes = await fetch(`${base}${prefix}/call/infer`, {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          data: [
            mvPrompt || 'high quality 3D character turnaround studio render, crisp clean lighting',
            fileRef,
            true,
            Number.isFinite(seed) ? seed : 42,
            false,
            3.0,
            28,
            1.0,
            'watermark, ugly, deformed, noisy, blurry, low contrast, split body, extra limbs, distorted face, smoke, fog, mist, red glow, red stripes, neon, fused bodies',
          ],
        }),
      });
      if (!postRes.ok) throw new Error(`MV-Adapter queue failed (${postRes.status})`);
      const { event_id } = (await postRes.json()) as { event_id?: string };
      if (!event_id) throw new Error('MV-Adapter returned no event_id');

      const sseRes = await fetch(`${base}${prefix}/call/infer/${event_id}`, { headers });
      if (!sseRes.ok) throw new Error(`MV-Adapter stream failed (${sseRes.status})`);
      const sseText = await sseRes.text();
      let resultData: unknown = null;
      let lastEvent = '';
      for (const line of sseText.split(/\r?\n/)) {
        if (line.startsWith('event:')) {
          lastEvent = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          const payload = line.slice(5).trim();
          if (lastEvent === 'complete') {
            resultData = JSON.parse(payload);
            break;
          }
          if (lastEvent === 'error') {
            throw new Error(`MV-Adapter GPU quota/error (${attempt.label}): ${payload.slice(0, 180)}`);
          }
        }
      }

      const gallery = Array.isArray(resultData) && Array.isArray(resultData[0]) ? resultData[0] : null;
      if (!gallery || gallery.length < 5) {
        throw new Error('MV-Adapter returned incomplete multi-view gallery');
      }

      // MV-Adapter-I2MV-SDXL 6-view azimuth layout: [0=0° Front, 1=45°, 2=90° Left, 3=180° Back, 4=270° Right, 5=315°]
      const viewIndex: Record<'back' | 'left' | 'right', number> = {
        left: 2,
        back: 3,
        right: 4,
      };

      const views: Partial<Record<'back' | 'left' | 'right', string>> = {};
      for (const angle of angles) {
        const item = gallery[viewIndex[angle]] as { image?: { url?: string; path?: string } } | undefined;
        const rawUrl = item?.image?.url || (item?.image?.path ? `${base}${prefix}/file=${item.image.path}` : '');
        if (!rawUrl) continue;
        const imgBlob = await fetch(rawUrl, { headers }).then((r) => r.blob());
        const objUrl = URL.createObjectURL(imgBlob);
        try {
          const vImg = await loadImageElement(objUrl);
          const tc = document.createElement('canvas');
          tc.width = vImg.width;
          tc.height = vImg.height;
          const tctx = tc.getContext('2d', { willReadFrequently: true })!;
          tctx.drawImage(vImg, 0, 0);
          const idata = tctx.getImageData(0, 0, vImg.width, vImg.height);
          stripWhiteStudioBg(idata.data, vImg.width, vImg.height, 18);
          tctx.putImageData(idata, 0, 0);
          views[angle] = tc.toDataURL('image/png');
        } finally {
          URL.revokeObjectURL(objUrl);
        }
      }

      if (Object.keys(views).length > 0) return views;
      throw new Error('MV-Adapter returned no usable turnaround images');
    } catch (err) {
      lastErr = err;
    }
  }

  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

async function compositeSideBySideCutouts(urls: string[], size = 768): Promise<string> {
  const imgs = await Promise.all(urls.map((u) => loadImageElement(u)));
  const cv = document.createElement('canvas');
  cv.width = size;
  cv.height = size;
  const ctx = cv.getContext('2d')!;
  const n = imgs.length;
  const slotW = Math.floor((size - 32) / n);
  const slotH = size - 48;
  imgs.forEach((im, i) => {
    const scale = Math.min(slotW / Math.max(1, im.width), slotH / Math.max(1, im.height));
    const dw = Math.round(im.width * scale);
    const dh = Math.round(im.height * scale);
    const x = 16 + i * slotW + Math.round((slotW - dw) / 2);
    const y = Math.round((size - dh) / 2);
    ctx.drawImage(im, x, y, dw, dh);
  });
  return cv.toDataURL('image/png');
}

/**
 * Desaturates red/orange poster edge spill on foreground cutouts before sending to MV-Adapter
 * so MV-Adapter does not amplify edge tint into red stripes.
 */
async function desaturateRedEdgeSpill(cutoutDataUrl: string): Promise<string> {
  const img = await loadImageElement(cutoutDataUrl);
  const cv = document.createElement('canvas');
  cv.width = img.width;
  cv.height = img.height;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  const idata = ctx.getImageData(0, 0, cv.width, cv.height);
  const d = idata.data;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] > 20 && d[i] > d[i + 1] + 24 && d[i] > d[i + 2] + 24) {
      const avg = Math.round((d[i] + d[i + 1] + d[i + 2]) / 3);
      d[i] = d[i + 1] = d[i + 2] = avg;
    }
  }
  ctx.putImageData(idata, 0, 0);
  return cv.toDataURL('image/png');
}

/**
 * Generates high-resolution 768×768 coherent 360° turnaround views (Back 180°, Left 90°, Right -90°)
 * using VAST-AI/MV-Adapter-I2MV-SDXL (from the creators of Tripo3D — 100% free Hugging Face GPU, CORS-enabled!).
 * Preserves overlapping multi-character compositions cleanly without slicing shoulders, and strips red edge spill.
 */
export async function runBrowserMvAdapterMultiView(
  cutoutDataUrl: string,
  angles: Array<'back' | 'left' | 'right'>,
  recognition?: ImageRecognitionResult | null,
  userPrompt = '',
  seed = 42,
  preIsolatedSubjects?: Array<{ subj: DetectedSceneSubject; cutoutUrl: string }>,
): Promise<{
  views: Partial<Record<'back' | 'left' | 'right', string>>;
  source: 'ai_synthesized';
  modelUsed: string;
}> {
  const cleanFront = await desaturateRedEdgeSpill(cutoutDataUrl);
  const subjects = recognition?.detectedSubjects ?? [];

  // Meshy-style multi-character flow: isolate each character first, generate 4 views per character independently,
  // and composite side-by-side cleanly so characters never collide in Back 180° or collapse in Right -90°.
  if (subjects.length >= 2 || (preIsolatedSubjects?.length ?? 0) >= 2) {
    const isolated =
      (preIsolatedSubjects?.length ?? 0) >= 2
        ? preIsolatedSubjects!
        : await isolateBrowserSubjects(cleanFront, subjects);
    if (isolated.length >= 2) {
      const perCharViews: Array<Partial<Record<'back' | 'left' | 'right', string>>> = [];
      for (const item of isolated) {
        const charPrompt = [
          `single character ${item.subj.name}`,
          item.subj.role,
          (recognition?.materialPalette ?? []).slice(0, 4).join(', '),
          userPrompt.trim(),
          '3d character turnaround, clean white studio background, high quality',
        ]
          .filter((s) => typeof s === 'string' && s.trim().length > 0)
          .join(', ')
          .slice(0, 340);
        const charRes = await runSingleMvAdapterCall(item.cutoutUrl, angles, charPrompt, seed);
        perCharViews.push(charRes);
      }

      const views: Partial<Record<'back' | 'left' | 'right', string>> = {};
      for (const ang of angles) {
        const imgs = perCharViews.map((v) => v[ang]).filter((u): u is string => Boolean(u));
        if (imgs.length === isolated.length) {
          views[ang] = await compositeSideBySideCutouts(imgs, 768);
        } else if (imgs.length > 0) {
          views[ang] = imgs[0];
        }
      }
      if (Object.keys(views).length > 0) {
        return {
          views,
          source: 'ai_synthesized',
          modelUsed: 'MV-Adapter SDXL (768px Per-Character Isolated)',
        };
      }
    }
  }

  const mvPrompt = [
    recognition?.subjectName,
    recognition?.subjectClass,
    (recognition?.materialPalette ?? []).slice(0, 4).join(', '),
    recognition?.backViewDescription,
    userPrompt.trim(),
    'consistent 3D character turnaround, matching outfits and pose, crisp neutral studio lighting, high quality',
  ]
    .filter((s) => typeof s === 'string' && s.trim().length > 0)
    .join(', ')
    .slice(0, 340);

  const views = await runSingleMvAdapterCall(cleanFront, angles, mvPrompt, seed);
  return {
    views,
    source: 'ai_synthesized',
    modelUsed: 'MV-Adapter SDXL (768px Free GPU)',
  };
}

/**
 * Generates REAL AI multi-view turnaround images (Back 180°, Left 90°, Right -90°)
 * using TencentARC/InstantMesh (Zero123++ 6-view diffusion on free Hugging Face GPU)!
 * Slices the 2×3 multi-view grid into complete, full-body transparent cutouts.
 */
export async function runBrowserZero123MultiView(
  cutoutDataUrl: string,
  angles: Array<'back' | 'left' | 'right'>,
  seed = 42,
): Promise<{
  views: Partial<Record<'back' | 'left' | 'right', string>>;
  source: 'ai_synthesized';
  modelUsed: string;
}> {
  const base = 'https://tencentarc-instantmesh.hf.space';
  const hfToken = getBrowserHfToken();
  const headers: Record<string, string> = hfToken ? { Authorization: `Bearer ${hfToken}` } : {};

  const cfg = (await fetch(`${base}/config`, { headers }).then((r) => r.json())) as {
    api_prefix?: string;
    dependencies?: Array<{ id?: number; api_name?: string }>;
  };
  const prefix = cfg.api_prefix || '';
  const deps = cfg.dependencies ?? [];
  const findFn = (name: string) => {
    const d = deps.find((x) => x.api_name === name || x.api_name === `/${name}`);
    return typeof d?.id === 'number' ? d.id : null;
  };
  const prepFn = findFn('preprocess');
  const mvsFn = findFn('generate_mvs');
  if (mvsFn == null) throw new Error('InstantMesh generate_mvs unavailable');

  // Upload clean cutout onto white square backdrop for Zero123++
  const blob = await dataUrlToBlob(cutoutDataUrl);
  const form = new FormData();
  form.append('files', blob, 'front.png');
  const upRes = await fetch(`${base}${prefix}/upload`, { method: 'POST', headers, body: form });
  if (!upRes.ok) throw new Error(`Zero123++ upload failed (${upRes.status})`);
  const paths = (await upRes.json()) as string[];
  const remotePath = paths?.[0];
  if (!remotePath) throw new Error('Zero123++ upload returned empty path');
  const fileRef: GradioFileRef = {
    path: remotePath,
    url: `${base}${prefix}/file=${remotePath}`,
    orig_name: 'front.png',
    meta: { _type: 'gradio.FileData' },
  };

  const sessionHash = `f3d_z123_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  let processedRef: unknown = fileRef;
  if (prepFn != null) {
    try {
      const pOut = await runSpaceGradioStep(base, prefix, prepFn, [fileRef, true], sessionHash, headers, 'Zero123++ Prep');
      if (pOut[0]) {
        const raw = pOut[0];
        processedRef =
          raw && typeof raw === 'object' && 'value' in (raw as Record<string, unknown>)
            ? (raw as Record<string, unknown>).value
            : raw;
      }
    } catch {
      processedRef = fileRef;
    }
  }

  const mvsOut = await runSpaceGradioStep(
    base,
    prefix,
    mvsFn,
    [processedRef, 50, Number.isFinite(seed) ? seed : 42],
    sessionHash,
    headers,
    'Zero123++ 6-View AI',
  );
  const gridUrl = extractMediaUrl(base, prefix, mvsOut[1] ?? mvsOut, /\.(png|jpg|jpeg|webp)(\?|$)/i);
  if (!gridUrl) throw new Error('Zero123++ returned no multi-view grid');

  const gridBlob = await fetch(gridUrl, { headers }).then((r) => r.blob());
  const gridObjUrl = URL.createObjectURL(gridBlob);
  try {
    const gridImg = await loadImageElement(gridObjUrl);
    // Auto-detect grid layout: InstantMesh outputs 3 cols × 2 rows (landscape 960×640);
    // standard Zero123++ outputs 2 cols × 3 rows (portrait 640×960).
    const isLandscapeGrid = gridImg.width > gridImg.height;
    const cols = isLandscapeGrid ? 3 : 2;
    const rows = isLandscapeGrid ? 2 : 3;
    const tileW = Math.floor(gridImg.width / cols);
    const tileH = Math.floor(gridImg.height / rows);
    if (tileW < 64 || tileH < 64) throw new Error('Invalid Zero123++ grid dimensions');

    // Row-major azimuths: 0=+30°, 1=+90°(Right), 2=+150°, 3=+210°(Back), 4=+270°(Left), 5=+330°
    const tileIndex: Record<'back' | 'left' | 'right', number> = {
      right: 1,
      back: 3,
      left: 4,
    };

    const views: Partial<Record<'back' | 'left' | 'right', string>> = {};
    for (const angle of angles) {
      const idx = tileIndex[angle];
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const tc = document.createElement('canvas');
      tc.width = tileW;
      tc.height = tileH;
      const tctx = tc.getContext('2d', { willReadFrequently: true })!;
      tctx.drawImage(gridImg, col * tileW, row * tileH, tileW, tileH, 0, 0, tileW, tileH);
      const idata = tctx.getImageData(0, 0, tileW, tileH);
      stripWhiteStudioBg(idata.data, tileW, tileH);
      tctx.putImageData(idata, 0, 0);
      views[angle] = tc.toDataURL('image/png');
    }

    return { views, source: 'ai_synthesized', modelUsed: 'Zero123++ (Free GPU)' };
  } finally {
    URL.revokeObjectURL(gridObjUrl);
  }
}

/**
 * Generates HD (768×768) Depth-Anything-V2 3D RGB-D projected Back 180°, Left 90°, and Right -90° cutouts
 * directly in-browser using real neural depth estimation, Z-buffered 3D rotation, volumetric back-shell extrusion,
 * bilateral gap filling, and humanoid rear hair/clothing continuity (no squished pillars or face-on-back!).
 */
export async function synthesizeBrowserTurnaroundCutouts(
  cutoutDataUrl: string,
  angles: Array<'back' | 'left' | 'right'>,
  depthRatio = 0.56,
  recognition?: ImageRecognitionResult | null,
): Promise<Partial<Record<'back' | 'left' | 'right', string>>> {
  const img = await loadImageElement(cutoutDataUrl);
  const maxEdge = 768;
  const scale = Math.min(1, maxEdge / Math.max(1, img.width, img.height));
  const w = Math.max(128, Math.round(img.width * scale));
  const h = Math.max(128, Math.round(img.height * scale));

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = w;
  srcCanvas.height = h;
  const sctx = srcCanvas.getContext('2d', { willReadFrequently: true })!;
  sctx.drawImage(img, 0, 0, w, h);
  const imgData = sctx.getImageData(0, 0, w, h);
  const src = imgData.data;

  // Guard: if caller passed a white-backdrop image by mistake, strip white border first
  let transparentPx = 0;
  for (let i = 3; i < src.length; i += 24) {
    if (src[i] < 200) transparentPx++;
  }
  if (transparentPx < (w * h) / 400) {
    stripWhiteStudioBg(src, w, h);
  }

  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (src[(y * w + x) * 4 + 3] >= 100) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) {
    minX = 0; maxX = w - 1; minY = 0; maxY = h - 1;
  }
  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;

  // Run REAL neural Depth-Anything-V2 depth analysis in-browser for accurate 3D depth separation!
  const depthField = new Float32Array(w * h);
  try {
    const dOut = await runBrowserDepthMap(cutoutDataUrl);
    for (let y = 0; y < h; y++) {
      const dy = Math.min(dOut.height - 1, Math.floor((y / h) * dOut.height));
      for (let x = 0; x < w; x++) {
        const dx = Math.min(dOut.width - 1, Math.floor((x / w) * dOut.width));
        depthField[y * w + x] = dOut.depthGrid[dy * dOut.width + dx] / 255;
      }
    }
  } catch {
    // Graceful distance-transform + luminance depth fallback if ONNX depth is unavailable
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const idx = y * w + x;
        if (src[idx * 4 + 3] < 80) continue;
        const nx = (x - cx) / (bw * 0.5);
        const ny = (y - cy) / (bh * 0.5);
        const lum = (src[idx * 4] * 0.299 + src[idx * 4 + 1] * 0.587 + src[idx * 4 + 2] * 0.114) / 255;
        depthField[idx] = Math.max(0.08, Math.min(1, 0.72 * Math.sqrt(Math.max(0, 1 - nx * nx * 0.65 - ny * ny * 0.35)) + 0.28 * lum));
      }
    }
  }

  // Compute smooth horizontal silhouette distance (interior thickness per pixel for rounded 3D volume)
  const edgeThick = new Float32Array(w * h);
  for (let y = minY; y <= maxY; y++) {
    let runStart = -1;
    for (let x = minX; x <= maxX + 1; x++) {
      const fg = x <= maxX && src[(y * w + x) * 4 + 3] >= 90;
      if (fg && runStart < 0) runStart = x;
      else if (!fg && runStart >= 0) {
        const span = Math.max(1, x - runStart);
        const half = span * 0.5;
        for (let xx = runStart; xx < x; xx++) {
          const t = (xx - runStart - half) / Math.max(1, half);
          edgeThick[y * w + xx] = Math.sqrt(Math.max(0.05, 1 - t * t)) * Math.min(1, span / (bw * 0.45));
        }
        runStart = -1;
      }
    }
  }

  // Detect humanoid category + sample natural rear hair/crown color from top 10% foreground pixels
  const isHumanoid = !recognition || ['person', 'anime', 'game_character', 'group', 'toy'].includes(recognition.category);
  let hairR = 32, hairG = 30, hairB = 34;
  const hintHair = hexToRgb(recognition?.backHints?.hairOrTopColorHex);
  if (hintHair) {
    [hairR, hairG, hairB] = hintHair;
  } else {
    let sr = 0, sg = 0, sb = 0, sn = 0;
    const hairMaxY = minY + Math.round(bh * 0.12);
    for (let y = minY; y <= hairMaxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const p = (y * w + x) * 4;
        if (src[p + 3] < 160) continue;
        const luma = 0.299 * src[p] + 0.587 * src[p + 1] + 0.114 * src[p + 2];
        if (luma < 125) {
          sr += src[p]; sg += src[p + 1]; sb += src[p + 2]; sn++;
        }
      }
    }
    if (sn > 20) {
      hairR = Math.round(sr / sn);
      hairG = Math.round(sg / sn);
      hairB = Math.round(sb / sn);
    }
  }

  // Helper: derive rear-facing RGB for a foreground pixel (removes front face skin on head -> hair crown)
  const getRearColor = (x: number, y: number): [number, number, number] => {
    const p = (y * w + x) * 4;
    let r = src[p], g = src[p + 1], b = src[p + 2];
    const relY = (y - minY) / bh;
    const d = depthField[y * w + x];

    if (isHumanoid && relY >= 0.02 && relY <= 0.26) {
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      // Detect illuminated front facial pixels (both colored skin and desaturated grayscale portraits)
      const isFaceRegion = luma > 78 && (r >= g * 0.9 && g >= b * 0.82 && maxC - minC < 95);
      if (isFaceRegion) {
        const strand = 0.86 + 0.22 * Math.sin(x * 0.45 + y * 0.08) * Math.cos(y * 0.12);
        const shade = (0.72 + 0.34 * d) * strand;
        // Blend smoothly at lower neck boundary (relY 0.20..0.26)
        const neckBlend = relY > 0.2 ? Math.min(1, (relY - 0.2) / 0.06) : 0;
        const hr = Math.min(255, Math.round(hairR * shade));
        const hg = Math.min(255, Math.round(hairG * shade));
        const hb = Math.min(255, Math.round(hairB * shade));
        r = Math.round(hr * (1 - neckBlend) + r * 0.72 * neckBlend);
        g = Math.round(hg * (1 - neckBlend) + g * 0.72 * neckBlend);
        b = Math.round(hb * (1 - neckBlend) + b * 0.72 * neckBlend);
        return [r, g, b];
      }
    }
    const ao = 0.76 + 0.26 * d;
    return [
      Math.min(255, Math.round(r * ao)),
      Math.min(255, Math.round(g * ao)),
      Math.min(255, Math.round(b * ao)),
    ];
  };

  // Helper: smooth 2-pass hole-filling inside projected 3D RGB-D surface so zero pinholes remain
  const fillProjectedGaps = (out: Uint8ClampedArray, zBuf: Float32Array) => {
    for (let pass = 0; pass < 2; pass++) {
      const copy = new Uint8ClampedArray(out);
      const zCopy = new Float32Array(zBuf);
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const idx = y * w + x;
          if (copy[idx * 4 + 3] >= 180) continue;
          let sumR = 0, sumG = 0, sumB = 0, sumZ = 0, cnt = 0;
          let hasL = false, hasR = false, hasU = false, hasD = false;
          for (let dy = -2; dy <= 2; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= h) continue;
            for (let dx = -2; dx <= 2; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= w) continue;
              const ni = yy * w + xx;
              if (copy[ni * 4 + 3] >= 180) {
                sumR += copy[ni * 4];
                sumG += copy[ni * 4 + 1];
                sumB += copy[ni * 4 + 2];
                sumZ += zCopy[ni];
                cnt++;
                if (dx < 0) hasL = true;
                if (dx > 0) hasR = true;
                if (dy < 0) hasU = true;
                if (dy > 0) hasD = true;
              }
            }
          }
          // Only bridge true interior gaps bounded on opposing sides (never bloat outer silhouette!)
          if (cnt >= 3 && ((hasL && hasR) || (hasU && hasD))) {
            out[idx * 4] = Math.round(sumR / cnt);
            out[idx * 4 + 1] = Math.round(sumG / cnt);
            out[idx * 4 + 2] = Math.round(sumB / cnt);
            out[idx * 4 + 3] = 255;
            zBuf[idx] = sumZ / cnt;
          }
        }
      }
    }
  };

  const outUrls: Partial<Record<'back' | 'left' | 'right', string>> = {};
  const depthScalePx = Math.max(bw, bh) * Math.max(0.32, Math.min(0.68, depthRatio * 0.85));

  // 1. HD Depth-Guided Back 180° (mirrored horizontal layout + rear hair/clothing continuity + depth AO)
  if (angles.includes('back')) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const mx = maxX - (x - minX);
        const si = (y * w + mx) * 4;
        const a = src[si + 3];
        if (a < 10) continue;
        const [r, g, b] = getRearColor(mx, y);
        const di = (y * w + x) * 4;
        out[di] = r;
        out[di + 1] = g;
        out[di + 2] = b;
        out[di + 3] = a;
      }
    }
    outUrls.back = rgbaToPngDataUrl(out, w, h);
  }

  // 2. HD True 3D Depth-Anything-V2 Z-Buffered Rotation for Left 90° and Right -90°
  for (const sideAngle of (['left', 'right'] as const).filter((a) => angles.includes(a))) {
    const out = new Uint8ClampedArray(w * h * 4);
    const zBuf = new Float32Array(w * h).fill(-1e9);

    // Rotate 54° around Y axis using true neural Depth-Anything-V2 depth planes + volumetric rear extrusion
    // (shows accurate depth separation between foreground & background characters without squished stripe artifacts!)
    const yaw = sideAngle === 'left' ? -0.92 : 0.92;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const focal = Math.max(w, h) * 2.4;

    const splat = (px: number, py: number, pz: number, r: number, g: number, b: number, a: number) => {
      const ix = Math.round(px);
      const iy = Math.round(py);
      for (let oy = 0; oy <= 1; oy++) {
        const yy = iy + oy;
        if (yy < 0 || yy >= h) continue;
        for (let ox = 0; ox <= 1; ox++) {
          const xx = ix + ox;
          if (xx < 0 || xx >= w) continue;
          const di = yy * w + xx;
          if (pz > zBuf[di]) {
            zBuf[di] = pz;
            out[di * 4] = r;
            out[di * 4 + 1] = g;
            out[di * 4 + 2] = b;
            out[di * 4 + 3] = a;
          }
        }
      }
    };

    for (let y = minY; y <= maxY; y++) {
      const dy = y - cy;
      for (let x = minX; x <= maxX; x++) {
        const idx = y * w + x;
        const a = src[idx * 4 + 3];
        if (a < 80) continue;

        const dx = x - cx;
        const d = depthField[idx];
        const thick = edgeThick[idx] * depthScalePx * 0.42;
        const zCenter = (d - 0.48) * depthScalePx;

        // Front neural surface + side rim extrusion slices + rear volumetric shell
        const fr = src[idx * 4], fg = src[idx * 4 + 1], fb = src[idx * 4 + 2];
        const [br, bg, bb] = getRearColor(x, y);

        const slices = 16;
        for (let s = 0; s < slices; s++) {
          const frac = s / (slices - 1); // 0 = front, 1 = back
          const z = zCenter + (0.5 - frac) * thick;
          const rx = dx * cosY + z * sinY;
          const rz = -dx * sinY + z * cosY;
          const persp = focal / Math.max(focal * 0.5, focal - rz);
          const projX = cx + rx * persp;
          const projY = cy + dy * persp;

          const shade = 0.84 + 0.18 * (1 - frac * 0.55);
          const rr = Math.min(255, Math.round((fr * (1 - frac) + br * frac) * shade));
          const rg = Math.min(255, Math.round((fg * (1 - frac) + bg * frac) * shade));
          const rb = Math.min(255, Math.round((fb * (1 - frac) + bb * frac) * shade));
          splat(projX, projY, rz, rr, rg, rb, a);
        }
      }
    }

    fillProjectedGaps(out, zBuf);
    outUrls[sideAngle] = rgbaToPngDataUrl(out, w, h);
  }

  return outUrls;
}

/**
 * Normal-aware color projection (from Forma3D Studio HTML):
 * Projects front cutout colors onto front-facing normals only (smoothstep -0.10..+0.35),
 * and synthesizes clean non-skin hair/garment tones for the sides & back so eyes/mouth/hands never bleed onto the rear.
 */
export async function projectCutoutColorsOntoGlb(
  glbArrayBuffer: ArrayBuffer,
  cutoutDataUrl: string,
  options: { yawDeg?: number; flipX?: boolean } = {},
): Promise<ArrayBuffer> {
  const yawDeg = options.yawDeg ?? 0;
  const flipX = options.flipX ?? false;

  const img = await loadImageElement(cutoutDataUrl);
  const targetSize = 518;
  const cnv = document.createElement('canvas');
  cnv.width = targetSize;
  cnv.height = targetSize;
  const cctx = cnv.getContext('2d', { willReadFrequently: true })!;
  cctx.drawImage(img, 0, 0, targetSize, targetSize);
  const rawPx = cctx.getImageData(0, 0, targetSize, targetSize).data;

  // Tightly normalize cutout inside 518x518 with 1.15x padding
  let xMin = targetSize, yMin = targetSize, xMax = 0, yMax = 0, found = false;
  for (let y = 0; y < targetSize; y++) {
    for (let x = 0; x < targetSize; x++) {
      if (rawPx[(y * targetSize + x) * 4 + 3] >= 180) {
        if (x < xMin) xMin = x;
        if (x > xMax) xMax = x;
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
        found = true;
      }
    }
  }
  const normCanvas = document.createElement('canvas');
  normCanvas.width = targetSize;
  normCanvas.height = targetSize;
  const nctx = normCanvas.getContext('2d', { willReadFrequently: true })!;
  let bounds = { xMin: 0, yMin: 0, xMax: targetSize - 1, yMax: targetSize - 1 };
  if (found && xMax > xMin && yMax > yMin) {
    const objW = xMax - xMin;
    const objH = yMax - yMin;
    const side = Math.max(objW, objH) * 1.15;
    const scale = targetSize / side;
    const drawW = objW * scale;
    const drawH = objH * scale;
    const dx = (targetSize - drawW) / 2;
    const dy = (targetSize - drawH) / 2;
    nctx.drawImage(cnv, xMin, yMin, objW, objH, dx, dy, drawW, drawH);
    bounds = {
      xMin: Math.max(0, Math.floor(dx)),
      yMin: Math.max(0, Math.floor(dy)),
      xMax: Math.min(targetSize - 1, Math.ceil(dx + drawW)),
      yMax: Math.min(targetSize - 1, Math.ceil(dy + drawH)),
    };
  } else {
    nctx.drawImage(cnv, 0, 0);
  }

  const pixels = nctx.getImageData(0, 0, targetSize, targetSize).data;
  const W = targetSize;
  const H = targetSize;

  const loader = new GLTFLoader();
  const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
    loader.parse(glbArrayBuffer, '', resolve as (g: unknown) => void, reject);
  });
  gltf.scene.updateMatrixWorld(true);

  const yawRad = (yawDeg * Math.PI) / 180;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);

  let minRx = Infinity, maxRx = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  const tmpPos = new THREE.Vector3();

  gltf.scene.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !obj.geometry?.attributes?.position) return;
    const posAttr = obj.geometry.attributes.position;
    for (let i = 0; i < posAttr.count; i++) {
      tmpPos.fromBufferAttribute(posAttr, i).applyMatrix4(obj.matrixWorld);
      const rx = tmpPos.x * cosY - tmpPos.z * sinY;
      if (rx < minRx) minRx = rx;
      if (rx > maxRx) maxRx = rx;
      if (tmpPos.y < minY) minY = tmpPos.y;
      if (tmpPos.y > maxY) maxY = tmpPos.y;
    }
  });

  const spanRx = maxRx - minRx;
  const spanY = maxY - minY;
  if (!isFinite(spanRx) || spanRx === 0 || spanY === 0) return glbArrayBuffer;

  const rawRowBack: Array<[number, number, number]> = new Array(H);
  let fallbackTone: [number, number, number] = [55, 55, 65];
  for (let y = 0; y < H; y++) {
    let sumR = 0, sumG = 0, sumB = 0, sumW = 0;
    let allR = 0, allG = 0, allB = 0, allCount = 0;
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      if (pixels[idx + 3] < 200) continue;
      const r = pixels[idx], g = pixels[idx + 1], b = pixels[idx + 2];
      allR += r; allG += g; allB += b; allCount++;
      const isSkin = r > 105 && g > 65 && b > 45 && r - b > 22 && r >= g;
      const weight = isSkin ? 0.08 : 1.0;
      sumR += r * weight;
      sumG += g * weight;
      sumB += b * weight;
      sumW += weight;
    }
    if (sumW > 0.5) {
      fallbackTone = [sumR / sumW, sumG / sumW, sumB / sumW];
      rawRowBack[y] = fallbackTone;
    } else if (allCount > 0) {
      fallbackTone = [allR / allCount, allG / allCount, allB / allCount];
      rawRowBack[y] = fallbackTone;
    } else {
      rawRowBack[y] = fallbackTone;
    }
  }

  const rowBackRGB: Array<[number, number, number]> = new Array(H);
  for (let y = 0; y < H; y++) {
    let sr = 0, sg = 0, sb = 0, c = 0;
    for (let dy = -5; dy <= 5; dy++) {
      const ny = Math.max(0, Math.min(H - 1, y + dy));
      sr += rawRowBack[ny][0];
      sg += rawRowBack[ny][1];
      sb += rawRowBack[ny][2];
      c++;
    }
    rowBackRGB[y] = [sr / c, sg / c, sb / c];
  }

  const sampleNearestOpaqueRGB = (px: number, py: number): [number, number, number] => {
    const cx = Math.max(0, Math.min(W - 1, px));
    const cy = Math.max(0, Math.min(H - 1, py));
    const idx0 = (cy * W + cx) * 4;
    if (pixels[idx0 + 3] >= 180) {
      return [pixels[idx0], pixels[idx0 + 1], pixels[idx0 + 2]];
    }
    for (let r = 1; r <= 18; r++) {
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          if (Math.abs(dx) !== r && Math.abs(dy) !== r) continue;
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
          const idx = (ny * W + nx) * 4;
          if (pixels[idx + 3] >= 180) {
            return [pixels[idx], pixels[idx + 1], pixels[idx + 2]];
          }
        }
      }
    }
    return rowBackRGB[cy];
  };

  const bWidth = Math.max(1, bounds.xMax - bounds.xMin);
  const bHeight = Math.max(1, bounds.yMax - bounds.yMin);
  const tmpNorm = new THREE.Vector3();
  const frontColor = new THREE.Color();
  const backColor = new THREE.Color();

  gltf.scene.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !obj.geometry?.attributes?.position) return;
    const geo = obj.geometry;
    const posAttr = geo.attributes.position;
    if (!geo.attributes.normal) geo.computeVertexNormals();
    const normAttr = geo.attributes.normal;

    const colors = new Float32Array(posAttr.count * 3);
    for (let i = 0; i < posAttr.count; i++) {
      tmpPos.fromBufferAttribute(posAttr, i).applyMatrix4(obj.matrixWorld);
      tmpNorm.fromBufferAttribute(normAttr, i).transformDirection(obj.matrixWorld).normalize();

      const rx = tmpPos.x * cosY - tmpPos.z * sinY;
      const rnz = tmpNorm.x * sinY + tmpNorm.z * cosY;

      let u = (rx - minRx) / spanRx;
      if (flipX) u = 1.0 - u;
      const v = 1.0 - (tmpPos.y - minY) / spanY;

      const px = Math.round(bounds.xMin + u * bWidth);
      const py = Math.max(0, Math.min(H - 1, Math.round(bounds.yMin + v * bHeight)));

      const [fr, fg, fb] = sampleNearestOpaqueRGB(px, py);
      const [br, bg, bb] = rowBackRGB[py];

      frontColor.setRGB(fr / 255, fg / 255, fb / 255, THREE.SRGBColorSpace);
      backColor.setRGB(br / 255, bg / 255, bb / 255, THREE.SRGBColorSpace).multiplyScalar(0.86);

      const frontWeight = THREE.MathUtils.smoothstep(rnz, -0.10, 0.35);
      backColor.lerp(frontColor, frontWeight);

      colors[i * 3] = backColor.r;
      colors[i * 3 + 1] = backColor.g;
      colors[i * 3 + 2] = backColor.b;
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    obj.material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.65,
      metalness: 0.05,
    });
  });

  const exporter = new GLTFExporter();
  return new Promise<ArrayBuffer>((resolve, reject) => {
    exporter.parse(
      gltf.scene,
      (result) => resolve(result as ArrayBuffer),
      (err) => reject(err),
      { binary: true },
    );
  });
}

/**
 * Direct-from-browser FREE Hugging Face GPU 3D Diffusion:
 * 0. Connected Google Colab / Kaggle GPU Worker
 * 1. Tencent Hunyuan3D-2mini-Turbo (Fast Native PBR)
 * 2. Microsoft TRELLIS Native PBR (1024-1536px UV PBR .GLB)
 * 3. VAST-AI TripoSG + PBR (open-source Tripo3D foundation model)
 * 4. Tencent Hunyuan3D-2.1 & Hunyuan3D-2 (/generation_all PBR -> lightweight /shape_generation + Normal-Aware Color Projection)
 */
export async function runBrowserFreeHf3D(params: {
  frontDataUrl: string;
  backDataUrl?: string;
  leftDataUrl?: string;
  rightDataUrl?: string;
  qualityTier: QualityTier;
  seed: number;
  onProgress?: (pct: number, stage: string) => void;
}): Promise<{ glbBlobUrl: string; providerLabel: string }> {
  const { frontDataUrl, qualityTier, seed, onProgress } = params;

  // 0. Priority #1: User's own Google Colab / Kaggle Free GPU Worker (no shared quota, full Hunyuan3D-2 PBR!)
  if (getBrowserWorkerUrl()) {
    return runBrowserWorker3D(params);
  }

  const imgBlob = await dataUrlToBlob(frontDataUrl);
  const numSeed = Number.isFinite(seed) ? seed : 42;
  const errors: string[] = [];

  for (const attempt of getHfHeaderAttempts()) {
    const { headers } = attempt;

    const uploadFile = async (base: string, prefix: string): Promise<GradioFileRef> => {
      const form = new FormData();
      form.append('files', imgBlob, 'front.png');
      const r = await fetch(`${base}${prefix}/upload`, { method: 'POST', headers, body: form });
      if (!r.ok) throw new Error(`Upload failed (${r.status})`);
      const paths = (await r.json()) as string[];
      const remotePath = paths?.[0];
      if (!remotePath) throw new Error('Empty upload path');
      return {
        path: remotePath,
        url: `${base}${prefix}/file=${remotePath}`,
        orig_name: 'front.png',
        meta: { _type: 'gradio.FileData' },
      };
    };

    const fetchAsBlobUrl = async (remoteUrl: string): Promise<string> => {
      const r = await fetch(remoteUrl, { headers });
      if (!r.ok) throw new Error(`Failed to fetch GLB (${r.status})`);
      const blob = await r.blob();
      return URL.createObjectURL(blob);
    };

    // 1. Microsoft TRELLIS Native PBR (High-Detail UV-Mapped 1024-2048px PBR GLB, tuned to finish inside ZeroGPU time limits!)
    try {
      const base = 'https://trellis-community-trellis.hf.space';
      const label = 'TRELLIS Native PBR (Free GPU)';
      onProgress?.(20, `Stage 2/4 · Connecting to ${label}...`);
      const cfg = (await fetch(`${base}/config`, { headers }).then((r) => r.json())) as {
        api_prefix?: string;
        dependencies?: Array<{ id?: number; api_name?: string }>;
      };
      const prefix = cfg.api_prefix || '';
      const deps = cfg.dependencies ?? [];
      const findFn = (name: string) => {
        const idx = deps.findIndex((d) => d.api_name === name || d.api_name === `/${name}`);
        if (idx < 0) return null;
        return typeof deps[idx].id === 'number' ? deps[idx].id! : idx;
      };
      const startFn = findFn('start_session');
      const prepFn = findFn('preprocess_image');
      const genFn = findFn('generate_and_extract_glb');
      if (genFn == null) throw new Error('TRELLIS endpoint not found');

      const frontRef = await uploadFile(base, prefix);
      const sessionHash = `f3d_btrl_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
      if (startFn != null) await runSpaceGradioStep(base, prefix, startFn, [], sessionHash, headers, label).catch(() => undefined);

      let cleanArg: unknown = frontRef;
      if (prepFn != null) {
        try {
          const pOut = await runSpaceGradioStep(base, prefix, prepFn, [frontRef], sessionHash, headers, label);
          if (pOut[0]) {
            const rawP = pOut[0];
            cleanArg =
              rawP && typeof rawP === 'object' && 'value' in (rawP as Record<string, unknown>)
                ? (rawP as Record<string, unknown>).value
                : rawP;
          }
        } catch {
          cleanArg = frontRef;
        }
      }

      const ssSteps = qualityTier === 'fast' ? 12 : qualityTier === 'cinema' ? 16 : 12;
      const slatSteps = qualityTier === 'fast' ? 12 : qualityTier === 'cinema' ? 14 : 12;
      const simplify = qualityTier === 'cinema' ? 0.93 : 0.95;
      const texSize = qualityTier === 'cinema' ? 1536 : 1024;
      onProgress?.(36, `Stage 3/4 · ${label} sculpting 3D latent geometry + ${texSize}px PBR...`);

      const out = await runSpaceGradioStep(
        base,
        prefix,
        genFn,
        [cleanArg, [], numSeed, 7.5, ssSteps, 3.0, slatSteps, 'stochastic', simplify, texSize],
        sessionHash,
        headers,
        label,
        onProgress,
      );
      const glbUrl =
        extractGlbUrl(base, prefix, out[2]) ||
        extractGlbUrl(base, prefix, out[3]) ||
        extractGlbUrl(base, prefix, out);
      if (!glbUrl) throw new Error('TRELLIS returned no GLB');
      onProgress?.(95, 'Stage 4/4 · Finalizing high-detail TRELLIS .GLB...');
      return { glbBlobUrl: await fetchAsBlobUrl(glbUrl), providerLabel: label };
    } catch (err) {
      errors.push(`TRELLIS (${attempt.label}): ${err instanceof Error ? err.message : String(err)}`);
    }

    // 2. VAST-AI TripoSG + PBR (Open-source Tripo3D diffusion model!)
    try {
      const base = 'https://vast-ai-triposg.hf.space';
      const label = 'TripoSG + PBR (Open-Source Tripo3D GPU)';
      onProgress?.(28, `Stage 2/4 · Connecting to ${label}...`);
      const cfg = (await fetch(`${base}/config`, { headers }).then((r) => r.json())) as {
        api_prefix?: string;
        dependencies?: Array<{ id?: number; api_name?: string }>;
      };
      const prefix = cfg.api_prefix || '';
      const findFn = (name: string) =>
        (cfg.dependencies ?? []).find((d) => d.api_name === name || d.api_name === `/${name}`)?.id;
      const startFn = findFn('start_session');
      const segFn = findFn('run_segmentation');
      const geomFn = findFn('image_to_3d');
      const texFn = findFn('run_texture');
      if (geomFn == null) throw new Error('TripoSG endpoint not found');

      const frontRef = await uploadFile(base, prefix);
      const sessionHash = `f3d_btsg_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
      if (startFn != null) await runSpaceGradioStep(base, prefix, startFn, [], sessionHash, headers, label).catch(() => undefined);

      let segArg: unknown = frontRef;
      if (segFn != null) {
        try {
          const sOut = await runSpaceGradioStep(base, prefix, segFn, [frontRef], sessionHash, headers, label);
          if (sOut[0]) {
            const rawS = sOut[0];
            segArg =
              rawS && typeof rawS === 'object' && 'value' in (rawS as Record<string, unknown>)
                ? (rawS as Record<string, unknown>).value
                : rawS;
          }
        } catch {
          segArg = frontRef;
        }
      }

      const steps = qualityTier === 'fast' ? 28 : 34;
      const targetFaces = qualityTier === 'cinema' ? 140000 : 100000;
      const geomOut = await runSpaceGradioStep(
        base,
        prefix,
        geomFn,
        [segArg, numSeed, steps, 7.0, true, targetFaces],
        sessionHash,
        headers,
        label,
        onProgress,
      );
      let bestUrl = extractGlbUrl(base, prefix, geomOut[0]);
      if (!bestUrl) throw new Error('TripoSG returned no geometry GLB');

      if (texFn != null) {
        try {
          onProgress?.(72, 'Stage 3/4 · TripoSG baking high-res UV PBR textures...');
          const rawGlb = geomOut[0];
          const glbArg =
            rawGlb && typeof rawGlb === 'object' && 'value' in (rawGlb as Record<string, unknown>)
              ? (rawGlb as Record<string, unknown>).value
              : rawGlb;
          const texOut = await runSpaceGradioStep(base, prefix, texFn, [frontRef, glbArg, numSeed], sessionHash, headers, label, onProgress);
          const texUrl = extractGlbUrl(base, prefix, texOut[0]);
          if (texUrl) bestUrl = texUrl;
        } catch {
          // Keep TripoSG geometry
        }
      }
      onProgress?.(95, 'Stage 4/4 · Finalizing TripoSG .GLB...');
      return { glbBlobUrl: await fetchAsBlobUrl(bestUrl), providerLabel: label };
    } catch (err) {
      errors.push(`TripoSG (${attempt.label}): ${err instanceof Error ? err.message : String(err)}`);
    }

    // 3. Tencent Hunyuan3D-2mini-Turbo, Hunyuan3D-2.1 & Hunyuan3D-2
    // First tries native PBR (/generation_all), then lightweight /shape_generation + Normal-Aware Color Projection!
    const hySpaces: Array<{
      base: string;
      label: string;
      hasCaption: boolean;
      endpoints: Array<{ ep: string; needsProjection: boolean }>;
    }> = [
      {
        base: 'https://tencent-hunyuan3d-2mini-turbo.hf.space',
        label: 'Hunyuan3D-2mini-Turbo PBR (Free GPU)',
        hasCaption: false,
        endpoints: [{ ep: 'generation_all', needsProjection: false }],
      },
      {
        base: 'https://tencent-hunyuan3d-2-1.hf.space',
        label: 'Hunyuan3D-2.1 (Free GPU)',
        hasCaption: false,
        endpoints: [
          { ep: 'generation_all', needsProjection: false },
          { ep: 'shape_generation', needsProjection: true },
        ],
      },
      {
        base: 'https://tencent-hunyuan3d-2.hf.space',
        label: 'Hunyuan3D-2 (Free GPU)',
        hasCaption: true,
        endpoints: [
          { ep: 'generation_all', needsProjection: false },
          { ep: 'shape_generation', needsProjection: true },
        ],
      },
    ];

    for (const sp of hySpaces) {
      let cfg: { api_prefix?: string; dependencies?: Array<{ id?: number; api_name?: string }> } | null = null;
      let frontRef: GradioFileRef | null = null;
      try {
        onProgress?.(32, `Stage 2/4 · Connecting to ${sp.label}...`);
        const cfgRes = await fetch(`${sp.base}/config`, { headers });
        if (!cfgRes.ok) throw new Error(`HTTP ${cfgRes.status}`);
        cfg = (await cfgRes.json()) as {
          api_prefix?: string;
          dependencies?: Array<{ id?: number; api_name?: string }>;
        };
      } catch (err) {
        errors.push(`${sp.label} (${attempt.label}): ${err instanceof Error ? err.message : String(err)}`);
        continue;
      }
      const prefix = cfg.api_prefix || '';

      for (const mode of sp.endpoints) {
        try {
          const dep = (cfg.dependencies ?? []).find(
            (d) => d.api_name === mode.ep || d.api_name === `/${mode.ep}`,
          );
          if (!dep || typeof dep.id !== 'number') continue;

          if (!frontRef) frontRef = await uploadFile(sp.base, prefix);
          const sessionHash = `f3d_bhy_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
          const octree = mode.needsProjection ? 256 : qualityTier === 'cinema' ? 320 : 256;
          const steps = mode.needsProjection ? 20 : qualityTier === 'fast' ? 20 : 28;
          const baseArgs = [
            frontRef,
            null,
            null,
            null,
            null,
            steps,
            5.0,
            numSeed,
            octree,
            true,
            8000,
            false,
          ];
          const args = sp.hasCaption ? [null, ...baseArgs] : baseArgs;

          if (mode.needsProjection) {
            onProgress?.(46, `Stage 3/4 · ${sp.label} fast shape + normal-aware coloring...`);
          }
          const out = await runSpaceGradioStep(
            sp.base,
            prefix,
            dep.id,
            args,
            sessionHash,
            headers,
            sp.label,
            onProgress,
          );
          const glbUrl =
            extractGlbUrl(sp.base, prefix, out[1]) ||
            extractGlbUrl(sp.base, prefix, out[0]) ||
            extractGlbUrl(sp.base, prefix, out);
          if (!glbUrl) throw new Error(`${sp.label} returned no GLB`);

          if (mode.needsProjection) {
            onProgress?.(88, 'Stage 4/4 · Applying normal-aware cutout colors in browser...');
            const r = await fetch(glbUrl, { headers });
            if (!r.ok) throw new Error(`Failed to fetch GLB (${r.status})`);
            const rawBuf = await r.arrayBuffer();
            const coloredBuf = await projectCutoutColorsOntoGlb(rawBuf, frontDataUrl, { yawDeg: 0, flipX: false });
            const coloredBlob = new Blob([coloredBuf], { type: 'model/gltf-binary' });
            return {
              glbBlobUrl: URL.createObjectURL(coloredBlob),
              providerLabel: `${sp.label} + Normal-Aware Color`,
            };
          }

          onProgress?.(95, `Stage 4/4 · Finalizing ${sp.label} .GLB...`);
          return { glbBlobUrl: await fetchAsBlobUrl(glbUrl), providerLabel: `${sp.label} PBR` };
        } catch (err) {
          errors.push(`${sp.label}/${mode.ep} (${attempt.label}): ${err instanceof Error ? err.message : String(err)}`);
        }
      }
    }
  }

  throw new Error(errors[0] || 'Free Hugging Face GPU Spaces are temporarily busy.');
}
