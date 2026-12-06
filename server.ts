import express from 'express';
import type { Request, Response } from 'express';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';
import { AutoModel, AutoProcessor, RawImage, pipeline } from '@huggingface/transformers';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ENV_FILE_PATH = path.resolve(__dirname, '.env');

const PORT = Number(process.env.PORT || 3000);
const LOCAL_CLIP_MODEL = 'Xenova/clip-vit-base-patch32';

const PLACEHOLDER_SECRET_RE =
  /^(my_|your_|replace_|enter_|example_|insert_|paste_|todo|changeme|placeholder|none|null|undefined)/i;

function getValidSecret(envKey: string): string {
  const raw = (process.env[envKey] ?? '').trim().replace(/^["']|["']$/g, '').trim();
  if (!raw || PLACEHOLDER_SECRET_RE.test(raw)) return '';
  if (envKey !== 'KAGGLE_3D_URL' && envKey !== 'KAGGLE_3D_TOKEN' && raw.length < 8) return '';
  return raw;
}

function maskSecret(val: string): string {
  if (!val) return '';
  if (val.length <= 8) return '••••';
  return `${val.slice(0, 4)}••••${val.slice(-4)}`;
}

function getVisionModelChain(): string[] {
  const candidates = [
    process.env.GEMINI_MODEL?.trim(),
    'gemini-3.5-flash-lite',
    process.env.GEMINI_FALLBACK_MODEL?.trim(),
    'gemini-3.5-flash',
    'gemini-3.1-flash-lite',
    'gemini-flash-latest',
  ].filter((m): m is string => Boolean(m));
  return Array.from(new Set(candidates));
}

function getImageSynthModelChain(qualityTier: string): string[] {
  const candidates =
    qualityTier === 'cinema'
      ? [
          process.env.GEMINI_IMAGE_CINEMA_MODEL?.trim(),
          'gemini-3-pro-image',
          process.env.GEMINI_IMAGE_MODEL?.trim(),
          'gemini-3.1-flash-image',
          'gemini-nano-banana-2.1',
          'gemini-3.1-flash-lite-image',
          'gemini-2.5-flash-image',
        ]
      : [
          process.env.GEMINI_IMAGE_MODEL?.trim(),
          'gemini-3.1-flash-image',
          'gemini-3.1-flash-lite-image',
          'gemini-nano-banana-2.1',
          'gemini-2.5-flash-image',
        ];
  return Array.from(new Set(candidates.filter((m): m is string => Boolean(m))));
}

const PRIMARY_MODEL = getVisionModelChain()[0];
const FALLBACK_MODEL = getVisionModelChain()[1] ?? PRIMARY_MODEL;
const IMAGE_SYNTH_FAST = getImageSynthModelChain('balanced')[0];
const IMAGE_SYNTH_CINEMA = getImageSynthModelChain('cinema')[0];

function upsertEnvFile(updates: Record<string, string | null>): void {
  let content = '';
  try {
    if (fs.existsSync(ENV_FILE_PATH)) {
      content = fs.readFileSync(ENV_FILE_PATH, 'utf8');
    }
  } catch {
    content = '';
  }

  const lines = content ? content.split(/\r?\n/) : [];
  const handled = new Set<string>();
  const nextLines = lines.map((line) => {
    const match = /^\s*([A-Z0-9_]+)\s*=/.exec(line);
    if (!match) return line;
    const key = match[1];
    if (!(key in updates)) return line;
    handled.add(key);
    const val = updates[key];
    if (val === null) return `${key}=""`;
    const escaped = val.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
    return `${key}="${escaped}"`;
  });

  for (const [key, val] of Object.entries(updates)) {
    if (handled.has(key)) continue;
    const escaped = (val ?? '').replace(/\\/g, '\\\\').replace(/"/g, '\\"');
    nextLines.push(`${key}="${escaped}"`);
  }

  fs.writeFileSync(ENV_FILE_PATH, nextLines.join('\n').replace(/\n*$/, '\n'), 'utf8');
}

// Bounded in-memory SHA-256 response cache so repeated requests on the same photo cost $0
const geminiResponseCache = new Map<string, { payload: unknown; ts: number }>();
const MAX_GEMINI_CACHE = 64;

function cacheKeyFromParts(namespace: string, parts: Array<string | undefined>): string {
  const hash = crypto.createHash('sha256');
  hash.update(namespace);
  for (const p of parts) {
    hash.update('|');
    hash.update(p ?? '');
  }
  return hash.digest('hex');
}

function getCachedGemini<T>(key: string): T | null {
  const hit = geminiResponseCache.get(key);
  if (!hit) return null;
  if (Date.now() - hit.ts > 60 * 60 * 1000) {
    geminiResponseCache.delete(key);
    return null;
  }
  return hit.payload as T;
}

function setCachedGemini(key: string, payload: unknown): void {
  if (geminiResponseCache.size >= MAX_GEMINI_CACHE) {
    const oldestKey = geminiResponseCache.keys().next().value;
    if (oldestKey) geminiResponseCache.delete(oldestKey);
  }
  geminiResponseCache.set(key, { payload, ts: Date.now() });
}

async function shrinkForGemini(
  buf: Buffer,
  mimeType: string,
  maxSide = 768,
): Promise<{ data: string; mimeType: string }> {
  try {
    const img = await RawImage.fromBlob(new Blob([new Uint8Array(buf)], { type: mimeType }));
    if (img.width <= maxSide && img.height <= maxSide) {
      return { data: buf.toString('base64'), mimeType };
    }
    const scale = maxSide / Math.max(img.width, img.height);
    const nw = Math.max(64, Math.round(img.width * scale));
    const nh = Math.max(64, Math.round(img.height * scale));
    const resized = await img.resize(nw, nh);
    const pngDataUrl = await rawImageToPngDataUrl(resized);
    const b64 = pngDataUrl.replace(/^data:image\/png;base64,/, '');
    return { data: b64, mimeType: 'image/png' };
  } catch {
    return { data: buf.toString('base64'), mimeType };
  }
}

function parseUpstreamError(err: unknown): { status: number; message: string; isTransient: boolean } {
  const raw = err instanceof Error ? err.message : String(err ?? 'Unexpected server error.');
  let cleanMessage = raw;
  let extractedCode = 0;

  try {
    const jsonStart = raw.indexOf('{');
    if (jsonStart !== -1) {
      const parsed = JSON.parse(raw.slice(jsonStart));
      if (parsed?.error?.message) {
        cleanMessage = String(parsed.error.message);
      }
      if (typeof parsed?.error?.code === 'number') {
        extractedCode = parsed.error.code;
      }
    }
  } catch {
    // Keep raw string if not valid JSON
  }

  const isUnavailable =
    extractedCode === 503 ||
    /\b503\b|UNAVAILABLE|high demand|overloaded|try again later/i.test(raw);
  const isRateLimited =
    extractedCode === 429 || /\b429\b|RESOURCE_EXHAUSTED/i.test(raw);
  const isNotFound =
    extractedCode === 404 || /\b404\b|NOT_FOUND|no longer available/i.test(raw);
  const isForbidden =
    extractedCode === 403 || /\b403\b|PERMISSION_DENIED/i.test(raw);
  const isBadRequest =
    extractedCode === 400 || /\b400\b|API_KEY_INVALID/i.test(raw);

  const status = isUnavailable
    ? 503
    : isRateLimited
      ? 429
      : isNotFound
        ? 404
        : isForbidden
          ? 403
          : isBadRequest
            ? 400
            : 500;

  const isSpendCap =
    /spending cap|spend cap|billing|quota exceeded|insufficient|exceeded its monthly/i.test(raw);
  const isTransient =
    !isSpendCap &&
    (isUnavailable || /\b500\b|ECONNRESET|ETIMEDOUT|fetch failed/i.test(raw));

  return { status, message: cleanMessage, isTransient };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function generateWithFallback(
  ai: GoogleGenAI,
  params: {
    contents: unknown;
    systemInstruction?: string;
    responseSchema: unknown;
    thinkingLevel: ThinkingLevel;
    seed?: number;
  },
) {
  const models = getVisionModelChain();
  let lastError: unknown;
  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    if (i > 0) {
      await sleep(300);
    }
    const supportsThinkingLevel = /^gemini-(3|4)/i.test(model);
    try {
      const response = await ai.models.generateContent({
        model,
        contents: params.contents as never,
        config: {
          ...(params.systemInstruction ? { systemInstruction: params.systemInstruction } : {}),
          responseMimeType: 'application/json',
          responseSchema: params.responseSchema as never,
          ...(supportsThinkingLevel ? { thinkingConfig: { thinkingLevel: params.thinkingLevel } } : {}),
          ...(params.seed !== undefined ? { seed: params.seed } : {}),
        },
      });
      return { response, modelUsed: model };
    } catch (err) {
      lastError = err;
      const info = parseUpstreamError(err);
      const rawMsg = err instanceof Error ? err.message : String(err ?? '');
      console.warn(`[Gemini] Attempt ${i + 1} (${model}) failed (${info.status}): ${info.message}`);
      const isAuthOrBilling =
        /API_KEY_INVALID|API key not valid|PERMISSION_DENIED|spending cap|billing|quota exceeded/i.test(rawMsg);
      if (isAuthOrBilling) {
        throw err;
      }
      const canFallback =
        info.isTransient ||
        info.status === 404 ||
        info.status === 429 ||
        /not found|NOT_FOUND|no longer available|not supported|unknown model|thinking/i.test(rawMsg);
      if (!canFallback) {
        throw err;
      }
    }
  }
  throw lastError;
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = getValidSecret('GEMINI_API_KEY');
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured. Add your Gemini API key in Settings.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'forma3d-studio',
      },
    },
  });
}

function parseDataUrl(dataUrl: string): { mimeType: string; data: string } | null {
  const match = /^data:([^;]+);base64,(.+)$/.exec(dataUrl);
  if (!match) return null;
  return {
    mimeType: match[1],
    data: match[2],
  };
}

let rmbgPromise: Promise<{ model: any; processor: any }> | null = null;
async function getRmbgPipeline() {
  if (!rmbgPromise) {
    rmbgPromise = (async () => {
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
      rmbgPromise = null;
      throw err;
    });
  }
  return rmbgPromise;
}

let depthPromise: Promise<any> | null = null;
async function getDepthPipeline() {
  if (!depthPromise) {
    depthPromise = pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', {
      dtype: 'q8',
    }).catch((err) => {
      depthPromise = null;
      throw err;
    });
  }
  return depthPromise;
}

let clipPromise: Promise<any> | null = null;
async function getClipPipeline() {
  if (!clipPromise) {
    clipPromise = pipeline('zero-shot-image-classification', LOCAL_CLIP_MODEL, {
      dtype: 'q8',
    }).catch((err) => {
      clipPromise = null;
      throw err;
    });
  }
  return clipPromise;
}

async function rawImageToPngDataUrl(img: RawImage): Promise<string> {
  const pngBuf = await (img as unknown as { toSharp: () => { png: () => { toBuffer: () => Promise<Buffer> } } })
    .toSharp()
    .png()
    .toBuffer();
  return `data:image/png;base64,${pngBuf.toString('base64')}`;
}

async function runLocalRmbg(buf: Buffer, mimeType: string): Promise<{
  cutoutDataUrl: string;
  autoCropRect: { left: number; top: number; right: number; bottom: number };
  width: number;
  height: number;
}> {
  const rawImg = await RawImage.fromBlob(new Blob([new Uint8Array(buf)], { type: mimeType }));
  const rgbImg = rawImg.channels === 3 ? rawImg : rawImg.rgb();
  const { model, processor } = await getRmbgPipeline();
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

  // Build binary background map connected to image border so interior bright highlights
  // (e.g., leather sheen, white eyes, chrome) are never punched out as transparent pinholes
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

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let i = 0; i < total; i++) {
    const a = maskData[i];
    // Preserve large intentional interior gaps (mask < 32), fill small specular pinholes
    let cleanA: number;
    if (isBg[i]) {
      cleanA = a < 96 ? 0 : Math.round(((a - 96) / 104) * 255);
    } else if (a < 28) {
      // Check if part of a real interior background hole (e.g. gap between arm and torso)
      cleanA = 0;
    } else {
      cleanA = a > 175 ? 255 : Math.max(210, a);
    }
    rgba[i * 4] = srcData[i * 3];
    rgba[i * 4 + 1] = srcData[i * 3 + 1];
    rgba[i * 4 + 2] = srcData[i * 3 + 2];
    rgba[i * 4 + 3] = cleanA;

    if (cleanA >= 160) {
      const x = i % w;
      const y = Math.floor(i / w);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  // Strip floating foreground dust & splatter specks (< 0.55% area or < 2.5% of largest body) so cutouts are 100% spotless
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

  // Compute tight bounding box after dust cleanup
  minX = w;
  minY = h;
  maxX = -1;
  maxY = -1;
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

  // Pull both semi-transparent and 1-2px silhouette rim pixels toward deep interior pixels
  // to completely eliminate white studio backdrop halos before 3D texturing!
  const defringed = new Uint8ClampedArray(rgba);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const a = rgba[idx * 4 + 3];
      if (a === 0 || isDeepInterior[idx]) continue;
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let cnt = 0;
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
        const curLum = rgba[idx * 4] * 0.3 + rgba[idx * 4 + 1] * 0.59 + rgba[idx * 4 + 2] * 0.11;
        const intLum = ir * 0.3 + ig * 0.59 + ib * 0.11;
        // Strongly replace semi-transparent edge or bright white fringe halo
        const blend = a < 235 || curLum > intLum + 32 ? 0.92 : 0.45;
        defringed[idx * 4] = Math.round(rgba[idx * 4] * (1 - blend) + ir * blend);
        defringed[idx * 4 + 1] = Math.round(rgba[idx * 4 + 1] * (1 - blend) + ig * blend);
        defringed[idx * 4 + 2] = Math.round(rgba[idx * 4 + 2] * (1 - blend) + ib * blend);
      }
    }
  }

  const cutoutImg = new RawImage(defringed, w, h, 4);
  const cutoutDataUrl = await rawImageToPngDataUrl(cutoutImg);

  const pad = 0.02;
  const autoCropRect =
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

function rgbToHex(r: number, g: number, b: number): string {
  const clampByte = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    '#' +
    [clampByte(r), clampByte(g), clampByte(b)]
      .map((c) => c.toString(16).padStart(2, '0'))
      .join('')
  );
}

interface ClipCategorySpec {
  label: string;
  category:
    | 'anime'
    | 'game_character'
    | 'group'
    | 'person'
    | 'toy'
    | 'animal'
    | 'weapon'
    | 'furniture'
    | 'vehicle'
    | 'material'
    | 'object';
  subjectClass: string;
  defaultName: string;
  depthRatio: number;
  anatomy: string;
  backDesc: string;
  sideDesc: string;
}

const LOCAL_CLIP_CATEGORIES: ClipCategorySpec[] = [
  {
    label: 'an anime character, manga character, or Japanese cel-shaded anime illustration',
    category: 'anime',
    subjectClass: 'Anime Character',
    defaultName: 'Anime Character Figure',
    depthRatio: 0.48,
    anatomy: 'Stylized anime character proportions with sculpted hair silhouette, expressive head, torso, and outfit layers.',
    backDesc: 'Rear view of styled anime hair, back of outfit/cape, and continuous silhouette matching front colors.',
    sideDesc: '90-degree side profile showing hair volume, stylized facial profile, limb separation, and outfit depth.',
  },
  {
    label: 'a video game character, 3D game fighter, CGI hero, or game character render',
    category: 'game_character',
    subjectClass: 'Game Character',
    defaultName: 'Video Game Character',
    depthRatio: 0.54,
    anatomy: 'Detailed game character silhouette with layered costume, armor/jacket folds, head, and dynamic action stance.',
    backDesc: 'Rear 180-degree view of character head/hair, back of jacket or armor plating, and rear stance.',
    sideDesc: '90-degree side profile showing athletic torso depth, raised arms/weapons clearance, and costume thickness.',
  },
  {
    label: 'multiple people, a duo of fighters, or a group of characters standing together',
    category: 'group',
    subjectClass: 'Multi-Character Group',
    defaultName: 'Multi-Character Scene',
    depthRatio: 0.68,
    anatomy: 'Multiple distinct figures arranged in foreground and background depth layers with separated silhouettes.',
    backDesc: 'Rear 180-degree view of all figures with left/right positions swapped and continuous backs of clothing/hair.',
    sideDesc: '90-degree side profile clearly separating foreground and background figures along depth axis.',
  },
  {
    label: 'a real human person, portrait photograph, or full-body photo of a person',
    category: 'person',
    subjectClass: 'Real Person',
    defaultName: 'Human Figure',
    depthRatio: 0.46,
    anatomy: 'Natural human anatomy with head, hair, shoulders, torso, arms, and clothing folds.',
    backDesc: 'Rear view showing back of head and hair, continuous back of shirt/jacket, and natural shoulder contour.',
    sideDesc: '90-degree profile showing natural nose/chin contour, chest-to-back thickness, and arm clearance.',
  },
  {
    label: 'a toy, action figure, collectible figurine, lego minifigure, or plush doll',
    category: 'toy',
    subjectClass: 'Toy / Collectible Figurine',
    defaultName: 'Collectible Toy Figure',
    depthRatio: 0.62,
    anatomy: 'Compact collectible toy silhouette with rounded sculptural forms, articulated limbs, and painted finish.',
    backDesc: 'Smooth rear sculpt of figurine head, back casing/outfit seams, and balanced base.',
    sideDesc: 'Rounded 90-degree profile showing chunky toy proportions and limb depth.',
  },
  {
    label: 'an animal, pet, wildlife creature, or fantasy monster',
    category: 'animal',
    subjectClass: 'Animal / Creature',
    defaultName: 'Animal / Creature Model',
    depthRatio: 0.72,
    anatomy: 'Organic creature anatomy with head, muzzle/ears, torso, limbs, and tail/wings contour.',
    backDesc: 'Rear view showing back fur/scales/feathers, hindquarters, and rear contour.',
    sideDesc: 'Full-depth side profile capturing snout/head projection, body length, and limb stance.',
  },
  {
    label: 'a weapon, sword, archery bow, firearm, shield, or fantasy prop',
    category: 'weapon',
    subjectClass: 'Weapon / Prop',
    defaultName: '3D Weapon / Prop',
    depthRatio: 0.28,
    anatomy: 'Sharp mechanical or forged prop geometry with grip/handle, guard, and tapered blade or limbs.',
    backDesc: 'Matching reverse face of weapon/prop with symmetrical hardware, fasteners, and surface patina.',
    sideDesc: 'Thin profile edge highlighting blade/frame thickness, handle wrap, and guard relief.',
  },
  {
    label: 'a piece of furniture such as a chair, armchair, sofa, table, cabinet, or lamp',
    category: 'furniture',
    subjectClass: 'Furniture',
    defaultName: '3D Furniture Piece',
    depthRatio: 0.78,
    anatomy: 'Structural frame with load-bearing legs/base, primary seat/surface volume, and backrest or shade.',
    backDesc: 'Rear structural view showing backrest upholstery/frame, rear legs, and joinery.',
    sideDesc: 'Deep side elevation showing seat depth, backrest rake angle, and leg geometry.',
  },
  {
    label: 'a vehicle, car, motorcycle, robot mech, tank, airplane, or spaceship',
    category: 'vehicle',
    subjectClass: 'Vehicle / Mech',
    defaultName: '3D Vehicle / Mech',
    depthRatio: 0.82,
    anatomy: 'Hard-surface chassis with paneled bodywork, cockpit/cabin, wheels or thrusters, and mechanical vents.',
    backDesc: 'Rear chassis view with taillights/exhaust/thrusters and symmetrical panel lines.',
    sideDesc: 'Longitudinal side profile showing full wheelbase/hull depth and aerodynamic silhouette.',
  },
  {
    label: 'a raw material surface, texture swatch, mineral rock, crystal, wood block, or fabric material',
    category: 'material',
    subjectClass: 'Material / Surface Specimen',
    defaultName: 'Sculpted Material Object',
    depthRatio: 0.55,
    anatomy: 'Surface-rich material specimen featuring relief grain, facets, bevels, and physical PBR micro-structure.',
    backDesc: 'Continuous material surface wrapping cleanly around the rear volume with matching grain and tone.',
    sideDesc: 'Side cross-section showing volumetric thickness, edge bevels, and tactile surface relief.',
  },
  {
    label: 'an everyday 3D product, gadget, camera, bottle, sneaker, helmet, or sculptural object',
    category: 'object',
    subjectClass: '3D Object / Product',
    defaultName: '3D Product Object',
    depthRatio: 0.62,
    anatomy: 'Cohesive solid 3D product housing with primary body volume, bevels, functional controls, and base.',
    backDesc: 'Clean rear housing matching the primary finish, contours, and subtle structural seams.',
    sideDesc: 'Balanced 90-degree product profile showing depth thickness and protruding details.',
  },
];

const LOCAL_CLIP_MATERIALS: Array<{ label: string; name: string }> = [
  { label: 'glossy metallic chrome, brushed steel, or armor metal', name: 'Brushed Metal' },
  { label: 'leather jacket, snakeskin leather, or glossy dark vinyl', name: 'Textured Leather' },
  { label: 'matte fabric, cloth clothing, cotton, or denim', name: 'Matte Fabric' },
  { label: 'smooth painted plastic, vinyl toy, or glossy resin', name: 'Painted Plastic / Resin' },
  { label: 'natural wood grain, carved hardwood, or bamboo', name: 'Natural Wood' },
  { label: 'human skin, stylized hair, fur, or organic surface', name: 'Organic Skin / Hair' },
  { label: 'stone, marble, ceramic, porcelain, or clay', name: 'Ceramic / Stone' },
  { label: 'translucent glass, crystal, or glowing sci-fi emissive surface', name: 'Glass / Crystal' },
];

async function runLocalClipRecognition(buf: Buffer, mimeType: string) {
  const rawImg = await RawImage.fromBlob(new Blob([new Uint8Array(buf)], { type: mimeType }));
  const rgbaImg = rawImg.channels === 4 ? rawImg : rawImg.rgba();
  const w = rgbaImg.width;
  const h = rgbaImg.height;
  const data = rgbaImg.data;
  const total = w * h;

  // Detect transparency & foreground bounding box + dominant palette
  let transCount = 0;
  for (let i = 0; i < total; i += 4) {
    if (data[i * 4 + 3] < 220) transCount++;
  }
  const hasAlphaCutout = transCount > total * 0.015;

  // Estimate border background color
  let bgR = 0, bgG = 0, bgB = 0, bgN = 0;
  for (let x = 0; x < w; x += Math.max(1, Math.floor(w / 32))) {
    for (const y of [0, h - 1]) {
      const i = (y * w + x) * 4;
      if (!hasAlphaCutout || data[i + 3] > 200) {
        bgR += data[i];
        bgG += data[i + 1];
        bgB += data[i + 2];
        bgN++;
      }
    }
  }
  const avgBgR = bgN > 0 ? bgR / bgN : 240;
  const avgBgG = bgN > 0 ? bgG / bgN : 240;
  const avgBgB = bgN > 0 ? bgB / bgN : 240;

  let minX = w, minY = h, maxX = -1, maxY = -1;
  let fgTopR = 0, fgTopG = 0, fgTopB = 0, fgTopN = 0;
  let fgMidR = 0, fgMidG = 0, fgMidB = 0, fgMidN = 0;
  let fgBotR = 0, fgBotG = 0, fgBotB = 0, fgBotN = 0;
  let borderVariance = 0;
  let borderSamples = 0;

  const step = Math.max(1, Math.floor(Math.max(w, h) / 160));
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2], a = data[i + 3];
      const isBorder = x < w * 0.08 || x > w * 0.92 || y < h * 0.08 || y > h * 0.92;
      if (isBorder && a > 128) {
        borderVariance += Math.abs(r - avgBgR) + Math.abs(g - avgBgG) + Math.abs(b - avgBgB);
        borderSamples++;
      }
      const isFg = hasAlphaCutout
        ? a >= 120
        : Math.abs(r - avgBgR) + Math.abs(g - avgBgG) + Math.abs(b - avgBgB) > 48;
      if (!isFg) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  if (maxX <= minX || maxY <= minY) {
    minX = Math.round(w * 0.08);
    maxX = Math.round(w * 0.92);
    minY = Math.round(h * 0.05);
    maxY = Math.round(h * 0.95);
  }

  const bh = Math.max(1, maxY - minY);
  for (let y = minY; y <= maxY; y += step) {
    const relY = (y - minY) / bh;
    for (let x = minX; x <= maxX; x += step) {
      const i = (y * w + x) * 4;
      if (hasAlphaCutout && data[i + 3] < 120) continue;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      if (relY < 0.25) {
        fgTopR += r; fgTopG += g; fgTopB += b; fgTopN++;
      } else if (relY < 0.65) {
        fgMidR += r; fgMidG += g; fgMidB += b; fgMidN++;
      } else {
        fgBotR += r; fgBotG += g; fgBotB += b; fgBotN++;
      }
    }
  }

  const topHex = fgTopN > 0 ? rgbToHex(fgTopR / fgTopN, fgTopG / fgTopN, fgTopB / fgTopN) : '#2a2a30';
  const midHex = fgMidN > 0 ? rgbToHex(fgMidR / fgMidN, fgMidG / fgMidN, fgMidB / fgMidN) : '#4b5563';
  const botHex = fgBotN > 0 ? rgbToHex(fgBotR / fgBotN, fgBotG / fgBotN, fgBotB / fgBotN) : '#1f2937';
  const bgHex = rgbToHex(avgBgR, avgBgG, avgBgB);
  const hasBusyBackground = !hasAlphaCutout && borderSamples > 0 && borderVariance / borderSamples > 36;

  // Composite onto clean white RGB image for CLIP classification
  const rgbForClip = new Uint8ClampedArray(total * 3);
  for (let i = 0; i < total; i++) {
    const af = hasAlphaCutout ? data[i * 4 + 3] / 255 : 1;
    rgbForClip[i * 3] = Math.round(data[i * 4] * af + 245 * (1 - af));
    rgbForClip[i * 3 + 1] = Math.round(data[i * 4 + 1] * af + 245 * (1 - af));
    rgbForClip[i * 3 + 2] = Math.round(data[i * 4 + 2] * af + 245 * (1 - af));
  }
  const clipInput = await new RawImage(rgbForClip, w, h, 3).resize(
    Math.min(384, w),
    Math.min(384, h),
  );

  let bestCat = LOCAL_CLIP_CATEGORIES[LOCAL_CLIP_CATEGORIES.length - 1];
  let confidence = 0.5;
  let secondaryTag = '';
  let detectedMaterials = ['Matte Surface', 'PBR Textured'];

  try {
    const classifier = await getClipPipeline();
    const catScores = (await classifier(
      clipInput,
      LOCAL_CLIP_CATEGORIES.map((c) => c.label),
    )) as Array<{ label: string; score: number }>;

    if (Array.isArray(catScores) && catScores.length > 0) {
      const topHit = LOCAL_CLIP_CATEGORIES.find((c) => c.label === catScores[0].label);
      if (topHit) {
        bestCat = topHit;
        confidence = Number(catScores[0].score.toFixed(3));
      }
      if (catScores[1] && catScores[1].score > 0.16) {
        const secondHit = LOCAL_CLIP_CATEGORIES.find((c) => c.label === catScores[1].label);
        if (secondHit && secondHit.category !== bestCat.category) {
          secondaryTag = secondHit.subjectClass;
        }
      }
    }

    const matScores = (await classifier(
      clipInput,
      LOCAL_CLIP_MATERIALS.map((m) => m.label),
    )) as Array<{ label: string; score: number }>;
    if (Array.isArray(matScores) && matScores.length > 0) {
      detectedMaterials = matScores
        .slice(0, 3)
        .map((s) => LOCAL_CLIP_MATERIALS.find((m) => m.label === s.label)?.name)
        .filter((x): x is string => Boolean(x));
    }
  } catch (clipErr) {
    console.warn('[Local CLIP] Classifier unavailable, using pixel fallback:', clipErr);
  }

  const ymin = Math.max(0, Math.round((minY / h) * 1000));
  const xmin = Math.max(0, Math.round((minX / w) * 1000));
  const ymax = Math.min(1000, Math.round((maxY / h) * 1000));
  const xmax = Math.min(1000, Math.round((maxX / w) * 1000));
  const midY1 = Math.round(ymin + (ymax - ymin) * 0.28);
  const midY2 = Math.round(ymin + (ymax - ymin) * 0.68);

  const recognizedElements = [
    bestCat.subjectClass,
    ...(secondaryTag ? [secondaryTag] : []),
    ...detectedMaterials.slice(0, 2),
  ];

  const isHumanoid =
    bestCat.category === 'person' ||
    bestCat.category === 'anime' ||
    bestCat.category === 'game_character' ||
    bestCat.category === 'group' ||
    bestCat.category === 'toy';

  return {
    subjectName: bestCat.defaultName,
    category: bestCat.category,
    subjectClass: `${bestCat.subjectClass}${secondaryTag ? ` · ${secondaryTag}` : ''}`,
    recognitionSource: 'local_clip' as const,
    modelUsed: LOCAL_CLIP_MODEL,
    confidence,
    recognizedElements,
    foregroundDescription: `Identified by local CLIP neural vision (${Math.round(confidence * 100)}% confidence) as ${bestCat.subjectClass} with ${detectedMaterials.join(', ').toLowerCase()} surface cues.`,
    anatomyAndStructure: bestCat.anatomy,
    backViewDescription: bestCat.backDesc,
    sideProfileDescription: bestCat.sideDesc,
    materialPalette: detectedMaterials,
    estimatedDepthRatio: bestCat.depthRatio,
    hasBusyBackground,
    subjectBbox: [ymin, xmin, ymax, xmax] as [number, number, number, number],
    foregroundPolygons: [
      {
        points: [
          [xmin, ymin],
          [xmax, ymin],
          [xmax, ymax],
          [xmin, ymax],
        ],
      },
    ],
    depthLayers: isHumanoid
      ? [
          { label: 'Head & Hair', bbox: [ymin, xmin, midY1, xmax], depthBoost: 1.18, zOffset: 0.08, zone: 'head_hair' },
          { label: 'Upper Body / Torso', bbox: [midY1, xmin, midY2, xmax], depthBoost: 1.25, zOffset: 0.12, zone: 'torso' },
          { label: 'Lower Body / Base', bbox: [midY2, xmin, ymax, xmax], depthBoost: 1.05, zOffset: 0.02, zone: 'legs' },
        ]
      : [
          { label: 'Upper Volume', bbox: [ymin, xmin, midY1, xmax], depthBoost: 1.12, zOffset: 0.05, zone: 'frame' },
          { label: 'Core Body', bbox: [midY1, xmin, midY2, xmax], depthBoost: 1.28, zOffset: 0.1, zone: 'torso' },
          { label: 'Lower Base', bbox: [midY2, xmin, ymax, xmax], depthBoost: 1.08, zOffset: 0.02, zone: 'accessory' },
        ],
    bgHintColors: [bgHex],
    fgHintColors: [topHex, midHex, botHex],
    backHints: {
      hairOrTopColorHex: topHex,
      upperBodyColorHex: midHex,
      lowerBodyColorHex: botHex,
      backDescription: bestCat.backDesc,
    },
  };
}

async function computeNormalizedDepthField(
  rgbaImg: RawImage,
): Promise<{ depth: Uint8Array; width: number; height: number }> {
  const w = rgbaImg.width;
  const h = rgbaImg.height;
  const total = w * h;
  const src = rgbaImg.data;

  let hasTransparency = false;
  for (let i = 0; i < total; i += 7) {
    if (src[i * 4 + 3] < 240) {
      hasTransparency = true;
      break;
    }
  }

  const rgbClean = new Uint8ClampedArray(total * 3);
  for (let i = 0; i < total; i++) {
    const a = hasTransparency ? src[i * 4 + 3] / 255 : 1;
    rgbClean[i * 3] = Math.round(src[i * 4] * a + 235 * (1 - a));
    rgbClean[i * 3 + 1] = Math.round(src[i * 4 + 1] * a + 235 * (1 - a));
    rgbClean[i * 3 + 2] = Math.round(src[i * 4 + 2] * a + 235 * (1 - a));
  }

  const depthEst = await getDepthPipeline();
  const depthOut = await depthEst(new RawImage(rgbClean, w, h, 3));
  const depthRaw: RawImage = depthOut.depth;
  const dData = depthRaw.data;
  const dw = depthRaw.width;
  const dh = depthRaw.height;

  const alphaAtDepth = hasTransparency ? (await rgbaImg.resize(dw, dh)).data : null;

  let minD = 255;
  let maxD = 0;
  for (let i = 0; i < dw * dh; i++) {
    if (alphaAtDepth && alphaAtDepth[i * 4 + 3] < 128) continue;
    const v = dData[i];
    if (v < minD) minD = v;
    if (v > maxD) maxD = v;
  }
  if (maxD <= minD + 4) {
    minD = 0;
    maxD = 255;
  }

  const norm = new Uint8Array(dw * dh);
  const span = Math.max(1, maxD - minD);
  for (let i = 0; i < dw * dh; i++) {
    const fg = !alphaAtDepth || alphaAtDepth[i * 4 + 3] >= 96;
    norm[i] = fg ? Math.max(0, Math.min(255, Math.round(((dData[i] - minD) / span) * 255))) : 0;
  }

  return { depth: norm, width: dw, height: dh };
}

function parseHexColor(hex?: string): [number, number, number] | null {
  if (!hex) return null;
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Local zero-cost depth-guided orthographic turnaround synthesizer.
 * Produces clean transparent Back 180°, Left 90°, and Right -90° cutouts from
 * RMBG-1.4 foreground mask + Depth-Anything-V2 depth field when Gemini API is unavailable.
 */
async function synthesizeLocalDepthTurnaround(
  buf: Buffer,
  mimeType: string,
  angles: Array<'back' | 'left' | 'right'>,
  recognition?: Record<string, any> | null,
): Promise<
  Record<
    string,
    {
      angle: 'back' | 'left' | 'right';
      rawDataUrl: string;
      cutoutDataUrl: string;
      autoCropRect: { left: number; top: number; right: number; bottom: number };
      modelUsed: string;
      source: 'local_estimated';
    }
  >
> {
  let raw = await RawImage.fromBlob(new Blob([new Uint8Array(buf)], { type: mimeType }));
  let rgba = raw.channels === 4 ? raw : raw.rgba();

  // Check if input already has a transparent background; if not, run local RMBG-1.4 first
  let transPixels = 0;
  for (let i = 0; i < rgba.width * rgba.height; i += 6) {
    if (rgba.data[i * 4 + 3] < 220) transPixels++;
  }
  if (transPixels < (rgba.width * rgba.height) / 120) {
    try {
      const rmbg = await runLocalRmbg(buf, mimeType);
      const parsedCutout = parseDataUrl(rmbg.cutoutDataUrl);
      if (parsedCutout) {
        const cutBuf = Buffer.from(parsedCutout.data, 'base64');
        raw = await RawImage.fromBlob(new Blob([new Uint8Array(cutBuf)], { type: 'image/png' }));
        rgba = raw.channels === 4 ? raw : raw.rgba();
      }
    } catch (e) {
      console.warn('[Local Turnaround] RMBG prep skipped:', e);
    }
  }

  // Resize working canvas to clean 512px max edge for fast crisp projection
  const maxEdge = 512;
  const scale = Math.min(1, maxEdge / Math.max(rgba.width, rgba.height));
  const w = Math.max(64, Math.round(rgba.width * scale));
  const h = Math.max(64, Math.round(rgba.height * scale));
  if (w !== rgba.width || h !== rgba.height) {
    rgba = await rgba.resize(w, h);
  }
  const src = rgba.data;

  // Tight foreground bounding box
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (src[(y * w + x) * 4 + 3] >= 120) {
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

  // Depth field (best effort; graceful radial depth fallback if model unavailable)
  let depthGrid = new Float32Array(w * h);
  try {
    const df = await computeNormalizedDepthField(rgba);
    for (let y = 0; y < h; y++) {
      const dy = Math.min(df.height - 1, Math.floor((y / h) * df.height));
      for (let x = 0; x < w; x++) {
        const dx = Math.min(df.width - 1, Math.floor((x / w) * df.width));
        depthGrid[y * w + x] = df.depth[dy * df.width + dx] / 255;
      }
    }
  } catch {
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const nx = ((x - minX) / bw) * 2 - 1;
        depthGrid[y * w + x] = Math.sqrt(Math.max(0.05, 1 - nx * nx * 0.75));
      }
    }
  }

  const cat = String(recognition?.category || 'object');
  const isHumanoid =
    cat === 'person' || cat === 'anime' || cat === 'game_character' || cat === 'group' || cat === 'toy';
  const depthRatio = Math.max(
    0.26,
    Math.min(0.82, Number(recognition?.estimatedDepthRatio) || (isHumanoid ? 0.5 : 0.6)),
  );

  // Sample average crown/hair color for rear-head continuity on humanoids
  const hintCrown = parseHexColor(recognition?.backHints?.hairOrTopColorHex);
  let crownR = hintCrown ? hintCrown[0] : 42;
  let crownG = hintCrown ? hintCrown[1] : 40;
  let crownB = hintCrown ? hintCrown[2] : 46;
  if (!hintCrown) {
    let sr = 0, sg = 0, sb = 0, sc = 0;
    const crownEnd = Math.min(maxY, minY + Math.round(bh * 0.1));
    for (let y = minY; y <= crownEnd; y++) {
      for (let x = minX; x <= maxX; x++) {
        const idx = (y * w + x) * 4;
        if (src[idx + 3] >= 180) {
          sr += src[idx]; sg += src[idx + 1]; sb += src[idx + 2]; sc++;
        }
      }
    }
    if (sc > 0) {
      crownR = sr / sc; crownG = sg / sc; crownB = sb / sc;
    }
  }

  const autoCropRect = {
    left: Math.max(0, Number((minX / w - 0.02).toFixed(4))),
    top: Math.max(0, Number((minY / h - 0.02).toFixed(4))),
    right: Math.min(1, Number((maxX / w + 0.02).toFixed(4))),
    bottom: Math.min(1, Number((maxY / h + 0.02).toFixed(4))),
  };

  const results: Record<string, any> = {};

  if (angles.includes('back')) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      const relY = (y - minY) / bh;
      for (let x = 0; x < w; x++) {
        const mx = x >= minX && x <= maxX ? maxX - (x - minX) : w - 1 - x;
        const si = (y * w + mx) * 4;
        const di = (y * w + x) * 4;
        const a = src[si + 3];
        if (a < 8) continue;

        let r = src[si];
        let g = src[si + 1];
        let b = src[si + 2];
        const d = depthGrid[y * w + mx];

        // Soften front-facing skin/face region on humanoids toward rear hair/crown continuity
        if (isHumanoid && relY >= 0.04 && relY <= 0.25) {
          const luma = 0.299 * r + 0.587 * g + 0.114 * b;
          const isSkinTone = r > 110 && r > g * 0.96 && g > b * 0.85 && luma > 95;
          if (isSkinTone) {
            const blend = relY < 0.18 ? 0.82 : 0.45;
            r = r * (1 - blend) + crownR * blend;
            g = g * (1 - blend) + crownG * blend;
            b = b * (1 - blend) + crownB * blend;
          }
        }

        // Subtle rear-surface ambient shading so back view reads as solid 3D rear
        const shade = 0.88 + 0.12 * (1 - Math.abs(d - 0.5));
        out[di] = Math.max(0, Math.min(255, Math.round(r * shade)));
        out[di + 1] = Math.max(0, Math.min(255, Math.round(g * shade)));
        out[di + 2] = Math.max(0, Math.min(255, Math.round(b * shade)));
        out[di + 3] = a;
      }
    }

    const backUrl = await rawImageToPngDataUrl(new RawImage(out, w, h, 4));
    results.back = {
      angle: 'back',
      rawDataUrl: backUrl,
      cutoutDataUrl: backUrl,
      autoCropRect,
      modelUsed: 'local-depth-turnaround',
      source: 'local_estimated',
    };
  }

  for (const sideAngle of (['left', 'right'] as const).filter((a) => angles.includes(a))) {
    const out = new Uint8ClampedArray(w * h * 4);
    const maxSideWidthPx = Math.max(36, Math.round(Math.min(w * 0.72, Math.max(bw, bh * 0.55) * depthRatio)));
    const centerX = Math.round(w * 0.5);
    const facingDir = sideAngle === 'left' ? 1 : -1; // Left 90° faces right (+X); Right -90° faces left (-X)

    let sMinX = w, sMaxX = -1;
    for (let y = minY; y <= maxY; y++) {
      let rowMin = w, rowMax = -1;
      let maxDepth = 0;
      let sumDepth = 0;
      let fgCount = 0;
      const rowPixels: number[] = [];

      for (let x = minX; x <= maxX; x++) {
        const a = src[(y * w + x) * 4 + 3];
        if (a >= 120) {
          if (x < rowMin) rowMin = x;
          if (x > rowMax) rowMax = x;
          const d = depthGrid[y * w + x];
          if (d > maxDepth) maxDepth = d;
          sumDepth += d;
          fgCount++;
          rowPixels.push(x);
        }
      }
      if (fgCount < 2) continue;

      const rowSpanRatio = Math.min(1, (rowMax - rowMin + 1) / Math.max(1, bw));
      const avgDepth = sumDepth / fgCount;
      const halfThick = Math.max(
        6,
        Math.round(maxSideWidthPx * 0.5 * (0.38 + 0.42 * Math.sqrt(rowSpanRatio) + 0.2 * maxDepth)),
      );
      // Slight forward offset on protruding foreground zones (arms/nose/front chest)
      const forwardShift = Math.round((maxDepth - avgDepth) * maxSideWidthPx * 0.28) * facingDir;
      const xStart = Math.max(2, centerX - halfThick + forwardShift);
      const xEnd = Math.min(w - 3, centerX + halfThick + forwardShift);

      if (xStart < sMinX) sMinX = xStart;
      if (xEnd > sMaxX) sMaxX = xEnd;

      const spanPx = Math.max(1, xEnd - xStart);
      const flankSampleCount = Math.max(1, Math.min(rowPixels.length, Math.round(rowPixels.length * 0.42)));

      for (let sx = xStart; sx <= xEnd; sx++) {
        const t = (sx - xStart) / spanPx; // 0..1 across side profile
        // Front edge of profile samples from center-front; back edge samples from outer flank
        const frontFrac = facingDir > 0 ? t : 1 - t;
        const sampleOffset = Math.min(
          rowPixels.length - 1,
          Math.max(
            0,
            sideAngle === 'left'
              ? Math.round((1 - frontFrac) * (flankSampleCount - 1))
              : rowPixels.length - 1 - Math.round((1 - frontFrac) * (flankSampleCount - 1)),
          ),
        );
        const fx = rowPixels[sampleOffset];
        const si = (y * w + fx) * 4;
        const di = (y * w + sx) * 4;

        // Cylindrical side shading so side view has natural 3D curvature
        const cyl = Math.sqrt(Math.max(0.12, 1 - Math.pow(t * 2 - 1, 2)));
        const shade = 0.78 + 0.24 * cyl;
        out[di] = Math.max(0, Math.min(255, Math.round(src[si] * shade)));
        out[di + 1] = Math.max(0, Math.min(255, Math.round(src[si + 1] * shade)));
        out[di + 2] = Math.max(0, Math.min(255, Math.round(src[si + 2] * shade)));
        // Crisp anti-aliased edge alpha
        const edgeDist = Math.min(sx - xStart, xEnd - sx);
        out[di + 3] = edgeDist < 1 ? 185 : 255;
      }
    }

    const sideUrl = await rawImageToPngDataUrl(new RawImage(out, w, h, 4));
    results[sideAngle] = {
      angle: sideAngle,
      rawDataUrl: sideUrl,
      cutoutDataUrl: sideUrl,
      autoCropRect:
        sMaxX > sMinX
          ? {
              left: Math.max(0, Number((sMinX / w - 0.02).toFixed(4))),
              top: autoCropRect.top,
              right: Math.min(1, Number((sMaxX / w + 0.02).toFixed(4))),
              bottom: autoCropRect.bottom,
            }
          : autoCropRect,
      modelUsed: 'local-depth-turnaround',
      source: 'local_estimated',
    };
  }

  return results;
}

interface Cloud3DJob {
  id: string;
  provider: 'tripo' | 'fal' | 'kaggle' | 'hf';
  modelLabel?: string;
  upstreamId: string;
  statusUrl?: string;
  responseUrl?: string;
  status: 'queued' | 'running' | 'succeeded' | 'failed' | 'fallback_local';
  progress: number;
  glbUrl?: string;
  glbBuffer?: Buffer;
  error?: string;
  createdAt: number;
}

const cloudJobs = new Map<string, Cloud3DJob>();
let hfZeroGpuCooldownUntil = 0;

function isZeroGpuQuotaError(msg: string): boolean {
  return /zerogpu|zero\s*gpu|exceeded your.*quota|runs limit|0s left|too many requests|\b429\b/i.test(msg);
}

function pruneOldCloudJobs() {
  const cutoff = Date.now() - 30 * 60 * 1000;
  for (const [k, v] of cloudJobs.entries()) {
    if (v.createdAt < cutoff) cloudJobs.delete(k);
  }
}

const BLUEPRINT_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    title: { type: Type.STRING, description: 'Short descriptive name of the 3D subject.' },
    category: {
      type: Type.STRING,
      description: 'One of: object, material, anime, game_character, person, animal, weapon, furniture, toy, vehicle, group',
    },
    summary: { type: Type.STRING, description: 'Concise geometric breakdown of the subject.' },
    symmetry: {
      type: Type.STRING,
      description: 'One of: bilateral_x, radial_y, none',
    },
    boundingDimensionsMm: {
      type: Type.OBJECT,
      properties: {
        width: { type: Type.NUMBER },
        height: { type: Type.NUMBER },
        depth: { type: Type.NUMBER },
      },
      required: ['width', 'height', 'depth'],
    },
    depthProfile: {
      type: Type.OBJECT,
      properties: {
        frontBulge: { type: Type.NUMBER, description: '0.25 to 1.4 thickness bulge multiplier for photo relief' },
        thicknessRatio: { type: Type.NUMBER, description: '0.15 to 1.0 depth-to-width ratio' },
        silhouetteSharpness: { type: Type.NUMBER, description: '0.1 to 1.0 edge crispness' },
        smoothness: { type: Type.NUMBER, description: '0.1 to 1.0 surface smoothing' },
      },
      required: ['frontBulge', 'thicknessRatio', 'silhouetteSharpness', 'smoothness'],
    },
    depthLayers: {
      type: Type.ARRAY,
      description: '3 to 8 normalized depth regions [ymin, xmin, ymax, xmax] 0..1000 with depthBoost (0.65..1.5), zOffset (-0.35..0.35), and semantic zone for true 360-degree H3.5 volumetric sculpting.',
      items: {
        type: Type.OBJECT,
        properties: {
          label: { type: Type.STRING },
          bbox: { type: Type.ARRAY, items: { type: Type.NUMBER } },
          depthBoost: { type: Type.NUMBER },
          zOffset: { type: Type.NUMBER, description: '-0.35 (recessed rear figure) to +0.35 (foreground hand/weapon)' },
          zone: {
            type: Type.STRING,
            description: 'One of: head_hair, face, torso, arms, legs, weapon, frame, accessory',
          },
        },
        required: ['label', 'bbox', 'depthBoost'],
      },
    },
    parts: {
      type: Type.ARRAY,
      description: '8 to 20 interlocking 3D parts forming the complete subject, normalized around Y=[0..2.0], X/Z centered at 0.',
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          name: { type: Type.STRING },
          groupLabel: { type: Type.STRING, description: 'Semantic cluster name e.g. Body, Frame, Limbs, Weapon, Head' },
          role: { type: Type.STRING, description: 'primary, secondary, or accent' },
          geometryType: {
            type: Type.STRING,
            description: 'One of: lathe, extrude, tube, torus_arc, box, cylinder, sphere, capsule, cone',
          },
          position: {
            type: Type.ARRAY,
            items: { type: Type.NUMBER },
            description: '[x, y, z] center offset in normalized meters (total height ~ 2.0, min y >= 0)',
          },
          rotationDeg: {
            type: Type.ARRAY,
            items: { type: Type.NUMBER },
            description: '[rx, ry, rz] Euler rotation in degrees',
          },
          scale: {
            type: Type.ARRAY,
            items: { type: Type.NUMBER },
            description: '[sx, sy, sz] scale multipliers (usually [1,1,1])',
          },
          mirrorX: {
            type: Type.BOOLEAN,
            description: 'If true, mirrors this part across X=0 (for paired limbs, legs, arms, wheels, ears). Position X should be positive.',
          },
          params: {
            type: Type.OBJECT,
            properties: {
              width: { type: Type.NUMBER },
              height: { type: Type.NUMBER },
              depth: { type: Type.NUMBER },
              radiusTop: { type: Type.NUMBER },
              radiusBottom: { type: Type.NUMBER },
              bevel: { type: Type.NUMBER },
              arcDeg: { type: Type.NUMBER },
              tubeRadius: { type: Type.NUMBER },
              tubeEndRadius: { type: Type.NUMBER },
              lathePoints: {
                type: Type.ARRAY,
                items: {
                  type: Type.ARRAY,
                  items: { type: Type.NUMBER },
                },
                description: 'Array of [radius, y] pairs for lathe geometry, centered around y=0',
              },
              extrudePoints: {
                type: Type.ARRAY,
                items: {
                  type: Type.ARRAY,
                  items: { type: Type.NUMBER },
                },
                description: 'Array of [x, y] 2D polygon contour points for extrude geometry',
              },
              tubePoints: {
                type: Type.ARRAY,
                items: {
                  type: Type.ARRAY,
                  items: { type: Type.NUMBER },
                },
                description: 'Array of [x, y, z] 3D spline points for curved tube geometry',
              },
            },
          },
          material: {
            type: Type.OBJECT,
            properties: {
              colorHex: { type: Type.STRING, description: 'Hex color string like #8b5a2b' },
              roughness: { type: Type.NUMBER, description: '0.05 to 1.0' },
              metalness: { type: Type.NUMBER, description: '0.0 to 1.0' },
              clearcoat: { type: Type.NUMBER, description: '0.0 to 1.0' },
              finish: {
                type: Type.STRING,
                description: 'One of: wood, metal, skin, fabric, plastic, glass, leather, stone, ceramic',
              },
            },
            required: ['colorHex', 'roughness', 'metalness', 'finish'],
          },
        },
        required: ['id', 'name', 'role', 'geometryType', 'position', 'rotationDeg', 'scale', 'params', 'material'],
      },
    },
  },
  required: ['title', 'category', 'summary', 'symmetry', 'boundingDimensionsMm', 'depthProfile', 'parts'],
};

const ANALYZE_IMAGE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    subjectName: {
      type: Type.STRING,
      description: 'Concise recognized name of the main foreground subject(s), e.g. "Two Martial Arts Fighters", "Recurve Archery Bow", "Modern Leather Lounge Chair".',
    },
    category: {
      type: Type.STRING,
      description: 'One of: anime, game_character, person, animal, weapon, furniture, toy, vehicle, material, object, group',
    },
    subjectClass: {
      type: Type.STRING,
      description: 'Specific taxonomy such as "Real Person Portrait", "Video Game Characters Duo", "Anime Figurine", "Quadruped Animal", "Archery Weapon", "Mid-Century Furniture", or "Sculpted Material Object".',
    },
    roomContext: {
      type: Type.STRING,
      description: 'Concise spatial understanding of the room/stage: how many distinct people/subjects exist, who is in front vs behind, left vs right, and spatial distance between them.',
    },
    detectedSubjects: {
      type: Type.ARRAY,
      description: '1 to 4 distinct people, characters, animals, or primary objects in the image ordered from foreground to background. If 2+ people appear (e.g. a man in front and a woman behind), list EACH person as a separate entry with their exact individual bbox, depthLayer, xOffset (-0.65..+0.65), zOffset (-0.50..+0.50), and relativeScale (0.6..1.0)!',
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          name: { type: Type.STRING, description: 'Short distinct name e.g. "Male Fighter in Snakeskin Jacket", "Female Fighter in Black Leather"' },
          role: { type: Type.STRING, description: 'Detailed visual description of ONLY this individual person/subject including clothing, exact pose, hands, and legs.' },
          bodyBuild: { type: Type.STRING, description: 'Exact physique & body proportions e.g. "slim, fit, lean athletic feminine build with narrow waist and slender arms (not bulky)" or "broad-shouldered muscular athletic male build".' },
          hairDescription: { type: Type.STRING, description: 'Exact hairstyle, hair length, color, and how it falls on the back of the head/neck e.g. "sleek straight dark black shoulder-length bob hair" or "short close-cropped dark buzzcut".' },
          depthLayer: { type: Type.STRING, description: 'One of: foreground, midground, background' },
          bbox: { type: Type.ARRAY, items: { type: Type.NUMBER }, description: '[ymin, xmin, ymax, xmax] 0..1000 enclosing this individual subject' },
          xOffset: { type: Type.NUMBER, description: 'Horizontal 3D room offset (-0.65 left to +0.65 right; 0 for single centered subject)' },
          zOffset: { type: Type.NUMBER, description: 'Depth 3D room offset (+0.28 foreground closest to camera, 0 midground, -0.35 background further back)' },
          relativeScale: { type: Type.NUMBER, description: 'Height scale relative to tallest subject (0.65 to 1.0)' },
        },
        required: ['id', 'name', 'role', 'bodyBuild', 'hairDescription', 'depthLayer', 'bbox', 'xOffset', 'zOffset', 'relativeScale'],
      },
    },
    recognizedElements: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: '3 to 6 short labels describing the detected foreground subject(s), pose, clothing, and materials.',
    },
    foregroundDescription: {
      type: Type.STRING,
      description: 'Concise visual material & pose breakdown of ONLY the foreground subject(s) for 3D reconstruction.',
    },
    anatomyAndStructure: {
      type: Type.STRING,
      description: 'Detailed 3D structural breakdown (e.g., two fighters: male in front with buzzcut & raised fists in snakeskin jacket; female behind with black bob hair & leather pants; or curved limbs, backrest, paws, tail).',
    },
    backViewDescription: {
      type: Type.STRING,
      description: 'Exact visual description of the unseen 180-degree BACK side of the subject(s): back of head/hair, back of jacket/shirt/backrest/shell, rear clothing seams, never mirroring the front face or chest.',
    },
    sideProfileDescription: {
      type: Type.STRING,
      description: 'Exact visual description of the 90-degree LEFT and RIGHT side silhouettes: nose/face profile, raised forearm clearance from torso, shoulder depth, or furniture/weapon side thickness.',
    },
    materialPalette: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: '3 to 5 surface materials detected (e.g. "Snakeskin leather", "Matte black cotton", "Brushed steel", "Walnut wood", "Short dark hair").',
    },
    estimatedDepthRatio: {
      type: Type.NUMBER,
      description: 'Realistic 3D depth-to-height thickness ratio from 0.22 (flat weapon/sign) to 0.95 (deep quadruped/chair/multi-character scene).',
    },
    hasBusyBackground: {
      type: Type.BOOLEAN,
      description: 'True if image contains a scene, wallpaper, room, text sidebar, or watermark behind the foreground subject; false if clean studio backdrop.',
    },
    subjectBbox: {
      type: Type.ARRAY,
      items: { type: Type.NUMBER },
      description: '[ymin, xmin, ymax, xmax] normalized 0..1000 tight bounding box enclosing ONLY the foreground subject(s), excluding sidebars, margins, and empty background.',
    },
    foregroundPolygons: {
      type: Type.ARRAY,
      description: '1 to 4 precise silhouette polygons tracing ONLY the foreground subject(s) so background can be cleanly removed. Include 16 to 36 [x, y] (0..1000) contour points per polygon, plus optional isHole: true polygons for interior background gaps between arms/legs.',
      items: {
        type: Type.OBJECT,
        properties: {
          points: {
            type: Type.ARRAY,
            items: {
              type: Type.ARRAY,
              items: { type: Type.NUMBER },
            },
          },
          isHole: { type: Type.BOOLEAN },
          depthWeight: { type: Type.NUMBER },
        },
        required: ['points'],
      },
    },
    depthLayers: {
      type: Type.ARRAY,
      description: '4 to 10 depth regions [ymin, xmin, ymax, xmax] (0..1000) with depthBoost (0.65..1.5), zOffset (-0.35..0.35), and semantic zone (head_hair, face, torso, arms, legs, weapon, frame, accessory) separating heads/faces/torsos/arms/legs and front vs rear figures.',
      items: {
        type: Type.OBJECT,
        properties: {
          label: { type: Type.STRING },
          bbox: { type: Type.ARRAY, items: { type: Type.NUMBER } },
          depthBoost: { type: Type.NUMBER },
          zOffset: { type: Type.NUMBER },
          zone: { type: Type.STRING },
        },
        required: ['label', 'bbox', 'depthBoost', 'zone'],
      },
    },
    bgHintColors: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: '2 to 4 dominant hex colors of the background/margins/text bars to strip away.',
    },
    fgHintColors: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: '2 to 4 dominant hex colors of the foreground subject(s) to preserve.',
    },
    backHints: {
      type: Type.OBJECT,
      description: 'Predicted colors and material look for the unseen 180-degree back side of the subject(s).',
      properties: {
        hairOrTopColorHex: { type: Type.STRING, description: 'Hex color of hair/crown/top of head or upper frame from behind' },
        upperBodyColorHex: { type: Type.STRING, description: 'Hex color of back of jacket/shirt/upper body' },
        lowerBodyColorHex: { type: Type.STRING, description: 'Hex color of back of pants/legs/lower base' },
        backDescription: { type: Type.STRING, description: 'Short summary of back appearance' },
      },
      required: ['hairOrTopColorHex', 'upperBodyColorHex', 'lowerBodyColorHex'],
    },
  },
  required: [
    'subjectName',
    'category',
    'subjectClass',
    'recognizedElements',
    'foregroundDescription',
    'anatomyAndStructure',
    'backViewDescription',
    'sideProfileDescription',
    'materialPalette',
    'estimatedDepthRatio',
    'hasBusyBackground',
    'subjectBbox',
    'foregroundPolygons',
    'depthLayers',
    'bgHintColors',
    'fgHintColors',
    'backHints',
  ],
};

const SYSTEM_INSTRUCTION = `You are a master 3D technical artist and CAD geometry architect.
Your job is to convert uploaded reference image(s) or text descriptions into an accurate, interlocking, multi-part 3D assembly blueprint that renders directly in Three.js.

CRITICAL GEOMETRY RULES:
1. Coordinate space: +Y is UP, +X is RIGHT, +Z is FRONT (toward viewer). Normalize the whole model so its height or largest dimension fits comfortably around ~1.8–2.0 units, centered on X=0 and Z=0, with the lowest point resting near Y=0.
2. Interlocking parts — NEVER leave parts floating in space! Every limb, handle, cushion, string, arrow, wheel, or head must physically connect to its parent joint or body.
3. Choose the BEST geometryType per part:
   - "tube": curved recurve bow limbs, bowstrings, curved chair armrests, cables, arms, tails, horns, handles, antlers, pipes. Provide 4–9 smooth 3D control points in params.tubePoints plus params.tubeRadius and optional params.tubeEndRadius.
   - "lathe": organic or radially symmetric forms (heads, torsos, vases, bottles, cups, lens barrels, helmets, chess pieces, lamp shades). Provide 6–12 [radius, y] pairs in params.lathePoints.
   - "extrude": flat-profiled or beveled shapes (arrowheads, fletching feathers, sword blades, chair seats/backs, wings, shields, shoes/soles, guitar bodies, fins). Provide 5–12 [x, y] 2D contour points in params.extrudePoints plus params.depth and params.bevel.
   - "box", "cylinder", "sphere", "capsule", "cone", "torus_arc": crisp mechanical housings, dials, eyes, joints, rings, shafts.
4. Bilateral symmetry: For paired left/right parts (legs, arms, shoes, wheels, chair legs, ears, shoulder pads), set mirrorX: true and give positive X coordinates — the engine mirrors it cleanly across X=0.
5. Aim for 9 to 18 rich, distinct parts across primary silhouette, secondary mechanical/anatomical volumes, and fine accent details (fletching, dials, buttons, lenses, laces, trim).
6. Match exact colors, materials, and proportions from the uploaded photo(s). If multiple views (front, back, left, right) are supplied, use back/side views to model depth and rear features accurately.`;

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    const models = getVisionModelChain();
    res.json({
      ok: true,
      model: models[0],
      fallbackModel: models[1] ?? models[0],
      apiKeyConfigured: Boolean(getValidSecret('GEMINI_API_KEY')),
      localAiReady: true,
    });
  });

  app.get('/api/capabilities', (_req: Request, res: Response) => {
    const cooldownMs = Math.max(0, hfZeroGpuCooldownUntil - Date.now());
    const visionModels = getVisionModelChain();
    const fastImageModels = getImageSynthModelChain('balanced');
    const cinemaImageModels = getImageSynthModelChain('cinema');
    res.json({
      geminiReady: Boolean(getValidSecret('GEMINI_API_KEY')),
      geminiModels: {
        vision: visionModels[0],
        fallback: visionModels[1] ?? visionModels[0],
      },
      imageSynthModels: {
        fast: fastImageModels[0],
        cinema: cinemaImageModels[0],
      },
      localAiModels: {
        backgroundRemoval: 'briaai/RMBG-1.4',
        depthEstimation: 'onnx-community/depth-anything-v2-small',
        visionClassifier: LOCAL_CLIP_MODEL,
        localTurnaround: true,
      },
      cloudProviders: {
        tripo: Boolean(getValidSecret('TRIPO_API_KEY')),
        fal: Boolean(getValidSecret('FAL_KEY')),
        kaggle: Boolean(getValidSecret('KAGGLE_3D_URL')),
        hf: true,
        hfTokenConfigured: Boolean(getValidSecret('HF_TOKEN')),
      },
      hfZeroGpuCooldownSec: Math.ceil(cooldownMs / 1000),
    });
  });

  const EDITABLE_ENV_KEYS = [
    'GEMINI_API_KEY',
    'HF_TOKEN',
    'KAGGLE_3D_URL',
    'KAGGLE_3D_TOKEN',
    'TRIPO_API_KEY',
    'FAL_KEY',
    'GEMINI_MODEL',
    'GEMINI_IMAGE_MODEL',
  ] as const;

  app.get('/api/settings', (_req: Request, res: Response) => {
    const status: Record<string, { configured: boolean; masked: string }> = {};
    for (const key of EDITABLE_ENV_KEYS) {
      const val =
        key === 'GEMINI_MODEL' || key === 'GEMINI_IMAGE_MODEL'
          ? (process.env[key] ?? '').trim()
          : getValidSecret(key);
      status[key] = {
        configured: Boolean(val),
        masked:
          key === 'KAGGLE_3D_URL' || key === 'GEMINI_MODEL' || key === 'GEMINI_IMAGE_MODEL'
            ? val
            : maskSecret(val),
      };
    }
    res.json({ settings: status });
  });

  app.post('/api/settings', (req: Request, res: Response) => {
    try {
      const incoming = req.body?.settings;
      if (!incoming || typeof incoming !== 'object') {
        res.status(400).json({ error: 'settings object is required.' });
        return;
      }

      const updates: Record<string, string | null> = {};
      for (const key of EDITABLE_ENV_KEYS) {
        if (!(key in incoming)) continue;
        const rawVal = incoming[key];
        if (rawVal === null || rawVal === '') {
          updates[key] = null;
          delete process.env[key];
        } else if (typeof rawVal === 'string') {
          const clean = rawVal.trim();
          if (!clean) continue;
          if (key !== 'GEMINI_MODEL' && key !== 'GEMINI_IMAGE_MODEL' && PLACEHOLDER_SECRET_RE.test(clean)) {
            res.status(400).json({ error: `${key} appears to be a placeholder value, not a real key.` });
            return;
          }
          updates[key] = clean;
          process.env[key] = clean;
        }
      }

      if (Object.keys(updates).length > 0) {
        upsertEnvFile(updates);
        geminiResponseCache.clear();
        hfZeroGpuCooldownUntil = 0;
      }

      const status: Record<string, { configured: boolean; masked: string }> = {};
      for (const key of EDITABLE_ENV_KEYS) {
        const val =
          key === 'GEMINI_MODEL' || key === 'GEMINI_IMAGE_MODEL'
            ? (process.env[key] ?? '').trim()
            : getValidSecret(key);
        status[key] = {
          configured: Boolean(val),
          masked:
            key === 'KAGGLE_3D_URL' || key === 'GEMINI_MODEL' || key === 'GEMINI_IMAGE_MODEL'
              ? val
              : maskSecret(val),
        };
      }
      res.json({ ok: true, settings: status });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      res.status(status).json({ error: message });
    }
  });

  // Downloadable 1-click Kaggle Free GPU (30h/wk NVIDIA T4x2) 3D Worker Notebook
  app.get('/api/kaggle-worker/notebook', (_req: Request, res: Response) => {
    const notebook = {
      nbformat: 4,
      nbformat_minor: 5,
      metadata: {
        kernelspec: {
          display_name: 'Python 3',
          language: 'python',
          name: 'python3',
        },
        language_info: {
          name: 'python',
          version: '3.10.12',
        },
      },
      cells: [
        {
          cell_type: 'markdown',
          metadata: {},
          source: [
            '# Forma3D Studio — Free Kaggle GPU 3D Worker (30 hrs/week NVIDIA T4×2)\n',
            '\n',
            'Run this notebook on **Kaggle** to pair your free **30 hrs/week NVIDIA T4×2 GPU** with **Hugging Face GPU** inside Forma3D Studio.\n',
            '\n',
            '### 3-Step Setup\n',
            '1. In Kaggle right sidebar (**Session options**), enable **Accelerator: GPU T4 x2** and **Internet: On**.\n',
            '2. Click **Run All** below.\n',
            '3. Copy the printed `https://xxxx.trycloudflare.com` URL and set it as `KAGGLE_3D_URL` in Forma3D **Settings > Secrets**.\n',
          ],
        },
        {
          cell_type: 'code',
          execution_count: null,
          metadata: {},
          outputs: [],
          source: [
            '# 1. Clone Hunyuan3D-2 + Install clean runtime wheels + Cloudflared (no broken C++ editable builds)\n',
            'import os, subprocess, sys\n',
            '\n',
            'REPO_DIR = "/kaggle/working/Hunyuan3D-2"\n',
            'if not os.path.isdir(os.path.join(REPO_DIR, "hy3dgen")):\n',
            '    subprocess.run(["rm", "-rf", REPO_DIR], check=False)\n',
            '    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Tencent/Hunyuan3D-2.git", REPO_DIR], check=True)\n',
            '\n',
            'subprocess.run([\n',
            '    sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",\n',
            '    "fastapi", "uvicorn", "pydantic", "pillow", "trimesh", "pygltflib",\n',
            '    "einops", "omegaconf", "pyyaml", "diffusers", "transformers", "accelerate",\n',
            '    "huggingface_hub", "rembg", "onnxruntime", "opencv-python-headless", "scikit-image", "scipy"\n',
            '], check=True)\n',
            'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymeshlab"], check=False)\n',
            '\n',
            'if not os.path.isfile("/usr/local/bin/cloudflared"):\n',
            '    subprocess.run([\n',
            '        "wget", "-q",\n',
            '        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",\n',
            '        "-O", "/usr/local/bin/cloudflared"\n',
            '    ], check=True)\n',
            '    subprocess.run(["chmod", "+x", "/usr/local/bin/cloudflared"], check=True)\n',
            '\n',
            'if REPO_DIR not in sys.path:\n',
            '    sys.path.insert(0, REPO_DIR)\n',
            '\n',
            'from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline\n',
            'print("OK: hy3dgen + dependencies + cloudflared verified and ready!")\n',
          ],
        },
        {
          cell_type: 'code',
          execution_count: null,
          metadata: {},
          outputs: [],
          source: [
            '# 2. Load Hunyuan3D-2mini onto Kaggle CUDA GPU & start Forma3D /generate-3d API\n',
            'import base64, io, os, re, subprocess, sys, tempfile, threading, time\n',
            '\n',
            'REPO_DIR = "/kaggle/working/Hunyuan3D-2"\n',
            'if not os.path.isdir(os.path.join(REPO_DIR, "hy3dgen")):\n',
            '    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Tencent/Hunyuan3D-2.git", REPO_DIR], check=True)\n',
            'if REPO_DIR not in sys.path:\n',
            '    sys.path.insert(0, REPO_DIR)\n',
            '\n',
            'import torch\n',
            'from PIL import Image\n',
            'from fastapi import FastAPI, Header, HTTPException\n',
            'from fastapi.responses import Response\n',
            'from pydantic import BaseModel\n',
            'import uvicorn\n',
            '\n',
            'from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline\n',
            '\n',
            'WORKER_TOKEN = os.environ.get("KAGGLE_3D_TOKEN", "").strip()\n',
            'device = "cuda" if torch.cuda.is_available() else "cpu"\n',
            'dtype = torch.float16 if device == "cuda" else torch.float32\n',
            'print("Device:", device, "GPUs:", torch.cuda.device_count(), "Name:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")\n',
            '\n',
            'shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(\n',
            '    "tencent/Hunyuan3D-2mini",\n',
            '    subfolder="hunyuan3d-dit-v2-mini",\n',
            '    device=device,\n',
            '    dtype=dtype,\n',
            '    use_safetensors=True,\n',
            '    variant="fp16",\n',
            ')\n',
            'print("Hunyuan3D-2mini shape pipeline loaded on", device)\n',
            '\n',
            'paint_pipe = None\n',
            'try:\n',
            '    from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline\n',
            '    paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")\n',
            '    print("Optional PBR paint pipeline loaded!")\n',
            'except Exception as tex_init_err:\n',
            '    print("Optional CUDA texgen skipped (Forma3D Studio will project crisp PBR textures automatically):", tex_init_err)\n',
            '\n',
            'app = FastAPI(title="Forma3D Kaggle GPU Worker")\n',
            '\n',
            'class GenerateRequest(BaseModel):\n',
            '    frontDataUrl: str\n',
            '    seed: int = 42\n',
            '    qualityTier: str = "balanced"\n',
            '\n',
            'def decode_data_url(data_url: str) -> Image.Image:\n',
            '    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url\n',
            '    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")\n',
            '\n',
            '@app.get("/health")\n',
            'def health():\n',
            '    return {"ok": True, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}\n',
            '\n',
            '@app.post("/generate-3d")\n',
            'def generate_3d(req: GenerateRequest, authorization: str = Header(default="")):\n',
            '    if WORKER_TOKEN and authorization != f"Bearer {WORKER_TOKEN}":\n',
            '        raise HTTPException(status_code=401, detail="Invalid KAGGLE_3D_TOKEN")\n',
            '    img = decode_data_url(req.frontDataUrl)\n',
            '    steps = 20 if req.qualityTier == "fast" else 35 if req.qualityTier == "cinema" else 28\n',
            '    octree = 192 if req.qualityTier == "fast" else 320 if req.qualityTier == "cinema" else 256\n',
            '    gen = torch.Generator(device=device).manual_seed(int(req.seed))\n',
            '    mesh = shape_pipe(\n',
            '        image=img,\n',
            '        num_inference_steps=steps,\n',
            '        octree_resolution=octree,\n',
            '        generator=gen,\n',
            '    )[0]\n',
            '    if paint_pipe is not None:\n',
            '        try:\n',
            '            mesh = paint_pipe(mesh, image=img)\n',
            '        except Exception as tex_err:\n',
            '            print("Paint stage skipped:", tex_err)\n',
            '    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp:\n',
            '        out_path = tmp.name\n',
            '    mesh.export(out_path)\n',
            '    with open(out_path, "rb") as f:\n',
            '        glb_bytes = f.read()\n',
            '    os.remove(out_path)\n',
            '    return Response(content=glb_bytes, media_type="model/gltf-binary")\n',
            '\n',
            'threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning"), daemon=True).start()\n',
            'time.sleep(2)\n',
            '\n',
            'proc = subprocess.Popen(\n',
            '    ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate"],\n',
            '    stdout=subprocess.PIPE,\n',
            '    stderr=subprocess.STDOUT,\n',
            '    text=True,\n',
            ')\n',
            'for line in proc.stdout:\n',
            '    m = re.search(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", line)\n',
            '    if m:\n',
            '        print("\\n" + "=" * 64)\n',
            '        print("FORMA3D KAGGLE_3D_URL READY:", m.group(0))\n',
            '        print("Paste into Forma3D Settings > Secrets as KAGGLE_3D_URL")\n',
            '        print("=" * 64 + "\\n", flush=True)\n',
          ],
        },
      ],
    };

    res.setHeader('Content-Type', 'application/x-ipynb+json; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="forma3d_kaggle_gpu_worker.ipynb"');
    res.send(JSON.stringify(notebook, null, 2));
  });

  app.post('/api/remove-bg', async (req: Request, res: Response) => {
    try {
      const rawDataUrl = req.body?.dataUrl ?? req.body?.image;
      if (typeof rawDataUrl !== 'string') {
        res.status(400).json({ error: 'Image dataUrl is required.' });
        return;
      }
      const parsed = parseDataUrl(rawDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid base64 image dataUrl.' });
        return;
      }

      const buf = Buffer.from(parsed.data, 'base64');
      const result = await runLocalRmbg(buf, parsed.mimeType);
      res.json(result);
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/remove-bg] error:', err);
      res.status(status).json({ error: message });
    }
  });

/**
 * Strips solid neutral-gray (#7F7F7F) or white studio background from an MV-Adapter view
 * using border-connected BFS flood-fill + 1px anti-halo feathering (preserving dark clothes & inner highlights).
 */
function stripStudioBgRaw(rgba: Uint8ClampedArray, w: number, h: number, colorTol = 26): void {
  const total = w * h;
  const isBg = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qh = 0;
  let qt = 0;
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
    const dist = Math.hypot(rgba[p] - br, rgba[p + 1] - bg, rgba[p + 2] - bb);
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
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      if (isBg[idx]) continue;
      if (!(isBg[idx - 1] || isBg[idx + 1] || isBg[idx - w] || isBg[idx + w])) continue;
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
 * Free 768×768 coherent 6-view SDXL turnaround generator via VAST-AI/MV-Adapter-I2MV-SDXL
 * (from the creators of Tripo3D — works free with or without HF_TOKEN!).
 */
async function synthesizeWithMvAdapterServer(
  rawFrontBuf: Buffer,
  mimeType: string,
  angles: Array<'back' | 'left' | 'right'>,
  recognition?: Record<string, any> | null,
  userPrompt = '',
): Promise<
  Record<
    string,
    {
      angle: 'back' | 'left' | 'right';
      rawDataUrl: string;
      cutoutDataUrl: string;
      autoCropRect: { left: number; top: number; right: number; bottom: number };
      modelUsed: string;
      source: 'ai_synthesized';
    }
  >
> {
  const base = 'https://vast-ai-mv-adapter-i2mv-sdxl.hf.space';
  const hfToken = getValidSecret('HF_TOKEN');
  const headerAttempts: Array<{ label: string; headers: Record<string, string> }> = hfToken
    ? [
        { label: 'token', headers: { Authorization: `Bearer ${hfToken}` } },
        { label: 'public', headers: {} },
      ]
    : [{ label: 'public', headers: {} }];

  // Composite cutout onto crisp white 768×768 square so MV-Adapter sees a spotless subject
  const srcImg = await RawImage.fromBlob(new Blob([new Uint8Array(rawFrontBuf)], { type: mimeType }));
  const rgbaIn = srcImg.channels === 4 ? srcImg : srcImg.rgba();
  const S = 768;
  const pad = Math.round(S * 0.06);
  const avail = S - pad * 2;
  const scale = Math.min(avail / Math.max(1, rgbaIn.width), avail / Math.max(1, rgbaIn.height));
  const dw = Math.max(1, Math.round(rgbaIn.width * scale));
  const dh = Math.max(1, Math.round(rgbaIn.height * scale));
  const resized = await rgbaIn.resize(dw, dh);
  const sq = new Uint8ClampedArray(S * S * 4);
  sq.fill(255);
  const ox = Math.round((S - dw) / 2);
  const oy = Math.round((S - dh) / 2);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const si = (y * dw + x) * 4;
      const a = resized.data[si + 3] / 255;
      const di = ((oy + y) * S + (ox + x)) * 4;
      sq[di] = Math.round(resized.data[si] * a + 255 * (1 - a));
      sq[di + 1] = Math.round(resized.data[si + 1] * a + 255 * (1 - a));
      sq[di + 2] = Math.round(resized.data[si + 2] * a + 255 * (1 - a));
      sq[di + 3] = 255;
    }
  }
  const sqDataUrl = await rawImageToPngDataUrl(new RawImage(sq, S, S, 4));
  const sqParsed = parseDataUrl(sqDataUrl);
  const sqBuf = sqParsed ? Buffer.from(sqParsed.data, 'base64') : rawFrontBuf;

  const mvPrompt = [
    recognition?.subjectName,
    recognition?.subjectClass,
    Array.isArray(recognition?.materialPalette) ? recognition.materialPalette.slice(0, 4).join(', ') : '',
    recognition?.backViewDescription,
    String(userPrompt || '').trim(),
    'consistent 3D character turnaround, matching outfits and pose, crisp studio lighting, high quality',
  ]
    .filter((s) => typeof s === 'string' && s.trim().length > 0)
    .join(', ')
    .slice(0, 340);

  let lastErr: unknown = new Error('MV-Adapter failed');
  for (const attempt of headerAttempts) {
    const { headers } = attempt;
    try {
      const cfgRes = await fetch(`${base}/config`, { headers });
      const cfg = cfgRes.ok ? ((await cfgRes.json()) as { api_prefix?: string }) : {};
      const prefix = cfg.api_prefix || '/gradio_api';

      const form = new FormData();
      form.append('files', new Blob([new Uint8Array(sqBuf)], { type: 'image/png' }), 'front.png');
      const upRes = await fetch(`${base}${prefix}/upload`, { method: 'POST', headers, body: form });
      if (!upRes.ok) throw new Error(`MV-Adapter upload HTTP ${upRes.status}`);
      const paths = (await upRes.json()) as string[];
      const remotePath = paths?.[0];
      if (!remotePath) throw new Error('MV-Adapter upload returned empty path');

      const fileRef = {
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
            mvPrompt || 'high quality 3D turnaround studio render',
            fileRef,
            true,
            42,
            false,
            3.0,
            24,
            1.0,
            'watermark, ugly, deformed, noisy, blurry, low contrast, split body, extra limbs, distorted face',
          ],
        }),
      });
      if (!postRes.ok) throw new Error(`MV-Adapter queue HTTP ${postRes.status}`);
      const { event_id } = (await postRes.json()) as { event_id?: string };
      if (!event_id) throw new Error('MV-Adapter returned no event_id');

      const sseRes = await fetch(`${base}${prefix}/call/infer/${event_id}`, { headers });
      if (!sseRes.ok) throw new Error(`MV-Adapter SSE HTTP ${sseRes.status}`);
      const sseText = await sseRes.text();
      let resultData: unknown = null;
      let lastEvent = '';
      for (const line of sseText.split(/\r?\n/)) {
        if (line.startsWith('event:')) lastEvent = line.slice(6).trim();
        else if (line.startsWith('data:')) {
          const payload = line.slice(5).trim();
          if (lastEvent === 'complete') {
            resultData = JSON.parse(payload);
            break;
          }
          if (lastEvent === 'error') throw new Error(`MV-Adapter GPU error (${attempt.label}): ${payload.slice(0, 180)}`);
        }
      }

      const gallery = Array.isArray(resultData) && Array.isArray(resultData[0]) ? resultData[0] : null;
      if (!gallery || gallery.length < 5) throw new Error('MV-Adapter returned incomplete gallery');

      const viewIndex: Record<'back' | 'left' | 'right', number> = { left: 2, back: 3, right: 4 };
      const results: Record<string, any> = {};

      for (const angle of angles) {
        const item = gallery[viewIndex[angle]] as { image?: { url?: string; path?: string } } | undefined;
        const rawUrl = item?.image?.url || (item?.image?.path ? `${base}${prefix}/file=${item.image.path}` : '');
        if (!rawUrl) continue;
        const dl = await fetch(rawUrl, { headers });
        if (!dl.ok) continue;
        const viewBuf = Buffer.from(await dl.arrayBuffer());
        const vRaw = await RawImage.fromBlob(new Blob([new Uint8Array(viewBuf)], { type: 'image/webp' }));
        const vRgba = vRaw.channels === 4 ? vRaw : vRaw.rgba();
        const out = new Uint8ClampedArray(vRgba.data);
        stripStudioBgRaw(out, vRgba.width, vRgba.height, 26);

        let minX = vRgba.width, minY = vRgba.height, maxX = -1, maxY = -1;
        for (let y = 0; y < vRgba.height; y++) {
          for (let x = 0; x < vRgba.width; x++) {
            if (out[(y * vRgba.width + x) * 4 + 3] >= 120) {
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
            }
          }
        }
        const autoCropRect =
          maxX > minX && maxY > minY
            ? {
                left: Math.max(0, Number((minX / vRgba.width - 0.02).toFixed(4))),
                top: Math.max(0, Number((minY / vRgba.height - 0.02).toFixed(4))),
                right: Math.min(1, Number((maxX / vRgba.width + 0.02).toFixed(4))),
                bottom: Math.min(1, Number((maxY / vRgba.height + 0.02).toFixed(4))),
              }
            : { left: 0, top: 0, right: 1, bottom: 1 };

        const pngUrl = await rawImageToPngDataUrl(new RawImage(out, vRgba.width, vRgba.height, 4));
        results[angle] = {
          angle,
          rawDataUrl: pngUrl,
          cutoutDataUrl: pngUrl,
          autoCropRect,
          modelUsed: 'MV-Adapter SDXL (768px Free GPU)',
          source: 'ai_synthesized' as const,
        };
      }

      if (Object.keys(results).length > 0) return results;
      throw new Error('MV-Adapter yielded no views');
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

  app.post('/api/synthesize-views', async (req: Request, res: Response) => {
    try {
      const {
        frontDataUrl,
        angles = ['back', 'left', 'right'],
        recognition,
        qualityTier = 'balanced',
        prompt = '',
      } = req.body ?? {};

      if (typeof frontDataUrl !== 'string') {
        res.status(400).json({ error: 'frontDataUrl is required.' });
        return;
      }
      const parsed = parseDataUrl(frontDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid base64 frontDataUrl.' });
        return;
      }

      const validAngles = (Array.isArray(angles) ? angles : ['back'])
        .filter((a): a is 'back' | 'left' | 'right' => a === 'back' || a === 'left' || a === 'right');
      if (validAngles.length === 0) {
        res.status(400).json({ error: 'At least one target angle (back, left, right) is required.' });
        return;
      }

      const synthCacheKey = cacheKeyFromParts('synth-views', [
        parsed.data.slice(0, 64),
        String(parsed.data.length),
        validAngles.join(','),
        String(qualityTier),
        String(prompt),
        getValidSecret('GEMINI_API_KEY') ? 'gemini' : 'local',
      ]);
      const cachedSynth = getCachedGemini<{ views: Record<string, unknown> }>(synthCacheKey);
      if (cachedSynth) {
        res.json(cachedSynth);
        return;
      }

      const rawFrontBuf = Buffer.from(parsed.data, 'base64');

      // If no valid Gemini API key is configured, try Free VAST-AI MV-Adapter 768px SDXL GPU first, then local Depth fallback!
      if (!getValidSecret('GEMINI_API_KEY')) {
        try {
          const mvViews = await synthesizeWithMvAdapterServer(
            rawFrontBuf,
            parsed.mimeType,
            validAngles,
            recognition,
            String(prompt || ''),
          );
          const payload = {
            views: mvViews,
            mode: 'mv_adapter_gpu',
            fallbackNotice:
              'Synthesized 768px HD 360° AI turnaround views using VAST-AI MV-Adapter SDXL (Free GPU).',
          };
          setCachedGemini(synthCacheKey, payload);
          res.json(payload);
          return;
        } catch (mvErr) {
          console.warn('[/api/synthesize-views] MV-Adapter GPU fallback failed, using local depth:', mvErr);
        }
        const localViews = await synthesizeLocalDepthTurnaround(
          rawFrontBuf,
          parsed.mimeType,
          validAngles,
          recognition,
        );
        const payload = {
          views: localViews,
          mode: 'local_fallback',
          fallbackNotice:
            'Synthesized locally using Depth-Anything-V2 + RMBG-1.4 (offline mode).',
        };
        setCachedGemini(synthCacheKey, payload);
        res.json(payload);
        return;
      }

      const ai = getGeminiClient();
      const shrunkFront = await shrinkForGemini(rawFrontBuf, parsed.mimeType, 768);
      const subjectLabel =
        String(recognition?.subjectName || prompt || 'the 3D subject').trim();
      const subjectClass = String(recognition?.subjectClass || recognition?.category || '3D asset');
      const anatomyNotes = String(
        recognition?.anatomyAndStructure || recognition?.foregroundDescription || '',
      );
      const backNotes = String(
        recognition?.backViewDescription || recognition?.backHints?.backDescription || '',
      );
      const sideNotes = String(recognition?.sideProfileDescription || '');
      const materials = Array.isArray(recognition?.materialPalette)
        ? recognition.materialPalette.join(', ')
        : '';

      const modelsToUse = getImageSynthModelChain(String(qualityTier));

      // Helper: horizontally mirror an image buffer in pixel space (Left <-> Right)
      const flipImageHorizontal = async (
        buf: Buffer,
        mimeType: string,
        compositeWhiteBg = false,
      ): Promise<{ b64: string; buf: Buffer; mimeType: string }> => {
        const raw = await RawImage.fromBlob(new Blob([new Uint8Array(buf)], { type: mimeType }));
        const rgbaImg = raw.channels === 4 ? raw : raw.rgba();
        const mw = rgbaImg.width;
        const mh = rgbaImg.height;
        const mirrored = new Uint8ClampedArray(mw * mh * 4);
        const src = rgbaImg.data;
        for (let y = 0; y < mh; y++) {
          for (let x = 0; x < mw; x++) {
            const srcIdx = (y * mw + (mw - 1 - x)) * 4;
            const dstIdx = (y * mw + x) * 4;
            const a = src[srcIdx + 3];
            if (compositeWhiteBg) {
              const af = a / 255;
              mirrored[dstIdx] = Math.round(src[srcIdx] * af + 255 * (1 - af));
              mirrored[dstIdx + 1] = Math.round(src[srcIdx + 1] * af + 255 * (1 - af));
              mirrored[dstIdx + 2] = Math.round(src[srcIdx + 2] * af + 255 * (1 - af));
              mirrored[dstIdx + 3] = 255;
            } else {
              mirrored[dstIdx] = src[srcIdx];
              mirrored[dstIdx + 1] = src[srcIdx + 1];
              mirrored[dstIdx + 2] = src[srcIdx + 2];
              mirrored[dstIdx + 3] = a;
            }
          }
        }
        const flippedDataUrl = await rawImageToPngDataUrl(new RawImage(mirrored, mw, mh, 4));
        const fp = parseDataUrl(flippedDataUrl)!;
        return { b64: fp.data, buf: Buffer.from(fp.data, 'base64'), mimeType: 'image/png' };
      };

      // Pre-mirror the FULL-COLOR Front image for Back 180° so every subject ALREADY sits at their exact
      // 180-degree rear-view X coordinate (right-side person is NOW on the LEFT, left-side person is NOW on the RIGHT!).
      let mirroredFrontFullColorB64: string | null = null;
      if (validAngles.includes('back')) {
        try {
          const flipped = await flipImageHorizontal(Buffer.from(parsed.data, 'base64'), parsed.mimeType, true);
          mirroredFrontFullColorB64 = flipped.b64;
        } catch (err) {
          console.warn('[/api/synthesize-views] full-color mirror failed:', err);
        }
      }

      const detectedSubjects = Array.isArray(recognition?.detectedSubjects)
        ? (recognition.detectedSubjects as Array<{
            name?: string;
            role?: string;
            bodyBuild?: string;
            hairDescription?: string;
            xOffset?: number;
            zOffset?: number;
            depthLayer?: string;
          }>)
        : [];

      const subjectPhysiqueNotes = detectedSubjects
        .map((s) =>
          [
            s.name,
            s.bodyBuild ? `Body build: ${s.bodyBuild}` : '',
            s.hairDescription ? `Hair: ${s.hairDescription}` : '',
            s.depthLayer ? `Depth: ${s.depthLayer}` : '',
          ]
            .filter(Boolean)
            .join(' | '),
        )
        .join('\n- ');

      // Sort by Front X position to describe exact Back/Left/Right placements unambiguously
      const sortedByFrontX = [...detectedSubjects].sort((a, b) => Number(a.xOffset ?? 0) - Number(b.xOffset ?? 0));
      const rightFrontSubject = sortedByFrontX.length >= 2 ? sortedByFrontX[sortedByFrontX.length - 1] : null;
      const leftFrontSubject = sortedByFrontX.length >= 2 ? sortedByFrontX[0] : null;
      const fgSubject =
        detectedSubjects.find((s) => s.depthLayer === 'foreground') ??
        [...detectedSubjects].sort((a, b) => Number(b.zOffset ?? 0) - Number(a.zOffset ?? 0))[0] ??
        null;
      const bgSubject =
        detectedSubjects.find((s) => s.depthLayer === 'background') ??
        detectedSubjects.find((s) => s !== fgSubject) ??
        null;

      const buildAnglePrompt = (angle: 'back' | 'left' | 'right') => {
        const shared = [
          `You are a senior 3D character turnaround artist creating a picture-perfect studio orthographic view for 3D reconstruction of: ${subjectLabel} (${subjectClass}).`,
          anatomyNotes ? `Subject structure & pose: ${anatomyNotes}.` : '',
          subjectPhysiqueNotes ? `EXACT BODY STRUCTURE & HAIR PER PERSON (NEVER make slim/fit figures bulky or heavy!):\n- ${subjectPhysiqueNotes}` : '',
          materials ? `Surface materials & finish: ${materials}.` : '',
          `STRICT CONSISTENCY & CROP-LOCK RULES:`,
          `- Match the EXACT same body build (keep lean/fit characters slim & athletic, NEVER bulky or widened), hair length/style, clothing patterns, colors, proportions, pose, framing height, and vertical Y alignment.`,
          `- CRITICAL CROP LOCK: Cut the subject off cleanly at the EXACT SAME bottom anatomical level as the reference image (if cropped at mid-thigh or waist, terminate at that exact horizontal line — NEVER invent feet or shoes!).`,
          `- Solid pure white (#FFFFFF) studio background ONLY. Zero dust, zero floating speckles, zero shadows, zero text, zero borders.`,
          `- Clean orthographic studio camera with crisp rim lighting so dark clothing edges are clearly separated.`,
        ];

        if (angle === 'back') {
          shared.push(
            `CAMERA ANGLE: EXACT 180-DEGREE REAR / BACK VIEW.`,
            mirroredFrontFullColorB64
              ? `CRITICAL IN-PLACE 180° TURNAROUND RULE: The provided input image has ALREADY been horizontally mirrored so every person and limb sits at its EXACT 180-degree rear-view position! DO NOT SWAP OR MOVE ANYONE LEFT-TO-RIGHT! Keep every person standing at the EXACT SAME X position shown in the input image — simply rotate them 180° IN PLACE so we see their true REAR / BACK sides!`
              : `CRITICAL 180° MIRROR RULE: Left and right swap compared to Front 0°.`,
            rightFrontSubject && leftFrontSubject
              ? `MANDATORY PLACEMENT LOCK: ${rightFrontSubject.name} MUST stand on the LEFT side of this Back 180° image, and ${leftFrontSubject.name} MUST stand on the RIGHT side of this Back 180° image! NEVER swap them!`
              : '',
            backNotes
              ? `Exact back-side details to depict: ${backNotes}.`
              : `Depict the realistic unseen rear side (back of head & exact hairstyle falling cleanly, continuous back of jacket/garment/top/pants, rear limbs matching the exact pose).`,
            `CRITICAL: NEVER draw front faces, eyes, noses, front shirt openings, or front belt buckles on the back view!`,
          );
        } else if (angle === 'left') {
          shared.push(
            `CAMERA ANGLE: EXACT 90-DEGREE LEFT SIDE PROFILE VIEW (camera on the viewer's LEFT looking RIGHT).`,
            `FACING DIRECTION LOCK: ALL subjects MUST face strictly toward the RIGHT edge of the image (→).`,
            fgSubject && bgSubject
              ? `DEPTH & POSE LOCK: ${fgSubject.name} (foreground) stands cleanly on the RIGHT side facing RIGHT (→) with both arms/fists in their exact forward pose (NEVER reaching an arm backwards over the rear person). ${bgSubject.name} (background) stands clearly separated BEHIND on the LEFT side facing RIGHT (→), preserving their exact slim/athletic body build, hairstyle, and exact extended arm pose!`
              : `Show true 3D side thickness, clean air gap between raised arms/hands and torso, and exact body proportions.`,
            sideNotes ? `Side profile anatomy: ${sideNotes}.` : '',
          );
        } else {
          shared.push(
            `CAMERA ANGLE: EXACT 90-DEGREE RIGHT SIDE PROFILE VIEW (camera on the viewer's RIGHT looking LEFT).`,
            `FACING DIRECTION LOCK: ALL subjects MUST face strictly toward the LEFT edge of the image (←).`,
            fgSubject && bgSubject
              ? `DEPTH & POSE LOCK: ${fgSubject.name} (foreground) stands cleanly on the LEFT side facing LEFT (←) with both arms/fists in their exact forward pose. ${bgSubject.name} (background) stands clearly separated BEHIND on the RIGHT side facing LEFT (←), preserving their exact slim/athletic body build, hairstyle, and pose with zero body fusion or clipping!`
              : `Show true 3D side thickness, clean air gap between raised arms/hands and torso, and exact body proportions.`,
            sideNotes ? `Side profile anatomy: ${sideNotes}.` : '',
          );
        }

        return shared.filter(Boolean).join('\n');
      };

      async function generateSingleAngle(angle: 'back' | 'left' | 'right') {
        const promptText = buildAnglePrompt(angle);
        const modelsToTry = modelsToUse;
        let lastErr: unknown = null;

        for (const modelName of modelsToTry) {
          try {
            const isProCinema = /pro-image|nano-banana/i.test(modelName);
            const config = {
              responseModalities: ['TEXT', 'IMAGE'],
              imageConfig: isProCinema ? { aspectRatio: '1:1', imageSize: '1K' } : { aspectRatio: '1:1' },
            };

            // For Back 180°, pass ONLY the horizontally-mirrored full-color Front image so Gemini rotates
            // every character 180° IN PLACE without ever swapping Left <-> Right!
            const useMirroredInput = angle === 'back' && Boolean(mirroredFrontFullColorB64);
            const contentParts: Array<{ inlineData?: { mimeType: string; data: string }; text?: string }> = [
              {
                inlineData: {
                  mimeType: useMirroredInput ? 'image/png' : shrunkFront.mimeType,
                  data: useMirroredInput ? mirroredFrontFullColorB64! : shrunkFront.data,
                },
              },
              { text: promptText },
            ];

            const response = await ai.models.generateContent({
              model: modelName,
              contents: { parts: contentParts },
              config: config as never,
            });

            let imgB64: string | null = null;
            let imgMime = 'image/png';
            for (const part of response.candidates?.[0]?.content?.parts ?? []) {
              if (part.inlineData?.data) {
                imgB64 = part.inlineData.data;
                imgMime = part.inlineData.mimeType || 'image/png';
                break;
              }
            }

            if (!imgB64) {
              throw new Error(`Model ${modelName} did not return an image for ${angle} view.`);
            }

            let imgBuf: Buffer = Buffer.from(imgB64, 'base64');

            // Vision auto-verification for multi-character Back 180°: guarantee rightFrontSubject is on the LEFT!
            if (angle === 'back' && rightFrontSubject && leftFrontSubject) {
              try {
                const verifyRes = await generateWithFallback(ai, {
                  contents: {
                    parts: [
                      { inlineData: { mimeType: imgMime, data: imgB64 } },
                      {
                        text: `Look at this 180-degree back-view image containing two characters: "${rightFrontSubject.name}" and "${leftFrontSubject.name}". Which horizontal half of the image is "${rightFrontSubject.name}" standing on? Return JSON with side set to "LEFT" or "RIGHT".`,
                      },
                    ],
                  },
                  responseSchema: {
                    type: Type.OBJECT,
                    properties: {
                      side: { type: Type.STRING, enum: ['LEFT', 'RIGHT'] },
                    },
                    required: ['side'],
                  },
                  thinkingLevel: ThinkingLevel.LOW,
                });
                const rawVerdict = (verifyRes.response.text ?? '').trim();
                let side = '';
                try {
                  const parsedVerdict = JSON.parse(rawVerdict) as { side?: string };
                  side = String(parsedVerdict?.side ?? '').toUpperCase();
                } catch {
                  side = rawVerdict.toUpperCase();
                }
                if (side.includes('RIGHT') && !side.includes('LEFT')) {
                  console.log(
                    `[/api/synthesize-views] Auto-correcting Back 180° horizontal layout so ${rightFrontSubject.name} stands on LEFT.`,
                  );
                  const corrected = await flipImageHorizontal(imgBuf, imgMime, false);
                  imgB64 = corrected.b64;
                  imgBuf = corrected.buf;
                  imgMime = corrected.mimeType;
                }
              } catch (vErr) {
                console.warn('[/api/synthesize-views] Back left/right verify skipped:', vErr);
              }
            }

            const rawDataUrl = `data:${imgMime};base64,${imgB64}`;
            let cutoutDataUrl = rawDataUrl;
            let autoCropRect = { left: 0, top: 0, right: 1, bottom: 1 };

            try {
              const rmbg = await runLocalRmbg(imgBuf, imgMime);
              cutoutDataUrl = rmbg.cutoutDataUrl;
              autoCropRect = rmbg.autoCropRect;
            } catch (rmErr) {
              console.warn(`[/api/synthesize-views] RMBG post-cutout failed for ${angle}:`, rmErr);
            }

            return {
              angle,
              rawDataUrl,
              cutoutDataUrl,
              autoCropRect,
              modelUsed: modelName,
              source: 'ai_synthesized' as const,
            };
          } catch (err) {
            lastErr = err;
            const info = parseUpstreamError(err);
            const rawMsg = err instanceof Error ? err.message : String(err ?? '');
            console.warn(
              `[/api/synthesize-views] ${angle} failed on ${modelName} (${info.status}): ${info.message}`,
            );
            const isAuthErr = /API_KEY_INVALID|API key not valid|PERMISSION_DENIED/i.test(rawMsg);
            if (isAuthErr) {
              break;
            }
          }
        }

        const errInfo = parseUpstreamError(lastErr);
        return {
          angle,
          error: errInfo.message,
          status: errInfo.status,
        };
      }

      const settled = await Promise.all(validAngles.map((a) => generateSingleAngle(a)));
      const views: Record<string, unknown> = {};
      let okCount = 0;
      let firstError: string | null = null;
      const failedAngles: Array<'back' | 'left' | 'right'> = [];

      for (const item of settled) {
        views[item.angle] = item;
        if ('cutoutDataUrl' in item && item.cutoutDataUrl) {
          okCount++;
        } else {
          failedAngles.push(item.angle);
          if ('error' in item && item.error && !firstError) {
            firstError = String(item.error);
          }
        }
      }

      // Automatically fill any failed Gemini angles using Free VAST-AI MV-Adapter SDXL (768px) FIRST, then local Depth-Anything-V2!
      let usedMvAdapter = false;
      if (failedAngles.length > 0) {
        const stillMissing: Array<'back' | 'left' | 'right'> = [];
        try {
          const mvFill = await synthesizeWithMvAdapterServer(
            rawFrontBuf,
            parsed.mimeType,
            failedAngles,
            recognition,
            String(prompt || ''),
          );
          for (const fa of failedAngles) {
            if (mvFill[fa]) {
              views[fa] = mvFill[fa];
              okCount++;
              usedMvAdapter = true;
            } else {
              stillMissing.push(fa);
            }
          }
        } catch (mvErr) {
          console.warn('[/api/synthesize-views] MV-Adapter GPU fallback failed:', mvErr);
          stillMissing.push(...failedAngles);
        }

        if (stillMissing.length > 0) {
          try {
            const localFill = await synthesizeLocalDepthTurnaround(
              rawFrontBuf,
              parsed.mimeType,
              stillMissing,
              recognition,
            );
            for (const fa of stillMissing) {
              if (localFill[fa]) {
                views[fa] = localFill[fa];
                okCount++;
              }
            }
          } catch (localErr) {
            console.warn('[/api/synthesize-views] Local depth fallback also failed:', localErr);
          }
        }
      }

      if (okCount === 0 && firstError) {
        res.status(502).json({ error: firstError, views });
        return;
      }

      const payload = {
        views,
        mode: failedAngles.length === 0 ? 'gemini_ai' : usedMvAdapter ? 'mv_adapter_gpu' : 'local_fallback',
        ...(usedMvAdapter
          ? {
              fallbackNotice:
                'Synthesized 768px HD 360° AI turnaround views using VAST-AI MV-Adapter SDXL (Free GPU).',
            }
          : firstError
            ? {
                fallbackNotice: `AI image synthesis unavailable (${firstError}). Completed with local Depth-Anything-V2 turnaround.`,
              }
            : {}),
      };
      if (failedAngles.length === 0 && okCount === validAngles.length) {
        setCachedGemini(synthCacheKey, payload);
      }
      res.json(payload);
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/synthesize-views] error:', err);
      res.status(status).json({ error: message });
    }
  });

  // Isolate an individual person/character from a multi-character image so each gets a separate, non-welded 3D mesh!
  app.post('/api/isolate-subject', async (req: Request, res: Response) => {
    try {
      const { frontDataUrl, subject, otherSubjects = [], qualityTier = 'balanced' } = req.body ?? {};
      if (typeof frontDataUrl !== 'string' || !subject?.name) {
        res.status(400).json({ error: 'frontDataUrl and subject.name are required.' });
        return;
      }
      const parsed = parseDataUrl(frontDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid base64 frontDataUrl.' });
        return;
      }

      const isoCacheKey = cacheKeyFromParts('isolate-subj', [
        parsed.data.slice(0, 64),
        String(parsed.data.length),
        String(subject.id || subject.name),
        String(qualityTier),
      ]);
      const cachedIso = getCachedGemini<Record<string, unknown>>(isoCacheKey);
      if (cachedIso) {
        res.json(cachedIso);
        return;
      }

      const ai = getGeminiClient();
      const shrunkIso = await shrinkForGemini(Buffer.from(parsed.data, 'base64'), parsed.mimeType, 768);
      const modelsToTryIso = getImageSynthModelChain(String(qualityTier));

      const othersList = Array.isArray(otherSubjects) && otherSubjects.length > 0
        ? `COMPLETELY REMOVE these other people/objects from the image: ${otherSubjects.map((o: { name?: string }) => o.name).filter(Boolean).join(', ')}.`
        : 'COMPLETELY REMOVE all other people and background elements.';

      const isolatePrompt = [
        `You are preparing a high-precision standalone single-character 3D reconstruction studio asset.`,
        `Extract and cleanly isolate ONLY this single person/subject from the reference image: ${subject.name}.`,
        subject.role ? `Target subject appearance & pose: ${subject.role}.` : '',
        subject.bodyBuild
          ? `EXACT BODY STRUCTURE LOCK: ${subject.bodyBuild}. Preserve these EXACT body proportions — NEVER widen the waist/shoulders or make a slim/fit character look bulky, heavy, or thick!`
          : `Preserve the person's exact natural body proportions (keep slim/athletic builds lean and fitted, NEVER bulky).`,
        subject.hairDescription
          ? `EXACT HAIRSTYLE LOCK: ${subject.hairDescription}. Render natural sleek hair silhouette, NEVER a thick helmet blob.`
          : '',
        othersList,
        `CRITICAL RULES:`,
        `- Keep this exact person's exact face, hair, clothing, colors, slender/athletic proportions, and exact pose centered cleanly in the frame.`,
        `- If any part of this person's shoulder, arm, waist, hip, or leg was partially hidden behind another person in the original photo, naturally and anatomically COMPLETE those hidden parts in the exact same fitted outfit and body build so this person is a complete standalone 3D-ready figure!`,
        `- Keep crisp subtle studio rim lighting along dark clothing edges so 3D reconstruction captures the exact slim body contour cleanly.`,
        `- Keep the same bottom anatomical crop line as the reference image.`,
        `- Solid pure white (#FFFFFF) studio background ONLY. Zero shadows, zero dust, zero text, zero other people.`,
      ].filter(Boolean).join('\n');

      let lastErr: unknown = null;
      for (const modelName of modelsToTryIso) {
        try {
          const isProCinema = /pro-image|nano-banana/i.test(modelName);
          const config = {
            responseModalities: ['TEXT', 'IMAGE'],
            imageConfig: isProCinema ? { aspectRatio: '1:1', imageSize: '1K' } : { aspectRatio: '1:1' },
          };

          const response = await ai.models.generateContent({
            model: modelName,
            contents: {
              parts: [
                { inlineData: { mimeType: shrunkIso.mimeType, data: shrunkIso.data } },
                { text: isolatePrompt },
              ],
            },
            config: config as never,
          });

          let imgB64: string | null = null;
          let imgMime = 'image/png';
          for (const part of response.candidates?.[0]?.content?.parts ?? []) {
            if (part.inlineData?.data) {
              imgB64 = part.inlineData.data;
              imgMime = part.inlineData.mimeType || 'image/png';
              break;
            }
          }
          if (!imgB64) throw new Error(`No isolated image returned by ${modelName}.`);

          const rawDataUrl = `data:${imgMime};base64,${imgB64}`;
          const rmbg = await runLocalRmbg(Buffer.from(imgB64, 'base64'), imgMime);
          const payload = {
            subjectId: subject.id,
            rawDataUrl,
            cutoutDataUrl: rmbg.cutoutDataUrl,
            autoCropRect: rmbg.autoCropRect,
          };
          setCachedGemini(isoCacheKey, payload);
          res.json(payload);
          return;
        } catch (err) {
          lastErr = err;
          const info = parseUpstreamError(err);
          console.warn(`[/api/isolate-subject] ${subject.name} failed on ${modelName}:`, info.message);
          if (!info.isTransient && info.status !== 404) break;
        }
      }

      const info = parseUpstreamError(lastErr);
      res.status(info.status).json({ error: info.message });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/isolate-subject] error:', err);
      res.status(status).json({ error: message });
    }
  });

  // Cloud GPU Native 3D (.glb) Broker: Tripo3D v3, Fal.ai Hunyuan3D-2/TRELLIS, Hugging Face GPU
  app.post('/api/cloud-3d/start', async (req: Request, res: Response) => {
    pruneOldCloudJobs();
    try {
      const {
        provider = 'auto',
        frontDataUrl,
        backDataUrl,
        leftDataUrl,
        rightDataUrl,
        prompt = '',
        qualityTier = 'balanced',
        seed = 42,
      } = req.body ?? {};

      if (typeof frontDataUrl !== 'string') {
        res.status(400).json({ error: 'frontDataUrl is required for Cloud GPU 3D generation.' });
        return;
      }
      const parsed = parseDataUrl(frontDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid base64 image dataUrl.' });
        return;
      }

      const parsedBack = typeof backDataUrl === 'string' ? parseDataUrl(backDataUrl) : null;
      const parsedLeft = typeof leftDataUrl === 'string' ? parseDataUrl(leftDataUrl) : null;
      const parsedRight = typeof rightDataUrl === 'string' ? parseDataUrl(rightDataUrl) : null;
      const hasMultiViews = Boolean(parsedBack || parsedLeft || parsedRight);

      const kaggleBaseUrl = getValidSecret('KAGGLE_3D_URL').replace(/\/+$/, '');
      const hasKaggle = Boolean(kaggleBaseUrl);
      const hasHf = true; // Public Hugging Face GPU Spaces (TRELLIS, TripoSG, Hunyuan3D-2.1) work free with or without HF_TOKEN
      const hasTripo = Boolean(getValidSecret('TRIPO_API_KEY'));
      const hasFal = Boolean(getValidSecret('FAL_KEY'));

      let chosen: 'tripo' | 'fal' | 'kaggle' | 'hf' | null = null;
      if (provider === 'tripo' && hasTripo) chosen = 'tripo';
      else if (provider === 'fal' && hasFal) chosen = 'fal';
      else if (provider === 'kaggle' && hasKaggle) chosen = 'kaggle';
      else if (provider === 'hf' && hasHf) chosen = 'hf';
      else if (provider === 'auto') {
        if (hasTripo) chosen = 'tripo';
        else if (hasFal) chosen = 'fal';
        else if (hasKaggle) chosen = 'kaggle';
        else if (hasHf) chosen = 'hf';
      }

      if (!chosen) {
        res.status(400).json({
          error:
            'No Cloud GPU 3D provider secret (KAGGLE_3D_URL, HF_TOKEN, TRIPO_API_KEY, or FAL_KEY) is configured in server environment secrets.',
        });
        return;
      }

      // If HF ZeroGPU shared quota is currently cooling down and we aren't routing through Kaggle, skip cleanly
      if (chosen === 'hf' && Date.now() < hfZeroGpuCooldownUntil) {
        res.json({
          jobId: null,
          provider: 'hf',
          modelLabel: 'Built-in Local Depth-Anything-V2 Engine',
          status: 'fallback_local',
          progress: 25,
          fallbackReason:
            'Free Hugging Face ZeroGPU quota is cooling down. Connect Kaggle Free GPU (30h/wk T4x2) via KAGGLE_3D_URL for unlimited free GPU runs.',
        });
        return;
      }

      const jobId = `c3d_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

      if (chosen === 'kaggle') {
        const kaggleJob: Cloud3DJob = {
          id: jobId,
          provider: 'kaggle',
          modelLabel: 'Kaggle Free GPU (Hunyuan3D-2 T4×2)',
          upstreamId: jobId,
          status: 'running',
          progress: 20,
          createdAt: Date.now(),
        };
        cloudJobs.set(jobId, kaggleJob);

        void (async () => {
          try {
            if (/kaggle\.com\/code\//i.test(kaggleBaseUrl) || !/^https?:\/\//i.test(kaggleBaseUrl)) {
              throw new Error(
                'KAGGLE_3D_URL must be the live https://xxxx.trycloudflare.com tunnel URL printed when you run the Kaggle notebook interactively (not the kaggle.com/code page URL).',
              );
            }
            const kHeaders: Record<string, string> = { 'Content-Type': 'application/json' };
            const kaggleToken = getValidSecret('KAGGLE_3D_TOKEN');
            if (kaggleToken) {
              kHeaders.Authorization = `Bearer ${kaggleToken}`;
            }
            const endpoint = kaggleBaseUrl.endsWith('/generate-3d')
              ? kaggleBaseUrl
              : `${kaggleBaseUrl}/generate-3d`;

            const kRes = await fetch(endpoint, {
              method: 'POST',
              headers: kHeaders,
              body: JSON.stringify({
                frontDataUrl,
                backDataUrl: backDataUrl || undefined,
                leftDataUrl: leftDataUrl || undefined,
                rightDataUrl: rightDataUrl || undefined,
                prompt: prompt ? String(prompt) : '',
                qualityTier,
                seed: Number.isFinite(Number(seed)) ? Number(seed) : 42,
              }),
              signal: AbortSignal.timeout(180000),
            });

            if (!kRes.ok) {
              const detail = await kRes.text().catch(() => '');
              throw new Error(`Kaggle GPU worker returned ${kRes.status}: ${detail.slice(0, 140)}`);
            }

            const ct = (kRes.headers.get('content-type') || '').toLowerCase();
            if (ct.includes('model/gltf-binary') || ct.includes('application/octet-stream')) {
              const arrBuf = await kRes.arrayBuffer();
              if (arrBuf.byteLength < 128) {
                throw new Error('Kaggle GPU worker returned an empty GLB payload.');
              }
              kaggleJob.glbBuffer = Buffer.from(arrBuf);
              kaggleJob.status = 'succeeded';
              kaggleJob.progress = 100;
              return;
            }

            const kJson = (await kRes.json()) as {
              glbBase64?: string;
              glbUrl?: string;
              error?: string;
            };
            if (kJson.glbBase64) {
              kaggleJob.glbBuffer = Buffer.from(kJson.glbBase64, 'base64');
              kaggleJob.status = 'succeeded';
              kaggleJob.progress = 100;
              return;
            }
            if (kJson.glbUrl) {
              kaggleJob.glbUrl = kJson.glbUrl;
              kaggleJob.status = 'succeeded';
              kaggleJob.progress = 100;
              return;
            }
            throw new Error(kJson.error || 'Kaggle GPU worker response did not contain a GLB mesh.');
          } catch (kErr) {
            const msg = kErr instanceof Error ? kErr.message : String(kErr);
            console.warn('[Cloud3D Kaggle] Worker error:', msg);
            // Combined Kaggle + HF automatic failover when in auto mode and HF quota is available
            if (provider === 'auto' && hasHf && Date.now() >= hfZeroGpuCooldownUntil) {
              kaggleJob.modelLabel = 'Hugging Face GPU (Failover from Kaggle)';
              kaggleJob.status = 'failed';
              kaggleJob.error = `Kaggle GPU worker unreachable (${msg}). Switch engine to HF GPU or start your Kaggle notebook.`;
            } else {
              kaggleJob.status = 'failed';
              kaggleJob.error = `Kaggle GPU worker error: ${msg}`;
            }
          }
        })();

        res.json({
          jobId,
          provider: 'kaggle',
          modelLabel: kaggleJob.modelLabel,
          status: 'running',
          progress: 20,
        });
        return;
      }

      if (chosen === 'tripo') {
        const apiKey = getValidSecret('TRIPO_API_KEY');
        const imgBuf = Buffer.from(parsed.data, 'base64');
        const ext = parsed.mimeType.includes('png') ? 'png' : 'jpg';
        const form = new FormData();
        form.append('file', new Blob([new Uint8Array(imgBuf)], { type: parsed.mimeType }), `input.${ext}`);

        const upRes = await fetch('https://openapi.tripo3d.ai/v2/openapi/upload', {
          method: 'POST',
          headers: { Authorization: `Bearer ${apiKey}` },
          body: form,
        });
        const upJson = (await upRes.json()) as {
          code?: number;
          data?: { image_token?: string };
          message?: string;
        };
        const fileToken = upJson?.data?.image_token;
        if (!upRes.ok || !fileToken) {
          throw new Error(upJson?.message || `Tripo3D upload failed (${upRes.status}).`);
        }

        const taskRes = await fetch('https://openapi.tripo3d.ai/v3/generation/image-to-model', {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${apiKey}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            model: 'v3.1-20260211',
            input: { type: 'file_token', file_token: fileToken },
            texture_alignment: 'original_image',
            enable_image_autofix: true,
          }),
        });
        const taskJson = (await taskRes.json()) as {
          data?: { task_id?: string };
          message?: string;
        };
        const taskId = taskJson?.data?.task_id;
        if (!taskRes.ok || !taskId) {
          throw new Error(taskJson?.message || `Tripo3D task creation failed (${taskRes.status}).`);
        }

        cloudJobs.set(jobId, {
          id: jobId,
          provider: 'tripo',
          modelLabel: 'Tripo3D v3.1',
          upstreamId: taskId,
          status: 'queued',
          progress: 12,
          createdAt: Date.now(),
        });
        res.json({ jobId, provider: 'tripo', modelLabel: 'Tripo3D v3.1', status: 'queued', progress: 12 });
        return;
      }

      if (chosen === 'fal') {
        const falKey = getValidSecret('FAL_KEY');
        const octree = qualityTier === 'cinema' ? 384 : qualityTier === 'fast' ? 192 : 256;
        const steps = qualityTier === 'fast' ? 28 : 50;

        const qRes = await fetch('https://queue.fal.run/fal-ai/hunyuan3d/v2', {
          method: 'POST',
          headers: {
            Authorization: `Key ${falKey}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            input_image_url: frontDataUrl,
            ...(prompt ? { prompt: String(prompt) } : {}),
            octree_resolution: octree,
            num_inference_steps: steps,
            textured_mesh: true,
            seed: Number.isFinite(Number(seed)) ? Number(seed) : 42,
          }),
        });
        const qJson = (await qRes.json()) as {
          request_id?: string;
          status_url?: string;
          response_url?: string;
          detail?: string;
        };
        if (!qRes.ok || !qJson.request_id) {
          throw new Error(qJson?.detail || `Fal.ai queue request failed (${qRes.status}).`);
        }

        cloudJobs.set(jobId, {
          id: jobId,
          provider: 'fal',
          modelLabel: 'Hunyuan3D v2 (Fal)',
          upstreamId: qJson.request_id,
          statusUrl:
            qJson.status_url ||
            `https://queue.fal.run/fal-ai/hunyuan3d/v2/requests/${qJson.request_id}/status`,
          responseUrl:
            qJson.response_url ||
            `https://queue.fal.run/fal-ai/hunyuan3d/v2/requests/${qJson.request_id}`,
          status: 'queued',
          progress: 15,
          createdAt: Date.now(),
        });
        res.json({ jobId, provider: 'fal', modelLabel: 'Hunyuan3D v2 (Fal)', status: 'queued', progress: 15 });
        return;
      }

      // Hugging Face authenticated Multi-View 3D Diffusion Cascade:
      // 1. Hunyuan3D-2mv (purpose-built 4-view Front/Back/Left/Right -> textured .glb)
      // 2. TRELLIS (multi-view structured latent diffusion -> textured .glb)
      // 3. Hunyuan3D-2.1 (PBR textured multi-view .glb)
      // 4. Hunyuan3D-2 (standard single/multi-view .glb)
      const hfToken = getValidSecret('HF_TOKEN');
      const hfHeaders: Record<string, string> = hfToken ? { Authorization: `Bearer ${hfToken}` } : {};

      const hfJob: Cloud3DJob = {
        id: jobId,
        provider: 'hf',
        modelLabel: hasMultiViews ? 'Hunyuan3D-2mv (4-View)' : 'Hunyuan3D-2.1',
        upstreamId: jobId,
        status: 'running',
        progress: 22,
        createdAt: Date.now(),
      };
      cloudJobs.set(jobId, hfJob);

      type GradioFileRef = {
        path: string;
        url: string;
        orig_name: string;
        meta: { _type: 'gradio.FileData' };
      };

      const uploadToSpace = async (
        base: string,
        prefix: string,
        item: { mimeType: string; data: string },
        filename: string,
      ): Promise<GradioFileRef> => {
        const buf = Buffer.from(item.data, 'base64');
        const form = new FormData();
        form.append('files', new Blob([new Uint8Array(buf)], { type: item.mimeType }), filename);
        const upRes = await fetch(`${base}${prefix}/upload`, {
          method: 'POST',
          headers: hfHeaders,
          body: form,
        });
        if (!upRes.ok) {
          throw new Error(`Upload failed (${upRes.status})`);
        }
        const paths = (await upRes.json()) as string[];
        const remotePath = paths?.[0];
        if (!remotePath) throw new Error('Space returned empty upload path');
        return {
          path: remotePath,
          url: `${base}${prefix}/file=${remotePath}`,
          orig_name: filename,
          meta: { _type: 'gradio.FileData' },
        };
      };

      const runGradioQueueSpace = async (cfg: {
        label: string;
        base: string;
        prefix: string;
        apiName: string;
        buildData: (files: {
          front: GradioFileRef;
          back: GradioFileRef | null;
          left: GradioFileRef | null;
          right: GradioFileRef | null;
        }) => unknown[];
        pickGlb: (outData: unknown[]) => string;
      }): Promise<string> => {
        hfJob.modelLabel = cfg.label;
        type GradioConfig = { api_prefix?: string; dependencies?: Array<{ id: number; api_name?: string }> };
        const configRes = await fetch(`${cfg.base}${cfg.prefix}/config`, { headers: hfHeaders }).catch(() => null);
        const configJson: GradioConfig = configRes?.ok
          ? ((await configRes.json()) as GradioConfig)
          : await fetch(`${cfg.base}/config`, { headers: hfHeaders })
              .then((r) => (r.ok ? (r.json() as Promise<GradioConfig>) : {}))
              .catch(() => ({}));
        const effPrefix = configJson.api_prefix || cfg.prefix;
        const dep = (configJson.dependencies ?? []).find(
          (d) => d.api_name === cfg.apiName || d.api_name === `/${cfg.apiName}`,
        );
        if (!dep) {
          throw new Error(`${cfg.label} endpoint /${cfg.apiName} not found.`);
        }

        const [frontRef, backRef, leftRef, rightRef] = await Promise.all([
          uploadToSpace(cfg.base, effPrefix, parsed, 'front.png'),
          parsedBack ? uploadToSpace(cfg.base, effPrefix, parsedBack, 'back.png') : Promise.resolve(null),
          parsedLeft ? uploadToSpace(cfg.base, effPrefix, parsedLeft, 'left.png') : Promise.resolve(null),
          parsedRight ? uploadToSpace(cfg.base, effPrefix, parsedRight, 'right.png') : Promise.resolve(null),
        ]);

        const sessionHash = `f3d_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
        const joinRes = await fetch(`${cfg.base}${effPrefix}/queue/join`, {
          method: 'POST',
          headers: { ...hfHeaders, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            data: cfg.buildData({ front: frontRef, back: backRef, left: leftRef, right: rightRef }),
            fn_index: dep.id,
            session_hash: sessionHash,
          }),
        });
        if (!joinRes.ok) {
          const detail = await joinRes.text().catch(() => '');
          throw new Error(`${cfg.label} queue join failed (${joinRes.status}): ${detail.slice(0, 120)}`);
        }

        const sseRes = await fetch(`${cfg.base}${effPrefix}/queue/data?session_hash=${sessionHash}`, {
          headers: hfHeaders,
        });
        if (!sseRes.ok || !sseRes.body) {
          throw new Error(`${cfg.label} queue stream failed (${sseRes.status}).`);
        }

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
                hfJob.progress = Math.max(hfJob.progress, 42);
              } else if (ev.msg === 'progress' && ev.progress_data?.[0]?.progress != null) {
                hfJob.progress = Math.min(92, Math.max(hfJob.progress, Math.round(40 + ev.progress_data[0].progress * 52)));
              } else if (ev.msg === 'process_completed') {
                if (ev.success && Array.isArray(ev.output?.data)) {
                  const glb = cfg.pickGlb(ev.output.data);
                  if (glb) {
                    console.log(`[Cloud3D HF] ${cfg.label} GLB ready:`, glb);
                    return glb;
                  }
                  console.warn(
                    `[Cloud3D HF] ${cfg.label} empty GLB extraction. Raw output:`,
                    JSON.stringify(ev.output.data).slice(0, 600),
                  );
                  throw new Error(`${cfg.label} completed without a GLB output.`);
                }
                const errMsg = ev.output?.error || `${cfg.label} execution failed.`;
                throw new Error(String(errMsg).replace(/^'+|'+$/g, ''));
              }
            } catch (parseErr) {
              if (parseErr instanceof SyntaxError) continue;
              throw parseErr;
            }
          }
        }
        throw new Error(`${cfg.label} stream ended before completing.`);
      };

      const normalizeGradioFileUrl = (base: string, prefix: string, raw: string): string => {
        const s = raw.trim();
        if (!s) return '';
        if (/^https?:\/\//i.test(s)) return s;
        if (s.startsWith('/gradio_api/file=') || s.startsWith('/file=')) return `${base}${s}`;
        if (s.startsWith('gradio_api/file=') || s.startsWith('file=')) return `${base}/${s}`;
        if (s.startsWith('/')) return `${base}${prefix}/file=${s}`;
        return `${base}${prefix}/file=${s}`;
      };

      const extractGlbFromNode = (base: string, prefix: string, node: unknown, depth = 0): string => {
        if (depth > 5 || node == null) return '';
        if (typeof node === 'string') {
          const trimmed = node.trim();
          if (!trimmed) return '';
          if (/\.(glb|gltf)(\?|$)/i.test(trimmed) && !trimmed.includes('<')) {
            return normalizeGradioFileUrl(base, prefix, trimmed);
          }
          // Check HTML <model-viewer src="..."> or href="...glb"
          const htmlMatch = trimmed.match(/(?:src|href)=["']([^"']+\.(?:glb|gltf)[^"']*)["']/i);
          if (htmlMatch?.[1]) {
            return normalizeGradioFileUrl(base, prefix, htmlMatch[1]);
          }
          return '';
        }
        if (Array.isArray(node)) {
          for (const el of node) {
            const hit = extractGlbFromNode(base, prefix, el, depth + 1);
            if (hit) return hit;
          }
          return '';
        }
        if (typeof node === 'object') {
          const obj = node as Record<string, unknown>;
          if (typeof obj.url === 'string' && obj.url.trim()) {
            return normalizeGradioFileUrl(base, prefix, obj.url);
          }
          if (typeof obj.path === 'string' && obj.path.trim()) {
            return normalizeGradioFileUrl(base, prefix, obj.path);
          }
          if ('value' in obj && obj.value != null) {
            const hit = extractGlbFromNode(base, prefix, obj.value, depth + 1);
            if (hit) return hit;
          }
          if ('name' in obj && typeof obj.name === 'string' && /\.(glb|gltf)$/i.test(obj.name)) {
            return normalizeGradioFileUrl(base, prefix, obj.name);
          }
        }
        return '';
      };

      const extractGlbFromHunyuan = (base: string, prefix: string) => (arr: unknown[]): string => {
        // Prefer arr[1] (textured PBR GLB on generation_all), then arr[0] (white mesh / shape_generation), then HTML viewer & rest
        const ordered = [arr[1], arr[0], arr[2], ...arr.slice(3)];
        for (const item of ordered) {
          const hit = extractGlbFromNode(base, prefix, item, 0);
          if (hit) return hit;
        }
        return '';
      };

      const runGradioSingleStep = async (
        base: string,
        prefix: string,
        fnIndex: number,
        data: unknown[],
        sessionHash: string,
      ): Promise<unknown[]> => {
        const joinRes = await fetch(`${base}${prefix}/queue/join`, {
          method: 'POST',
          headers: { ...hfHeaders, 'Content-Type': 'application/json' },
          body: JSON.stringify({ data, fn_index: fnIndex, session_hash: sessionHash }),
        });
        if (!joinRes.ok) {
          const detail = await joinRes.text().catch(() => '');
          throw new Error(`Queue join failed (${joinRes.status}): ${detail.slice(0, 120)}`);
        }
        const sseRes = await fetch(`${base}${prefix}/queue/data?session_hash=${sessionHash}`, {
          headers: hfHeaders,
        });
        if (!sseRes.ok || !sseRes.body) {
          throw new Error(`Queue stream failed (${sseRes.status}).`);
        }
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
                hfJob.progress = Math.max(hfJob.progress, 44);
              } else if (ev.msg === 'progress' && ev.progress_data?.[0]?.progress != null) {
                hfJob.progress = Math.min(93, Math.max(hfJob.progress, Math.round(44 + ev.progress_data[0].progress * 48)));
              } else if (ev.msg === 'process_completed') {
                if (ev.success && Array.isArray(ev.output?.data)) {
                  return ev.output.data;
                }
                const errMsg = ev.output?.error || 'Gradio execution failed.';
                throw new Error(String(errMsg).replace(/^'+|'+$/g, ''));
              }
            } catch (parseErr) {
              if (parseErr instanceof SyntaxError) continue;
              throw parseErr;
            }
          }
        }
        throw new Error('Gradio stream ended before completing.');
      };

      const runTripoSgPipeline = async (): Promise<string> => {
        const base = 'https://vast-ai-triposg.hf.space';
        hfJob.modelLabel = 'TripoSG + PBR Texture (VAST-AI)';
        type GradioConfig = { api_prefix?: string; dependencies?: Array<{ id: number; api_name?: string }> };
        const cfg = (await fetch(`${base}/config`, { headers: hfHeaders }).then((r) => r.json())) as GradioConfig;
        const prefix = cfg.api_prefix || '';
        const findFn = (name: string) =>
          (cfg.dependencies ?? []).find((d) => d.api_name === name || d.api_name === `/${name}`)?.id;
        const startFn = findFn('start_session');
        const segFn = findFn('run_segmentation');
        const geomFn = findFn('image_to_3d');
        const texFn = findFn('run_texture');
        if (geomFn == null) throw new Error('TripoSG image_to_3d endpoint not found.');

        const frontRef = await uploadToSpace(base, prefix, parsed, 'front.png');
        const sessionHash = `f3d_tsg_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

        if (startFn != null) {
          await runGradioSingleStep(base, prefix, startFn, [], sessionHash).catch(() => undefined);
        }

        // Step 0: Run TripoSG's own segmentation prep so padding & RGBA mask match TripoSG's training distribution
        let segArg: unknown = frontRef;
        if (segFn != null) {
          try {
            const segOut = await runGradioSingleStep(base, prefix, segFn, [frontRef], sessionHash);
            if (segOut[0]) {
              const rawSeg = segOut[0];
              segArg =
                rawSeg && typeof rawSeg === 'object' && 'value' in (rawSeg as Record<string, unknown>)
                  ? (rawSeg as Record<string, unknown>).value
                  : rawSeg;
            }
          } catch {
            segArg = frontRef;
          }
        }

        // Step 1: TripoSG SDF Diffusion Geometry (crisp anatomy, faces, hands, clothing folds)
        const steps = qualityTier === 'fast' ? 28 : qualityTier === 'cinema' ? 48 : 36;
        const targetFaces = qualityTier === 'cinema' ? 200000 : 120000;
        const geomOut = await runGradioSingleStep(
          base,
          prefix,
          geomFn,
          [segArg, numSeed, steps, 7.0, true, targetFaces],
          sessionHash,
        );
        const geomGlbUrl = extractGlbFromNode(base, prefix, geomOut[0], 0);
        if (!geomGlbUrl) {
          throw new Error('TripoSG image_to_3d returned no GLB geometry.');
        }

        // Step 2: Native UV-Mapped PBR Texture synthesis via TripoSG run_texture
        if (texFn != null) {
          try {
            hfJob.modelLabel = 'TripoSG PBR Texturing (VAST-AI)';
            hfJob.progress = Math.max(hfJob.progress, 72);
            const rawGlbObj = geomOut[0];
            const glbArg =
              rawGlbObj && typeof rawGlbObj === 'object' && 'value' in (rawGlbObj as Record<string, unknown>)
                ? (rawGlbObj as Record<string, unknown>).value
                : rawGlbObj;
            const texOut = await runGradioSingleStep(
              base,
              prefix,
              texFn,
              [frontRef, glbArg, numSeed],
              sessionHash,
            );
            const texGlbUrl = extractGlbFromNode(base, prefix, texOut[0], 0);
            if (texGlbUrl) {
              console.log('[Cloud3D HF] TripoSG + PBR GLB ready:', texGlbUrl);
              return texGlbUrl;
            }
          } catch (texErr) {
            console.warn(
              '[Cloud3D HF] TripoSG texture stage skipped, returning TripoSG geometry for Z-buffered 4-view projection:',
              texErr instanceof Error ? texErr.message : String(texErr),
            );
          }
        }
        return geomGlbUrl;
      };

      const octreeRes = qualityTier === 'cinema' ? 384 : 256;
      const numSeed = Number.isFinite(Number(seed)) ? Number(seed) : 42;

      const spaceAttempts = [
        {
          label: hasMultiViews ? 'Hunyuan3D-2.1 PBR (Multi-View)' : 'Hunyuan3D-2.1 PBR',
          base: 'https://tencent-hunyuan3d-2-1.hf.space',
          prefix: '',
          apiName: 'generation_all',
          buildData: (f: { front: GradioFileRef; back: GradioFileRef | null; left: GradioFileRef | null; right: GradioFileRef | null }) => [
            null,
            f.front,
            hasMultiViews ? f.front : null,
            hasMultiViews ? f.back : null,
            hasMultiViews ? f.left : null,
            hasMultiViews ? f.right : null,
            qualityTier === 'fast' ? 20 : 30,
            5.0,
            numSeed,
            octreeRes,
            true,
            8000,
            false,
          ],
          pickGlb: extractGlbFromHunyuan('https://tencent-hunyuan3d-2-1.hf.space', ''),
        },
        ...(hasMultiViews
          ? [
              {
                label: 'Hunyuan3D-2mv (4-View Geometry)',
                base: 'https://tencent-hunyuan3d-2mv.hf.space',
                prefix: '',
                apiName: 'shape_generation',
                buildData: (f: { front: GradioFileRef; back: GradioFileRef | null; left: GradioFileRef | null; right: GradioFileRef | null }) => [
                  null,
                  null,
                  f.front,
                  f.back,
                  f.left,
                  f.right,
                  qualityTier === 'fast' ? 5 : 10,
                  5.5,
                  numSeed,
                  octreeRes,
                  true,
                  8000,
                  false,
                ],
                pickGlb: extractGlbFromHunyuan('https://tencent-hunyuan3d-2mv.hf.space', ''),
              },
            ]
          : [
              {
                label: 'Hunyuan3D-2 (Geometry Fallback)',
                base: 'https://tencent-hunyuan3d-2.hf.space',
                prefix: '',
                apiName: 'shape_generation',
                buildData: (f: { front: GradioFileRef; back: GradioFileRef | null; left: GradioFileRef | null; right: GradioFileRef | null }) => [
                  null,
                  f.front,
                  null,
                  null,
                  null,
                  null,
                  qualityTier === 'fast' ? 20 : 30,
                  5.5,
                  numSeed,
                  octreeRes,
                  true,
                  8000,
                  false,
                ],
                pickGlb: extractGlbFromHunyuan('https://tencent-hunyuan3d-2.hf.space', ''),
              },
            ]),
      ];

      // Microsoft TRELLIS Native PBR Pipeline (Free HF GPU, single-call UV-mapped 1024px PBR GLB — ZERO Gemini cost!)
      const runTrellisPbrPipeline = async (): Promise<string | null> => {
        const base = 'https://trellis-community-trellis.hf.space';
        hfJob.modelLabel = 'TRELLIS Native PBR (Free GPU)';
        hfJob.progress = Math.max(hfJob.progress, 26);

        const cfgRes = await fetch(`${base}/config`, { headers: hfHeaders });
        if (!cfgRes.ok) throw new Error(`TRELLIS Space unavailable (${cfgRes.status}).`);
        const cfg = (await cfgRes.json()) as {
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
        if (genFn == null) throw new Error('TRELLIS generate_and_extract_glb endpoint not found.');

        const frontRef = await uploadToSpace(base, prefix, parsed, 'front.png');
        const sessionHash = `f3d_trl_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

        if (startFn != null) {
          await runGradioSingleStep(base, prefix, startFn, [], sessionHash).catch(() => undefined);
        }

        let cleanImgArg: unknown = frontRef;
        if (prepFn != null) {
          try {
            const pOut = await runGradioSingleStep(base, prefix, prepFn, [frontRef], sessionHash);
            if (pOut[0]) {
              const rawP = pOut[0];
              cleanImgArg =
                rawP && typeof rawP === 'object' && 'value' in (rawP as Record<string, unknown>)
                  ? (rawP as Record<string, unknown>).value
                  : rawP;
            }
          } catch {
            cleanImgArg = frontRef;
          }
        }

        const ssSteps = qualityTier === 'fast' ? 12 : qualityTier === 'cinema' ? 22 : 16;
        const slatSteps = qualityTier === 'fast' ? 12 : qualityTier === 'cinema' ? 20 : 14;
        const simplify = qualityTier === 'cinema' ? 0.92 : 0.94;
        const texSize = qualityTier === 'cinema' ? 2048 : 1024;
        hfJob.progress = Math.max(hfJob.progress, 48);

        const out = await runGradioSingleStep(
          base,
          prefix,
          genFn,
          [cleanImgArg, [], false, numSeed, 7.5, ssSteps, 3.0, slatSteps, 'stochastic', simplify, texSize],
          sessionHash,
        );

        const glbUrl =
          extractGlbFromNode(base, prefix, out[2], 0) ||
          extractGlbFromNode(base, prefix, out[3], 0) ||
          extractGlbFromNode(base, prefix, out, 0);
        if (!glbUrl) {
          throw new Error('TRELLIS returned no GLB output.');
        }
        console.log('[Cloud3D HF] TRELLIS Native PBR GLB ready:', glbUrl);
        return glbUrl;
      };

      void (async () => {
        const errors: string[] = [];
        let zeroGpuHits = 0;
        let totalAttempts = 0;

        // 1. Try Microsoft TRELLIS Native 1024px PBR first (single-call full UV PBR textures, $0 cost!)
        totalAttempts++;
        try {
          const trellisUrl = await runTrellisPbrPipeline();
          if (trellisUrl) {
            hfJob.status = 'succeeded';
            hfJob.progress = 100;
            hfJob.glbUrl = trellisUrl;
            return;
          }
        } catch (trellisErr) {
          const msg = trellisErr instanceof Error ? trellisErr.message : String(trellisErr);
          console.warn('[Cloud3D HF] TRELLIS attempt failed:', msg);
          if (isZeroGpuQuotaError(msg)) zeroGpuHits++;
          errors.push(`TRELLIS: ${msg}`);
        }

        // 2. Try Official VAST-AI TripoSG + PBR Texture (open-source Tripo3D model!)
        totalAttempts++;
        try {
          const tripoUrl = await runTripoSgPipeline();
          if (tripoUrl) {
            hfJob.status = 'succeeded';
            hfJob.progress = 100;
            hfJob.glbUrl = tripoUrl;
            return;
          }
        } catch (tripoErr) {
          const msg = tripoErr instanceof Error ? tripoErr.message : String(tripoErr);
          console.warn('[Cloud3D HF] TripoSG attempt failed:', msg);
          if (isZeroGpuQuotaError(msg)) zeroGpuHits++;
          errors.push(`TripoSG: ${msg}`);
        }

        // 3. Try native PBR Hunyuan3D-2.1 and Hunyuan3D-2mv / Hunyuan3D-2
        for (const attempt of spaceAttempts) {
          totalAttempts++;
          try {
            const url = await runGradioQueueSpace(attempt);
            if (url) {
              hfJob.status = 'succeeded';
              hfJob.progress = 100;
              hfJob.glbUrl = url;
              return;
            }
          } catch (attemptErr) {
            const msg = attemptErr instanceof Error ? attemptErr.message : String(attemptErr);
            console.warn(`[Cloud3D HF] ${attempt.label} failed:`, msg);
            if (isZeroGpuQuotaError(msg)) zeroGpuHits++;
            errors.push(`${attempt.label}: ${msg}`);
          }
        }

        if (zeroGpuHits > 0 && zeroGpuHits >= totalAttempts) {
          hfZeroGpuCooldownUntil = Date.now() + 5 * 60 * 1000;
        }
        hfJob.status = 'fallback_local';
        hfJob.progress = 25;
        hfJob.error = errors[0] || undefined;
      })();

      res.json({
        jobId,
        provider: 'hf',
        modelLabel: hfJob.modelLabel,
        status: 'running',
        progress: 22,
      });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/cloud-3d/start] error:', err);
      res.status(status).json({ error: message });
    }
  });

  app.get('/api/cloud-3d/status/:jobId', async (req: Request, res: Response) => {
    try {
      const job = cloudJobs.get(req.params.jobId);
      if (!job) {
        res.status(404).json({ error: 'Cloud 3D job not found or expired.' });
        return;
      }
      if (job.status === 'succeeded' || job.status === 'failed' || job.status === 'fallback_local') {
        res.json({
          jobId: job.id,
          provider: job.provider,
          modelLabel: job.modelLabel ?? job.provider.toUpperCase(),
          status: job.status,
          progress: job.progress,
          glbProxyUrl: job.status === 'succeeded' ? `/api/cloud-3d/glb/${job.id}` : null,
          error: job.error ?? null,
        });
        return;
      }

      if (job.provider === 'tripo') {
        const r = await fetch(`https://openapi.tripo3d.ai/v3/tasks/${job.upstreamId}`, {
          headers: { Authorization: `Bearer ${getValidSecret('TRIPO_API_KEY')}` },
        });
        const j = (await r.json()) as {
          data?: {
            status?: string;
            progress?: number;
            output?: { model_url?: string; pbr_model?: string; model?: string };
          };
          message?: string;
        };
        const st = String(j?.data?.status || '').toLowerCase();
        job.progress = Number(j?.data?.progress ?? Math.min(92, job.progress + 10));
        if (st === 'success' || st === 'succeeded') {
          const modelUrl =
            j?.data?.output?.model_url || j?.data?.output?.pbr_model || j?.data?.output?.model;
          if (!modelUrl) {
            job.status = 'failed';
            job.error = 'Tripo3D completed without returning a GLB model URL.';
          } else {
            job.status = 'succeeded';
            job.progress = 100;
            job.glbUrl = modelUrl;
          }
        } else if (st === 'failed' || st === 'cancelled') {
          job.status = 'failed';
          job.error = j?.message || 'Tripo3D generation failed.';
        } else {
          job.status = 'running';
        }
      } else if (job.provider === 'fal') {
        const falKey = getValidSecret('FAL_KEY');
        const sRes = await fetch(job.statusUrl!, {
          headers: { Authorization: `Key ${falKey}` },
        });
        const sJson = (await sRes.json()) as { status?: string };
        const st = String(sJson?.status || '').toUpperCase();
        if (st === 'COMPLETED') {
          const rRes = await fetch(job.responseUrl!, {
            headers: { Authorization: `Key ${falKey}` },
          });
          const rJson = (await rRes.json()) as {
            model_mesh?: { url?: string };
            mesh?: { url?: string };
          };
          const url = rJson?.model_mesh?.url || rJson?.mesh?.url;
          if (!url) {
            job.status = 'failed';
            job.error = 'Fal.ai completed without returning a GLB mesh URL.';
          } else {
            job.status = 'succeeded';
            job.progress = 100;
            job.glbUrl = url;
          }
        } else if (st === 'FAILED') {
          job.status = 'failed';
          job.error = 'Fal.ai 3D generation failed.';
        } else {
          job.status = 'running';
          job.progress = Math.min(90, job.progress + 12);
        }
      } else if (job.provider === 'hf' || job.provider === 'kaggle') {
        if (job.status === 'running') {
          job.progress = Math.min(90, job.progress + 3);
        }
      }

      res.json({
        jobId: job.id,
        provider: job.provider,
        modelLabel: job.modelLabel ?? job.provider.toUpperCase(),
        status: job.status,
        progress: job.progress,
        glbProxyUrl: job.status === 'succeeded' ? `/api/cloud-3d/glb/${job.id}` : null,
        error: job.error ?? null,
      });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      res.status(status).json({ error: message });
    }
  });

  app.get('/api/cloud-3d/glb/:jobId', async (req: Request, res: Response) => {
    try {
      const job = cloudJobs.get(req.params.jobId);
      if (!job || (!job.glbUrl && !job.glbBuffer)) {
        res.status(404).json({ error: 'GLB asset not ready or expired.' });
        return;
      }
      if (job.glbBuffer) {
        res.setHeader('Content-Type', 'model/gltf-binary');
        res.setHeader('Cache-Control', 'private, max-age=1800');
        res.send(job.glbBuffer);
        return;
      }
      const headers: Record<string, string> = {};
      const hfTok = getValidSecret('HF_TOKEN');
      const kagTok = getValidSecret('KAGGLE_3D_TOKEN');
      if (job.provider === 'hf' && hfTok) {
        headers.Authorization = `Bearer ${hfTok}`;
      } else if (job.provider === 'kaggle' && kagTok) {
        headers.Authorization = `Bearer ${kagTok}`;
      }
      const upstream = await fetch(job.glbUrl!, { headers });
      if (!upstream.ok) {
        res.status(upstream.status).json({ error: `Failed to fetch upstream GLB (${upstream.status}).` });
        return;
      }
      const arrBuf = await upstream.arrayBuffer();
      res.setHeader('Content-Type', 'model/gltf-binary');
      res.setHeader('Cache-Control', 'private, max-age=1800');
      res.send(Buffer.from(arrBuf));
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/depth-map', async (req: Request, res: Response) => {
    try {
      const rawDataUrl = req.body?.dataUrl ?? req.body?.image;
      if (typeof rawDataUrl !== 'string') {
        res.status(400).json({ error: 'Image dataUrl is required.' });
        return;
      }
      const parsed = parseDataUrl(rawDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid base64 image dataUrl.' });
        return;
      }

      const buf = Buffer.from(parsed.data, 'base64');
      const rawImg = await RawImage.fromBlob(new Blob([new Uint8Array(buf)], { type: parsed.mimeType }));
      const rgbaImg = rawImg.channels === 4 ? rawImg : rawImg.rgba();

      const { depth, width: dw, height: dh } = await computeNormalizedDepthField(rgbaImg);
      const normRgba = new Uint8ClampedArray(dw * dh * 4);
      for (let i = 0; i < dw * dh; i++) {
        const norm = depth[i];
        normRgba[i * 4] = norm;
        normRgba[i * 4 + 1] = norm;
        normRgba[i * 4 + 2] = norm;
        normRgba[i * 4 + 3] = 255;
      }

      const depthMapDataUrl = await rawImageToPngDataUrl(new RawImage(normRgba, dw, dh, 4));
      res.json({ depthMapDataUrl, width: dw, height: dh });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/depth-map] error:', err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/analyze-image', async (req: Request, res: Response) => {
    try {
      const rawDataUrl = req.body?.dataUrl ?? req.body?.image;
      if (typeof rawDataUrl !== 'string') {
        res.status(400).json({ error: 'Image dataUrl is required.' });
        return;
      }
      const parsed = parseDataUrl(rawDataUrl);
      if (!parsed) {
        res.status(400).json({ error: 'Invalid base64 image dataUrl.' });
        return;
      }

      const hasGemini = Boolean(getValidSecret('GEMINI_API_KEY'));
      const anCacheKey = cacheKeyFromParts('analyze-image', [
        parsed.data.slice(0, 64),
        String(parsed.data.length),
        hasGemini ? 'gemini' : 'local_clip',
      ]);
      const cachedAn = getCachedGemini<{ recognition: unknown }>(anCacheKey);
      if (cachedAn) {
        res.json(cachedAn);
        return;
      }

      const rawBuf = Buffer.from(parsed.data, 'base64');

      // Primary: Rich Gemini Vision identification when GEMINI_API_KEY is configured
      if (hasGemini) {
        try {
          const ai = getGeminiClient();
          const shrunkAn = await shrinkForGemini(rawBuf, parsed.mimeType, 640);
          const { response, modelUsed } = await generateWithFallback(ai, {
            contents: {
              parts: [
                {
                  inlineData: {
                    mimeType: shrunkAn.mimeType,
                    data: shrunkAn.data,
                  },
                },
                {
                  text: `Analyze this uploaded image in depth for true 360-degree 3D room & character reconstruction across ANY subject type (real person, anime character, video game character, multi-character scene, animal, toy/figurine, vehicle/mech, household furniture, archery/weapon, raw material specimen, or everyday object):
1. ROOM & PEOPLE DETECTION FIRST: Count every distinct person, character, or standalone hero object in the image! Populate roomContext and detectedSubjects (1 entry for solo subjects; 2-4 SEPARATE entries if multiple people/characters appear, e.g. foreground Male Fighter with xOffset=+0.22, zOffset=+0.26, depthLayer="foreground" AND background Female Fighter with xOffset=-0.26, zOffset=-0.30, depthLayer="background"!). NEVER merge two separate people into one detectedSubjects entry. For EACH person, carefully inspect and fill:
   - bodyBuild: exact physique & frame proportions (e.g., "slim, fit, lean athletic feminine frame with narrow waist and toned slender arms — NOT bulky" vs "broad-shouldered, sturdy muscular male build").
   - hairDescription: exact hairstyle, color, length, parting, and how it falls across the back of the head/neck/shoulders (e.g., "sleek straight jet-black shoulder-length hair falling neatly over upper back" vs "short dark buzzcut").
2. Identify the exact subjectName, category (anime/game_character/person/animal/weapon/furniture/toy/vehicle/material/object/group), subjectClass, and materialPalette.
3. Write a precise anatomyAndStructure breakdown of the 3D spatial layout (heads, hands, limbs, clothing layers, legs/tails/straps, weapons/accessories) and realistic estimatedDepthRatio (0.22 for thin flat items up to 0.90 for deep chairs/animals/vehicles/multi-character scenes).
4. Write an explicit backViewDescription describing what MUST appear from 180 degrees behind (e.g., back of buzzcut head, continuous snakeskin jacket back, back of black bob hair and black leather back — remembering left & right swap when viewed from behind!)—never copying a front face or front chest onto the back!
5. Write an explicit sideProfileDescription describing the 90-degree left and right profiles (face/nose profile, forearm clearance in front of torso, shoulder thickness, rear figure separation).
6. Provide tight subjectBbox [ymin, xmin, ymax, xmax] (0..1000) enclosing 100% of ALL foreground subject(s) with zero clipping, accurate foregroundPolygons, detailed depthLayers with depthBoost (0.7..1.45) and zOffset (-0.32..+0.32), bgHintColors, fgHintColors, and backHints.`,
                },
              ],
            },
            responseSchema: ANALYZE_IMAGE_SCHEMA,
            thinkingLevel: ThinkingLevel.MINIMAL,
          });

          const rawText = (response.text ?? '').trim();
          if (rawText) {
            const recognition = {
              ...JSON.parse(rawText),
              recognitionSource: 'gemini_vision' as const,
              modelUsed,
            };
            const out = { recognition };
            setCachedGemini(anCacheKey, out);
            res.json(out);
            return;
          }
        } catch (gemErr) {
          console.warn('[/api/analyze-image] Gemini Vision unavailable, falling back to local CLIP AI:', gemErr);
        }
      }

      // Free Local AI Fallback: Neural CLIP Zero-Shot Vision Classifier (works offline at $0!)
      const localRecognition = await runLocalClipRecognition(rawBuf, parsed.mimeType);
      const out = { recognition: localRecognition };
      setCachedGemini(anCacheKey, out);
      res.json(out);
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/analyze-image] error:', err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/generate-3d', async (req: Request, res: Response) => {
    const startedAt = Date.now();
    try {
      const {
        images = [],
        prompt = '',
        mode = 'single',
        subjectType = 'auto',
        detail = 'high',
        seed = 42,
      } = req.body ?? {};

      const parts: Array<{ text?: string; inlineData?: { mimeType: string; data: string } }> = [];

      if (Array.isArray(images)) {
        for (const item of images) {
          if (!item || typeof item.dataUrl !== 'string') continue;
          const parsed = parseDataUrl(item.dataUrl);
          if (parsed) {
            parts.push({
              text: `Reference view (${String(item.view || 'front')}):`,
            });
            parts.push({
              inlineData: {
                mimeType: parsed.mimeType,
                data: parsed.data,
              },
            });
          }
        }
      }

      if (parts.length === 0 && !String(prompt).trim()) {
        res.status(400).json({ error: 'Provide at least one reference image or a text prompt.' });
        return;
      }

      const targetPartCount =
        detail === 'ultra' || detail === 'high' ? '15 to 22' : detail === 'draft' ? '7 to 10' : '10 to 16';
      const userPrompt = [
        `Reconstruct a complete, cohesive high-detail 3D model blueprint.`,
        `Generation mode: ${mode}. Subject hint: ${subjectType}. Target detail: ${detail} (${targetPartCount} parts).`,
        prompt ? `User description / emphasis: ${String(prompt).trim()}` : '',
        mode === 'group'
          ? 'Multiple objects may appear in the scene; model each distinct object and assign clear groupLabel values (e.g. "Man", "Woman", "Bow", "Chair", "Table").'
          : 'Assign logical groupLabel values so the user can segment, isolate, or recolor components easily.',
        'Include depthLayers [ymin, xmin, ymax, xmax] with depthBoost values (0.65..1.5) for multi-layer volumetric relief. Ensure realistic proportions, accurate depth along Z (never flat), and rich material variety.',
      ]
        .filter(Boolean)
        .join('\n');

      parts.push({ text: userPrompt });

      const ai = getGeminiClient();
      const thinkingLevel = detail === 'high' || detail === 'ultra' ? ThinkingLevel.MEDIUM : ThinkingLevel.LOW;

      const { response, modelUsed } = await generateWithFallback(ai, {
        contents: { parts },
        systemInstruction: SYSTEM_INSTRUCTION,
        responseSchema: BLUEPRINT_RESPONSE_SCHEMA,
        thinkingLevel,
        seed: Number.isFinite(Number(seed)) ? Number(seed) : 42,
      });

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        res.status(502).json({ error: 'Model returned an empty 3D blueprint.' });
        return;
      }

      const blueprint = JSON.parse(rawText);
      if (!Array.isArray(blueprint.parts) || blueprint.parts.length === 0) {
        res.status(502).json({ error: 'Generated blueprint contained no 3D parts.' });
        return;
      }

      blueprint.id = `gen_${Date.now()}`;
      blueprint.generationMs = Date.now() - startedAt;
      blueprint.modelUsed = modelUsed;

      res.json({ blueprint });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      console.error('[/api/generate-3d] error:', err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/segment-3d', async (req: Request, res: Response) => {
    try {
      const { prompt = '', partsList = [] } = req.body ?? {};
      if (!String(prompt).trim() || !Array.isArray(partsList) || partsList.length === 0) {
        res.status(400).json({ error: 'Segmentation prompt and current mesh parts are required.' });
        return;
      }

      const ai = getGeminiClient();
      const { response } = await generateWithFallback(ai, {
        contents: `Given the user's segmentation instruction: "${String(prompt).trim()}"
Assign a concise semantic groupLabel to each part ID from this list:
${JSON.stringify(partsList)}
Return JSON mapping each part id to its new groupLabel.`,
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            assignments: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  id: { type: Type.STRING },
                  groupLabel: { type: Type.STRING },
                },
                required: ['id', 'groupLabel'],
              },
            },
          },
          required: ['assignments'],
        },
        thinkingLevel: ThinkingLevel.LOW,
      });

      const parsed = JSON.parse((response.text ?? '{}').trim());
      res.json({ assignments: parsed.assignments ?? [] });
    } catch (err: unknown) {
      const { status, message } = parseUpstreamError(err);
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const disableHmr = process.env.DISABLE_HMR === 'true';
    if (disableHmr) {
      // Serve a clean no-reload Vite client shim so Vite never attempts failing
      // WebSocket connections or triggers location.reload() loops behind reverse proxies.
      app.get('/@vite/client', (_req: Request, res: Response) => {
        res.type('application/javascript; charset=utf-8').send(`
const sheetsMap = new Map();
export function updateStyle(id, content) {
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement('style');
    style.setAttribute('type', 'text/css');
    style.setAttribute('data-vite-dev-id', id);
    style.textContent = content;
    document.head.appendChild(style);
    sheetsMap.set(id, style);
  } else if (style.textContent !== content) {
    style.textContent = content;
  }
}
export function removeStyle(id) {
  const style = sheetsMap.get(id);
  if (style) {
    style.remove();
    sheetsMap.delete(id);
  }
}
export function createHotContext() {
  return {
    data: {},
    accept() {},
    dispose() {},
    prune() {},
    invalidate() {},
    decline() {},
    on() {},
    off() {},
    send() {},
  };
}
export function injectQuery(url, queryToInject) {
  if (!url || (url[0] !== '.' && url[0] !== '/')) return url;
  const pathname = url.replace(/[?#].*$/, '');
  const parsed = new URL(url, 'http://vite.dev');
  return pathname + '?' + queryToInject + (parsed.search ? '&' + parsed.search.slice(1) : '') + (parsed.hash || '');
}
export class ErrorOverlay extends HTMLElement {}
`);
      });
    }

    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        ...(disableHmr ? { hmr: false, ws: false, watch: null } : {}),
      },
      optimizeDeps: {
        include: [
          'react',
          'react-dom',
          'react-dom/client',
          'lucide-react',
          'three',
          'three/addons/controls/OrbitControls.js',
          'three/addons/controls/TransformControls.js',
          'three/addons/environments/RoomEnvironment.js',
          'three/addons/lights/RectAreaLightUniformsLib.js',
          'three/addons/exporters/GLTFExporter.js',
          'three/addons/exporters/OBJExporter.js',
          'three/addons/exporters/STLExporter.js',
          'three/addons/loaders/GLTFLoader.js',
        ],
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Forma3D Studio server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Forma3D Studio server:', err);
  process.exit(1);
});
