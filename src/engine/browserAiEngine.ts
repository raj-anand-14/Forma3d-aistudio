import type { CropRect, ImageRecognitionResult, QualityTier } from '../types/studio';

const LOCAL_CLIP_MODEL = 'Xenova/clip-vit-base-patch32';
const BROWSER_HF_TOKEN_KEY = 'forma3d_browser_hf_token';

export function getBrowserHfToken(): string {
  try {
    return (localStorage.getItem(BROWSER_HF_TOKEN_KEY) || '').trim();
  } catch {
    return '';
  }
}

export function setBrowserHfToken(token: string | null): void {
  try {
    if (!token || !token.trim()) {
      localStorage.removeItem(BROWSER_HF_TOKEN_KEY);
    } else {
      localStorage.setItem(BROWSER_HF_TOKEN_KEY, token.trim());
    }
  } catch {
    // Ignore storage errors in restricted contexts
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

/**
 * Runs real neural briaai/RMBG-1.4 foreground segmentation directly inside the browser
 * (for static GitHub Pages mode), preserving dark interior clothing (shirts, pants, hair)
 * via border-connected background flood-fill and stripping edge halos & floating dust.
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

  // Border-connected background map so dark interior clothing (shirts, pants, hair, eyes)
  // can NEVER be punched out as transparent holes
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

  // Strip floating dust & sidebar text specks (< 0.55% area or < 2.5% of largest body)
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

  // Compute tight bounding box + defringe 1-2px edge halos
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

const BROWSER_CLIP_CATEGORIES = [
  { label: 'an anime character, manga character, or Japanese cel-shaded anime illustration', category: 'anime' as const, subjectClass: 'Anime Character', defaultName: 'Anime Character Figure', depthRatio: 0.48 },
  { label: 'a video game character, 3D game fighter, CGI hero, or game character render', category: 'game_character' as const, subjectClass: 'Game Character', defaultName: 'Video Game Character', depthRatio: 0.54 },
  { label: 'multiple people, a duo of fighters, or a group of characters standing together', category: 'group' as const, subjectClass: 'Multi-Character Group', defaultName: 'Multi-Character Scene', depthRatio: 0.68 },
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

export async function runBrowserClipRecognition(imageDataUrl: string): Promise<ImageRecognitionResult> {
  const classifier = await getBrowserClipPipeline();
  const catScores = (await classifier(
    imageDataUrl,
    BROWSER_CLIP_CATEGORIES.map((c) => c.label),
  )) as Array<{ label: string; score: number }>;

  const top =
    BROWSER_CLIP_CATEGORIES.find((c) => c.label === catScores?.[0]?.label) ??
    BROWSER_CLIP_CATEGORIES[BROWSER_CLIP_CATEGORIES.length - 1];
  const confidence = Number((catScores?.[0]?.score ?? 0.5).toFixed(3));

  const matScores = (await classifier(
    imageDataUrl,
    BROWSER_CLIP_MATERIALS.map((m) => m.label),
  )) as Array<{ label: string; score: number }>;
  const materials = (matScores ?? [])
    .slice(0, 3)
    .map((m) => BROWSER_CLIP_MATERIALS.find((x) => x.label === m.label)?.name)
    .filter((x): x is string => Boolean(x));

  return {
    subjectName: top.defaultName,
    category: top.category,
    subjectClass: top.subjectClass,
    recognitionSource: 'local_clip',
    modelUsed: `${LOCAL_CLIP_MODEL} (browser)`,
    confidence,
    recognizedElements: [top.subjectClass, ...materials.slice(0, 2)],
    foregroundDescription: `Identified in-browser by CLIP neural AI (${Math.round(confidence * 100)}%) as ${top.subjectClass} (${materials.join(', ') || 'textured PBR'}).`,
    anatomyAndStructure: `360° ${top.subjectClass} reconstruction with ${materials.join(', ').toLowerCase() || 'detailed PBR'} materials.`,
    backViewDescription: `Rear 180° silhouette and continuous outfit/surface matching the front ${top.subjectClass}.`,
    sideProfileDescription: `90° orthographic profile with balanced depth ratio (${top.depthRatio}).`,
    materialPalette: materials.length > 0 ? materials : ['PBR Textured'],
    estimatedDepthRatio: top.depthRatio,
    hasBusyBackground: true,
    subjectBbox: [40, 40, 960, 960],
    foregroundPolygons: [],
    depthLayers: [],
    bgHintColors: ['#ffffff'],
    fgHintColors: ['#333333'],
  };
}

/**
 * Generates clean, background-free Back 180° and Left/Right 90° profile cutouts in-browser
 * directly from the transparent RMBG-1.4 cutout canvas.
 */
export async function synthesizeBrowserTurnaroundCutouts(
  cutoutDataUrl: string,
  angles: Array<'back' | 'left' | 'right'>,
  depthRatio = 0.52,
): Promise<Partial<Record<'back' | 'left' | 'right', string>>> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Could not load cutout image for browser turnaround.'));
    el.src = cutoutDataUrl;
  });

  const maxEdge = 512;
  const scale = Math.min(1, maxEdge / Math.max(1, img.width, img.height));
  const w = Math.max(64, Math.round(img.width * scale));
  const h = Math.max(64, Math.round(img.height * scale));

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = w;
  srcCanvas.height = h;
  const sctx = srcCanvas.getContext('2d', { willReadFrequently: true })!;
  sctx.drawImage(img, 0, 0, w, h);
  const src = sctx.getImageData(0, 0, w, h).data;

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

  const outUrls: Partial<Record<'back' | 'left' | 'right', string>> = {};

  if (angles.includes('back')) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const mx = x >= minX && x <= maxX ? maxX - (x - minX) : w - 1 - x;
        const si = (y * w + mx) * 4;
        const di = (y * w + x) * 4;
        const a = src[si + 3];
        if (a < 8) continue;
        out[di] = Math.round(src[si] * 0.92);
        out[di + 1] = Math.round(src[si + 1] * 0.92);
        out[di + 2] = Math.round(src[si + 2] * 0.92);
        out[di + 3] = a;
      }
    }
    outUrls.back = rgbaToPngDataUrl(out, w, h);
  }

  for (const sideAngle of (['left', 'right'] as const).filter((a) => angles.includes(a))) {
    const out = new Uint8ClampedArray(w * h * 4);
    const maxSideW = Math.max(36, Math.round(Math.min(w * 0.7, Math.max(bw, bh * 0.55) * depthRatio)));
    const centerX = Math.round(w * 0.5);

    for (let y = minY; y <= maxY; y++) {
      const rowPixels: number[] = [];
      for (let x = minX; x <= maxX; x++) {
        if (src[(y * w + x) * 4 + 3] >= 120) rowPixels.push(x);
      }
      if (rowPixels.length < 2) continue;
      const rowSpanRatio = Math.min(1, (rowPixels[rowPixels.length - 1] - rowPixels[0] + 1) / bw);
      const halfThick = Math.max(6, Math.round(maxSideW * 0.5 * (0.4 + 0.6 * Math.sqrt(rowSpanRatio))));
      const xStart = Math.max(2, centerX - halfThick);
      const xEnd = Math.min(w - 3, centerX + halfThick);
      const span = Math.max(1, xEnd - xStart);
      const flankCount = Math.max(1, Math.min(rowPixels.length, Math.round(rowPixels.length * 0.42)));

      for (let sx = xStart; sx <= xEnd; sx++) {
        const t = (sx - xStart) / span;
        const frontFrac = sideAngle === 'left' ? t : 1 - t;
        const idxOff = Math.min(
          rowPixels.length - 1,
          Math.max(
            0,
            sideAngle === 'left'
              ? Math.round((1 - frontFrac) * (flankCount - 1))
              : rowPixels.length - 1 - Math.round((1 - frontFrac) * (flankCount - 1)),
          ),
        );
        const fx = rowPixels[idxOff];
        const si = (y * w + fx) * 4;
        const di = (y * w + sx) * 4;
        const cyl = Math.sqrt(Math.max(0.15, 1 - Math.pow(t * 2 - 1, 2)));
        const shade = 0.8 + 0.22 * cyl;
        out[di] = Math.min(255, Math.round(src[si] * shade));
        out[di + 1] = Math.min(255, Math.round(src[si + 1] * shade));
        out[di + 2] = Math.min(255, Math.round(src[si + 2] * shade));
        out[di + 3] = 255;
      }
    }
    outUrls[sideAngle] = rgbaToPngDataUrl(out, w, h);
  }

  return outUrls;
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

function extractGlbUrl(base: string, prefix: string, node: unknown, depth = 0): string {
  if (depth > 5 || node == null) return '';
  if (typeof node === 'string') {
    const t = node.trim();
    if (/\.(glb|gltf)(\?|$)/i.test(t) && !t.includes('<')) return normalizeGradioUrl(base, prefix, t);
    const m = t.match(/(?:src|href)=["']([^"']+\.(?:glb|gltf)[^"']*)["']/i);
    if (m?.[1]) return normalizeGradioUrl(base, prefix, m[1]);
    return '';
  }
  if (Array.isArray(node)) {
    for (const el of node) {
      const hit = extractGlbUrl(base, prefix, el, depth + 1);
      if (hit) return hit;
    }
    return '';
  }
  if (typeof node === 'object') {
    const obj = node as Record<string, unknown>;
    if (typeof obj.url === 'string' && obj.url.trim()) return normalizeGradioUrl(base, prefix, obj.url);
    if (typeof obj.path === 'string' && obj.path.trim()) return normalizeGradioUrl(base, prefix, obj.path);
    if ('value' in obj && obj.value != null) {
      const hit = extractGlbUrl(base, prefix, obj.value, depth + 1);
      if (hit) return hit;
    }
  }
  return '';
}

/**
 * Direct-from-browser FREE Hugging Face GPU 3D Diffusion (TRELLIS Native PBR -> TripoSG -> Hunyuan3D-2.1).
 * Works directly on static GitHub Pages (https://raj-anand-14.github.io) because all 4 Spaces support CORS!
 */
export async function runBrowserFreeHf3D(params: {
  frontDataUrl: string;
  qualityTier: QualityTier;
  seed: number;
  onProgress?: (pct: number, stage: string) => void;
}): Promise<{ glbBlobUrl: string; providerLabel: string }> {
  const { frontDataUrl, qualityTier, seed, onProgress } = params;
  const hfToken = getBrowserHfToken();
  const headers: Record<string, string> = hfToken ? { Authorization: `Bearer ${hfToken}` } : {};
  const imgBlob = await dataUrlToBlob(frontDataUrl);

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

  const runGradioStep = async (
    base: string,
    prefix: string,
    fnIndex: number,
    data: unknown[],
    sessionHash: string,
    label: string,
  ): Promise<unknown[]> => {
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
            onProgress?.(42, `${label} sculpting high-detail 3D geometry & PBR textures...`);
          } else if (ev.msg === 'progress' && ev.progress_data?.[0]?.progress != null) {
            const p = Math.min(92, Math.round(42 + ev.progress_data[0].progress * 50));
            onProgress?.(p, `${label} diffusing 3D mesh (${p}%)...`);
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
  };

  const fetchAsBlobUrl = async (remoteUrl: string): Promise<string> => {
    const r = await fetch(remoteUrl, { headers });
    if (!r.ok) throw new Error(`Failed to fetch GLB (${r.status})`);
    const blob = await r.blob();
    return URL.createObjectURL(blob);
  };

  const numSeed = Number.isFinite(seed) ? seed : 42;
  const errors: string[] = [];

  // 1. Microsoft TRELLIS Native PBR (High-Detail UV-Mapped 1024-2048px PBR GLB!)
  try {
    const base = 'https://trellis-community-trellis.hf.space';
    const label = 'TRELLIS Native PBR (Free GPU)';
    onProgress?.(22, `Connecting to ${label}...`);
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
    if (startFn != null) await runGradioStep(base, prefix, startFn, [], sessionHash, label).catch(() => undefined);

    let cleanArg: unknown = frontRef;
    if (prepFn != null) {
      try {
        const pOut = await runGradioStep(base, prefix, prepFn, [frontRef], sessionHash, label);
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

    const ssSteps = qualityTier === 'fast' ? 12 : qualityTier === 'cinema' ? 22 : 16;
    const slatSteps = qualityTier === 'fast' ? 12 : qualityTier === 'cinema' ? 20 : 14;
    const simplify = qualityTier === 'cinema' ? 0.92 : 0.94;
    const texSize = qualityTier === 'cinema' ? 2048 : 1024;
    onProgress?.(36, `${label} generating 3D geometry + ${texSize}px PBR texture...`);

    const out = await runGradioStep(
      base,
      prefix,
      genFn,
      [cleanArg, [], false, numSeed, 7.5, ssSteps, 3.0, slatSteps, 'stochastic', simplify, texSize],
      sessionHash,
      label,
    );
    const glbUrl =
      extractGlbUrl(base, prefix, out[2]) ||
      extractGlbUrl(base, prefix, out[3]) ||
      extractGlbUrl(base, prefix, out);
    if (!glbUrl) throw new Error('TRELLIS returned no GLB');
    onProgress?.(95, 'Downloading high-detail TRELLIS .GLB...');
    return { glbBlobUrl: await fetchAsBlobUrl(glbUrl), providerLabel: label };
  } catch (err) {
    errors.push(`TRELLIS: ${err instanceof Error ? err.message : String(err)}`);
  }

  // 2. VAST-AI TripoSG + PBR (Open-source Tripo3D diffusion model!)
  try {
    const base = 'https://vast-ai-triposg.hf.space';
    const label = 'TripoSG + PBR (Free GPU)';
    onProgress?.(28, `Connecting to ${label}...`);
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
    if (startFn != null) await runGradioStep(base, prefix, startFn, [], sessionHash, label).catch(() => undefined);

    let segArg: unknown = frontRef;
    if (segFn != null) {
      try {
        const sOut = await runGradioStep(base, prefix, segFn, [frontRef], sessionHash, label);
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

    const steps = qualityTier === 'fast' ? 28 : qualityTier === 'cinema' ? 48 : 36;
    const targetFaces = qualityTier === 'cinema' ? 200000 : 120000;
    const geomOut = await runGradioStep(
      base,
      prefix,
      geomFn,
      [segArg, numSeed, steps, 7.0, true, targetFaces],
      sessionHash,
      label,
    );
    let bestUrl = extractGlbUrl(base, prefix, geomOut[0]);
    if (!bestUrl) throw new Error('TripoSG returned no geometry GLB');

    if (texFn != null) {
      try {
        onProgress?.(72, 'TripoSG painting high-res UV PBR textures...');
        const rawGlb = geomOut[0];
        const glbArg =
          rawGlb && typeof rawGlb === 'object' && 'value' in (rawGlb as Record<string, unknown>)
            ? (rawGlb as Record<string, unknown>).value
            : rawGlb;
        const texOut = await runGradioStep(base, prefix, texFn, [frontRef, glbArg, numSeed], sessionHash, label);
        const texUrl = extractGlbUrl(base, prefix, texOut[0]);
        if (texUrl) bestUrl = texUrl;
      } catch {
        // Keep TripoSG geometry for 4-view PBR projection
      }
    }
    onProgress?.(95, 'Downloading TripoSG .GLB...');
    return { glbBlobUrl: await fetchAsBlobUrl(bestUrl), providerLabel: label };
  } catch (err) {
    errors.push(`TripoSG: ${err instanceof Error ? err.message : String(err)}`);
  }

  // 3. Tencent Hunyuan3D-2.1 PBR
  try {
    const base = 'https://tencent-hunyuan3d-2-1.hf.space';
    const label = 'Hunyuan3D-2.1 PBR (Free GPU)';
    onProgress?.(32, `Connecting to ${label}...`);
    const cfg = (await fetch(`${base}/config`, { headers }).then((r) => r.json())) as {
      api_prefix?: string;
      dependencies?: Array<{ id?: number; api_name?: string }>;
    };
    const prefix = cfg.api_prefix || '';
    const dep = (cfg.dependencies ?? []).find(
      (d) => d.api_name === 'generation_all' || d.api_name === '/generation_all',
    );
    if (!dep || typeof dep.id !== 'number') throw new Error('Hunyuan3D-2.1 endpoint not found');

    const frontRef = await uploadFile(base, prefix);
    const sessionHash = `f3d_bhy_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    const octree = qualityTier === 'cinema' ? 384 : 256;
    const steps = qualityTier === 'fast' ? 20 : qualityTier === 'cinema' ? 35 : 30;
    const out = await runGradioStep(
      base,
      prefix,
      dep.id,
      [null, frontRef, null, null, null, null, steps, 5.0, numSeed, octree, true, 8000, false],
      sessionHash,
      label,
    );
    const glbUrl =
      extractGlbUrl(base, prefix, out[1]) ||
      extractGlbUrl(base, prefix, out[0]) ||
      extractGlbUrl(base, prefix, out);
    if (!glbUrl) throw new Error('Hunyuan3D-2.1 returned no GLB');
    onProgress?.(95, 'Downloading Hunyuan3D-2.1 .GLB...');
    return { glbBlobUrl: await fetchAsBlobUrl(glbUrl), providerLabel: label };
  } catch (err) {
    errors.push(`Hunyuan3D-2.1: ${err instanceof Error ? err.message : String(err)}`);
  }

  throw new Error(errors[0] || 'Free Hugging Face GPU Spaces are temporarily busy.');
}
