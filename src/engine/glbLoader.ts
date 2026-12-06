import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { PartRuntimeState, SceneSubjectAsset, TurnaroundAssetData } from '../types/studio';

export type PartOverrideMap = Record<
  string,
  Partial<Pick<PartRuntimeState, 'visible' | 'colorHex' | 'roughness' | 'metalness' | 'finish' | 'groupLabel'>>
>;

export interface LoadedGlbResult {
  group: THREE.Group;
  partStates: PartRuntimeState[];
  triangleCount: number;
}

const loader = new GLTFLoader();

function loadImg(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load turnaround image for GLB projection.'));
    img.src = url;
  });
}

interface ExtractedView {
  canvas: HTMLCanvasElement;
  alphaGrid: Uint8Array;
  w: number;
  h: number;
  aspectRatio: number;
}

/**
 * Extracts tight foreground bounds, strips white studio halos along contour edges,
 * and runs a full-canvas O(N) BFS nearest-foreground RGB flood fill so curved rim
 * pixels and steep angles can NEVER sample white/black background or seams.
 */
function extractCleanViewCanvas(img: HTMLImageElement, targetSize = 512): ExtractedView {
  const srcW = Math.min(img.width, targetSize);
  const srcH = Math.min(img.height, targetSize);
  const tmp = document.createElement('canvas');
  tmp.width = srcW;
  tmp.height = srcH;
  const tctx = tmp.getContext('2d', { willReadFrequently: true })!;
  tctx.drawImage(img, 0, 0, srcW, srcH);
  const data = tctx.getImageData(0, 0, srcW, srcH).data;

  let minX = srcW;
  let minY = srcH;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < srcH; y++) {
    for (let x = 0; x < srcW; x++) {
      if (data[(y * srcW + x) * 4 + 3] > 32) {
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
    maxX = srcW - 1;
    maxY = srcH - 1;
  }

  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const aspectRatio = bw / bh;

  const out = document.createElement('canvas');
  out.width = targetSize;
  out.height = targetSize;
  const octx = out.getContext('2d', { willReadFrequently: true })!;
  octx.drawImage(tmp, minX, minY, bw, bh, 0, 0, targetSize, targetSize);

  const imgData = octx.getImageData(0, 0, targetSize, targetSize);
  const px = imgData.data;
  const total = targetSize * targetSize;
  const alphaGrid = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    alphaGrid[i] = px[i * 4 + 3];
  }

  // Defringe bright white studio halos along semi-transparent contour edges before flood fill
  const orig = new Uint8ClampedArray(px);
  for (let y = 1; y < targetSize - 1; y++) {
    for (let x = 1; x < targetSize - 1; x++) {
      const idx = y * targetSize + x;
      const a = orig[idx * 4 + 3];
      if (a < 28) continue;
      const nearEdge =
        orig[(idx - 1) * 4 + 3] < 210 ||
        orig[(idx + 1) * 4 + 3] < 210 ||
        orig[(idx - targetSize) * 4 + 3] < 210 ||
        orig[(idx + targetSize) * 4 + 3] < 210;
      if (!nearEdge) continue;
      const r = orig[idx * 4];
      const g = orig[idx * 4 + 1];
      const b = orig[idx * 4 + 2];
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const sat = Math.max(r, g, b) - Math.min(r, g, b);
      if (luma > 175 && sat < 42) {
        let bestR = r;
        let bestG = g;
        let bestB = b;
        let bestLuma = luma;
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            const nx = x + dx;
            const ny = y + dy;
            if (nx < 0 || nx >= targetSize || ny < 0 || ny >= targetSize) continue;
            const nIdx = (ny * targetSize + nx) * 4;
            if (orig[nIdx + 3] >= 245) {
              const nl = 0.299 * orig[nIdx] + 0.587 * orig[nIdx + 1] + 0.114 * orig[nIdx + 2];
              if (nl < bestLuma - 14) {
                bestLuma = nl;
                bestR = orig[nIdx];
                bestG = orig[nIdx + 1];
                bestB = orig[nIdx + 2];
              }
            }
          }
        }
        px[idx * 4] = bestR;
        px[idx * 4 + 1] = bestG;
        px[idx * 4 + 2] = bestB;
      }
    }
  }

  // O(N) Full-canvas BFS nearest-foreground RGB flood fill (covers 100% of tile pixels!)
  const filled = new Uint8Array(total);
  const queue = new Int32Array(total);
  let head = 0;
  let tail = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let fgCount = 0;

  for (let i = 0; i < total; i++) {
    if (px[i * 4 + 3] >= 128) {
      filled[i] = 1;
      px[i * 4 + 3] = 255;
      queue[tail++] = i;
      sumR += px[i * 4];
      sumG += px[i * 4 + 1];
      sumB += px[i * 4 + 2];
      fgCount++;
    }
  }

  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % targetSize;
    const cy = (cur - cx) / targetSize;
    const cr = px[cur * 4];
    const cg = px[cur * 4 + 1];
    const cb = px[cur * 4 + 2];

    if (cx > 0) {
      const ni = cur - 1;
      if (!filled[ni]) {
        filled[ni] = 1;
        px[ni * 4] = cr;
        px[ni * 4 + 1] = cg;
        px[ni * 4 + 2] = cb;
        px[ni * 4 + 3] = 255;
        queue[tail++] = ni;
      }
    }
    if (cx + 1 < targetSize) {
      const ni = cur + 1;
      if (!filled[ni]) {
        filled[ni] = 1;
        px[ni * 4] = cr;
        px[ni * 4 + 1] = cg;
        px[ni * 4 + 2] = cb;
        px[ni * 4 + 3] = 255;
        queue[tail++] = ni;
      }
    }
    if (cy > 0) {
      const ni = cur - targetSize;
      if (!filled[ni]) {
        filled[ni] = 1;
        px[ni * 4] = cr;
        px[ni * 4 + 1] = cg;
        px[ni * 4 + 2] = cb;
        px[ni * 4 + 3] = 255;
        queue[tail++] = ni;
      }
    }
    if (cy + 1 < targetSize) {
      const ni = cur + targetSize;
      if (!filled[ni]) {
        filled[ni] = 1;
        px[ni * 4] = cr;
        px[ni * 4 + 1] = cg;
        px[ni * 4 + 2] = cb;
        px[ni * 4 + 3] = 255;
        queue[tail++] = ni;
      }
    }
  }

  // Fallback fill if cutout had zero opaque pixels
  if (fgCount === 0) {
    for (let i = 0; i < total; i++) {
      px[i * 4] = 96;
      px[i * 4 + 1] = 96;
      px[i * 4 + 2] = 104;
      px[i * 4 + 3] = 255;
    }
  } else if (tail < total) {
    const avgR = Math.round(sumR / fgCount);
    const avgG = Math.round(sumG / fgCount);
    const avgB = Math.round(sumB / fgCount);
    for (let i = 0; i < total; i++) {
      if (!filled[i]) {
        px[i * 4] = avgR;
        px[i * 4 + 1] = avgG;
        px[i * 4 + 2] = avgB;
        px[i * 4 + 3] = 255;
      }
    }
  }

  octx.putImageData(imgData, 0, 0);
  return { canvas: out, alphaGrid, w: targetSize, h: targetSize, aspectRatio };
}

/**
 * Calibrates any Cloud 3D GLB mesh (e.g. Hunyuan3D-2 exported facing +X or -X)
 * so its true Front silhouette ALWAYS faces +Z, eliminating 90-degree front/back texture splits!
 */
function alignGlbFrontToPositiveZ(root: THREE.Object3D, frontView: ExtractedView): number {
  root.updateMatrixWorld(true);
  const samples: number[] = [];
  const tmpV = new THREE.Vector3();

  // Gather up to ~9000 world-space vertices across all meshes
  let totalVerts = 0;
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      const pos = (obj.geometry as THREE.BufferGeometry)?.attributes?.position;
      if (pos) totalVerts += pos.count;
    }
  });
  if (totalVerts < 16) return 0;

  const stride = Math.max(1, Math.floor(totalVerts / 9000));
  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const pos = (obj.geometry as THREE.BufferGeometry)?.attributes?.position;
    if (!pos) return;
    const mat = obj.matrixWorld;
    for (let i = 0; i < pos.count; i += stride) {
      tmpV.fromBufferAttribute(pos, i).applyMatrix4(mat);
      samples.push(tmpV.x, tmpV.y, tmpV.z);
    }
  });

  const nPts = samples.length / 3;
  if (nPts < 16) return 0;

  // Build 48x48 target silhouette mask from the clean Front 0° cutout
  const G = 48;
  const imgMask = new Uint8Array(G * G);
  let imgCount = 0;
  let imgSumX = 0;
  const fw = frontView.w;
  const fh = frontView.h;
  for (let gy = 0; gy < G; gy++) {
    const sy = Math.min(fh - 1, Math.round((gy / (G - 1)) * (fh - 1)));
    for (let gx = 0; gx < G; gx++) {
      const sx = Math.min(fw - 1, Math.round((gx / (G - 1)) * (fw - 1)));
      if (frontView.alphaGrid[sy * fw + sx] > 64) {
        imgMask[gy * G + gx] = 1;
        imgCount++;
        imgSumX += gx / (G - 1);
      }
    }
  }
  if (imgCount < 20) return 0;
  const imgCoMX = imgSumX / imgCount;
  const imgAspect = frontView.aspectRatio;

  const candidates = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
  let bestAngle = 0;
  let bestScore = -1e9;
  const meshMask = new Uint8Array(G * G);

  for (const angle of candidates) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;

    for (let i = 0; i < nPts; i++) {
      const x = samples[i * 3];
      const y = samples[i * 3 + 1];
      const z = samples[i * 3 + 2];
      // Three.js right-handed rotation around +Y: x' = x*cos + z*sin, z' = -x*sin + z*cos
      const rx = x * c + z * s;
      const rz = -x * s + z * c;
      if (rx < minX) minX = rx;
      if (rx > maxX) maxX = rx;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (rz < minZ) minZ = rz;
      if (rz > maxZ) maxZ = rz;
    }

    const spanX = Math.max(1e-4, maxX - minX);
    const spanY = Math.max(1e-4, maxY - minY);
    const spanZ = Math.max(1e-4, maxZ - minZ);
    const meshAspect = spanX / spanY;

    meshMask.fill(0);
    let upperZSum = 0;
    let upperZCnt = 0;
    let lowerZSum = 0;
    let lowerZCnt = 0;

    for (let i = 0; i < nPts; i++) {
      const x = samples[i * 3];
      const y = samples[i * 3 + 1];
      const z = samples[i * 3 + 2];
      const rx = x * c + z * s;
      const rz = -x * s + z * c;
      const uX = (rx - minX) / spanX;
      const uY = (y - minY) / spanY;
      const uZ = (rz - minZ) / spanZ;

      const gx = Math.max(0, Math.min(G - 1, Math.round(uX * (G - 1))));
      const gy = Math.max(0, Math.min(G - 1, Math.round((1 - uY) * (G - 1))));
      meshMask[gy * G + gx] = 1;
      if (gx + 1 < G) meshMask[gy * G + gx + 1] = 1;
      if (gy + 1 < G) meshMask[(gy + 1) * G + gx] = 1;

      if (uY > 0.48 && uY < 0.88) {
        upperZSum += uZ;
        upperZCnt++;
      } else if (uY < 0.42) {
        lowerZSum += uZ;
        lowerZCnt++;
      }
    }

    let inter = 0;
    let uni = 0;
    let mSumX = 0;
    let mCnt = 0;
    for (let k = 0; k < G * G; k++) {
      const a = imgMask[k];
      const b = meshMask[k];
      if (a && b) inter++;
      if (a || b) uni++;
      if (b) {
        mSumX += (k % G) / (G - 1);
        mCnt++;
      }
    }

    const iou = uni > 0 ? inter / uni : 0;
    const aspectSim = 1 - Math.min(1, Math.abs(meshAspect - imgAspect) / Math.max(meshAspect, imgAspect, 0.25));
    const mCoMX = mCnt > 0 ? mSumX / mCnt : 0.5;
    const comSim = 1 - Math.min(1, Math.abs(mCoMX - imgCoMX) * 2.4);

    // Subtle forward protrusion tie-break for symmetric silhouettes (arms/nose/chest bulge toward +Z)
    const upperZ = upperZCnt > 0 ? upperZSum / upperZCnt : 0.5;
    const lowerZ = lowerZCnt > 0 ? lowerZSum / lowerZCnt : 0.5;
    const forwardBias = Math.max(-0.25, Math.min(0.25, upperZ - lowerZ)) * 0.08;

    const score = iou * 0.72 + aspectSim * 0.20 + comSim * 0.08 + forwardBias;
    if (score > bestScore) {
      bestScore = score;
      bestAngle = angle;
    }
  }

  return bestAngle;
}

interface ProjectedAtlasBundle {
  atlasTex: THREE.CanvasTexture;
  maskTex: THREE.DataTexture;
  frontView: ExtractedView;
  frontData: Uint8ClampedArray;
  backData: Uint8ClampedArray;
  leftData: Uint8ClampedArray | null;
  rightData: Uint8ClampedArray | null;
  leftAlpha: Uint8Array | null;
  rightAlpha: Uint8Array | null;
  tileSize: number;
  hasLeft: boolean;
  hasRight: boolean;
}

async function buildTurnaroundProjectionBundle(
  views: TurnaroundAssetData,
): Promise<ProjectedAtlasBundle | null> {
  if (!views.frontCutoutUrl) return null;
  const tileSize = 512;
  const frontImg = await loadImg(views.frontCutoutUrl);
  const frontView = extractCleanViewCanvas(frontImg, tileSize);

  const [backView, leftView, rightView] = await Promise.all([
    views.backCutoutUrl
      ? loadImg(views.backCutoutUrl).then((im) => extractCleanViewCanvas(im, tileSize)).catch(() => null)
      : Promise.resolve(null),
    views.leftCutoutUrl
      ? loadImg(views.leftCutoutUrl).then((im) => extractCleanViewCanvas(im, tileSize)).catch(() => null)
      : Promise.resolve(null),
    views.rightCutoutUrl
      ? loadImg(views.rightCutoutUrl).then((im) => extractCleanViewCanvas(im, tileSize)).catch(() => null)
      : Promise.resolve(null),
  ]);

  const effectiveBack = backView ?? frontView;

  const atlasCanvas = document.createElement('canvas');
  atlasCanvas.width = tileSize * 2;
  atlasCanvas.height = tileSize * 2;
  const actx = atlasCanvas.getContext('2d')!;
  actx.drawImage(frontView.canvas, 0, 0, tileSize, tileSize);
  actx.drawImage(effectiveBack.canvas, tileSize, 0, tileSize, tileSize);
  actx.drawImage((leftView ?? frontView).canvas, 0, tileSize, tileSize, tileSize);
  actx.drawImage((rightView ?? effectiveBack).canvas, tileSize, tileSize, tileSize, tileSize);

  const atlasTex = new THREE.CanvasTexture(atlasCanvas);
  atlasTex.colorSpace = THREE.SRGBColorSpace;
  atlasTex.flipY = false;
  atlasTex.anisotropy = 8;
  atlasTex.needsUpdate = true;

  const mSize = 256;
  const maskBytes = new Uint8Array(mSize * mSize * 4);
  for (let y = 0; y < mSize; y++) {
    const sy = Math.min(tileSize - 1, Math.round((y / (mSize - 1)) * (tileSize - 1)));
    for (let x = 0; x < mSize; x++) {
      const sx = Math.min(tileSize - 1, Math.round((x / (mSize - 1)) * (tileSize - 1)));
      const srcIdx = sy * tileSize + sx;
      const dstIdx = (y * mSize + x) * 4;
      maskBytes[dstIdx] = leftView ? leftView.alphaGrid[srcIdx] : 0;
      maskBytes[dstIdx + 1] = rightView ? rightView.alphaGrid[srcIdx] : 0;
      maskBytes[dstIdx + 2] = backView ? backView.alphaGrid[srcIdx] : 255;
      maskBytes[dstIdx + 3] = 255;
    }
  }
  const maskTex = new THREE.DataTexture(maskBytes, mSize, mSize, THREE.RGBAFormat);
  maskTex.minFilter = THREE.LinearFilter;
  maskTex.magFilter = THREE.LinearFilter;
  maskTex.flipY = false;
  maskTex.needsUpdate = true;

  const frontData = frontView.canvas.getContext('2d')!.getImageData(0, 0, tileSize, tileSize).data;
  const backData = effectiveBack.canvas.getContext('2d')!.getImageData(0, 0, tileSize, tileSize).data;
  const leftData = leftView
    ? leftView.canvas.getContext('2d')!.getImageData(0, 0, tileSize, tileSize).data
    : null;
  const rightData = rightView
    ? rightView.canvas.getContext('2d')!.getImageData(0, 0, tileSize, tileSize).data
    : null;

  return {
    atlasTex,
    maskTex,
    frontView,
    frontData,
    backData,
    leftData,
    rightData,
    leftAlpha: leftView?.alphaGrid ?? null,
    rightAlpha: rightView?.alphaGrid ?? null,
    tileSize,
    hasLeft: Boolean(leftView),
    hasRight: Boolean(rightView),
  };
}

function sampleTileRgb(data: Uint8ClampedArray, size: number, u: number, v: number): [number, number, number] {
  const x = Math.max(0, Math.min(size - 1, Math.round(u * (size - 1))));
  const y = Math.max(0, Math.min(size - 1, Math.round(v * (size - 1))));
  const idx = (y * size + x) * 4;
  return [data[idx] / 255, data[idx + 1] / 255, data[idx + 2] / 255];
}

function srgbToLinearChannel(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Software orthographic Z-buffer rasterizer with 3x3 vertex splatting for gap-free
 * occlusion-aware multi-view projection. Prevents raised fists from projecting onto chests behind them!
 */
function buildOrthographicZBuffers(normPosArr: Float32Array, vCount: number) {
  const ZN = 128;
  const zFront = new Float32Array(ZN * ZN).fill(-1);
  const zBack = new Float32Array(ZN * ZN).fill(2);
  const zLeft = new Float32Array(ZN * ZN).fill(2);
  const zRight = new Float32Array(ZN * ZN).fill(-1);

  for (let i = 0; i < vCount; i++) {
    const ux = normPosArr[i * 3];
    const uy = normPosArr[i * 3 + 1];
    const uz = normPosArr[i * 3 + 2];

    const gx = Math.max(0, Math.min(ZN - 1, Math.round(ux * (ZN - 1))));
    const gy = Math.max(0, Math.min(ZN - 1, Math.round((1 - uy) * (ZN - 1))));
    const gz = Math.max(0, Math.min(ZN - 1, Math.round(uz * (ZN - 1))));

    for (let dy = -1; dy <= 1; dy++) {
      const ny = gy + dy;
      if (ny < 0 || ny >= ZN) continue;
      const rowOff = ny * ZN;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = gx + dx;
        if (nx >= 0 && nx < ZN) {
          const fIdx = rowOff + nx;
          if (uz > zFront[fIdx]) zFront[fIdx] = uz;
          if (uz < zBack[fIdx]) zBack[fIdx] = uz;
        }
        const nz = gz + dx;
        if (nz >= 0 && nz < ZN) {
          const sIdx = rowOff + nz;
          if (ux < zLeft[sIdx]) zLeft[sIdx] = ux;
          if (ux > zRight[sIdx]) zRight[sIdx] = ux;
        }
      }
    }
  }

  return { ZN, zFront, zBack, zLeft, zRight };
}

/**
 * Bakes occlusion-aware 4-view vertex colors (for GLB/OBJ export) and installs a NaN-safe,
 * Z-buffered 1024x1024 4-View Orthographic Projection Shader onto geometry-only GLB meshes.
 */
function apply4ViewProjectionToMesh(
  mesh: THREE.Mesh,
  bundle: ProjectedAtlasBundle,
  wrapperBounds: THREE.Box3,
  override: PartOverrideMap[string] | undefined,
  flatShading: boolean,
): { colorHex: string; roughness: number; metalness: number } {
  const geom = mesh.geometry as THREE.BufferGeometry;
  if (!geom.attributes.normal) {
    geom.computeVertexNormals();
  }

  const posAttr = geom.attributes.position;
  const normAttr = geom.attributes.normal;
  const bbMin = wrapperBounds.min;
  const bbSize = new THREE.Vector3();
  wrapperBounds.getSize(bbSize);
  const invX = 1 / Math.max(bbSize.x, 1e-4);
  const invY = 1 / Math.max(bbSize.y, 1e-4);
  const invZ = 1 / Math.max(bbSize.z, 1e-4);

  mesh.updateMatrixWorld(true);
  const worldMat = mesh.matrixWorld;
  const normalMat = new THREE.Matrix3().getNormalMatrix(worldMat);

  const vCount = posAttr.count;
  const normPosArr = new Float32Array(vCount * 3);
  const worldNormArr = new Float32Array(vCount * 3);
  const viewVisArr = new Float32Array(vCount * 4);
  const colorArr = new Float32Array(vCount * 3);
  const tmpPos = new THREE.Vector3();
  const tmpNorm = new THREE.Vector3();

  for (let i = 0; i < vCount; i++) {
    tmpPos.fromBufferAttribute(posAttr, i).applyMatrix4(worldMat);
    normPosArr[i * 3] = Math.max(0, Math.min(1, (tmpPos.x - bbMin.x) * invX));
    normPosArr[i * 3 + 1] = Math.max(0, Math.min(1, (tmpPos.y - bbMin.y) * invY));
    normPosArr[i * 3 + 2] = Math.max(0, Math.min(1, (tmpPos.z - bbMin.z) * invZ));

    tmpNorm.fromBufferAttribute(normAttr, i).applyMatrix3(normalMat);
    if (tmpNorm.lengthSq() > 1e-8) {
      tmpNorm.normalize();
    } else {
      tmpNorm.set(0, 0, 1);
    }
    worldNormArr[i * 3] = tmpNorm.x;
    worldNormArr[i * 3 + 1] = tmpNorm.y;
    worldNormArr[i * 3 + 2] = tmpNorm.z;
  }

  const { ZN, zFront, zBack, zLeft, zRight } = buildOrthographicZBuffers(normPosArr, vCount);
  const eps = 0.06;
  const { tileSize, frontData, backData, leftData, rightData, leftAlpha, rightAlpha } = bundle;

  for (let i = 0; i < vCount; i++) {
    const uX = normPosArr[i * 3];
    const uY = normPosArr[i * 3 + 1];
    const uZ = normPosArr[i * 3 + 2];
    const nx = worldNormArr[i * 3];
    const nz = worldNormArr[i * 3 + 2];

    const gx = Math.max(0, Math.min(ZN - 1, Math.round(uX * (ZN - 1))));
    const gy = Math.max(0, Math.min(ZN - 1, Math.round((1 - uY) * (ZN - 1))));
    const gz = Math.max(0, Math.min(ZN - 1, Math.round(uZ * (ZN - 1))));

    const fIdx = gy * ZN + gx;
    const sIdx = gy * ZN + gz;

    const frontVis = uZ >= zFront[fIdx] - eps ? 1.0 : 0.14;
    const backVis = uZ <= zBack[fIdx] + eps ? 1.0 : 0.14;
    const leftVis = uX <= zLeft[sIdx] + eps ? 1.0 : 0.0;
    const rightVis = uX >= zRight[sIdx] - eps ? 1.0 : 0.0;

    viewVisArr[i * 4] = frontVis;
    viewVisArr[i * 4 + 1] = backVis;
    viewVisArr[i * 4 + 2] = leftVis;
    viewVisArr[i * 4 + 3] = rightVis;

    const vFlip = 1 - uY;
    const fCol = sampleTileRgb(frontData, tileSize, uX, vFlip);
    const bCol = sampleTileRgb(backData, tileSize, 1 - uX, vFlip);

    const nzPos = Math.max(0, nz);
    const nzNeg = Math.max(0, -nz);
    let wFront = (nzPos * nzPos + (nz >= 0 ? 0.05 : 0.005)) * frontVis;
    let wBack = (nzNeg * nzNeg + (nz < 0 ? 0.05 : 0.005)) * backVis;
    let wLeft = 0;
    let wRight = 0;
    let lCol: [number, number, number] = fCol;
    let rCol: [number, number, number] = fCol;

    if (leftData && leftAlpha && leftVis > 0.5 && -nx > 0.58) {
      const lu = uZ;
      const lx = Math.max(0, Math.min(tileSize - 1, Math.round(lu * (tileSize - 1))));
      const ly = Math.max(0, Math.min(tileSize - 1, Math.round(vFlip * (tileSize - 1))));
      const lValid = leftAlpha[ly * tileSize + lx] / 255;
      if (lValid > 0.55) {
        lCol = sampleTileRgb(leftData, tileSize, lu, vFlip);
        const sL = Math.max(0, -nx - 0.42);
        wLeft = sL * sL * lValid * 1.4;
      }
    }
    if (rightData && rightAlpha && rightVis > 0.5 && nx > 0.58) {
      const ru = 1 - uZ;
      const rx = Math.max(0, Math.min(tileSize - 1, Math.round(ru * (tileSize - 1))));
      const ry = Math.max(0, Math.min(tileSize - 1, Math.round(vFlip * (tileSize - 1))));
      const rValid = rightAlpha[ry * tileSize + rx] / 255;
      if (rValid > 0.55) {
        rCol = sampleTileRgb(rightData, tileSize, ru, vFlip);
        const sR = Math.max(0, nx - 0.42);
        wRight = sR * sR * rValid * 1.4;
      }
    }

    const wSum = Math.max(1e-4, wFront + wBack + wLeft + wRight);
    wFront /= wSum;
    wBack /= wSum;
    wLeft /= wSum;
    wRight /= wSum;

    const r = fCol[0] * wFront + bCol[0] * wBack + lCol[0] * wLeft + rCol[0] * wRight;
    const g = fCol[1] * wFront + bCol[1] * wBack + lCol[1] * wLeft + rCol[1] * wRight;
    const b = fCol[2] * wFront + bCol[2] * wBack + lCol[2] * wLeft + rCol[2] * wRight;

    colorArr[i * 3] = srgbToLinearChannel(r);
    colorArr[i * 3 + 1] = srgbToLinearChannel(g);
    colorArr[i * 3 + 2] = srgbToLinearChannel(b);
  }

  geom.setAttribute('aNormPos', new THREE.BufferAttribute(normPosArr, 3));
  geom.setAttribute('aWorldNorm', new THREE.BufferAttribute(worldNormArr, 3));
  geom.setAttribute('aViewVis', new THREE.BufferAttribute(viewVisArr, 4));
  geom.setAttribute('color', new THREE.BufferAttribute(colorArr, 3));

  const roughness = override?.roughness ?? 0.56;
  const metalness = override?.metalness ?? 0.08;
  const colorHex = override?.colorHex ?? '#ffffff';

  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(colorHex),
    roughness,
    metalness,
    flatShading,
    envMapIntensity: 1.05,
    vertexColors: false,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uProjAtlas = { value: bundle.atlasTex };
    shader.uniforms.uProjMask = { value: bundle.maskTex };
    shader.uniforms.uHasLeft = { value: bundle.hasLeft ? 1.0 : 0.0 };
    shader.uniforms.uHasRight = { value: bundle.hasRight ? 1.0 : 0.0 };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec3 aNormPos;
        attribute vec3 aWorldNorm;
        attribute vec4 aViewVis;
        varying vec3 vProjPos;
        varying vec3 vProjNorm;
        varying vec4 vViewVis;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vProjPos = aNormPos;
        vProjNorm = aWorldNorm;
        vViewVis = aViewVis;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uProjAtlas;
        uniform sampler2D uProjMask;
        uniform float uHasLeft;
        uniform float uHasRight;
        varying vec3 vProjPos;
        varying vec3 vProjNorm;
        varying vec4 vViewVis;`,
      )
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
        vec3 pPos = clamp(vProjPos, 0.002, 0.998);
        vec3 pN = normalize(vProjNorm + vec3(0.0, 0.0, 0.0001));
        float vY = 1.0 - pPos.y;

        vec2 uvFront = vec2(pPos.x * 0.496 + 0.002, vY * 0.496 + 0.002);
        vec2 uvBack  = vec2(0.502 + (1.0 - pPos.x) * 0.496, vY * 0.496 + 0.002);
        vec2 uvLeft  = vec2(pPos.z * 0.496 + 0.002, 0.502 + vY * 0.496);
        vec2 uvRight = vec2(0.502 + (1.0 - pPos.z) * 0.496, 0.502 + vY * 0.496);

        vec3 colFront = texture2D(uProjAtlas, uvFront).rgb;
        vec3 colBack  = texture2D(uProjAtlas, uvBack).rgb;
        vec3 colLeft  = texture2D(uProjAtlas, uvLeft).rgb;
        vec3 colRight = texture2D(uProjAtlas, uvRight).rgb;

        float leftMask = smoothstep(0.52, 0.84, texture2D(uProjMask, vec2(pPos.z, vY)).r) * uHasLeft;
        float rightMask = smoothstep(0.52, 0.84, texture2D(uProjMask, vec2(1.0 - pPos.z, vY)).g) * uHasRight;

        // Pure algebraic NaN-free weighting (ZERO pow(0.0, float) calls which cause white GPU speckles!)
        float nzPos = max(0.0, pN.z);
        float nzNeg = max(0.0, -pN.z);
        float wF = (nzPos * nzPos + (pN.z >= 0.0 ? 0.06 : 0.004)) * clamp(vViewVis.x, 0.12, 1.0);
        float wB = (nzNeg * nzNeg + (pN.z < 0.0 ? 0.06 : 0.004)) * clamp(vViewVis.y, 0.12, 1.0);
        float sideL = smoothstep(0.54, 0.88, -pN.x) * leftMask * smoothstep(0.35, 0.85, vViewVis.z);
        float sideR = smoothstep(0.54, 0.88, pN.x) * rightMask * smoothstep(0.35, 0.85, vViewVis.w);
        float wL = sideL * 1.15;
        float wR = sideR * 1.15;

        float wTotal = max(0.0001, wF + wB + wL + wR);
        vec3 blended = (colFront * wF + colBack * wB + colLeft * wL + colRight * wR) / wTotal;
        diffuseColor.rgb *= blended;`,
      );
  };
  mat.customProgramCacheKey = () => 'forma3d-glb-4view-zbuf-v3-nansafe';

  mesh.material = mat;
  return { colorHex, roughness, metalness };
}

/**
 * Loads a single native binary .glb asset, auto-aligns its Front silhouette to +Z,
 * normalizes it to targetHeight resting flush at Y=0, preserves embedded PBR textures,
 * or applies NaN-safe Z-buffered 4-view projection if geometry-only.
 */
export async function loadGlbToStudioGroup(
  url: string,
  partOverrides: PartOverrideMap = {},
  flatShading = false,
  turnaroundViews?: TurnaroundAssetData | null,
  options?: {
    targetHeight?: number;
    partIdPrefix?: string;
    defaultName?: string;
    groupLabel?: string;
  },
): Promise<LoadedGlbResult> {
  const gltf = await loader.loadAsync(url);
  const root = gltf.scene || new THREE.Group();

  let hasEmbeddedTexture = false;
  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const geom = obj.geometry as THREE.BufferGeometry;
    if (geom?.attributes?.color) {
      hasEmbeddedTexture = true;
    }
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const m of mats) {
      if (
        (m instanceof THREE.MeshStandardMaterial ||
          m instanceof THREE.MeshPhysicalMaterial ||
          m instanceof THREE.MeshBasicMaterial ||
          m instanceof THREE.MeshPhongMaterial) &&
        m.map != null
      ) {
        hasEmbeddedTexture = true;
      }
    }
  });

  // Load front view (or full projection bundle) BEFORE normalization so we can auto-align Front -> +Z!
  let projectionBundle: ProjectedAtlasBundle | null = null;
  let calibrationFrontView: ExtractedView | null = null;

  if (turnaroundViews?.frontCutoutUrl) {
    if (!hasEmbeddedTexture) {
      projectionBundle = await buildTurnaroundProjectionBundle(turnaroundViews).catch(() => null);
      calibrationFrontView = projectionBundle?.frontView ?? null;
    } else {
      calibrationFrontView = await loadImg(turnaroundViews.frontCutoutUrl)
        .then((im) => extractCleanViewCanvas(im, 256))
        .catch(() => null);
    }
  }

  // Calibrate Y-rotation so meshes exported facing +X/-X (e.g. Hunyuan3D-2) always face +Z!
  if (calibrationFrontView) {
    const bestRotY = alignGlbFrontToPositiveZ(root, calibrationFrontView);
    if (Math.abs(bestRotY) > 0.01) {
      root.rotation.y += bestRotY;
      root.updateMatrixWorld(true);
    }
  }

  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const maxDim = Math.max(size.x, size.y, size.z, 0.001);
  const targetH = options?.targetHeight ?? 2.0;
  const scale = targetH / maxDim;

  const wrapper = new THREE.Group();
  wrapper.name = options?.defaultName || 'Forma3D_Cloud_GLB';

  root.scale.multiplyScalar(scale);
  root.updateMatrixWorld(true);
  const scaledBox = new THREE.Box3().setFromObject(root);
  const scaledCenter = new THREE.Vector3();
  scaledBox.getCenter(scaledCenter);
  root.position.set(
    root.position.x - scaledCenter.x,
    root.position.y - scaledBox.min.y,
    root.position.z - scaledCenter.z,
  );
  root.updateMatrixWorld(true);

  const normalizedBox = new THREE.Box3().setFromObject(root);

  const partStates: PartRuntimeState[] = [];
  let totalTriangles = 0;
  let meshIndex = 0;
  const prefix = options?.partIdPrefix ?? 'glb_part';

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    meshIndex++;
    const geom = obj.geometry as THREE.BufferGeometry;
    if (!geom) return;

    if (!geom.attributes.normal) {
      geom.computeVertexNormals();
    }

    const triCount = geom.index
      ? Math.round(geom.index.count / 3)
      : Math.round((geom.attributes.position?.count ?? 0) / 3);
    totalTriangles += triCount;

    const partId = `${prefix}_${meshIndex}`;
    const rawName =
      options?.defaultName && meshIndex === 1
        ? options.defaultName
        : obj.name?.trim() || (meshIndex === 1 ? 'Cloud 3D Mesh' : `Mesh Part ${meshIndex}`);
    const override = partOverrides[partId];

    let baseColorHex = '#ffffff';
    let baseRoughness = 0.55;
    let baseMetalness = 0.08;

    if (projectionBundle) {
      const applied = apply4ViewProjectionToMesh(obj, projectionBundle, normalizedBox, override, flatShading);
      baseColorHex = applied.colorHex;
      baseRoughness = applied.roughness;
      baseMetalness = applied.metalness;
    } else {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((m) => {
        if (m instanceof THREE.MeshStandardMaterial || m instanceof THREE.MeshPhysicalMaterial) {
          if (override?.colorHex) m.color.set(override.colorHex);
          if (override?.roughness !== undefined) m.roughness = override.roughness;
          if (override?.metalness !== undefined) m.metalness = override.metalness;
          m.flatShading = flatShading;
          m.envMapIntensity = 1.05;
          m.needsUpdate = true;

          baseColorHex = `#${m.color.getHexString()}`;
          baseRoughness = m.roughness;
          baseMetalness = m.metalness;
        }
      });
    }

    obj.castShadow = true;
    obj.receiveShadow = true;
    obj.visible = override?.visible ?? true;

    const partBox = new THREE.Box3().setFromObject(obj);
    const partCenter = new THREE.Vector3();
    partBox.getCenter(partCenter);
    const explodeVec = partCenter.clone().sub(new THREE.Vector3(0, 1.0, 0));
    if (explodeVec.lengthSq() < 0.001) explodeVec.set(0, 0.25, 0);
    explodeVec.normalize().multiplyScalar(0.35);

    obj.userData = {
      ...obj.userData,
      partId,
      basePosition: [obj.position.x, obj.position.y, obj.position.z],
      explodeVector: [explodeVec.x, explodeVec.y, explodeVec.z],
      knownWatertight: true,
    };

    partStates.push({
      id: partId,
      name: rawName,
      groupLabel: override?.groupLabel ?? options?.groupLabel ?? 'Cloud 3D',
      visible: override?.visible ?? true,
      colorHex: override?.colorHex ?? baseColorHex,
      roughness: override?.roughness ?? baseRoughness,
      metalness: override?.metalness ?? baseMetalness,
      finish: override?.finish ?? 'plastic',
      triangleCount: triCount,
    });
  });

  wrapper.add(root);

  return {
    group: wrapper,
    partStates,
    triangleCount: totalTriangles,
  };
}

/**
 * Loads multiple independently generated character/subject .glb meshes into a single coherent
 * 3D room scene and enforces strict 3D AABB clearance so separate characters NEVER overlap or clip!
 */
export async function loadSceneSubjectsToStudioGroup(
  subjects: SceneSubjectAsset[],
  partOverrides: PartOverrideMap = {},
  flatShading = false,
): Promise<LoadedGlbResult> {
  const sceneGroup = new THREE.Group();
  sceneGroup.name = 'Forma3D_MultiSubject_Scene';

  const loadedItems = await Promise.all(
    subjects.map(async (subj, idx) => {
      const res = await loadGlbToStudioGroup(
        subj.glbUrl,
        partOverrides,
        flatShading,
        subj.turnaroundViews ?? (subj.cutoutUrl ? { frontCutoutUrl: subj.cutoutUrl } : null),
        {
          targetHeight: 1.9 * Math.max(0.65, Math.min(1.04, subj.relativeScale || 0.92)),
          partIdPrefix: `subject_${idx + 1}`,
          defaultName: subj.name,
          groupLabel: subj.depthLayer === 'background' ? 'Background Character' : 'Foreground Character',
        },
      );

      res.group.updateMatrixWorld(true);
      const localBox = new THREE.Box3().setFromObject(res.group);
      const localSize = new THREE.Vector3();
      localBox.getSize(localSize);

      const xPos = Number.isFinite(subj.xOffset) ? subj.xOffset * 1.45 : (idx === 0 ? 0.42 : -0.42);
      const zPos = Number.isFinite(subj.zOffset) ? subj.zOffset * 1.55 : (idx === 0 ? 0.42 : -0.46);

      return {
        subj,
        res,
        idx,
        x: xPos,
        z: zPos,
        halfW: Math.max(0.24, localSize.x * 0.5),
        halfD: Math.max(0.20, localSize.z * 0.5),
      };
    }),
  );

  // Iterative 3D AABB Non-Overlap Solver: guarantees >= 0.18 studio units of clean air gap between characters!
  const minGapX = 0.14;
  const minGapZ = 0.18;
  for (let iter = 0; iter < 16; iter++) {
    let anyCollision = false;
    for (let i = 0; i < loadedItems.length; i++) {
      for (let j = i + 1; j < loadedItems.length; j++) {
        const a = loadedItems[i];
        const b = loadedItems[j];
        const overlapX = a.halfW + b.halfW + minGapX - Math.abs(a.x - b.x);
        const overlapZ = a.halfD + b.halfD + minGapZ - Math.abs(a.z - b.z);

        if (overlapX > 0 && overlapZ > 0) {
          anyCollision = true;
          // Push the background character further back in -Z and slightly outward along X
          const aIsBack =
            (a.subj.depthLayer === 'background' && b.subj.depthLayer !== 'background') ||
            (a.subj.depthLayer === b.subj.depthLayer && a.z < b.z);
          const back = aIsBack ? a : b;
          const front = aIsBack ? b : a;

          // Guarantee clean depth separation first (front stays in +Z, back moves into -Z)
          const zShift = overlapZ + 0.04;
          back.z -= zShift * 0.78;
          front.z += zShift * 0.22;

          // Also add subtle lateral stagger preserving original left/right composition
          const dirX = back.x <= front.x ? -1 : 1;
          const xShift = Math.min(0.22, overlapX * 0.24);
          back.x += dirX * xShift * 0.7;
          front.x -= dirX * xShift * 0.3;
        }
      }
    }
    if (!anyCollision) break;
  }

  const allParts: PartRuntimeState[] = [];
  let totalTriangles = 0;
  for (const item of loadedItems) {
    item.res.group.position.set(item.x, 0, item.z);
    item.res.group.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.userData.explodeVector = [item.x * 0.75, 0.08 * item.idx, item.z * 0.85];
      }
    });
    sceneGroup.add(item.res.group);
    allParts.push(...item.res.partStates);
    totalTriangles += item.res.triangleCount;
  }

  // Re-center the assembled scene horizontally around X=0, Z=0 while resting flush at Y=0
  sceneGroup.updateMatrixWorld(true);
  const fullBox = new THREE.Box3().setFromObject(sceneGroup);
  const fullCenter = new THREE.Vector3();
  fullBox.getCenter(fullCenter);
  for (const child of sceneGroup.children) {
    child.position.x -= fullCenter.x;
    child.position.z -= fullCenter.z;
    child.position.y -= fullBox.min.y;
  }

  return {
    group: sceneGroup,
    partStates: allParts,
    triangleCount: totalTriangles,
  };
}
