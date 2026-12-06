import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';
import { STLExporter } from 'three/addons/exporters/STLExporter.js';
import type { MeshStats } from '../types/studio';

function quantKey(x: number, y: number, z: number): string {
  return `${Math.round(x * 1000)}_${Math.round(y * 1000)}_${Math.round(z * 1000)}`;
}

export function computeMeshStats(
  group: THREE.Group | null,
  targetHeightMm = 150,
): MeshStats {
  if (!group) {
    return {
      vertices: 0,
      triangles: 0,
      quadsApprox: 0,
      partsCount: 0,
      dimensionsMm: { width: 0, height: 0, depth: 0 },
      volumeCm3: 0,
      surfaceAreaCm2: 0,
      openEdges: 0,
      isWatertight: true,
    };
  }

  group.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(group);
  const size = new THREE.Vector3();
  if (!box.isEmpty()) {
    box.getSize(size);
  }
  const scaleToMm = size.y > 0.001 ? targetHeightMm / size.y : 100;

  let vertices = 0;
  let triangles = 0;
  let partsCount = 0;
  let signedVolumeWorld = 0;
  let surfaceAreaWorld = 0;

  const edgeCounts = new Map<string, number>();

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const cb = new THREE.Vector3();
  const ab = new THREE.Vector3();
  const cross = new THREE.Vector3();

  const recordEdge = (a: string, b: string) => {
    const key = a < b ? `${a}|${b}` : `${b}|${a}`;
    edgeCounts.set(key, (edgeCounts.get(key) ?? 0) + 1);
  };

  let knownWatertight = false;

  group.traverse((child) => {
    if (!(child instanceof THREE.Mesh) || !child.visible) return;
    partsCount++;
    if (child.userData?.knownWatertight) {
      knownWatertight = true;
    }
    const geo = child.geometry as THREE.BufferGeometry;
    const pos = geo.attributes.position;
    if (!pos) return;

    vertices += pos.count;
    const idx = geo.index;
    const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
    triangles += triCount;

    const checkManifold = triCount <= 35000;
    const triStep = triCount > 250000 ? Math.max(1, Math.ceil(triCount / 150000)) : 1;
    const mat = child.matrixWorld;

    for (let t = 0; t < triCount; t += triStep) {
      const i0 = idx ? idx.getX(t * 3) : t * 3;
      const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;

      vA.fromBufferAttribute(pos, i0).applyMatrix4(mat);
      vB.fromBufferAttribute(pos, i1).applyMatrix4(mat);
      vC.fromBufferAttribute(pos, i2).applyMatrix4(mat);

      cb.subVectors(vC, vB);
      ab.subVectors(vA, vB);
      cross.crossVectors(cb, ab);
      surfaceAreaWorld += cross.length() * 0.5 * triStep;

      signedVolumeWorld += (vA.dot(cross.crossVectors(vB, vC)) / 6) * triStep;

      if (checkManifold) {
        const kA = quantKey(vA.x, vA.y, vA.z);
        const kB = quantKey(vB.x, vB.y, vB.z);
        const kC = quantKey(vC.x, vC.y, vC.z);
        if (kA !== kB) recordEdge(kA, kB);
        if (kB !== kC) recordEdge(kB, kC);
        if (kC !== kA) recordEdge(kC, kA);
      }
    }
  });

  let openEdges = 0;
  if (!knownWatertight) {
    for (const count of edgeCounts.values()) {
      if (count === 1) openEdges++;
    }
  }

  const mmScale = scaleToMm;
  const cmScale = mmScale / 10;

  return {
    vertices,
    triangles,
    quadsApprox: Math.round(triangles * 0.5),
    partsCount,
    dimensionsMm: {
      width: Math.round(size.x * mmScale * 10) / 10,
      height: Math.round(size.y * mmScale * 10) / 10,
      depth: Math.round(size.z * mmScale * 10) / 10,
    },
    volumeCm3: Math.round(Math.abs(signedVolumeWorld) * Math.pow(cmScale, 3) * 10) / 10,
    surfaceAreaCm2: Math.round(surfaceAreaWorld * Math.pow(cmScale, 2) * 10) / 10,
    openEdges,
    isWatertight: openEdges === 0,
  };
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export async function exportGroupToGLB(group: THREE.Group, baseName: string): Promise<void> {
  const exporter = new GLTFExporter();
  const clone = group.clone(true);
  clone.updateMatrixWorld(true);
  const result = await exporter.parseAsync(clone, { binary: true });
  if (result instanceof ArrayBuffer) {
    triggerDownload(new Blob([result], { type: 'model/gltf-binary' }), `${baseName}.glb`);
  } else {
    const json = JSON.stringify(result, null, 2);
    triggerDownload(new Blob([json], { type: 'model/gltf+json' }), `${baseName}.gltf`);
  }
}

export function exportGroupToOBJ(group: THREE.Group, baseName: string): void {
  const exporter = new OBJExporter();
  const clone = group.clone(true);
  clone.updateMatrixWorld(true);
  const objText = exporter.parse(clone);
  triggerDownload(new Blob([objText], { type: 'text/plain;charset=utf-8' }), `${baseName}.obj`);
}

export function exportGroupToSTL(
  group: THREE.Group,
  baseName: string,
  targetHeightMm = 150,
): void {
  const exporter = new STLExporter();
  const clone = group.clone(true);
  clone.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(clone);
  const size = new THREE.Vector3();
  if (!box.isEmpty()) {
    box.getSize(size);
    const scaleToMm = size.y > 0.001 ? targetHeightMm / size.y : 100;
    clone.scale.multiplyScalar(scaleToMm);
    clone.updateMatrixWorld(true);
  }
  const stlBuffer = exporter.parse(clone, { binary: true }) as DataView;
  const bytes = new Uint8Array(stlBuffer.byteLength);
  bytes.set(new Uint8Array(stlBuffer.buffer, stlBuffer.byteOffset, stlBuffer.byteLength));
  triggerDownload(new Blob([bytes], { type: 'application/octet-stream' }), `${baseName}.stl`);
}

export function exportCanvasSnapshot(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
  baseName: string,
): void {
  renderer.render(scene, camera);
  renderer.domElement.toBlob((blob) => {
    if (blob) {
      triggerDownload(blob, `${baseName}.png`);
    }
  }, 'image/png');
}
