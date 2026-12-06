import * as THREE from 'three';
import type {
  Blueprint3D,
  BlueprintPart,
  DetailLevel,
  PartRuntimeState,
} from '../types/studio';
import { getFinishTexturePair } from './proceduralTextures';

const DEG2RAD = Math.PI / 180;

function createTaperedTubeGeometry(
  points: Array<[number, number, number]>,
  radiusStart: number,
  radiusEnd: number,
  tubularSegments: number,
  radialSegments: number,
): THREE.BufferGeometry {
  const vectors = points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  if (vectors.length < 2) {
    return new THREE.CylinderGeometry(radiusEnd, radiusStart, 0.5, radialSegments, 4);
  }
  const curve = new THREE.CatmullRomCurve3(vectors, false, 'catmullrom', 0.45);
  const frames = curve.computeFrenetFrames(tubularSegments, false);
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const P = new THREE.Vector3();
  const N = new THREE.Vector3();
  const B = new THREE.Vector3();
  const vertex = new THREE.Vector3();

  for (let i = 0; i <= tubularSegments; i++) {
    const u = i / tubularSegments;
    curve.getPointAt(u, P);
    N.copy(frames.normals[i]);
    B.copy(frames.binormals[i]);
    const r = Math.max(0.002, THREE.MathUtils.lerp(radiusStart, radiusEnd, u));

    for (let j = 0; j <= radialSegments; j++) {
      const v = (j / radialSegments) * Math.PI * 2;
      const sin = Math.sin(v);
      const cos = -Math.cos(v);

      vertex.x = cos * N.x + sin * B.x;
      vertex.y = cos * N.y + sin * B.y;
      vertex.z = cos * N.z + sin * B.z;
      vertex.normalize();

      normals.push(vertex.x, vertex.y, vertex.z);
      positions.push(P.x + r * vertex.x, P.y + r * vertex.y, P.z + r * vertex.z);
      uvs.push(u, j / radialSegments);
    }
  }

  for (let j = 1; j <= tubularSegments; j++) {
    for (let i = 1; i <= radialSegments; i++) {
      const a = (radialSegments + 1) * (j - 1) + (i - 1);
      const b = (radialSegments + 1) * j + (i - 1);
      const c = (radialSegments + 1) * j + i;
      const d = (radialSegments + 1) * (j - 1) + i;
      indices.push(a, b, d, b, c, d);
    }
  }

  // Add end caps so tube is watertight
  const startCenterIdx = positions.length / 3;
  const startPt = curve.getPointAt(0);
  const startTangent = curve.getTangentAt(0).negate();
  positions.push(startPt.x, startPt.y, startPt.z);
  normals.push(startTangent.x, startTangent.y, startTangent.z);
  uvs.push(0, 0.5);
  for (let i = 0; i < radialSegments; i++) {
    indices.push(startCenterIdx, i + 1, i);
  }

  const endCenterIdx = positions.length / 3;
  const endPt = curve.getPointAt(1);
  const endTangent = curve.getTangentAt(1);
  positions.push(endPt.x, endPt.y, endPt.z);
  normals.push(endTangent.x, endTangent.y, endTangent.z);
  uvs.push(1, 0.5);
  const ringOffset = tubularSegments * (radialSegments + 1);
  for (let i = 0; i < radialSegments; i++) {
    indices.push(endCenterIdx, ringOffset + i, ringOffset + i + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function createPartGeometry(
  part: BlueprintPart,
  detail: DetailLevel,
  flatShading: boolean,
): THREE.BufferGeometry {
  const segMul =
    detail === 'ultra' ? 2.4 : detail === 'high' ? 1.6 : detail === 'draft' ? 0.6 : 1.0;
  const radialSeg = Math.max(8, Math.round(28 * segMul));
  const curveSeg = Math.max(12, Math.round(36 * segMul));
  const p = part.params || {};

  let geo: THREE.BufferGeometry;

  switch (part.geometryType) {
    case 'tube': {
      const pts: Array<[number, number, number]> =
        p.tubePoints && p.tubePoints.length >= 2
          ? p.tubePoints
          : [
              [0, -0.3, 0],
              [0, 0, 0.1],
              [0, 0.3, 0],
            ];
      const r0 = Math.max(0.003, p.tubeRadius ?? 0.035);
      const r1 = Math.max(0.002, p.tubeEndRadius ?? r0);
      geo = createTaperedTubeGeometry(pts, r0, r1, curveSeg, Math.max(8, Math.round(14 * segMul)));
      break;
    }

    case 'lathe': {
      const rawPts = p.lathePoints && p.lathePoints.length >= 2
        ? p.lathePoints
        : [
            [0.0, -0.25],
            [0.18, -0.2],
            [0.22, 0.0],
            [0.15, 0.22],
            [0.0, 0.25],
          ];
      const vec2 = rawPts.map(([r, y]) => new THREE.Vector2(Math.max(0, r), y));
      const spline = new THREE.SplineCurve(vec2);
      const sampled = spline.getPoints(Math.max(10, Math.round(22 * segMul)));
      // Ensure non-negative radii
      for (const pt of sampled) {
        if (pt.x < 0) pt.x = 0;
      }
      geo = new THREE.LatheGeometry(sampled, radialSeg);
      break;
    }

    case 'extrude': {
      const pts = p.extrudePoints && p.extrudePoints.length >= 3
        ? p.extrudePoints
        : [
            [-0.2, -0.2],
            [0.2, -0.2],
            [0.2, 0.2],
            [-0.2, 0.2],
          ];
      const shape = new THREE.Shape();
      shape.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) {
        shape.lineTo(pts[i][0], pts[i][1]);
      }
      shape.closePath();

      const depth = Math.max(0.006, p.depth ?? 0.08);
      const bevel = Math.max(0, Math.min(depth * 0.45, p.bevel ?? 0.015));
      geo = new THREE.ExtrudeGeometry(shape, {
        steps: 1,
        depth,
        bevelEnabled: bevel > 0.001,
        bevelThickness: bevel,
        bevelSize: bevel,
        bevelSegments: detail === 'high' ? 4 : detail === 'draft' ? 1 : 2,
        curveSegments: Math.max(4, Math.round(10 * segMul)),
      });
      // Center extrusion along Z
      geo.translate(0, 0, -depth * 0.5);
      break;
    }

    case 'torus_arc': {
      const r = Math.max(0.02, p.radiusTop ?? p.width ?? 0.2);
      const tube = Math.max(0.004, p.tubeRadius ?? 0.028);
      const arc = ((p.arcDeg ?? 360) * Math.PI) / 180;
      geo = new THREE.TorusGeometry(r, tube, Math.max(8, Math.round(14 * segMul)), radialSeg, arc);
      break;
    }

    case 'cylinder': {
      const rt = Math.max(0.002, p.radiusTop ?? (p.width ?? 0.2) * 0.5);
      const rb = Math.max(0.002, p.radiusBottom ?? rt);
      const h = Math.max(0.005, p.height ?? 0.4);
      geo = new THREE.CylinderGeometry(rt, rb, h, radialSeg, Math.max(1, Math.round(4 * segMul)));
      break;
    }

    case 'cone': {
      const rb = Math.max(0.005, p.radiusBottom ?? (p.width ?? 0.2) * 0.5);
      const h = Math.max(0.01, p.height ?? 0.4);
      geo = new THREE.ConeGeometry(rb, h, radialSeg, 2);
      break;
    }

    case 'capsule': {
      const r = Math.max(0.005, p.radiusTop ?? (p.width ?? 0.14) * 0.5);
      const len = Math.max(0.01, (p.height ?? 0.4) - r * 2);
      geo = new THREE.CapsuleGeometry(r, len, Math.max(4, Math.round(8 * segMul)), radialSeg);
      break;
    }

    case 'sphere': {
      const r = Math.max(0.005, p.radiusTop ?? (p.width ?? 0.3) * 0.5);
      geo = new THREE.SphereGeometry(r, radialSeg, Math.max(8, Math.round(20 * segMul)));
      break;
    }

    case 'box':
    default: {
      const w = Math.max(0.005, p.width ?? 0.25);
      const h = Math.max(0.005, p.height ?? 0.25);
      const d = Math.max(0.005, p.depth ?? 0.25);
      const segs = detail === 'high' ? 4 : detail === 'draft' ? 1 : 2;
      geo = new THREE.BoxGeometry(w, h, d, segs, segs, segs);
      break;
    }
  }

  if (flatShading) {
    geo = geo.toNonIndexed();
  }
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  return geo;
}

export interface BuildAssemblyOptions {
  detail: DetailLevel;
  flatShading: boolean;
  useTextures: boolean;
  maxAnisotropy?: number;
  partOverrides?: Record<
    string,
    Partial<Pick<PartRuntimeState, 'visible' | 'colorHex' | 'roughness' | 'metalness' | 'finish' | 'groupLabel'>>
  >;
}

export interface BuiltAssembly {
  group: THREE.Group;
  partStates: PartRuntimeState[];
}

export function buildBlueprintGroup(
  blueprint: Blueprint3D,
  options: BuildAssemblyOptions,
): BuiltAssembly {
  const rootGroup = new THREE.Group();
  rootGroup.name = blueprint.title || 'Forma3DModel';

  const partStates: PartRuntimeState[] = [];
  const expandedParts: Array<{ part: BlueprintPart; sideSign: 1 | -1; suffix: string }> = [];

  for (const part of blueprint.parts) {
    if (part.mirrorX) {
      expandedParts.push({ part, sideSign: 1, suffix: ' (R)' });
      expandedParts.push({ part, sideSign: -1, suffix: ' (L)' });
    } else {
      expandedParts.push({ part, sideSign: 1, suffix: '' });
    }
  }

  for (let idx = 0; idx < expandedParts.length; idx++) {
    const { part, sideSign, suffix } = expandedParts[idx];
    const runtimeId = suffix ? `${part.id}_${sideSign > 0 ? 'r' : 'l'}` : part.id;
    const override = options.partOverrides?.[runtimeId];

    const colorHex = override?.colorHex ?? part.material.colorHex ?? '#9ca3af';
    const roughness = override?.roughness ?? part.material.roughness ?? 0.55;
    const metalness = override?.metalness ?? part.material.metalness ?? 0.1;
    const finish = override?.finish ?? part.material.finish ?? 'plastic';
    const visible = override?.visible ?? true;
    const groupLabel = override?.groupLabel ?? part.groupLabel ?? 'Body';

    const geo = createPartGeometry(part, options.detail, options.flatShading);

    const matProps: THREE.MeshPhysicalMaterialParameters = {
      color: new THREE.Color(colorHex),
      roughness: THREE.MathUtils.clamp(roughness, 0.04, 1.0),
      metalness: THREE.MathUtils.clamp(metalness, 0.0, 1.0),
      clearcoat:
        part.material.clearcoat ??
        (finish === 'ceramic' || finish === 'glass'
          ? 0.85
          : finish === 'butterfly_leather'
            ? 0.42
            : finish === 'snakeskin'
              ? 0.25
              : 0),
      clearcoatRoughness: finish === 'butterfly_leather' ? 0.22 : 0.15,
      flatShading: options.flatShading,
    };

    if (finish === 'glass') {
      matProps.transparent = true;
      matProps.opacity = 0.52;
      matProps.roughness = 0.08;
      matProps.metalness = 0.05;
    }

    if (options.useTextures && finish !== 'glass') {
      const texPair = getFinishTexturePair(finish, options.maxAnisotropy ?? 4);
      matProps.map = texPair.map;
      matProps.bumpMap = texPair.bumpMap;
      matProps.bumpScale =
        finish === 'snakeskin'
          ? 0.024
          : finish === 'butterfly_leather'
            ? 0.014
            : finish === 'leather' || finish === 'stone'
              ? 0.012
              : 0.006;
    }

    const material = new THREE.MeshPhysicalMaterial(matProps);
    const mesh = new THREE.Mesh(geo, material);
    const fullName = `${part.name}${suffix}`;
    mesh.name = fullName;
    mesh.castShadow = finish !== 'glass';
    mesh.receiveShadow = true;
    mesh.visible = visible;

    const px = (part.position?.[0] ?? 0) * sideSign;
    const py = part.position?.[1] ?? 0;
    const pz = part.position?.[2] ?? 0;

    const rx = (part.rotationDeg?.[0] ?? 0) * DEG2RAD;
    const ry = (part.rotationDeg?.[1] ?? 0) * sideSign * DEG2RAD;
    const rz = (part.rotationDeg?.[2] ?? 0) * sideSign * DEG2RAD;

    const sx = (part.scale?.[0] ?? 1) * (sideSign < 0 && part.geometryType === 'tube' ? -1 : 1);
    const sy = part.scale?.[1] ?? 1;
    const sz = part.scale?.[2] ?? 1;

    mesh.position.set(px, py, pz);
    mesh.rotation.set(rx, ry, rz);
    mesh.scale.set(sx, sy, sz);

    // If mirrored tube flips winding, mark double-sided so normals stay visible
    if (sx < 0) {
      material.side = THREE.DoubleSide;
    }

    const triCount = geo.index
      ? Math.floor(geo.index.count / 3)
      : Math.floor((geo.attributes.position?.count ?? 0) / 3);

    mesh.userData = {
      partId: runtimeId,
      partName: fullName,
      groupLabel,
      finish,
      baseColorHex: colorHex,
      baseRoughness: roughness,
      baseMetalness: metalness,
      basePosition: [px, py, pz],
      explodeVector: [0, 0, 0],
    };

    rootGroup.add(mesh);

    partStates.push({
      id: runtimeId,
      name: fullName,
      groupLabel,
      visible,
      colorHex,
      roughness,
      metalness,
      finish,
      triangleCount: triCount,
    });
  }

  // Normalize scale to ~1.95 max dimension and ground bottom at y = 0
  rootGroup.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(rootGroup);
  if (!box.isEmpty()) {
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.001);
    const normScale = 1.95 / maxDim;

    rootGroup.scale.setScalar(normScale);
    rootGroup.updateMatrixWorld(true);

    const scaledBox = new THREE.Box3().setFromObject(rootGroup);
    const scaledCenter = new THREE.Vector3();
    scaledBox.getCenter(scaledCenter);
    rootGroup.position.set(-scaledCenter.x, -scaledBox.min.y, -scaledCenter.z);
    rootGroup.updateMatrixWorld(true);

    // Precompute radial explode vectors away from assembly center
    const worldCenter = new THREE.Vector3(0, (scaledBox.max.y - scaledBox.min.y) * 0.5, 0);
    const meshCenter = new THREE.Vector3();
    const childBox = new THREE.Box3();
    rootGroup.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        childBox.setFromObject(child);
        childBox.getCenter(meshCenter);
        const dir = meshCenter.clone().sub(worldCenter);
        if (dir.lengthSq() < 0.0004) {
          dir.set(0, 0.25, 0);
        }
        dir.normalize().multiplyScalar(0.65 / normScale);
        child.userData.explodeVector = [dir.x, dir.y, dir.z];
      }
    });
  }

  return { group: rootGroup, partStates };
}
