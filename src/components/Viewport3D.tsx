import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import {
  Box,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Grid,
  Maximize2,
  Move,
  Orbit,
  Printer,
  Redo2,
  RefreshCw,
  RotateCcw,
  RotateCw,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Undo2,
} from 'lucide-react';
import type {
  CameraPreset,
  ModelTransformState,
  RenderStyle,
  StudioEnvPreset,
  TransformToolMode,
} from '../types/studio';
import {
  exportCanvasSnapshot,
  exportGroupToGLB,
  exportGroupToOBJ,
  exportGroupToSTL,
} from '../engine/printAndExport';

export interface Viewport3DHandle {
  exportGLB: (name: string) => Promise<void>;
  exportOBJ: (name: string) => void;
  exportSTL: (name: string, targetHeightMm: number) => void;
  exportPNG: (name: string) => void;
  setCameraPreset: (preset: CameraPreset) => void;
}

interface Viewport3DProps {
  modelGroup: THREE.Group | null;
  renderStyle: RenderStyle;
  envPreset: StudioEnvPreset;
  exposure: number;
  fov: number;
  explodeAmount: number;
  showGrid: boolean;
  showAxes: boolean;
  showRigCage: boolean;
  autoRotate: boolean;
  selectedPartId: string | null;
  transformMode: TransformToolMode;
  modelTransform: ModelTransformState;
  referenceThumbUrl?: string | null;
  trianglesCount: number;
  verticesCount: number;
  isWatertight: boolean;
  canUndo: boolean;
  canRedo: boolean;
  onSelectPart: (partId: string | null) => void;
  onChangeRenderStyle: (style: RenderStyle) => void;
  onChangeEnvPreset: (env: StudioEnvPreset) => void;
  onToggleGrid: () => void;
  onToggleAutoRotate: () => void;
  onChangeTransformMode: (mode: TransformToolMode) => void;
  onTransformChange: (next: ModelTransformState) => void;
  onResetTransform: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onRegenerate?: () => void;
  onEditMesh?: () => void;
  onOpenPrint: () => void;
  onCheckPrintability: () => void;
  onOpenExport: () => void;
  isGenerating?: boolean;
  elapsedSec?: number;
  genProgress?: number;
  genStage?: string;
  generationViewpoints?: Array<{
    id: string;
    label: string;
    imageUrl?: string | null;
    status: 'idle' | 'generating' | 'ready' | 'error';
    preset: CameraPreset;
  }>;
  detectedSubjectNames?: string[];
}

const ENV_CONFIGS: Record<
  StudioEnvPreset,
  {
    bg: number;
    hemiSky: number;
    hemiGround: number;
    keyColor: number;
    rimColor: number;
    grid1: number;
    grid2: number;
    orbClass: string;
    label: string;
  }
> = {
  studio: {
    bg: 0x0b1219,
    hemiSky: 0xdbeafe,
    hemiGround: 0x162230,
    keyColor: 0xfff6eb,
    rimColor: 0x38bdf8,
    grid1: 0x223344,
    grid2: 0x15222e,
    orbClass: 'from-slate-200 to-slate-500',
    label: 'Studio',
  },
  daylight: {
    bg: 0x1e293b,
    hemiSky: 0xe0f2fe,
    hemiGround: 0x475569,
    keyColor: 0xfffbeb,
    rimColor: 0x93c5fd,
    grid1: 0x3b4d68,
    grid2: 0x293548,
    orbClass: 'from-amber-200 to-amber-500',
    label: 'Daylight',
  },
  sunset: {
    bg: 0x1c1518,
    hemiSky: 0xfed7aa,
    hemiGround: 0x2e1f27,
    keyColor: 0xfb923c,
    rimColor: 0x38bdf8,
    grid1: 0x442f36,
    grid2: 0x291e22,
    orbClass: 'from-orange-300 to-rose-600',
    label: 'Sunset',
  },
  night: {
    bg: 0x0b0d13,
    hemiSky: 0x64748b,
    hemiGround: 0x0f172a,
    keyColor: 0x93c5fd,
    rimColor: 0x2dd4bf,
    grid1: 0x1e293b,
    grid2: 0x111827,
    orbClass: 'from-cyan-400 to-indigo-900',
    label: 'Night',
  },
  white: {
    bg: 0xe5e7eb,
    hemiSky: 0xffffff,
    hemiGround: 0x9ca3af,
    keyColor: 0xffffff,
    rimColor: 0xe2e8f0,
    grid1: 0xcbd5e1,
    grid2: 0xdbe1e8,
    orbClass: 'from-white to-slate-300',
    label: 'Clean White',
  },
};

const ENV_ORDER: StudioEnvPreset[] = ['studio', 'daylight', 'sunset', 'night', 'white'];

const RENDER_STYLE_ORBS: Array<{ id: RenderStyle; label: string; swatch: string }> = [
  { id: 'pbr', label: 'PBR', swatch: 'radial-gradient(circle at 35% 30%, #ffffff, #64748b 65%, #1e293b)' },
  { id: 'solid', label: 'Clay', swatch: 'radial-gradient(circle at 35% 30%, #f1f5f9, #94a3b8 70%, #475569)' },
  { id: 'normal', label: 'Normal', swatch: 'radial-gradient(circle at 35% 30%, #a855f7, #38bdf8 55%, #4f46e5)' },
  { id: 'wireframe', label: 'Wire', swatch: 'repeating-linear-gradient(45deg, #2dd4bf 0 2px, #0f172a 2px 6px)' },
  { id: 'quad', label: 'Topology', swatch: 'repeating-linear-gradient(0deg, #14b8a6 0 1px, #131b26 1px 6px)' },
];

const CAMERA_PRESETS: Array<{ id: CameraPreset; label: string }> = [
  { id: 'iso', label: 'Iso' },
  { id: 'front', label: 'Front' },
  { id: 'back', label: 'Back' },
  { id: 'left', label: 'Left' },
  { id: 'right', label: 'Right' },
  { id: 'top', label: 'Top' },
];

function detectSoftwareWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

interface AxisScreenPt {
  x: number;
  y: number;
  z: number;
}

export const Viewport3D = forwardRef<Viewport3DHandle, Viewport3DProps>(function Viewport3D(
  {
    modelGroup,
    renderStyle,
    envPreset,
    exposure,
    fov,
    explodeAmount,
    showGrid,
    showAxes,
    showRigCage,
    autoRotate,
    selectedPartId,
    transformMode,
    modelTransform,
    referenceThumbUrl,
    trianglesCount,
    verticesCount,
    isWatertight,
    canUndo,
    canRedo,
    onSelectPart,
    onChangeRenderStyle,
    onChangeEnvPreset,
    onToggleGrid,
    onToggleAutoRotate,
    onChangeTransformMode,
    onTransformChange,
    onResetTransform,
    onUndo,
    onRedo,
    onRegenerate,
    onEditMesh,
    onOpenPrint,
    onCheckPrintability,
    onOpenExport,
    isGenerating = false,
    elapsedSec = 0,
    genProgress = 0,
    genStage = '',
  },
  ref,
) {
  const mountRef = useRef<HTMLDivElement>(null);
  const [hudCollapsed, setHudCollapsed] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [triadAxes, setTriadAxes] = useState<{ x: AxisScreenPt; y: AxisScreenPt; z: AxisScreenPt }>({
    x: { x: 18, y: 8, z: 0.4 },
    y: { x: 0, y: -22, z: 0.2 },
    z: { x: -16, y: 10, z: 0.8 },
  });

  // Refs holding Three.js instances across React re-renders
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const transformControlsRef = useRef<TransformControls | null>(null);
  const modelHolderRef = useRef<THREE.Group | null>(null);
  const rigHolderRef = useRef<THREE.Group | null>(null);
  const idleCrystalRef = useRef<THREE.Group | null>(null);
  const genStageHolderRef = useRef<THREE.Group | null>(null);
  const genAnimClockRef = useRef(0);
  const isGeneratingRef = useRef(isGenerating);
  isGeneratingRef.current = isGenerating;
  const genProgressRef = useRef(genProgress);
  genProgressRef.current = genProgress;
  const genPointerRef = useRef(new THREE.Vector2(0, 0));
  const genShaderMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const selectionBoxRef = useRef<THREE.Box3Helper | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const axesRef = useRef<THREE.AxesHelper | null>(null);
  const lightsRef = useRef<{
    hemi: THREE.HemisphereLight;
    key: THREE.DirectionalLight;
    rim: THREE.DirectionalLight;
  } | null>(null);

  const isSoftwareGlRef = useRef(false);
  const isDraggingGizmoRef = useRef(false);
  const requestRenderRef = useRef<() => void>(() => {});
  const targetCamPosRef = useRef<THREE.Vector3 | null>(null);
  const targetLookAtRef = useRef<THREE.Vector3 | null>(null);
  const currentExplodeRef = useRef(0);
  const targetExplodeRef = useRef(0);
  const autoRotateRef = useRef(autoRotate);
  const lockScaleRef = useRef(modelTransform.lockScale);
  lockScaleRef.current = modelTransform.lockScale;
  const lastTransformRef = useRef<ModelTransformState>(modelTransform);
  lastTransformRef.current = modelTransform;

  const onSelectPartRef = useRef(onSelectPart);
  onSelectPartRef.current = onSelectPart;
  const onTransformChangeRef = useRef(onTransformChange);
  onTransformChangeRef.current = onTransformChange;

  // Store original materials per mesh UUID for lossless style switching
  const originalMaterialsRef = useRef(new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>());
  const overlayObjectsRef = useRef<THREE.Object3D[]>([]);

  const applyCameraPreset = (preset: CameraPreset) => {
    const cam = cameraRef.current;
    const controls = controlsRef.current;
    if (!cam || !controls) return;
    const dist = 3.2;
    const centerY = 0.95;
    const pos = new THREE.Vector3();
    switch (preset) {
      case 'front':
        pos.set(0, centerY, dist);
        break;
      case 'back':
        pos.set(0, centerY, -dist);
        break;
      case 'left':
        pos.set(-dist, centerY, 0);
        break;
      case 'right':
        pos.set(dist, centerY, 0);
        break;
      case 'top':
        pos.set(0, centerY + dist, 0.05);
        break;
      case 'iso':
      default:
        pos.set(2.1, 1.85, 2.35);
        break;
    }
    targetCamPosRef.current = pos;
    targetLookAtRef.current = new THREE.Vector3(0, centerY, 0);
    requestRenderRef.current();
  };

  useImperativeHandle(ref, () => ({
    exportGLB: async (name: string) => {
      if (!modelHolderRef.current) return;
      await exportGroupToGLB(modelHolderRef.current, name);
    },
    exportOBJ: (name: string) => {
      if (!modelHolderRef.current) return;
      exportGroupToOBJ(modelHolderRef.current, name);
    },
    exportSTL: (name: string, targetHeightMm: number) => {
      if (!modelHolderRef.current) return;
      exportGroupToSTL(modelHolderRef.current, name, targetHeightMm);
    },
    exportPNG: (name: string) => {
      if (!rendererRef.current || !sceneRef.current || !cameraRef.current) return;
      const tc = transformControlsRef.current;
      const helper = tc?.getHelper();
      const box = selectionBoxRef.current;
      const prevHelper = helper ? helper.visible : false;
      const prevBox = box ? box.visible : false;
      if (helper) helper.visible = false;
      if (box) box.visible = false;
      exportCanvasSnapshot(rendererRef.current, sceneRef.current, cameraRef.current, name);
      if (helper) helper.visible = prevHelper;
      if (box) box.visible = prevBox;
      requestRenderRef.current();
    },
    setCameraPreset: applyCameraPreset,
  }));

  // Initialize Three.js WebGL scene once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareWebGL();
    isSoftwareGlRef.current = isSoftwareGl;

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 240);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const handleContextRestored = () => {
      setContextLost(false);
      requestRenderRef.current();
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(ENV_CONFIGS.studio.bg);
    scene.fog = new THREE.FogExp2(ENV_CONFIGS.studio.bg, 0.045);
    sceneRef.current = scene;

    // Studio reflection environment
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTex = pmremGenerator.fromScene(roomEnv, 0.04).texture;
    scene.environment = envTex;
    roomEnv.dispose();
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 100);
    camera.position.set(2.1, 1.85, 2.35);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.95, 0);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.55;
    controls.maxDistance = 12;
    controls.maxPolarAngle = Math.PI * 0.65;
    controls.autoRotate = !isSoftwareGl && autoRotateRef.current;
    controls.autoRotateSpeed = 1.4;
    controls.update();
    controlsRef.current = controls;

    // 3-Point Studio Rig
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x262936, 0.85);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff4e6, 2.2);
    keyLight.position.set(3.2, 4.8, 3.6);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 16;
    const d = 2.6;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 1.15);
    rimLight.position.set(-3.0, 2.8, -3.5);
    scene.add(rimLight);

    lightsRef.current = { hemi, key: keyLight, rim: rimLight };

    if (!isSoftwareGl) {
      RectAreaLightUniformsLib.init();
      const softbox = new THREE.RectAreaLight(0xffffff, 2.4, 3.5, 2.2);
      softbox.position.set(-2.6, 3.0, 2.2);
      softbox.lookAt(0, 0.9, 0);
      scene.add(softbox);
    }

    // Contact shadow grounding plane
    const shadowCanvas = document.createElement('canvas');
    shadowCanvas.width = 128;
    shadowCanvas.height = 128;
    const sCtx = shadowCanvas.getContext('2d');
    if (sCtx) {
      const grad = sCtx.createRadialGradient(64, 64, 4, 64, 64, 62);
      grad.addColorStop(0, 'rgba(0, 0, 0, 0.55)');
      grad.addColorStop(0.55, 'rgba(0, 0, 0, 0.22)');
      grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      sCtx.fillStyle = grad;
      sCtx.fillRect(0, 0, 128, 128);
    }
    const shadowTex = new THREE.CanvasTexture(shadowCanvas);
    const contactPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(3.4, 3.4),
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
        opacity: 0.7,
      }),
    );
    contactPlane.rotation.x = -Math.PI / 2;
    contactPlane.position.y = 0.002;
    scene.add(contactPlane);

    const grid = new THREE.GridHelper(8, 24, ENV_CONFIGS.studio.grid1, ENV_CONFIGS.studio.grid2);
    grid.position.y = 0;
    scene.add(grid);
    gridRef.current = grid;

    const axes = new THREE.AxesHelper(1.2);
    axes.position.y = 0.01;
    axes.visible = false;
    scene.add(axes);
    axesRef.current = axes;

    const modelHolder = new THREE.Group();
    modelHolder.name = 'ActiveModelHolder';
    scene.add(modelHolder);
    modelHolderRef.current = modelHolder;

    const rigHolder = new THREE.Group();
    rigHolder.name = 'RigOverlayHolder';
    scene.add(rigHolder);
    rigHolderRef.current = rigHolder;

    // Tripo-style Purple Selection Bounding Highlight
    const selBox = new THREE.Box3Helper(new THREE.Box3(), 0xa855f7);
    selBox.visible = false;
    scene.add(selBox);
    selectionBoxRef.current = selBox;

    // Interactive X, Y, Z TransformControls (Move / Rotate / Scale)
    const tc = new TransformControls(camera, renderer.domElement);
    tc.setSize(0.85);
    const tcHelper = tc.getHelper();
    tcHelper.visible = false;
    scene.add(tcHelper);
    transformControlsRef.current = tc;

    tc.addEventListener('dragging-changed', (ev) => {
      const dragging = Boolean(ev.value);
      isDraggingGizmoRef.current = dragging;
      controls.enabled = !dragging;
    });

    tc.addEventListener('objectChange', () => {
      const round2 = (n: number) => Math.round(n * 100) / 100;
      const round1 = (n: number) => Math.round(n * 10) / 10;
      const rad2deg = 180 / Math.PI;

      // Enforce uniform scaling if lockScale is enabled during gizmo drag
      if (tc.getMode() === 'scale' && lockScaleRef.current) {
        const prev = lastTransformRef.current.scale;
        const sx = modelHolder.scale.x;
        const sy = modelHolder.scale.y;
        const sz = modelHolder.scale.z;
        const dx = Math.abs(sx - prev[0]);
        const dy = Math.abs(sy - prev[1]);
        const dz = Math.abs(sz - prev[2]);
        const uni = Math.max(0.15, Math.min(4, dx >= dy && dx >= dz ? sx : dy >= dz ? sy : sz));
        modelHolder.scale.set(uni, uni, uni);
      } else {
        modelHolder.scale.set(
          Math.max(0.15, Math.min(4, modelHolder.scale.x)),
          Math.max(0.15, Math.min(4, modelHolder.scale.y)),
          Math.max(0.15, Math.min(4, modelHolder.scale.z)),
        );
      }

      if (selBox.visible) {
        selBox.box.setFromObject(modelHolder);
      }

      onTransformChangeRef.current({
        position: [round2(modelHolder.position.x), round2(modelHolder.position.y), round2(modelHolder.position.z)],
        rotationDeg: [
          round1(modelHolder.rotation.x * rad2deg),
          round1(modelHolder.rotation.y * rad2deg),
          round1(modelHolder.rotation.z * rad2deg),
        ],
        scale: [round2(modelHolder.scale.x), round2(modelHolder.scale.y), round2(modelHolder.scale.z)],
        lockScale: lockScaleRef.current,
      });
      requestRenderRef.current();
    });

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let lastTime = performance.now();
    const invCamQuat = new THREE.Quaternion();
    const vx = new THREE.Vector3();
    const vy = new THREE.Vector3();
    const vz = new THREE.Vector3();

    const updateTriadProjection = () => {
      invCamQuat.copy(camera.quaternion).invert();
      vx.set(1, 0, 0).applyQuaternion(invCamQuat);
      vy.set(0, 1, 0).applyQuaternion(invCamQuat);
      vz.set(0, 0, 1).applyQuaternion(invCamQuat);
      const r = 22;
      setTriadAxes({
        x: { x: vx.x * r, y: -vx.y * r, z: vx.z },
        y: { x: vy.x * r, y: -vy.y * r, z: vy.z },
        z: { x: vz.x * r, y: -vz.y * r, z: vz.z },
      });
    };

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (typeof gl.fenceSync === 'function') {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        const poll = () => {
          const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (state === gl.UNSIGNALED) {
            frameId = window.setTimeout(poll, 5);
          } else {
            if (sync) gl.deleteSync(sync);
            frameId = window.setTimeout(cb, 80);
          }
        };
        frameId = window.setTimeout(poll, 5);
      } else {
        frameId = window.setTimeout(cb, 80);
      }
    }

    function requestRender() {
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame((now) => {
        renderDirty = false;
        const delta = Math.min(0.1, (now - lastTime) / 1000);
        lastTime = now;

        let needsFollowUp = false;

        if (targetCamPosRef.current && targetLookAtRef.current) {
          controls.target.x = THREE.MathUtils.damp(controls.target.x, targetLookAtRef.current.x, 10, delta);
          controls.target.y = THREE.MathUtils.damp(controls.target.y, targetLookAtRef.current.y, 10, delta);
          controls.target.z = THREE.MathUtils.damp(controls.target.z, targetLookAtRef.current.z, 10, delta);

          // Orbit spherically around controls.target so switching Front <-> Back NEVER flies through the model!
          const curOff = camera.position.clone().sub(controls.target);
          const tgtOff = targetCamPosRef.current.clone().sub(targetLookAtRef.current);
          const curSph = new THREE.Spherical().setFromVector3(curOff);
          const tgtSph = new THREE.Spherical().setFromVector3(tgtOff);

          let dTheta = tgtSph.theta - curSph.theta;
          while (dTheta > Math.PI) dTheta -= Math.PI * 2;
          while (dTheta < -Math.PI) dTheta += Math.PI * 2;

          curSph.radius = THREE.MathUtils.damp(curSph.radius, tgtSph.radius, 10, delta);
          curSph.phi = THREE.MathUtils.damp(curSph.phi, tgtSph.phi, 10, delta);
          curSph.theta = curSph.theta + dTheta * (1 - Math.exp(-10 * delta));

          camera.position.setFromSpherical(curSph).add(controls.target);

          if (camera.position.distanceTo(targetCamPosRef.current) < 0.025) {
            camera.position.copy(targetCamPosRef.current);
            controls.target.copy(targetLookAtRef.current);
            targetCamPosRef.current = null;
            targetLookAtRef.current = null;
          } else {
            needsFollowUp = true;
          }
        }

        if (Math.abs(currentExplodeRef.current - targetExplodeRef.current) > 0.002) {
          currentExplodeRef.current = THREE.MathUtils.damp(
            currentExplodeRef.current,
            targetExplodeRef.current,
            10,
            delta,
          );
          const t = currentExplodeRef.current;
          modelHolder.traverse((child) => {
            if (child instanceof THREE.Mesh && child.userData.basePosition && child.userData.explodeVector) {
              const bp = child.userData.basePosition as [number, number, number];
              const ev = child.userData.explodeVector as [number, number, number];
              child.position.set(bp[0] + ev[0] * t, bp[1] + ev[1] * t, bp[2] + ev[2] * t);
            }
          });
          needsFollowUp = true;
        }

        if (idleCrystalRef.current && idleCrystalRef.current.visible) {
          genAnimClockRef.current += delta;
          idleCrystalRef.current.rotation.y += delta * 0.42;
          idleCrystalRef.current.position.y = 1.2 + Math.sin(genAnimClockRef.current * 1.4) * 0.06;
          needsFollowUp = true;
        }

        if (genStageHolderRef.current && genStageHolderRef.current.visible) {
          genAnimClockRef.current += delta;
          genStageHolderRef.current.rotation.y = Math.sin(genAnimClockRef.current * 0.52) * 0.44;
          const sm = genShaderMatRef.current;
          if (sm) {
            sm.uniforms.uTime.value = genAnimClockRef.current;
            const targetFocus = Math.max(0.05, Math.min(1, genProgressRef.current / 100));
            sm.uniforms.uFocus.value += (targetFocus - sm.uniforms.uFocus.value) * Math.min(1, delta * 3.5);
            sm.uniforms.uPointer.value.lerp(genPointerRef.current, Math.min(1, delta * 6.0));
          }
          needsFollowUp = true;
        }

        controls.update();
        if (!isSoftwareGl && autoRotateRef.current) {
          needsFollowUp = true;
        }

        updateTriadProjection();
        renderer.render(scene, camera);

        const done = () => {
          renderBusy = false;
          if (renderDirty || needsFollowUp) {
            requestRender();
          }
        };

        if (isSoftwareGl) {
          afterDraw(done);
        } else {
          done();
        }
      });
    }

    requestRenderRef.current = requestRender;

    controls.addEventListener('start', () => {
      targetCamPosRef.current = null;
      targetLookAtRef.current = null;
    });
    controls.addEventListener('change', () => {
      requestRender();
    });

    // Click-to-select 3D mesh part
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const onPointerUp = (e: PointerEvent) => {
      if (isDraggingGizmoRef.current) return;
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(modelHolder.children, true);
      const meshHit = hits.find((h) => h.object instanceof THREE.Mesh && h.object.visible);
      if (meshHit && meshHit.object.userData.partId) {
        onSelectPartRef.current(String(meshHit.object.userData.partId));
      } else {
        onSelectPartRef.current(null);
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!isGeneratingRef.current) return;
      const rect = renderer.domElement.getBoundingClientRect();
      genPointerRef.current.set(
        ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
        -((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1,
      );
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(entry.contentRect.width, 100);
        const h = Math.max(entry.contentRect.height, 100);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h, false);
        requestRender();
      }
    });
    resizeObserver.observe(container);

    requestRender();

    return () => {
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
      tc.detach();
      tc.dispose();
      tcHelper.dispose();
      scene.remove(tcHelper);
      controls.dispose();
      envTex.dispose();
      shadowTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Keyboard shortcuts: H toggles HUD; W/E/R switch Move/Rotate/Scale gizmo modes
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const k = e.key.toLowerCase();
      if (k === 'h') setHudCollapsed((prev) => !prev);
      if (k === 'w') onChangeTransformMode(transformMode === 'translate' ? 'none' : 'translate');
      if (k === 'e') onChangeTransformMode(transformMode === 'rotate' ? 'none' : 'rotate');
      if (k === 'r') onChangeTransformMode(transformMode === 'scale' ? 'none' : 'scale');
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [transformMode, onChangeTransformMode]);

  // Swap active model group cleanly
  useEffect(() => {
    const holder = modelHolderRef.current;
    const selBox = selectionBoxRef.current;
    if (!holder) return;

    for (const obj of overlayObjectsRef.current) {
      obj.parent?.remove(obj);
      if (obj instanceof THREE.LineSegments) {
        obj.geometry.dispose();
        (obj.material as THREE.Material).dispose();
      }
    }
    overlayObjectsRef.current = [];

    while (holder.children.length > 0) {
      holder.remove(holder.children[0]);
    }

    if (modelGroup) {
      modelGroup.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          originalMaterialsRef.current.set(child, child.material);
        }
      });
      holder.add(modelGroup);
    }

    if (selBox && selBox.visible) {
      selBox.box.setFromObject(holder);
    }

    requestRenderRef.current();
  }, [modelGroup]);

  // Idle floating faceted 3D crystal prism (Forma3D / Tripo3D ready state when no model is loaded)
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    if (!idleCrystalRef.current) {
      const cubeGrp = new THREE.Group();
      cubeGrp.name = 'Forma3D_Idle_Cube_Logo';

      // Sleek dark metallic beveled outer cube + glowing teal/cyan wireframe edges & inner core
      const outerGeo = new THREE.BoxGeometry(0.92, 0.92, 0.92);
      const outerMat = new THREE.MeshStandardMaterial({
        color: 0x131926,
        emissive: 0x0f172a,
        emissiveIntensity: 0.45,
        roughness: 0.25,
        metalness: 0.65,
        transparent: true,
        opacity: 0.92,
      });
      const outerMesh = new THREE.Mesh(outerGeo, outerMat);
      cubeGrp.add(outerMesh);

      const edgeLine = new THREE.LineSegments(
        new THREE.EdgesGeometry(outerGeo),
        new THREE.LineBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.95 }),
      );
      outerMesh.add(edgeLine);

      // Inner glowing cyan core cube
      const coreGeo = new THREE.BoxGeometry(0.36, 0.36, 0.36);
      const coreMat = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x2dd4bf,
        emissiveIntensity: 0.95,
        roughness: 0.15,
        metalness: 0.2,
      });
      const coreMesh = new THREE.Mesh(coreGeo, coreMat);
      coreMesh.rotation.set(Math.PI / 4, Math.PI / 4, 0);
      cubeGrp.add(coreMesh);

      // Corner vertex nodes for CAD/3D-studio precision look
      const nodeGeo = new THREE.SphereGeometry(0.038, 12, 12);
      const nodeMat = new THREE.MeshBasicMaterial({ color: 0x5eead4 });
      const h = 0.46;
      for (const sx of [-h, h]) {
        for (const sy of [-h, h]) {
          for (const sz of [-h, h]) {
            const node = new THREE.Mesh(nodeGeo, nodeMat);
            node.position.set(sx, sy, sz);
            cubeGrp.add(node);
          }
        }
      }

      cubeGrp.position.set(0, 1.32, 0);
      cubeGrp.rotation.set(0.35, 0.68, 0);
      scene.add(cubeGrp);
      idleCrystalRef.current = cubeGrp;
    }

    idleCrystalRef.current.visible = !modelGroup && !isGenerating;
    requestRenderRef.current();
  }, [modelGroup, isGenerating]);

  // Tripo3D-style live high-density 3D Point-Cloud Formation while generating
  useEffect(() => {
    const scene = sceneRef.current;
    const holder = modelHolderRef.current;
    if (!scene || !holder) return;

    if (!genStageHolderRef.current) {
      const stageGrp = new THREE.Group();
      stageGrp.name = 'Tripo3D_Live_Generation_Stage';
      stageGrp.visible = false;
      scene.add(stageGrp);
      genStageHolderRef.current = stageGrp;
    }
    const stage = genStageHolderRef.current;

    const clearStage = () => {
      while (stage.children.length > 0) {
        const ch = stage.children[0];
        stage.remove(ch);
        ch.traverse((obj) => {
          if (obj instanceof THREE.Mesh || obj instanceof THREE.Points || obj instanceof THREE.Line || obj instanceof THREE.LineSegments) {
            obj.geometry?.dispose();
            const m = obj.material;
            if (Array.isArray(m)) m.forEach((mm) => mm.dispose());
            else m?.dispose();
          }
        });
      }
    };

    if (!isGenerating) {
      genShaderMatRef.current = null;
      clearStage();
      stage.visible = false;
      holder.visible = true;
      requestRenderRef.current();
      return;
    }

    holder.visible = false;
    stage.visible = true;
    stage.rotation.y = 0;
    clearStage();

    // Tripo3D-style glowing water-focus volumetric 3D point cloud (cohesive, never scattering)
    let cancelled = false;
    const addPointCloud = (positions: Float32Array, colors: Float32Array, phases: Float32Array) => {
      if (cancelled || !genStageHolderRef.current?.visible) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
      geo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));

      const mat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: true,
        blending: THREE.NormalBlending,
        uniforms: {
          uTime: { value: genAnimClockRef.current },
          uFocus: { value: Math.max(0.08, genProgressRef.current / 100) },
          uPointer: { value: genPointerRef.current.clone() },
          uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
        },
        vertexShader: /* glsl */ `
          attribute vec3 aColor;
          attribute float aPhase;
          uniform float uTime;
          uniform float uFocus;
          uniform vec2 uPointer;
          uniform float uPixelRatio;
          varying vec3 vColor;
          varying float vGlow;

          void main() {
            vec3 pos = position;
            // Subtle cohesive water-surface shimmer that focuses cleanly without scattering
            float waveAmp = mix(0.012, 0.002, uFocus);
            float ripple = sin(pos.y * 5.0 - uTime * 2.2 + aPhase) * 0.65
                         + cos(pos.x * 4.5 + uTime * 1.8 + aPhase * 0.7) * 0.35;
            pos.x += ripple * waveAmp * 0.4;
            pos.z += cos(pos.y * 4.2 - uTime * 2.0 + aPhase) * waveAmp;

            vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
            vec4 clipPos = projectionMatrix * mvPosition;
            vec2 ndc = clipPos.xy / max(0.001, clipPos.w);

            float cursorDist = length(ndc - uPointer);
            float cursorFocus = exp(-cursorDist * cursorDist * 10.0);

            float scanY = 1.05 + sin(uTime * 1.1) * 0.95;
            float scanBand = exp(-pow((pos.y - scanY) * 4.0, 2.0));

            vGlow = clamp(0.78 + 0.16 * uFocus + 0.20 * scanBand + 0.25 * cursorFocus, 0.0, 1.0);
            vec3 aquaGlow = vec3(0.45, 0.88, 0.98);
            vec3 silverBase = mix(vec3(0.68, 0.76, 0.85), aColor, 0.35 + 0.65 * uFocus);
            vColor = mix(silverBase, aquaGlow, scanBand * 0.42 + cursorFocus * 0.45);

            float baseSize = mix(10.5, 7.5, uFocus) + scanBand * 2.5 + cursorFocus * 3.0;
            gl_PointSize = clamp((baseSize * uPixelRatio) / max(0.5, -mvPosition.z), 1.8, 7.5);
            gl_Position = clipPos;
          }
        `,
        fragmentShader: /* glsl */ `
          varying vec3 vColor;
          varying float vGlow;

          void main() {
            vec2 c = gl_PointCoord - vec2(0.5);
            float d = length(c);
            if (d > 0.5) discard;
            float circle = smoothstep(0.5, 0.18, d);
            gl_FragColor = vec4(vColor, circle * vGlow);
          }
        `,
      });
      genShaderMatRef.current = mat;
      const pts = new THREE.Points(geo, mat);
      pts.name = 'Live_3D_PointCloud';
      stage.add(pts);
      requestRenderRef.current();
    };

    if (referenceThumbUrl) {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        if (cancelled) return;
        const S = 156;
        const cv = document.createElement('canvas');
        cv.width = S;
        cv.height = S;
        const ctx = cv.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        ctx.drawImage(img, 0, 0, S, S);
        const px = ctx.getImageData(0, 0, S, S).data;

        // Tight crop bounds inside S×S so the point cloud fills the viewport hero framing cleanly
        let minX = S, maxX = -1, minY = S, maxY = -1;
        for (let y = 0; y < S; y++) {
          for (let x = 0; x < S; x++) {
            if (px[(y * S + x) * 4 + 3] >= 80) {
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
            }
          }
        }
        if (maxX <= minX || maxY <= minY) {
          minX = 0; maxX = S - 1; minY = 0; maxY = S - 1;
        }
        const bw = Math.max(1, maxX - minX);
        const bh = Math.max(1, maxY - minY);
        const aspect = bw / bh;
        const worldH = 1.95;
        const worldW = Math.min(2.15, worldH * aspect);

        const ptsList: number[] = [];
        const colList: number[] = [];
        const phaseList: number[] = [];
        for (let y = minY; y <= maxY; y += 2) {
          for (let x = minX; x <= maxX; x += 2) {
            const idx = (y * S + x) * 4;
            const a = px[idx + 3];
            if (a < 80) continue;
            const u = (x - minX) / bw - 0.5;
            const v = 1 - (y - minY) / bh;
            const rC = px[idx] / 255;
            const gC = px[idx + 1] / 255;
            const bC = px[idx + 2] / 255;
            const lum = rC * 0.299 + gC * 0.587 + bC * 0.114;
            const radial = Math.max(0.05, 1 - Math.hypot(u * 1.85, (v - 0.5) * 1.85) * 0.72);
            const h1 = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
            const rnd1 = h1 - Math.floor(h1) - 0.5;
            const h2 = Math.sin(x * 39.346 + y * 11.135) * 24634.6345;
            const rnd2 = h2 - Math.floor(h2) - 0.5;
            const zThick = radial * 0.26 + lum * 0.08;
            const jx = rnd1 * 0.012;
            const jy = rnd2 * 0.012;

            // Filled volumetric depth slices (front, mid-interior, back) so 3D rotation is solid, not hollow ()
            const depthSlices = [-1.0, -0.45, 0.0, 0.45, 1.0];
            for (let s = 0; s < depthSlices.length; s++) {
              const df = depthSlices[s];
              const depthShade = 0.72 + (df + 1.0) * 0.14;
              ptsList.push(u * worldW + jx, v * worldH + 0.08 + jy, df * zThick + rnd1 * 0.025);
              colList.push(
                Math.min(1, (0.28 + rC * 0.72) * depthShade),
                Math.min(1, (0.34 + gC * 0.66) * depthShade),
                Math.min(1, (0.40 + bC * 0.60) * depthShade),
              );
              phaseList.push((rnd1 + 0.5 + s * 0.2) * Math.PI * 2);
            }
          }
        }
        if (ptsList.length > 0) {
          addPointCloud(new Float32Array(ptsList), new Float32Array(colList), new Float32Array(phaseList));
        }
      };
      img.src = referenceThumbUrl;
    } else {
      const count = 4200;
      const pos = new Float32Array(count * 3);
      const col = new Float32Array(count * 3);
      const ph = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        const phi = Math.acos(1 - (2 * (i + 0.5)) / count);
        const theta = Math.PI * (1 + Math.sqrt(5)) * i;
        const rad = 0.68 + ((i % 7) - 3) * 0.025;
        pos[i * 3] = rad * Math.sin(phi) * Math.cos(theta);
        pos[i * 3 + 1] = 0.98 + rad * Math.cos(phi) * 1.05;
        pos[i * 3 + 2] = rad * Math.sin(phi) * Math.sin(theta);
        col[i * 3] = 0.55;
        col[i * 3 + 1] = 0.88;
        col[i * 3 + 2] = 1.0;
        ph[i] = (i % 64) * 0.1;
      }
      addPointCloud(pos, col, ph);
    }

    requestRenderRef.current();
    return () => {
      cancelled = true;
    };
  }, [isGenerating, referenceThumbUrl]);

  // Sync TransformControls mode & numeric modelTransform (position, rotationDeg X/Y/Z, scale X/Y/Z)
  useEffect(() => {
    const holder = modelHolderRef.current;
    const tc = transformControlsRef.current;
    const selBox = selectionBoxRef.current;
    if (!holder || !tc) return;

    if (!isDraggingGizmoRef.current) {
      const deg2rad = Math.PI / 180;
      holder.position.set(
        modelTransform.position[0],
        modelTransform.position[1],
        modelTransform.position[2],
      );
      holder.rotation.set(
        modelTransform.rotationDeg[0] * deg2rad,
        modelTransform.rotationDeg[1] * deg2rad,
        modelTransform.rotationDeg[2] * deg2rad,
      );
      holder.scale.set(
        modelTransform.scale[0],
        modelTransform.scale[1],
        modelTransform.scale[2],
      );
      holder.updateMatrixWorld(true);
    }

    const helper = tc.getHelper();
    if (transformMode !== 'none' && holder.children.length > 0) {
      tc.attach(holder);
      tc.setMode(transformMode);
      helper.visible = true;
      if (selBox) {
        selBox.box.setFromObject(holder);
        selBox.visible = true;
      }
    } else {
      tc.detach();
      helper.visible = false;
      if (selBox) selBox.visible = false;
    }

    requestRenderRef.current();
  }, [transformMode, modelTransform, modelGroup]);

  // Apply RenderStyle + selection highlight + rig overlay
  useEffect(() => {
    const holder = modelHolderRef.current;
    const rigHolder = rigHolderRef.current;
    if (!holder || !rigHolder) return;

    for (const obj of overlayObjectsRef.current) {
      obj.parent?.remove(obj);
      if (obj instanceof THREE.LineSegments) {
        obj.geometry.dispose();
        (obj.material as THREE.Material).dispose();
      }
    }
    overlayObjectsRef.current = [];

    while (rigHolder.children.length > 0) {
      rigHolder.remove(rigHolder.children[0]);
    }

    holder.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      const orig = originalMaterialsRef.current.get(child);
      if (!orig) return;

      const isSelected = selectedPartId && child.userData.partId === selectedPartId;
      const origSingle = Array.isArray(orig) ? orig[0] : orig;
      const baseColor =
        origSingle instanceof THREE.MeshStandardMaterial || origSingle instanceof THREE.MeshBasicMaterial
          ? origSingle.color.clone()
          : new THREE.Color(0x9ca3af);

      const posCount = child.geometry.getAttribute('position')?.count ?? 0;
      const triApprox = child.geometry.index ? child.geometry.index.count / 3 : posCount / 3;
      const isUltraDense = triApprox > 350000;

      if (renderStyle === 'pbr') {
        child.material = orig;
        if (origSingle instanceof THREE.MeshStandardMaterial) {
          origSingle.wireframe = false;
          origSingle.emissive.setHex(isSelected ? 0x0d9488 : 0x000000);
          origSingle.emissiveIntensity = isSelected ? 0.35 : 0;
        }
      } else if (renderStyle === 'solid') {
        child.material = new THREE.MeshStandardMaterial({
          color: isSelected ? 0x2dd4bf : 0xd1d5db,
          roughness: 0.62,
          metalness: 0.06,
        });
      } else if (renderStyle === 'normal') {
        child.material = new THREE.MeshNormalMaterial();
      } else if (renderStyle === 'wireframe') {
        child.material = new THREE.MeshStandardMaterial({
          color: isSelected ? 0x2dd4bf : baseColor,
          roughness: 0.5,
          metalness: 0.1,
          wireframe: true,
        });
      } else if (renderStyle === 'quad') {
        child.material = new THREE.MeshStandardMaterial({
          color: isSelected ? 0x134e4a : 0x1e2430,
          roughness: 0.72,
          metalness: 0.12,
          wireframe: isUltraDense,
        });
        if (!isUltraDense) {
          const edges = new THREE.EdgesGeometry(child.geometry, 18);
          const line = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.75 }),
          );
          child.add(line);
          overlayObjectsRef.current.push(line);
        }
      } else if (renderStyle === 'unlit') {
        child.material = new THREE.MeshBasicMaterial({
          color: isSelected ? 0x2dd4bf : baseColor,
        });
      } else if (renderStyle === 'toon') {
        child.material = new THREE.MeshToonMaterial({
          color: isSelected ? 0x2dd4bf : baseColor,
        });
      } else if (renderStyle === 'sketch') {
        child.material = new THREE.MeshBasicMaterial({
          color: isUltraDense ? 0x0f172a : 0xf1f5f9,
          wireframe: isUltraDense,
        });
        if (!isUltraDense) {
          const edges = new THREE.EdgesGeometry(child.geometry, 20);
          const line = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({ color: 0x0f172a }),
          );
          child.add(line);
          overlayObjectsRef.current.push(line);
        }
      } else if (renderStyle === 'hologram') {
        child.material = new THREE.MeshBasicMaterial({
          color: 0x2dd4bf,
          wireframe: isUltraDense,
          transparent: true,
          opacity: isUltraDense ? 0.45 : 0.28,
          depthWrite: false,
        });
        if (!isUltraDense) {
          const wire = new THREE.LineSegments(
            new THREE.WireframeGeometry(child.geometry),
            new THREE.LineBasicMaterial({ color: 0x5eead4, transparent: true, opacity: 0.45 }),
          );
          child.add(wire);
          overlayObjectsRef.current.push(wire);
        }
      }
    });

    if (showRigCage && modelGroup) {
      const box = new THREE.Box3().setFromObject(holder);
      if (!box.isEmpty()) {
        const boxHelper = new THREE.Box3Helper(box, 0x14b8a6);
        rigHolder.add(boxHelper);
      }
      const jointGeo = new THREE.OctahedronGeometry(0.032, 0);
      const jointMat = new THREE.MeshBasicMaterial({ color: 0x2dd4bf, wireframe: true });
      const center = new THREE.Vector3();
      const b = new THREE.Box3();
      const bonePts: THREE.Vector3[] = [];
      holder.traverse((child) => {
        if (child instanceof THREE.Mesh && child.visible) {
          b.setFromObject(child);
          b.getCenter(center);
          const j = new THREE.Mesh(jointGeo, jointMat);
          j.position.copy(center);
          rigHolder.add(j);
          bonePts.push(center.clone());
        }
      });
      if (bonePts.length >= 2) {
        const lineGeo = new THREE.BufferGeometry().setFromPoints(bonePts);
        const spineLine = new THREE.Line(
          lineGeo,
          new THREE.LineBasicMaterial({ color: 0x14b8a6, transparent: true, opacity: 0.6 }),
        );
        rigHolder.add(spineLine);
      }
    }

    requestRenderRef.current();
  }, [modelGroup, renderStyle, selectedPartId, showRigCage]);

  // Update environment preset, exposure, FOV, grid, axes, autoRotate, explode
  useEffect(() => {
    const scene = sceneRef.current;
    const lights = lightsRef.current;
    const renderer = rendererRef.current;
    const camera = cameraRef.current;
    const grid = gridRef.current;
    const axes = axesRef.current;
    const controls = controlsRef.current;
    if (!scene || !lights || !renderer || !camera || !controls) return;

    const cfg = ENV_CONFIGS[envPreset];
    scene.background = new THREE.Color(cfg.bg);
    scene.fog = new THREE.FogExp2(cfg.bg, 0.042);
    lights.hemi.color.setHex(cfg.hemiSky);
    lights.hemi.groundColor.setHex(cfg.hemiGround);
    lights.key.color.setHex(cfg.keyColor);
    lights.rim.color.setHex(cfg.rimColor);

    if (grid) grid.visible = showGrid;
    if (axes) axes.visible = showAxes;

    renderer.toneMappingExposure = exposure;
    camera.fov = fov;
    camera.updateProjectionMatrix();

    autoRotateRef.current = autoRotate;
    controls.autoRotate = !isSoftwareGlRef.current && autoRotate;
    targetExplodeRef.current = explodeAmount;

    requestRenderRef.current();
  }, [envPreset, exposure, fov, showGrid, showAxes, autoRotate, explodeAmount]);

  const cycleEnv = () => {
    const idx = ENV_ORDER.indexOf(envPreset);
    onChangeEnvPreset(ENV_ORDER[(idx + 1) % ENV_ORDER.length]);
  };

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#16181f]">
      {/* Isolated WebGL mount container */}
      <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      {contextLost && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-[#0d0f13]/95 text-center p-6">
          <Box className="w-10 h-10 text-teal-400 mb-3" />
          <p className="text-sm font-medium text-slate-200">
            WebGL viewport paused while graphics context resets
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Your 3D model remains intact and exportable.
          </p>
        </div>
      )}

      {/* Top-Right Mesh Readout (shown when model is loaded) + Interactive XYZ Axis Orientation Gizmo */}
      <div className="absolute top-3 right-3 z-10 flex items-start gap-3">
        {!isGenerating && modelGroup && trianglesCount > 0 && (
          <div className="hidden sm:grid grid-cols-2 gap-x-4 gap-y-0.5 text-[11px] bg-[#0e151f]/85 border border-white/8 rounded-lg px-3 py-2 pointer-events-none">
            <span className="text-slate-400">Topology</span>
            <span className="text-right text-slate-200 font-medium">Triangle</span>
            <span className="text-slate-400">Faces</span>
            <span className="text-right font-mono tabular-nums text-white">
              {trianglesCount.toLocaleString()}
            </span>
            <span className="text-slate-400">Vertices</span>
            <span className="text-right font-mono tabular-nums text-white">
              {verticesCount.toLocaleString()}
            </span>
          </div>
        )}

        {/* Interactive X / Y / Z Axis Orientation Triad */}
        <div
          className="relative w-16 h-16 rounded-full bg-[#151821]/75 border border-white/10 shadow-lg select-none"
          title="Click X, Y, or Z to snap camera angle"
        >
          <svg viewBox="-32 -32 64 64" className="w-full h-full">
            <line x1="0" y1="0" x2={triadAxes.x.x} y2={triadAxes.x.y} stroke="#ef4444" strokeWidth="2.2" />
            <line x1="0" y1="0" x2={triadAxes.y.x} y2={triadAxes.y.y} stroke="#22c55e" strokeWidth="2.2" />
            <line x1="0" y1="0" x2={triadAxes.z.x} y2={triadAxes.z.y} stroke="#3b82f6" strokeWidth="2.2" />
            <circle cx="0" cy="0" r="2.5" fill="#94a3b8" />
          </svg>
          {[
            { axis: 'X', pt: triadAxes.x, color: 'bg-red-500 hover:bg-red-400', preset: 'right' as CameraPreset },
            { axis: 'Y', pt: triadAxes.y, color: 'bg-emerald-500 hover:bg-emerald-400', preset: 'top' as CameraPreset },
            { axis: 'Z', pt: triadAxes.z, color: 'bg-blue-500 hover:bg-blue-400', preset: 'front' as CameraPreset },
          ]
            .sort((a, b) => a.pt.z - b.pt.z)
            .map((item) => (
              <button
                key={item.axis}
                type="button"
                onClick={() => applyCameraPreset(item.preset)}
                style={{
                  left: `calc(50% + ${item.pt.x}px)`,
                  top: `calc(50% + ${item.pt.y}px)`,
                }}
                className={`absolute -translate-x-1/2 -translate-y-1/2 w-4 h-4 rounded-full ${item.color} text-[9px] font-bold text-white flex items-center justify-center shadow transition-transform hover:scale-110`}
                title={`Snap to ${item.axis} view`}
              >
                {item.axis}
              </button>
            ))}
        </div>
      </div>

      {/* Right-Side Vertical Floating Toolbar (Viewport & X/Y/Z Transform Gizmos) */}
      <div className="absolute right-3 top-24 z-10 flex flex-col gap-1.5">
        <div className="flex flex-col gap-1 p-1 rounded-xl bg-[#1a1d26]/90 border border-white/10 shadow-xl">
          <button
            type="button"
            onClick={cycleEnv}
            title={`Lighting: ${ENV_CONFIGS[envPreset].label}`}
            className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-white/10 transition-colors"
          >
            <Sun className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => {
              if (rendererRef.current && sceneRef.current && cameraRef.current) {
                exportCanvasSnapshot(rendererRef.current, sceneRef.current, cameraRef.current, 'forma3d_shot');
              }
            }}
            title="Capture PNG Snapshot"
            className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-white/10 transition-colors"
          >
            <Camera className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={onToggleGrid}
            title="Toggle Floor Grid"
            className={`p-2 rounded-lg transition-colors ${
              showGrid ? 'bg-teal-500/20 text-teal-300' : 'text-slate-300 hover:text-white hover:bg-white/10'
            }`}
          >
            <Grid className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={onToggleAutoRotate}
            title="Turntable Auto-Rotate"
            className={`p-2 rounded-lg transition-colors ${
              autoRotate ? 'bg-teal-500/20 text-teal-300' : 'text-slate-300 hover:text-white hover:bg-white/10'
            }`}
          >
            <Orbit className="w-4 h-4" />
          </button>
        </div>

        {/* Transform Gizmo Buttons: Move / Rotate / Scale (X, Y, Z) */}
        <div className="flex flex-col gap-1 p-1 rounded-xl bg-[#1a1d26]/90 border border-white/10 shadow-xl">
          <button
            type="button"
            onClick={() => onChangeTransformMode(transformMode === 'translate' ? 'none' : 'translate')}
            title="Move Position X/Y/Z (W)"
            className={`p-2 rounded-lg transition-colors ${
              transformMode === 'translate'
                ? 'bg-violet-500/25 text-violet-300 border border-violet-400/50'
                : 'text-slate-300 hover:text-white hover:bg-white/10 border border-transparent'
            }`}
          >
            <Move className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => onChangeTransformMode(transformMode === 'rotate' ? 'none' : 'rotate')}
            title="Rotate Angle X/Y/Z (E)"
            className={`p-2 rounded-lg transition-colors ${
              transformMode === 'rotate'
                ? 'bg-violet-500/25 text-violet-300 border border-violet-400/50'
                : 'text-slate-300 hover:text-white hover:bg-white/10 border border-transparent'
            }`}
          >
            <RotateCw className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => onChangeTransformMode(transformMode === 'scale' ? 'none' : 'scale')}
            title="Scale Size X/Y/Z (R)"
            className={`p-2 rounded-lg transition-colors ${
              transformMode === 'scale'
                ? 'bg-violet-500/25 text-violet-300 border border-violet-400/50'
                : 'text-slate-300 hover:text-white hover:bg-white/10 border border-transparent'
            }`}
          >
            <Maximize2 className="w-4 h-4" />
          </button>
          {(modelTransform.position.some((v) => Math.abs(v) > 0.001) ||
            modelTransform.rotationDeg.some((v) => Math.abs(v) > 0.01) ||
            modelTransform.scale.some((v) => Math.abs(v - 1) > 0.001)) && (
            <button
              type="button"
              onClick={onResetTransform}
              title="Reset Position, Angle & Size"
              className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-white/10 transition-colors"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* Collapsible Bottom Tripo-Style Hero Copy + Material Pill + Action Bar */}
      <div
        className="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 flex flex-col items-center gap-2"
        style={{ maxWidth: 'min(960px, 96%)' }}
      >
        {/* Ready-for-New-3D-Model Hero Copy (sits cleanly right above the shading pill) */}
        {!hudCollapsed && !modelGroup && !isGenerating && (
          <div className="pointer-events-none flex flex-col items-center text-center px-4 mb-1">
            <h2 className="text-2xl sm:text-3xl font-bold text-white tracking-tight drop-shadow">
              Ready for a new 3D model?
            </h2>
            <p className="text-xs sm:text-sm text-slate-400 mt-1">
              Generate 3D from an image, or upload your own model
            </p>
          </div>
        )}

        {/* Tripo3D-Style Clean Centered Generating Timer Under Live 3D Point Cloud */}
        {isGenerating && (
          <div className="pointer-events-none flex flex-col items-center text-center px-4 mb-1">
            <div className="text-base sm:text-lg font-semibold text-white tracking-tight drop-shadow">
              Generating... {elapsedSec}s
            </div>
            {genStage && (
              <div className="text-xs text-cyan-300/90 mt-0.5 max-w-md truncate">
                {genStage} ({Math.round(genProgress)}%)
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          onClick={() => setHudCollapsed((p) => !p)}
          className="flex items-center gap-1 px-3 py-1 rounded-md bg-[#181b24]/95 border border-white/15 text-[11px] font-medium text-slate-300 hover:text-white hover:border-cyan-400/50 transition-colors whitespace-nowrap shadow-lg"
          title="Toggle viewport controls (H)"
        >
          {hudCollapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          {hudCollapsed ? 'Show Controls' : 'Hide Controls'}
        </button>

        {!hudCollapsed && (
          <>

        {/* Material & Environment Quick Orbs (single compact horizontal pill) */}
        <div className="flex flex-nowrap items-center gap-2 px-3 py-1.5 rounded-2xl bg-[#131924]/95 border border-white/10 shadow-xl max-w-full overflow-x-auto">
          {referenceThumbUrl && (
            <img
              src={referenceThumbUrl}
              alt="Source reference"
              referrerPolicy="no-referrer"
              className="w-7 h-7 rounded-lg object-cover border border-white/15 shrink-0"
            />
          )}

          <div className="flex items-center gap-1.5 shrink-0">
            {RENDER_STYLE_ORBS.map((orb) => (
              <button
                key={orb.id}
                type="button"
                onClick={() => onChangeRenderStyle(orb.id)}
                title={`${orb.label} Shading`}
                className={`w-6 h-6 rounded-full border-2 transition-transform hover:scale-110 shrink-0 ${
                  renderStyle === orb.id ? 'border-teal-400 scale-110' : 'border-white/15'
                }`}
                style={{ background: orb.swatch }}
              />
            ))}
          </div>

          <div className="h-4 w-px bg-white/10 shrink-0" />

          <div className="flex items-center gap-1.5 shrink-0">
            {ENV_ORDER.map((env) => (
              <button
                key={env}
                type="button"
                onClick={() => onChangeEnvPreset(env)}
                title={ENV_CONFIGS[env].label}
                className={`w-5 h-5 rounded-full bg-gradient-to-br ${ENV_CONFIGS[env].orbClass} border transition-transform hover:scale-110 shrink-0 ${
                  envPreset === env ? 'border-teal-400 scale-110' : 'border-white/20'
                }`}
              />
            ))}
          </div>

          <div className="h-4 w-px bg-white/10 hidden lg:block shrink-0" />

          <div className="hidden lg:flex items-center gap-0.5 shrink-0">
            {CAMERA_PRESETS.map((cam) => (
              <button
                key={cam.id}
                type="button"
                onClick={() => applyCameraPreset(cam.id)}
                className="px-2 py-0.5 text-[10px] font-medium text-slate-400 hover:text-white hover:bg-white/5 rounded transition-colors whitespace-nowrap"
              >
                {cam.label}
              </button>
            ))}
          </div>
        </div>

        {/* Tripo Bottom Action Bar: Undo/Redo · Regenerate · Edit mesh · 3D Print · Check printability · Export */}
        <div className="flex flex-nowrap items-center gap-1.5 px-3 py-1.5 rounded-2xl bg-[#111722]/95 border border-white/10 shadow-2xl max-w-full overflow-x-auto">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            title="Undo (Ctrl+Z)"
            className="p-1.5 rounded-lg text-slate-300 hover:text-white hover:bg-white/10 disabled:opacity-30 transition-colors"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={!canRedo}
            onClick={onRedo}
            title="Redo (Ctrl+Y)"
            className="p-1.5 rounded-lg text-slate-300 hover:text-white hover:bg-white/10 disabled:opacity-30 transition-colors"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>

          <div className="h-4 w-px bg-white/10 mx-0.5" />

          {onRegenerate && (
            <button
              type="button"
              disabled={isGenerating}
              onClick={onRegenerate}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium text-slate-200 hover:text-white hover:bg-white/5 transition-colors whitespace-nowrap disabled:opacity-40"
            >
              <RefreshCw className="w-3.5 h-3.5 text-slate-300" />
              Regenerate
            </button>
          )}

          {onEditMesh && (
            <button
              type="button"
              onClick={onEditMesh}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium text-slate-200 hover:text-white hover:bg-white/5 transition-colors whitespace-nowrap"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-slate-300" />
              Edit mesh
            </button>
          )}

          <button
            type="button"
            onClick={onOpenPrint}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium text-slate-200 hover:text-white hover:bg-white/5 transition-colors whitespace-nowrap"
          >
            <Printer className="w-3.5 h-3.5 text-slate-300" />
            3D Print
          </button>

          <button
            type="button"
            onClick={onCheckPrintability}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-medium transition-colors whitespace-nowrap ${
              isWatertight
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/20'
                : 'bg-amber-500/15 border-amber-500/35 text-amber-200 hover:bg-amber-500/25'
            }`}
          >
            {isWatertight ? (
              <CheckCircle2 className="w-3.5 h-3.5" />
            ) : (
              <ShieldCheck className="w-3.5 h-3.5" />
            )}
            Check printability
          </button>

          <button
            type="button"
            onClick={onOpenExport}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-gradient-to-r from-cyan-400 to-indigo-500 hover:from-cyan-300 hover:to-indigo-400 text-[#061018] text-xs font-semibold transition-all whitespace-nowrap ml-0.5 shadow-lg"
          >
            <Download className="w-3.5 h-3.5" />
            Export
          </button>
        </div>
          </>
        )}
      </div>
    </div>
  );
});
