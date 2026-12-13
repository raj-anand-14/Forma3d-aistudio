import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import * as THREE from 'three';
import {
  Bone,
  Box,
  CheckCircle2,
  Cloud,
  Crop,
  Download,
  Eraser,
  Eye,
  FlipHorizontal2,
  Grid2x2,
  Image as ImageIcon,
  KeyRound,
  Layers,
  Loader2,
  Paintbrush,
  PanelLeftClose,
  PanelLeftOpen,
  Printer,
  Redo2,
  RefreshCw,
  RotateCcw,
  RotateCw,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  Wand2,
} from 'lucide-react';
import { SAMPLE_PRESETS } from './data/presets';
import { buildBlueprintGroup } from './engine/meshBuilder';
import {
  buildPhotoSculptGroup,
  generatePreparedImageSet,
} from './engine/photoSculptBuilder';
import { buildMultiViewSdfGroup } from './engine/multiViewSdfBuilder';
import { loadGlbToStudioGroup, loadSceneSubjectsToStudioGroup } from './engine/glbLoader';
import {
  getBrowserGeminiKey,
  getBrowserHfToken,
  getBrowserTripoKey,
  getBrowserWorkerUrl,
  isolateBrowserSubjects,
  runBrowserClipRecognition,
  runBrowserDepthMap,
  runBrowserFreeHf3D,
  runBrowserMvAdapterMultiView,
  runBrowserRmbg,
  runBrowserTripo3D,
  runBrowserWorker3D,
  runBrowserWorkerSynthesizeViews,
  runBrowserZero123MultiView,
  synthesizeBrowserTurnaroundCutouts,
  type PersonAssignmentMap,
} from './engine/browserAiEngine';
import { computeMeshStats } from './engine/printAndExport';
import { drawSmartUvMap } from './engine/proceduralTextures';
import { Viewport3D } from './components/Viewport3D';
import type { Viewport3DHandle } from './components/Viewport3D';
import { RightInspector } from './components/RightInspector';
import type { SessionAssetItem } from './components/RightInspector';
import { SamplesDrawer } from './components/SamplesDrawer';
import { CheckPeopleModal } from './components/CheckPeopleModal';
import { PipelineModal } from './components/PipelineModal';
import { SettingsModal } from './components/SettingsModal';
import { ExportModal } from './components/ExportModal';
import type {
  Blueprint3D,
  CropRect,
  DetailLevel,
  DetectedSceneSubject,
  GenerationEngine,
  GenerationMode,
  ImagePreprocessSettings,
  ImageRecognitionResult,
  MeshStats,
  ModelTransformState,
  PartRuntimeState,
  QualityTier,
  RenderStyle,
  SamplePreset,
  SceneSubjectAsset,
  ServerCapabilities,
  StudioEnvPreset,
  StudioToolTab,
  SubjectCategory,
  TopSection,
  TransformToolMode,
  TurnaroundAngle,
  TurnaroundViewSet,
} from './types/studio';

const DEFAULT_MODEL_TRANSFORM: ModelTransformState = {
  position: [0, 0, 0],
  rotationDeg: [0, 0, 0],
  scale: [1, 1, 1],
  lockScale: true,
};

function createInitialTurnaround(): TurnaroundViewSet {
  return {
    front: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'uploaded', error: null },
    back: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'ai_synthesized', error: null },
    left: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'ai_synthesized', error: null },
    right: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'ai_synthesized', error: null },
  };
}

function fileToResizedDataUrl(file: File, maxEdge = 1024): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Could not read uploaded file.'));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error('Unsupported image format.'));
      img.onload = () => {
        const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          resolve(String(reader.result));
          return;
        }
        ctx.drawImage(img, 0, 0, w, h);
        const keepPng = file.type === 'image/png' || file.type === 'image/webp';
        resolve(keepPng ? canvas.toDataURL('image/png') : canvas.toDataURL('image/jpeg', 0.92));
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  });
}

async function urlToDataUrl(url: string): Promise<string> {
  if (url.startsWith('data:')) return url;
  const res = await fetch(url);
  const blob = await res.blob();
  const file = new File([blob], 'sample.jpg', { type: blob.type || 'image/jpeg' });
  return fileToResizedDataUrl(file, 1024);
}

async function safeJsonResponse<T = any>(res: Response): Promise<T | null> {
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('application/json')) return null;
  try {
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

const RAIL_ITEMS: Array<{ id: StudioToolTab; label: string; icon: typeof Box }> = [
  { id: 'model', label: 'Model', icon: Box },
  { id: 'image', label: 'Image', icon: ImageIcon },
  { id: 'segment', label: 'Segment', icon: Scissors },
  { id: 'retopo', label: 'Retopo', icon: Grid2x2 },
  { id: 'uv', label: 'Smart UV', icon: Layers },
  { id: 'texture', label: 'Texture', icon: Paintbrush },
  { id: 'rig', label: 'Rig', icon: Bone },
  { id: 'print', label: '3D Print', icon: Printer },
];

export default function App() {
  const viewportRef = useRef<Viewport3DHandle>(null);
  const uvCanvasRef = useRef<HTMLCanvasElement>(null);

  // Navigation & drawers
  const [topSection, setTopSection] = useState<TopSection>('workspace');
  const [activeTool, setActiveTool] = useState<StudioToolTab>('model');
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [samplesOpen, setSamplesOpen] = useState(false);
  const [pipelineOpen, setPipelineOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [synthNotice, setSynthNotice] = useState<string | null>(null);
  const [apiReady, setApiReady] = useState<boolean | null>(null);
  const [capabilities, setCapabilities] = useState<ServerCapabilities | null>(null);

  // Generation settings (Auto Best + H3.5 Cinema quality default)
  const [engine, setEngine] = useState<GenerationEngine>('auto');
  const [qualityTier, setQualityTier] = useState<QualityTier>('cinema');
  const [genMode, setGenMode] = useState<GenerationMode>('single');
  const [subjectType, setSubjectType] = useState<SubjectCategory>('auto');
  const [detail, setDetail] = useState<DetailLevel>('cinema');
  const [useTextures, setUseTextures] = useState(true);
  const [seed, setSeed] = useState(42);
  const [prompt, setPrompt] = useState('');

  // Image inputs, AI recognition, 4-View turnaround studio & non-destructive edits
  const [frontImage, setFrontImage] = useState<string | null>(null);
  const [editedFrontImage, setEditedFrontImage] = useState<string | null>(null);
  const [hasCustomPhoto, setHasCustomPhoto] = useState(false);
  const [hasLoadedModel, setHasLoadedModel] = useState(false);
  const [customModelGenerated, setCustomModelGenerated] = useState(false);
  const [, setImagePrepConfirmed] = useState(true);
  const [isAnalyzingImage, setIsAnalyzingImage] = useState(false);
  const [isRemovingBg, setIsRemovingBg] = useState(false);
  const [isSynthesizingViews, setIsSynthesizingViews] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [recognition, setRecognition] = useState<ImageRecognitionResult | null>(null);
  const [neuralAutoCropRect, setNeuralAutoCropRect] = useState<CropRect | null>(null);
  const [turnaround, setTurnaround] = useState<TurnaroundViewSet>(() => createInitialTurnaround());
  const [activePreviewAngle, setActivePreviewAngle] = useState<TurnaroundAngle>('front');
  const [backImage, setBackImage] = useState<string | null>(null);
  const [leftImage, setLeftImage] = useState<string | null>(null);
  const [rightImage, setRightImage] = useState<string | null>(null);
  const [cutoutPreview, setCutoutPreview] = useState<string | null>(null);
  const [imgSettings, setImgSettings] = useState<ImagePreprocessSettings>({
    maskMode: 'ai_foreground',
    bgRemoved: false,
    bgThreshold: 36,
    feather: 1,
    reliefDepth: 1.15,
    mirrorBack: true,
    invertMask: false,
    rotationDeg: 0,
    flipH: false,
    brightness: 100,
    contrast: 100,
    saturation: 100,
    cropZoom: 1.0,
    cropRect: { left: 0, top: 0, right: 1, bottom: 1 },
    aiRecognition: null,
    neuralCutoutUrl: null,
    neuralDepthUrl: null,
  });

  // Generation progress
  const [splitSubjectsWithAi, setSplitSubjectsWithAi] = useState(false);
  const [checkPeopleOpen, setCheckPeopleOpen] = useState(false);
  const [verifiedPersonCutouts, setVerifiedPersonCutouts] = useState<Array<{
    subj: DetectedSceneSubject;
    cutoutUrl: string;
  }> | null>(null);
  const [savedPersonMap, setSavedPersonMap] = useState<PersonAssignmentMap | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [genProgress, setGenProgress] = useState(0);
  const [genStage, setGenStage] = useState('');
  const [elapsedSec, setElapsedSec] = useState(0);
  const [genError, setGenError] = useState<string | null>(null);

  // Blueprint history (Undo / Redo)
  const [history, setHistory] = useState<Blueprint3D[]>([SAMPLE_PRESETS[0].blueprint]);
  const [historyIdx, setHistoryIdx] = useState(0);
  const activeBlueprint = history[historyIdx] ?? SAMPLE_PRESETS[0].blueprint;

  // Mesh & part runtime state
  const [partOverrides, setPartOverrides] = useState<
    Record<string, Partial<Pick<PartRuntimeState, 'visible' | 'colorHex' | 'roughness' | 'metalness' | 'finish' | 'groupLabel'>>>
  >({});
  const [modelGroup, setModelGroup] = useState<THREE.Group | null>(null);
  const [partStates, setPartStates] = useState<PartRuntimeState[]>([]);
  const [selectedPartId, setSelectedPartId] = useState<string | null>(null);
  const [soloPartId, setSoloPartId] = useState<string | null>(null);

  // Viewport & mesh tool state
  const [renderStyle, setRenderStyle] = useState<RenderStyle>('pbr');
  const [envPreset, setEnvPreset] = useState<StudioEnvPreset>('studio');
  const [exposure, setExposure] = useState(1.1);
  const [fov, setFov] = useState(42);
  const [flatShading, setFlatShading] = useState(false);
  const [explodeAmount, setExplodeAmount] = useState(0);
  const [showGrid, setShowGrid] = useState(true);
  const [showAxes, setShowAxes] = useState(false);
  const [showRigCage, setShowRigCage] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);

  // Segment & UV & Print tools & Tripo X/Y/Z Transform + Export Modal
  const [segmentPrompt, setSegmentPrompt] = useState('');
  const [isSegmenting, setIsSegmenting] = useState(false);
  const [uvMode, setUvMode] = useState<'atlas' | 'checker'>('atlas');
  const [targetHeightMm, setTargetHeightMm] = useState(150);
  const [exportBusy, setExportBusy] = useState<string | null>(null);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [transformMode, setTransformMode] = useState<TransformToolMode>('none');
  const [modelTransform, setModelTransform] = useState<ModelTransformState>(DEFAULT_MODEL_TRANSFORM);
  const [printCheckNote, setPrintCheckNote] = useState<string | null>(null);
  const [sessionAssets, setSessionAssets] = useState<SessionAssetItem[]>(() =>
    SAMPLE_PRESETS.map((p) => ({
      id: p.blueprint.id,
      title: p.title,
      thumbUrl: p.imageUrl,
      triangles: p.blueprint.parts.length * 900,
      blueprint: p.blueprint,
    })),
  );

  // Check backend health & live capabilities
  const refreshCapabilities = useCallback(async () => {
    try {
      const r = await fetch('/api/capabilities');
      const d = r.ok ? await safeJsonResponse<ServerCapabilities>(r) : null;
      if (d) {
        setCapabilities(d);
        setApiReady(Boolean(d.geminiReady));
        return;
      }
    } catch {
      // Static GitHub Pages mode: run RMBG-1.4 + CLIP in browser & direct free HF GPU Spaces!
    }
    const hasBrowserGem = Boolean(getBrowserGeminiKey());
    const hasBrowserWorker = Boolean(getBrowserWorkerUrl());
    setCapabilities({
      geminiReady: hasBrowserGem,
      geminiModels: { vision: 'gemini-3.5-flash-lite', fallback: 'gemini-3.5-flash' },
      imageSynthModels: { fast: 'MV-Adapter SDXL (Free GPU)', cinema: 'MV-Adapter SDXL (Free GPU)' },
      localAiModels: {
        backgroundRemoval: 'briaai/RMBG-1.4 (Browser)',
        depthEstimation: 'onnx-community/depth-anything-v2-small (Browser)',
        visionClassifier: 'Xenova/clip-vit-base-patch32 + Depth (Browser)',
        localTurnaround: true,
      },
      cloudProviders: {
        tripo: false,
        fal: false,
        kaggle: hasBrowserWorker,
        hf: true,
        hfTokenConfigured: Boolean(getBrowserHfToken()),
      },
      hfZeroGpuCooldownSec: 0,
    });
    setApiReady(hasBrowserGem || hasBrowserWorker);
  }, []);

  useEffect(() => {
    void refreshCapabilities();
  }, [refreshCapabilities]);

  // Push new blueprint onto undo/redo stack
  const pushBlueprint = useCallback(
    (bp: Blueprint3D) => {
      setHistory((prev) => [...prev.slice(0, historyIdx + 1), bp]);
      setHistoryIdx((idx) => idx + 1);
      setPartOverrides({});
      setSelectedPartId(null);
      setSoloPartId(null);
      setExplodeAmount(0);
      setModelTransform(DEFAULT_MODEL_TRANSFORM);
      setTransformMode('none');
      setPrintCheckNote(null);
      if (bp.boundingDimensionsMm?.height) {
        setTargetHeightMm(
          Math.min(300, Math.max(40, Math.round(bp.boundingDimensionsMm.height * 0.25))),
        );
      }
    },
    [historyIdx],
  );

  // Keep editedFrontImage & transparent cutoutPreview synchronized
  useEffect(() => {
    let cancelled = false;
    if (!frontImage) {
      setEditedFrontImage(null);
      setCutoutPreview(null);
      return;
    }

    generatePreparedImageSet(frontImage, imgSettings, 640)
      .then(({ editedUrl, cutoutUrl }) => {
        if (!cancelled) {
          setEditedFrontImage(editedUrl);
          setCutoutPreview(cutoutUrl);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setEditedFrontImage(frontImage);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [frontImage, imgSettings]);

  // Rebuild Three.js group whenever blueprint, detail, shading, textures, engine, photo, or overrides change
  useEffect(() => {
    let cancelled = false;

    async function rebuild() {
      // Strict step-by-step gate: do NOT generate 3D automatically on home screen or when a new photo is uploaded
      if (!hasLoadedModel || (hasCustomPhoto && !customModelGenerated && genMode !== 'text')) {
        if (!cancelled) {
          setModelGroup(null);
          setPartStates([]);
        }
        return;
      }

      // 0. Multi-Subject Separated 3D Scene Assembly (each person/character is a separate .glb!)
      if (activeBlueprint.sceneSubjects && activeBlueprint.sceneSubjects.length > 0) {
        try {
          const loadedScene = await loadSceneSubjectsToStudioGroup(
            activeBlueprint.sceneSubjects,
            partOverrides,
            flatShading,
          );
          if (cancelled) return;
          setModelGroup(loadedScene.group);
          setPartStates(loadedScene.partStates);
          return;
        } catch (err) {
          console.warn('[Multi-Subject GLB Loader] failed:', err);
        }
      }

      // 1. Native Cloud GPU or Imported .GLB Asset
      if (activeBlueprint.glbUrl) {
        try {
          const loaded = await loadGlbToStudioGroup(
            activeBlueprint.glbUrl,
            partOverrides,
            flatShading,
            activeBlueprint.turnaroundViews ?? null,
          );
          if (cancelled) return;
          setModelGroup(loaded.group);
          setPartStates(loaded.partStates);
          return;
        } catch (err) {
          console.warn('[GLB Loader] failed:', err);
        }
      }

      // 2. True 3D Multi-View Volumetric SDF + 4-View PBR Atlas Engine
      if (
        activeBlueprint.turnaroundViews?.frontCutoutUrl &&
        engine !== 'structural' &&
        activeBlueprint.engineUsed !== 'structural'
      ) {
        try {
          const sdfOverride = partOverrides.multiview_sdf_main;
          const result = await buildMultiViewSdfGroup(
            activeBlueprint.turnaroundViews,
            activeBlueprint.qualityTier ?? qualityTier,
            {
              reliefDepth: imgSettings.reliefDepth,
              flatShading,
              visible: sdfOverride?.visible ?? true,
              colorHex: sdfOverride?.colorHex ?? '#ffffff',
              roughness: sdfOverride?.roughness ?? 0.56,
              metalness: sdfOverride?.metalness ?? 0.06,
              backHints: recognition?.backHints ?? null,
            },
          );
          if (cancelled) return;
          setModelGroup(result.group);
          setPartStates([
            {
              id: 'multiview_sdf_main',
              name: recognition?.subjectName || activeBlueprint.title || '360° Volumetric Mesh',
              groupLabel: 'Subject',
              visible: sdfOverride?.visible ?? true,
              colorHex: sdfOverride?.colorHex ?? '#ffffff',
              roughness: sdfOverride?.roughness ?? 0.56,
              metalness: sdfOverride?.metalness ?? 0.06,
              finish: sdfOverride?.finish ?? 'plastic',
              triangleCount: result.triangleCount,
            },
          ]);
          return;
        } catch (err) {
          console.warn('[MultiViewSDF] fallback to photo-sculpt:', err);
        }
      }

      // 3. Legacy Photo-Sculpt fallback (for older single-view assets)
      const sourceImg = hasCustomPhoto
        ? frontImage
        : (frontImage ?? activeBlueprint.sourceImageUrl);

      const shouldRenderSculpt =
        (hasCustomPhoto && customModelGenerated && engine !== 'structural') ||
        (!hasCustomPhoto &&
          engine !== 'structural' &&
          (engine === 'photosculpt' ||
            activeBlueprint.engineUsed === 'photosculpt' ||
            activeBlueprint.engineUsed === 'hybrid'));

      const effectiveImgSettings: ImagePreprocessSettings = {
        ...imgSettings,
        neuralCutoutUrl: imgSettings.neuralCutoutUrl ?? activeBlueprint.neuralCutoutUrl ?? null,
        neuralDepthUrl: imgSettings.neuralDepthUrl ?? activeBlueprint.neuralDepthUrl ?? null,
      };

      if (shouldRenderSculpt && sourceImg) {
        try {
          const result = await buildPhotoSculptGroup(
            sourceImg,
            effectiveImgSettings,
            detail,
            activeBlueprint.depthProfile,
            {
              flatShading,
              visible: partOverrides.photosculpt_main?.visible ?? true,
              colorHex: partOverrides.photosculpt_main?.colorHex ?? '#ffffff',
              roughness: partOverrides.photosculpt_main?.roughness ?? 0.58,
              metalness: partOverrides.photosculpt_main?.metalness ?? 0.08,
            },
            activeBlueprint.depthLayers ?? recognition?.depthLayers,
          );
          if (cancelled) return;
          setCutoutPreview(result.cutoutPreviewUrl);
          setModelGroup(result.group);
          setPartStates([
            {
              id: 'photosculpt_main',
              name: recognition?.subjectName || activeBlueprint.title || 'Volumetric Sculpt Mesh',
              groupLabel: 'Subject',
              visible: partOverrides.photosculpt_main?.visible ?? true,
              colorHex: partOverrides.photosculpt_main?.colorHex ?? '#ffffff',
              roughness: partOverrides.photosculpt_main?.roughness ?? 0.58,
              metalness: partOverrides.photosculpt_main?.metalness ?? 0.08,
              finish: partOverrides.photosculpt_main?.finish ?? 'plastic',
              triangleCount: result.triangleCount,
            },
          ]);
          return;
        } catch {
          // Fall back gracefully to structural assembly if image cannot load
        }
      }

      // 4. Parametric AI CAD / Built-in Sample Preset
      const built = buildBlueprintGroup(activeBlueprint, {
        detail,
        flatShading,
        useTextures,
        partOverrides,
      });

      if (cancelled) return;
      setModelGroup(built.group);
      setPartStates(built.partStates);
    }

    rebuild();
    return () => {
      cancelled = true;
    };
  }, [
    activeBlueprint,
    detail,
    qualityTier,
    flatShading,
    useTextures,
    engine,
    genMode,
    frontImage,
    hasCustomPhoto,
    customModelGenerated,
    recognition,
    imgSettings,
    partOverrides,
  ]);

  // Compute live 3D print & mesh statistics, factoring in X/Y/Z scale transform
  const rawMeshStats: MeshStats = useMemo(
    () => computeMeshStats(modelGroup, targetHeightMm),
    [modelGroup, targetHeightMm],
  );

  const meshStats: MeshStats = useMemo(() => {
    const [sx, sy, sz] = modelTransform.scale;
    const volMul = sx * sy * sz;
    const areaMul = Math.pow(sx * sy * sz, 2 / 3);
    return {
      ...rawMeshStats,
      dimensionsMm: {
        width: Math.round(rawMeshStats.dimensionsMm.width * sx * 10) / 10,
        height: Math.round(rawMeshStats.dimensionsMm.height * sy * 10) / 10,
        depth: Math.round(rawMeshStats.dimensionsMm.depth * sz * 10) / 10,
      },
      volumeCm3: Math.round(rawMeshStats.volumeCm3 * volMul * 10) / 10,
      surfaceAreaCm2: Math.round(rawMeshStats.surfaceAreaCm2 * areaMul * 10) / 10,
    };
  }, [rawMeshStats, modelTransform.scale]);

  // Redraw Smart UV canvas whenever UV tab opens or parts change
  useEffect(() => {
    if (activeTool === 'uv' && uvCanvasRef.current) {
      drawSmartUvMap(
        uvCanvasRef.current,
        partStates.map((p) => p.name),
        uvMode,
      );
    }
  }, [activeTool, partStates, uvMode]);

  // Undo / Redo keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          setHistoryIdx((i) => Math.min(history.length - 1, i + 1));
        } else {
          setHistoryIdx((i) => Math.max(0, i - 1));
        }
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        setHistoryIdx((i) => Math.min(history.length - 1, i + 1));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [history.length]);

  // Elapsed timer during AI generation
  useEffect(() => {
    if (!isGenerating) return;
    const t0 = performance.now();
    const id = window.setInterval(() => {
      setElapsedSec((performance.now() - t0) / 1000);
    }, 100);
    return () => clearInterval(id);
  }, [isGenerating]);

  const resetPhotoEdits = useCallback((keepRecognition = true) => {
    setImgSettings((s) => ({
      ...s,
      maskMode: keepRecognition && s.aiRecognition ? 'ai_foreground' : s.maskMode,
      bgRemoved: false,
      rotationDeg: 0,
      flipH: false,
      brightness: 100,
      contrast: 100,
      saturation: 100,
      cropZoom: 1.0,
      cropRect: { left: 0, top: 0, right: 1, bottom: 1 },
      invertMask: false,
      aiRecognition: keepRecognition ? s.aiRecognition : null,
      neuralCutoutUrl: keepRecognition ? s.neuralCutoutUrl : null,
      neuralDepthUrl: null,
    }));
  }, []);

  const computeSubjectCropRect = useCallback((rec: ImageRecognitionResult): CropRect => {
    const [ymin, xmin, ymax, xmax] = rec.subjectBbox ?? [0, 0, 1000, 1000];
    const pad = 0.08;
    const left = Math.max(0, Math.min(0.84, xmin / 1000 - pad));
    const top = Math.max(0, Math.min(0.84, ymin / 1000 - pad));
    const right = Math.max(left + 0.14, Math.min(1, xmax / 1000 + pad));
    const bottom = Math.max(top + 0.14, Math.min(1, ymax / 1000 + pad));
    return { left, top, right, bottom };
  }, []);

  const analyzeUploadedImage = useCallback(async (dataUrl: string) => {
    setIsAnalyzingImage(true);
    setAnalyzeError(null);
    try {
      const payloadUrl = dataUrl.startsWith('data:') ? dataUrl : await urlToDataUrl(dataUrl);
      const res = await fetch('/api/analyze-image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataUrl: payloadUrl }),
      });
      const data = await safeJsonResponse<{ recognition?: ImageRecognitionResult; error?: string }>(res);
      let rec: ImageRecognitionResult;

      if (!data) {
        // Static / Browser mode: run CLIP + instance detection directly in browser
        rec = await runBrowserClipRecognition(payloadUrl);
      } else if (!res.ok || !data.recognition) {
        throw new Error(String(data.error || `Recognition failed (${res.status})`));
      } else {
        rec = data.recognition;
      }

      setRecognition(rec);
      setSubjectType(rec.category);
      setPrompt(rec.subjectName);
      setImgSettings((s) => ({ ...s, maskMode: 'ai_foreground', aiRecognition: rec }));

      // Automatically segment individual person cutouts when 2+ people are detected
      const subjects = (rec.detectedSubjects ?? []).filter((s) => s && s.name);
      if (rec.category === 'group' || subjects.length >= 2) {
        setGenMode('group');
        setSplitSubjectsWithAi(true);
        let cutoutSource = (imgSettings.bgRemoved && cutoutPreview) || imgSettings.neuralCutoutUrl;
        if (!cutoutSource) {
          const rmbg = await runNeuralRemoveBgRequest(payloadUrl);
          if (rmbg?.cutoutDataUrl) {
            cutoutSource = rmbg.cutoutDataUrl;
            setImgSettings((s) => ({
              ...s,
              bgRemoved: true,
              maskMode: 'ai_foreground',
              neuralCutoutUrl: rmbg.cutoutDataUrl,
            }));
          }
        }
        const isolated = await isolateBrowserSubjects(cutoutSource || payloadUrl, subjects);
        if (isolated.length >= 2) {
          setVerifiedPersonCutouts(isolated);
        }
      } else {
        setGenMode((prev) => (prev === 'text' ? 'single' : prev));
      }
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : 'Could not analyze image.');
    } finally {
      setIsAnalyzingImage(false);
    }
  }, []);

  const runNeuralRemoveBgRequest = useCallback(
    async (sourceUrl: string): Promise<{ cutoutDataUrl: string; autoCropRect: CropRect } | null> => {
      setIsRemovingBg(true);
      setAnalyzeError(null);
      try {
        const payloadUrl = sourceUrl.startsWith('data:') ? sourceUrl : await urlToDataUrl(sourceUrl);
        const res = await fetch('/api/remove-bg', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dataUrl: payloadUrl }),
        });
        const data = await safeJsonResponse<{ cutoutDataUrl?: string; autoCropRect?: CropRect; error?: string }>(res);
        if (!data) {
          // Static GitHub Pages mode: run REAL neural briaai/RMBG-1.4 directly inside the browser!
          const browserCut = await runBrowserRmbg(payloadUrl);
          setNeuralAutoCropRect(browserCut.autoCropRect);
          return { cutoutDataUrl: browserCut.cutoutDataUrl, autoCropRect: browserCut.autoCropRect };
        }
        if (!res.ok || !data.cutoutDataUrl) {
          throw new Error(String(data.error || `Background removal failed (${res.status})`));
        }
        const rect = (data.autoCropRect as CropRect) || { left: 0, top: 0, right: 1, bottom: 1 };
        setNeuralAutoCropRect(rect);
        return { cutoutDataUrl: String(data.cutoutDataUrl), autoCropRect: rect };
      } catch (err) {
        setAnalyzeError(
          err instanceof Error ? err.message : 'Neural background removal failed, using fallback.',
        );
        return null;
      } finally {
        setIsRemovingBg(false);
      }
    },
    [],
  );

  const handleNeuralRemoveBackground = useCallback(async () => {
    if (!frontImage || isRemovingBg) return;
    if (imgSettings.bgRemoved) {
      setImgSettings((s) => ({ ...s, bgRemoved: false }));
      return;
    }
    const isFullCrop = (r?: CropRect) =>
      !r || (r.left <= 0.005 && r.top <= 0.005 && r.right >= 0.995 && r.bottom >= 0.995);
    if (imgSettings.neuralCutoutUrl) {
      setImgSettings((s) => ({
        ...s,
        bgRemoved: true,
        maskMode: 'ai_foreground',
        ...(neuralAutoCropRect && isFullCrop(s.cropRect)
          ? { cropRect: neuralAutoCropRect, cropZoom: 1.0 }
          : {}),
      }));
      return;
    }
    const result = await runNeuralRemoveBgRequest(frontImage);
    if (result) {
      setImgSettings((s) => ({
        ...s,
        bgRemoved: true,
        maskMode: 'ai_foreground',
        neuralCutoutUrl: result.cutoutDataUrl,
        neuralDepthUrl: null,
        ...(result.autoCropRect && isFullCrop(s.cropRect)
          ? { cropRect: result.autoCropRect, cropZoom: 1.0 }
          : {}),
      }));
      setTurnaround((prev) => ({
        ...prev,
        front: { ...prev.front, cutoutUrl: result.cutoutDataUrl, status: 'ready', error: null },
      }));
      setVerifiedPersonCutouts(null);
      setSavedPersonMap(null);
    } else {
      setImgSettings((s) => ({
        ...s,
        bgRemoved: true,
        maskMode: s.aiRecognition ? 'ai_foreground' : 'auto_flood',
      }));
    }
  }, [frontImage, isRemovingBg, imgSettings.bgRemoved, imgSettings.neuralCutoutUrl, neuralAutoCropRect, runNeuralRemoveBgRequest]);

  const handleApplyAutoCrop = useCallback(async () => {
    if (!frontImage || isRemovingBg) return;
    if (neuralAutoCropRect) {
      setImgSettings((s) => ({ ...s, cropRect: neuralAutoCropRect, cropZoom: 1.0 }));
      return;
    }
    const result = await runNeuralRemoveBgRequest(frontImage);
    if (result) {
      setImgSettings((s) => ({
        ...s,
        neuralCutoutUrl: s.neuralCutoutUrl ?? result.cutoutDataUrl,
        cropRect: result.autoCropRect,
        cropZoom: 1.0,
      }));
      return;
    }
    if (recognition) {
      const nextCrop = computeSubjectCropRect(recognition);
      setImgSettings((s) => ({ ...s, cropRect: nextCrop, cropZoom: 1.0 }));
    }
  }, [frontImage, isRemovingBg, neuralAutoCropRect, recognition, computeSubjectCropRect, runNeuralRemoveBgRequest]);

  const handleOneClickPrepAndUnlock = useCallback(async () => {
    if (!frontImage || isRemovingBg) return;
    if (imgSettings.neuralCutoutUrl && neuralAutoCropRect) {
      setImgSettings((s) => ({
        ...s,
        bgRemoved: true,
        maskMode: 'ai_foreground',
        cropRect: neuralAutoCropRect,
        cropZoom: 1.0,
      }));
      setImagePrepConfirmed(true);
      setGenError(null);
      return;
    }
    const result = await runNeuralRemoveBgRequest(frontImage);
    if (result) {
      setImgSettings((s) => ({
        ...s,
        bgRemoved: true,
        maskMode: 'ai_foreground',
        neuralCutoutUrl: result.cutoutDataUrl,
        neuralDepthUrl: null,
        cropRect: result.autoCropRect,
        cropZoom: 1.0,
      }));
    } else {
      const fallbackCrop = recognition ? computeSubjectCropRect(recognition) : imgSettings.cropRect;
      setImgSettings((s) => ({
        ...s,
        bgRemoved: true,
        maskMode: s.aiRecognition ? 'ai_foreground' : 'auto_flood',
        cropRect: fallbackCrop,
        cropZoom: 1.0,
      }));
    }
    setImagePrepConfirmed(true);
    setGenError(null);
  }, [
    frontImage,
    isRemovingBg,
    imgSettings.neuralCutoutUrl,
    imgSettings.cropRect,
    neuralAutoCropRect,
    recognition,
    computeSubjectCropRect,
    runNeuralRemoveBgRequest,
  ]);

  const handleConfirmImagePrep = useCallback(() => {
    setImagePrepConfirmed(true);
    setGenError(null);
    setActiveTool('model');
  }, []);

  const startUploadedPhotoWorkflow = useCallback(
    (dataUrl: string) => {
      setFrontImage(dataUrl);
      setEditedFrontImage(dataUrl);
      setHasCustomPhoto(true);
      setCustomModelGenerated(false);
      setImagePrepConfirmed(true);
      setRecognition(null);
      setNeuralAutoCropRect(null);
      setAnalyzeError(null);
      setActivePreviewAngle('front');
      setTurnaround({
        front: {
          rawUrl: dataUrl,
          cutoutUrl: null,
          depthUrl: null,
          status: 'ready',
          source: 'uploaded',
          error: null,
        },
        back: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'ai_synthesized', error: null },
        left: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'ai_synthesized', error: null },
        right: { rawUrl: null, cutoutUrl: null, depthUrl: null, status: 'idle', source: 'ai_synthesized', error: null },
      });
      setGenMode((prev) => (prev === 'text' ? 'single' : prev));
      setPartOverrides({});
      setSelectedPartId(null);
      setSoloPartId(null);
      setExplodeAmount(0);
      setGenError(null);
      setImgSettings((s) => ({
        ...s,
        maskMode: 'ai_foreground',
        bgRemoved: false,
        rotationDeg: 0,
        flipH: false,
        brightness: 100,
        contrast: 100,
        saturation: 100,
        cropZoom: 1.0,
        cropRect: { left: 0, top: 0, right: 1, bottom: 1 },
        invertMask: false,
        aiRecognition: null,
        neuralCutoutUrl: null,
        neuralDepthUrl: null,
      }));
      setActiveTool('model');
      setDrawerOpen(true);
      setVerifiedPersonCutouts(null);
      setSavedPersonMap(null);
      setSplitSubjectsWithAi(false);
      setSynthNotice(
        'Photo loaded. Step 1: Click Remove BG & Crop Subject -> Step 2: Check people (if 2+ people) -> Step 3: Synthesize 4 Views -> Step 4: Generate 3D Model.',
      );
    },
    [],
  );

  const synthesizeTurnaroundAngles = useCallback(
    async (
      angles: Array<'back' | 'left' | 'right'>,
      overrideFrontDataUrl?: string,
    ): Promise<Partial<Record<'back' | 'left' | 'right', string>>> => {
      const sourceRaw = frontImage;
      if (!overrideFrontDataUrl && !sourceRaw) return {};

      setIsSynthesizingViews(true);
      setTurnaround((prev) => {
        const next = { ...prev };
        for (const a of angles) {
          next[a] = { ...next[a], status: 'generating', error: null };
        }
        return next;
      });

      try {
        let frontForSynth = overrideFrontDataUrl;
        if (!frontForSynth && sourceRaw) {
          let activeSet = { ...imgSettings };
          if (!activeSet.neuralCutoutUrl && (activeSet.bgRemoved || recognition?.hasBusyBackground)) {
            const rmbg = await runNeuralRemoveBgRequest(sourceRaw);
            if (rmbg) {
              activeSet = {
                ...activeSet,
                bgRemoved: true,
                maskMode: 'ai_foreground',
                neuralCutoutUrl: rmbg.cutoutDataUrl,
                cropRect:
                  activeSet.cropRect.left === 0 &&
                  activeSet.cropRect.top === 0 &&
                  activeSet.cropRect.right === 1 &&
                  activeSet.cropRect.bottom === 1
                    ? rmbg.autoCropRect
                    : activeSet.cropRect,
              };
              setImgSettings(activeSet);
            }
          }
          const prep = await generatePreparedImageSet(sourceRaw, activeSet, 1024);
          // ALWAYS pass the transparent RGBA cutout (never solid white preparedFor3DUrl) so silhouettes stay spotless!
          frontForSynth = prep.cutoutUrl || prep.preparedFor3DUrl;
        }

        // Priority #0: Connected Colab Pro GPU Worker (Qwen-Image-Edit on L4/A100, $0 API cost!)
        if (getBrowserWorkerUrl() && frontForSynth) {
          try {
            const qw = await runBrowserWorkerSynthesizeViews({
              frontDataUrl: frontForSynth,
              angles,
              recognition,
              prompt,
              seed,
              preIsolatedSubjects: verifiedPersonCutouts ?? undefined,
            });
            const resolved: Partial<Record<'back' | 'left' | 'right', string>> = {};
            setSynthNotice(
              `Synthesized 360° turnaround views using ${qw.modelUsed}! Click Generate 3D Model to sculpt your full PBR .GLB.`,
            );
            setTurnaround((prev) => {
              const next = { ...prev };
              for (const a of angles) {
                const imgUrl = qw.views[a] || frontForSynth;
                resolved[a] = imgUrl;
                next[a] = {
                  rawUrl: imgUrl,
                  cutoutUrl: imgUrl,
                  depthUrl: null,
                  status: 'ready',
                  source: 'ai_synthesized',
                  modelUsed: qw.modelUsed,
                  error: null,
                };
              }
              return next;
            });
            return resolved;
          } catch {
            // Fall through to /api/synthesize-views or MV-Adapter SDXL if worker is on 15GB T4 or offline
          }
        }

        const res = await fetch('/api/synthesize-views', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            frontDataUrl: frontForSynth,
            angles,
            recognition,
            qualityTier,
            prompt,
          }),
        });

        const data = await safeJsonResponse<{
          views?: Record<
            string,
            {
              rawDataUrl?: string;
              cutoutDataUrl?: string;
              source?: 'ai_synthesized' | 'local_estimated';
              modelUsed?: string;
              error?: string;
            }
          >;
          fallbackNotice?: string;
          error?: string;
        }>(res);

        if (!data && frontForSynth) {
          // Static GitHub Pages mode: Priority #1 = VAST-AI/MV-Adapter-I2MV-SDXL (768px Tripo3D SDXL multi-view),
          // Priority #2 = Zero123++ (InstantMesh), Priority #3 = clean local transparent-cutout profiles!
          const resolved: Partial<Record<'back' | 'left' | 'right', string>> = {};
          try {
            const mv = await runBrowserMvAdapterMultiView(
              frontForSynth,
              angles,
              recognition,
              prompt,
              seed,
              verifiedPersonCutouts ?? undefined,
            );
            setSynthNotice(
              'Synthesized 768px HD 360° AI turnaround views using VAST-AI MV-Adapter SDXL (Free GPU). Click Generate 3D Model to sculpt your full PBR .GLB!',
            );
            setTurnaround((prev) => {
              const next = { ...prev };
              for (const a of angles) {
                const imgUrl = mv.views[a] || frontForSynth;
                resolved[a] = imgUrl;
                next[a] = {
                  rawUrl: imgUrl,
                  cutoutUrl: imgUrl,
                  depthUrl: null,
                  status: 'ready',
                  source: 'ai_synthesized',
                  modelUsed: mv.modelUsed,
                  error: null,
                };
              }
              return next;
            });
            return resolved;
          } catch {
            try {
              const z123 = await runBrowserZero123MultiView(frontForSynth, angles, seed);
              setSynthNotice(
                'Synthesized 360° AI turnaround views using Zero123++ (Free GPU fallback). Click Generate 3D Model to sculpt your full PBR .GLB!',
              );
              setTurnaround((prev) => {
                const next = { ...prev };
                for (const a of angles) {
                  const imgUrl = z123.views[a] || frontForSynth;
                  resolved[a] = imgUrl;
                  next[a] = {
                    rawUrl: imgUrl,
                    cutoutUrl: imgUrl,
                    depthUrl: null,
                    status: 'ready',
                    source: 'ai_synthesized',
                    modelUsed: z123.modelUsed,
                    error: null,
                  };
                }
                return next;
              });
              return resolved;
            } catch {
              setSynthNotice(
                'Free HF ZeroGPU multi-view quota is currently exhausted — connect your Colab Pro GPU worker in Settings (Qwen-Image-Edit) or retry after ZeroGPU resets.',
              );
              setTurnaround((prev) => {
                const next = { ...prev };
                for (const a of angles) {
                  next[a] = {
                    ...next[a],
                    status: 'error',
                    error: 'Free HF ZeroGPU quota exhausted. Connect Colab Pro GPU in Settings or retry shortly.',
                  };
                }
                return next;
              });
              return resolved;
            }
          }
        }

        setSynthNotice(data?.fallbackNotice ? String(data.fallbackNotice) : null);
        const returnedViews = data?.views ?? {};

        const resolvedCutouts: Partial<Record<'back' | 'left' | 'right', string>> = {};

        setTurnaround((prev) => {
          const next = { ...prev };
          for (const a of angles) {
            const item = returnedViews[a];
            if (item?.cutoutDataUrl) {
              resolvedCutouts[a] = item.cutoutDataUrl;
              next[a] = {
                rawUrl: item.rawDataUrl ?? item.cutoutDataUrl,
                cutoutUrl: item.cutoutDataUrl,
                depthUrl: null,
                status: 'ready',
                source: item.source === 'local_estimated' ? 'local_estimated' : 'ai_synthesized',
                modelUsed: item.modelUsed ?? null,
                error: null,
              };
            } else {
              next[a] = {
                ...next[a],
                status: 'error',
                error: item?.error || data?.error || `Failed to synthesize ${a} view.`,
              };
            }
          }
          return next;
        });

        return resolvedCutouts;
      } catch (err) {
        const msg = err instanceof Error ? err.message : '4-view synthesis failed.';
        setTurnaround((prev) => {
          const next = { ...prev };
          for (const a of angles) {
            next[a] = { ...next[a], status: 'error', error: msg };
          }
          return next;
        });
        return {};
      } finally {
        setIsSynthesizingViews(false);
      }
    },
    [
      frontImage,
      imgSettings,
      recognition,
      qualityTier,
      prompt,
      seed,
      verifiedPersonCutouts,
      runNeuralRemoveBgRequest,
    ],
  );

  const handleAngleOverrideUpload = async (
    e: ChangeEvent<HTMLInputElement>,
    angle: 'back' | 'left' | 'right',
  ) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const dataUrl = await fileToResizedDataUrl(file, 1024);
      if (angle === 'back') setBackImage(dataUrl);
      if (angle === 'left') setLeftImage(dataUrl);
      if (angle === 'right') setRightImage(dataUrl);

      setTurnaround((prev) => ({
        ...prev,
        [angle]: {
          rawUrl: dataUrl,
          cutoutUrl: dataUrl,
          depthUrl: null,
          status: 'generating',
          source: 'uploaded',
          error: null,
        },
      }));

      // Automatically clean background on uploaded extra angle
      try {
        const res = await fetch('/api/remove-bg', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dataUrl }),
        });
        const d = await res.json();
        const cleanUrl = res.ok && d.cutoutDataUrl ? String(d.cutoutDataUrl) : dataUrl;
        setTurnaround((prev) => ({
          ...prev,
          [angle]: {
            rawUrl: dataUrl,
            cutoutUrl: cleanUrl,
            depthUrl: null,
            status: 'ready',
            source: 'uploaded',
            error: null,
          },
        }));
      } catch {
        setTurnaround((prev) => ({
          ...prev,
          [angle]: {
            rawUrl: dataUrl,
            cutoutUrl: dataUrl,
            depthUrl: null,
            status: 'ready',
            source: 'uploaded',
            error: null,
          },
        }));
      }
      setActivePreviewAngle(angle);
    } catch (err) {
      setGenError(err instanceof Error ? err.message : 'Failed to load angle image.');
    }
  };

  const handleGlbImport = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const blobUrl = URL.createObjectURL(file);
    const cleanTitle = file.name.replace(/\.(glb|gltf)$/i, '') || 'Imported 3D Model';
    const glbBp: Blueprint3D = {
      id: `glb_${Date.now()}`,
      title: cleanTitle,
      category: 'object',
      summary: `Imported native 3D glTF/GLB asset (${(file.size / 1024 / 1024).toFixed(2)} MB).`,
      symmetry: 'none',
      boundingDimensionsMm: { width: 150, height: 150, depth: 150 },
      depthProfile: { frontBulge: 1, thicknessRatio: 0.6, silhouetteSharpness: 0.9, smoothness: 0.5 },
      parts: [],
      glbUrl: blobUrl,
      engineUsed: 'tripo_cloud',
    };
    setHasCustomPhoto(false);
    setHasLoadedModel(true);
    setCustomModelGenerated(true);
    setGenError(null);
    setSessionAssets((prev) => [
      {
        id: glbBp.id,
        title: glbBp.title,
        triangles: 50000,
        blueprint: glbBp,
      },
      ...prev.filter((a) => a.id !== glbBp.id),
    ]);
    pushBlueprint(glbBp);
  };

  const handleFileUpload = async (
    e: ChangeEvent<HTMLInputElement>,
    slot: 'front' | 'back' | 'left' | 'right',
  ) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const dataUrl = await fileToResizedDataUrl(file, 1024);
      if (slot === 'front') {
        startUploadedPhotoWorkflow(dataUrl);
      } else {
        if (slot === 'back') setBackImage(dataUrl);
        if (slot === 'left') setLeftImage(dataUrl);
        if (slot === 'right') setRightImage(dataUrl);
        setTurnaround((prev) => ({
          ...prev,
          [slot]: {
            rawUrl: dataUrl,
            cutoutUrl: dataUrl,
            depthUrl: null,
            status: 'ready',
            source: 'uploaded',
            error: null,
          },
        }));
      }
      setGenError(null);
    } catch (err) {
      setGenError(err instanceof Error ? err.message : 'Failed to load image.');
    }
  };

  const handleDropFront = async (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    try {
      const dataUrl = await fileToResizedDataUrl(file, 1024);
      startUploadedPhotoWorkflow(dataUrl);
    } catch (err) {
      setGenError(err instanceof Error ? err.message : 'Failed to load dropped image.');
    }
  };

  const hasCloudProviderReady = Boolean(
    capabilities?.cloudProviders.kaggle || capabilities?.cloudProviders.hf,
  );

  const runGeneration = async (
    overrideImageUrl?: string,
    overridePrompt?: string,
    overrideEngine?: GenerationEngine,
  ) => {
    const targetImg = overrideImageUrl ?? editedFrontImage ?? frontImage;
    const rawFront = overrideImageUrl ?? frontImage;
    const targetPrompt = overridePrompt ?? prompt;
    const activeEngine = overrideEngine ?? engine;

    if (genMode !== 'text' && !targetImg) {
      setGenError('Upload a reference photo or switch to Text-to-3D mode.');
      return;
    }
    if (genMode === 'text' && !targetPrompt.trim()) {
      setGenError('Enter a text description of the 3D object to generate.');
      return;
    }

    const tStart = performance.now();
    setGenError(null);
    setIsGenerating(true);
    setElapsedSec(0);
    setGenProgress(8);
    setGenStage('Preparing clean background-free subject...');

    const isExplicitCloud =
      activeEngine === 'tripo_cloud' ||
      activeEngine === 'fal_cloud' ||
      activeEngine === 'kaggle_cloud' ||
      activeEngine === 'hf_cloud';
    const shouldUseCloud =
      genMode !== 'text' &&
      Boolean(rawFront) &&
      (isExplicitCloud || (activeEngine === 'auto' && hasCloudProviderReady));

    // Collect any already-synthesized or user-uploaded turnaround views up front
    const sharedViews: Partial<Record<'back' | 'left' | 'right', string>> = {
      back: turnaround.back.status === 'ready' ? turnaround.back.cutoutUrl ?? undefined : backImage ?? undefined,
      left: turnaround.left.status === 'ready' ? turnaround.left.cutoutUrl ?? undefined : leftImage ?? undefined,
      right: turnaround.right.status === 'ready' ? turnaround.right.cutoutUrl ?? undefined : rightImage ?? undefined,
    };

    // PATH A: Cloud GPU Native 3D .GLB Generation (Kaggle Free T4x2 + Hugging Face GPU + Tripo / Fal)
    if (shouldUseCloud && rawFront) {
      try {
        let activeSettings = { ...imgSettings };
        let activeRec = recognition;

        // 0. Pre-flight check BEFORE spending any Gemini credits or time:
        // If we rely solely on Free HF ZeroGPU (no Kaggle/Tripo/Fal) and its shared quota is cooling down, abort cleanly in 0.1s!
        try {
          const capRes = await fetch('/api/capabilities');
          const capJson = capRes.ok
            ? await safeJsonResponse<{
                cloudProviders?: { tripo?: boolean; fal?: boolean; kaggle?: boolean; hf?: boolean };
                hfZeroGpuCooldownSec?: number;
              }>(capRes)
            : null;
          if (capJson) {
            const hasDedicated3D = Boolean(
              capJson.cloudProviders?.tripo ||
                capJson.cloudProviders?.fal ||
                capJson.cloudProviders?.kaggle,
            );
            if (!hasDedicated3D && (capJson.hfZeroGpuCooldownSec ?? 0) > 0) {
              throw new Error('__FALLBACK_LOCAL__');
            }
          }
        } catch (capErr) {
          if (capErr instanceof Error && capErr.message === '__FALLBACK_LOCAL__') {
            throw capErr;
          }
        }

        // Only call Gemini Vision if the user explicitly enabled optional AI Multi-Subject Splitting
        if (splitSubjectsWithAi && !activeRec && !overrideImageUrl) {
          setGenProgress(10);
          setGenStage('Analyzing room layout & counting people/subjects...');
          try {
            const anRes = await fetch('/api/analyze-image', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ dataUrl: rawFront }),
            });
            const anJson = await anRes.json();
            if (anRes.ok && anJson.recognition) {
              activeRec = anJson.recognition as ImageRecognitionResult;
              setRecognition(activeRec);
            }
          } catch {
            // Continue with zero-cost direct 3D generation
          }
        }

        if (!activeSettings.neuralCutoutUrl && !overrideImageUrl) {
          setGenProgress(15);
          setGenStage('Running local RMBG-1.4 clean foreground cutout...');
          const rmbg = await runNeuralRemoveBgRequest(rawFront);
          if (rmbg) {
            activeSettings = { ...activeSettings, bgRemoved: true, neuralCutoutUrl: rmbg.cutoutDataUrl };
            setImgSettings(activeSettings);
          }
        }
        const prep = await generatePreparedImageSet(rawFront, activeSettings, 1024);

        const cloudProvider =
          activeEngine === 'tripo_cloud'
            ? 'tripo'
            : activeEngine === 'fal_cloud'
              ? 'fal'
              : activeEngine === 'kaggle_cloud'
                ? 'kaggle'
                : activeEngine === 'hf_cloud'
                  ? 'hf'
                  : 'auto';

        const runSingleCloudGlbJob = async (
          payload: {
            frontDataUrl: string;
            backDataUrl?: string;
            leftDataUrl?: string;
            rightDataUrl?: string;
            promptText: string;
          },
          progressBase: number,
          progressSpan: number,
          stagePrefix: string,
        ): Promise<{ glbProxyUrl: string; providerLabel: string }> => {
          // Priority #0 (Static / GitHub Pages only): Tripo3D v3.1 browser client
          // On localhost (server.ts), let /api/cloud-3d/start handle TRIPO_API_KEY server-side with zero CORS!
          if (
            !capabilities?.cloudProviders?.tripo &&
            getBrowserTripoKey() &&
            (cloudProvider === 'tripo' || cloudProvider === 'auto')
          ) {
            const tripoRes = await runBrowserTripo3D({
              frontDataUrl: payload.frontDataUrl,
              backDataUrl: payload.backDataUrl,
              leftDataUrl: payload.leftDataUrl,
              rightDataUrl: payload.rightDataUrl,
              onProgress: (pct, stage) => {
                setGenProgress(Math.min(96, Math.round(progressBase + (pct / 100) * progressSpan)));
                setGenStage(`${stagePrefix}${stage}`);
              },
            });
            return { glbProxyUrl: tripoRes.glbBlobUrl, providerLabel: tripoRes.providerLabel };
          }

          // If the user configured a Google Colab / Kaggle GPU worker URL in browser storage, use it directly
          // (works on both GitHub Pages and localhost without shared ZeroGPU quota limits!)
          if (
            !capabilities?.cloudProviders?.tripo &&
            getBrowserWorkerUrl() &&
            (cloudProvider === 'kaggle' || cloudProvider === 'auto')
          ) {
            const workerRes = await runBrowserWorker3D({
              frontDataUrl: payload.frontDataUrl,
              backDataUrl: payload.backDataUrl,
              leftDataUrl: payload.leftDataUrl,
              rightDataUrl: payload.rightDataUrl,
              qualityTier,
              seed,
              onProgress: (pct, stage) => {
                setGenProgress(Math.min(96, Math.round(progressBase + (pct / 100) * progressSpan)));
                setGenStage(`${stagePrefix}${stage}`);
              },
            });
            return { glbProxyUrl: workerRes.glbBlobUrl, providerLabel: workerRes.providerLabel };
          }

          const startRes = await fetch('/api/cloud-3d/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              provider: cloudProvider,
              frontDataUrl: payload.frontDataUrl,
              backDataUrl: payload.backDataUrl,
              leftDataUrl: payload.leftDataUrl,
              rightDataUrl: payload.rightDataUrl,
              prompt: payload.promptText,
              qualityTier,
              seed,
            }),
          });
          const startJson = await safeJsonResponse<Record<string, any>>(startRes);
          if (!startJson) {
            // Static GitHub Pages mode: call CORS-enabled free Hugging Face GPU Spaces (TRELLIS -> TripoSG -> Hunyuan3D-2.1) directly!
            const directRes = await runBrowserFreeHf3D({
              frontDataUrl: payload.frontDataUrl,
              backDataUrl: payload.backDataUrl,
              leftDataUrl: payload.leftDataUrl,
              rightDataUrl: payload.rightDataUrl,
              qualityTier,
              seed,
              onProgress: (pct, stage) => {
                setGenProgress(Math.min(96, Math.round(progressBase + (pct / 100) * progressSpan)));
                setGenStage(`${stagePrefix}${stage}`);
              },
            });
            return { glbProxyUrl: directRes.glbBlobUrl, providerLabel: directRes.providerLabel };
          }
          if (startJson.status === 'fallback_local') {
            throw new Error('__FALLBACK_LOCAL__');
          }
          if (!startRes.ok || !startJson.jobId) {
            throw new Error(String(startJson.error || `Cloud GPU job failed (${startRes.status})`));
          }

          const jobId = String(startJson.jobId);
          let providerLabel = String(startJson.modelLabel || startJson.provider || cloudProvider);

          for (let poll = 0; poll < 90; poll++) {
            await new Promise((r) => setTimeout(r, 2000));
            const stRes = await fetch(`/api/cloud-3d/status/${jobId}`);
            const stJson = await stRes.json();
            if (!stRes.ok) {
              throw new Error(String(stJson.error || 'Cloud GPU status error.'));
            }
            if (stJson.status === 'fallback_local') {
              throw new Error('__FALLBACK_LOCAL__');
            }
            if (stJson.modelLabel) providerLabel = String(stJson.modelLabel);
            const jobPct = Math.max(0, Math.min(100, Number(stJson.progress || 25 + poll * 2)));
            setGenProgress(Math.min(96, Math.round(progressBase + (jobPct / 100) * progressSpan)));
            setGenStage(`${stagePrefix}${providerLabel} building 3D mesh & textures...`);
            if (stJson.status === 'succeeded' && stJson.glbProxyUrl) {
              return { glbProxyUrl: String(stJson.glbProxyUrl), providerLabel };
            }
            if (stJson.status === 'failed') {
              throw new Error(String(stJson.error || `${providerLabel} generation failed.`));
            }
          }
          throw new Error('Cloud GPU generation timed out.');
        };

        // 2. OPTIONAL MULTI-PERSON SEPARATION (via Check People manual map or Split Multi-Subject AI):
        const detectedSubjects =
          verifiedPersonCutouts && verifiedPersonCutouts.length >= 2
            ? verifiedPersonCutouts.map((v) => v.subj)
            : splitSubjectsWithAi
              ? (activeRec?.detectedSubjects ?? []).filter((s) => s && s.name).slice(0, 3)
              : [];
        if (detectedSubjects.length >= 2) {
          setGenProgress(20);
          setGenStage(
            `Detected ${detectedSubjects.length} separate people — isolating each character cleanly...`,
          );

          let validIsolated: Array<{ subj: (typeof detectedSubjects)[number]; cutoutUrl: string }> =
            verifiedPersonCutouts && verifiedPersonCutouts.length >= 2 ? verifiedPersonCutouts : [];

          if (validIsolated.length < 2) {
            const isolatedList = await Promise.all(
              detectedSubjects.map(async (subj) => {
                try {
                  const isoRes = await fetch('/api/isolate-subject', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                      frontDataUrl: prep.cutoutUrl || prep.preparedFor3DUrl,
                      subject: subj,
                      otherSubjects: detectedSubjects.filter((o) => o.id !== subj.id),
                      qualityTier,
                    }),
                  });
                  const isoJson = await safeJsonResponse<{ cutoutDataUrl?: string }>(isoRes);
                  if (isoRes.ok && isoJson?.cutoutDataUrl) {
                    return { subj, cutoutUrl: String(isoJson.cutoutDataUrl) };
                  }
                } catch (isoErr) {
                  console.warn(`[Isolate] ${subj.name} skipped:`, isoErr);
                }
                return null;
              }),
            );

            validIsolated = isolatedList.filter(
              (x): x is { subj: (typeof detectedSubjects)[number]; cutoutUrl: string } => Boolean(x),
            );
          }

          // Browser fallback if server endpoint is unavailable or returned fewer than 2 cutouts
          if (validIsolated.length < 2) {
            validIsolated = await isolateBrowserSubjects(
              prep.cutoutUrl || prep.preparedFor3DUrl,
              detectedSubjects,
            );
          }

          if (validIsolated.length >= 2) {
            setVerifiedPersonCutouts(validIsolated);
            const sceneSubjects: SceneSubjectAsset[] = [];
            let lastLabel = 'TripoSG + PBR';
            const perSpan = Math.floor(68 / validIsolated.length);

            for (let idx = 0; idx < validIsolated.length; idx++) {
              const item = validIsolated[idx];
              const basePct = 26 + idx * perSpan;
              setGenProgress(basePct);
              setGenStage(
                `[${idx + 1}/${validIsolated.length}] Synthesizing 3D viewpoints & mesh for ${item.subj.name}...`,
              );

              // Synthesize clean individual Back view for this standalone person (zero left/right swap!)
              let charBack: string | undefined;
              try {
                const bvRes = await fetch('/api/synthesize-views', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({
                    frontDataUrl: item.cutoutUrl,
                    angles: ['back'],
                    prompt: item.subj.name,
                    qualityTier,
                    recognition: {
                      subjectName: item.subj.name,
                      subjectClass: 'Single Character',
                      anatomyAndStructure: [
                        item.subj.role,
                        item.subj.bodyBuild ? `Body structure: ${item.subj.bodyBuild}` : '',
                        item.subj.hairDescription ? `Hair: ${item.subj.hairDescription}` : '',
                      ]
                        .filter(Boolean)
                        .join('. '),
                      backViewDescription: `Exact 180-degree rear view of ${item.subj.name} preserving exact physique (${item.subj.bodyBuild || 'exact proportions from image'}), exact hair (${item.subj.hairDescription || 'matching front view hair'}), and outfit back.`,
                      detectedSubjects: [item.subj],
                    },
                  }),
                });
                const bvJson = await bvRes.json();
                if (bvRes.ok && bvJson?.views?.back?.cutoutDataUrl) {
                  charBack = String(bvJson.views.back.cutoutDataUrl);
                }
              } catch {
                // Proceed with front cutout even if back synth fails
              }

              const { glbProxyUrl, providerLabel } = await runSingleCloudGlbJob(
                {
                  frontDataUrl: item.cutoutUrl,
                  backDataUrl: charBack,
                  promptText: `${item.subj.name}: ${item.subj.role}`,
                },
                basePct + 4,
                perSpan - 4,
                `[${idx + 1}/${validIsolated.length} ${item.subj.name}] `,
              );
              lastLabel = providerLabel;

              sceneSubjects.push({
                id: item.subj.id || `subj_${idx + 1}`,
                name: item.subj.name,
                role: item.subj.role,
                glbUrl: glbProxyUrl,
                cutoutUrl: item.cutoutUrl,
                turnaroundViews: {
                  frontCutoutUrl: item.cutoutUrl,
                  backCutoutUrl: charBack ?? null,
                },
                xOffset: item.subj.xOffset,
                zOffset: item.subj.zOffset,
                relativeScale: item.subj.relativeScale,
                depthLayer: item.subj.depthLayer,
              });
            }

            const sceneBp: Blueprint3D = {
              id: `cloud3d_scene_${Date.now()}`,
              title: activeRec?.subjectName || targetPrompt.trim() || `${sceneSubjects.length}-Character 3D Scene`,
              category: 'group',
              summary: `${sceneSubjects.length} separate 3D characters generated independently by ${lastLabel} & assembled in 3D room space.`,
              symmetry: 'none',
              boundingDimensionsMm: { width: 175, height: 185, depth: 120 },
              depthProfile: { frontBulge: 1, thicknessRatio: 0.72, silhouetteSharpness: 0.94, smoothness: 0.5 },
              parts: [],
              sourceImageUrl: rawFront,
              sceneSubjects,
              turnaroundViews: {
                frontCutoutUrl: prep.cutoutUrl || prep.preparedFor3DUrl,
                backCutoutUrl: sharedViews.back ?? null,
                leftCutoutUrl: sharedViews.left ?? null,
                rightCutoutUrl: sharedViews.right ?? null,
              },
              qualityTier,
              engineUsed: activeEngine,
              generationMs: Math.round(performance.now() - tStart),
            };

            setGenProgress(100);
            setGenStage('Complete');
            setHasLoadedModel(true);
            setCustomModelGenerated(true);
            setHasCustomPhoto(false);
            setSessionAssets((prev) => [
              {
                id: sceneBp.id,
                title: sceneBp.title,
                thumbUrl: prep.cutoutUrl ?? cutoutPreview ?? editedFrontImage ?? rawFront,
                triangles: sceneSubjects.length * 120000,
                blueprint: sceneBp,
              },
              ...prev.filter((a) => a.id !== sceneBp.id),
            ]);
            pushBlueprint(sceneBp);
            setIsGenerating(false);
            return;
          }
        }

        // 3. DIRECT ZERO-COST 3D DIFFUSION (TRELLIS Native PBR / TripoSG + PBR / Hunyuan3D-2.1):
        // Sends the clean local RMBG-1.4 cutout (+ any views already uploaded/synthesized) straight to GPU — $0 Gemini cost!
        setGenProgress(24);
        const { glbProxyUrl, providerLabel } = await runSingleCloudGlbJob(
          {
            frontDataUrl: prep.cutoutUrl || prep.preparedFor3DUrl,
            backDataUrl: sharedViews.back ?? undefined,
            leftDataUrl: sharedViews.left ?? undefined,
            rightDataUrl: sharedViews.right ?? undefined,
            promptText: targetPrompt,
          },
          30,
          66,
          '',
        );

        const cloudBp: Blueprint3D = {
          id: `cloud3d_${Date.now()}`,
          title: activeRec?.subjectName || targetPrompt.trim() || `${providerLabel} 3D Model`,
          category: subjectType === 'auto' ? activeRec?.category ?? 'object' : subjectType,
          summary: `Native 360° 3D mesh generated by ${providerLabel}.`,
          symmetry: 'none',
          boundingDimensionsMm: { width: 145, height: 180, depth: 95 },
          depthProfile: { frontBulge: 1, thicknessRatio: 0.65, silhouetteSharpness: 0.92, smoothness: 0.5 },
          parts: [],
          sourceImageUrl: rawFront,
          glbUrl: glbProxyUrl,
          turnaroundViews: {
            frontCutoutUrl: prep.cutoutUrl || prep.preparedFor3DUrl,
            backCutoutUrl: sharedViews.back ?? null,
            leftCutoutUrl: sharedViews.left ?? null,
            rightCutoutUrl: sharedViews.right ?? null,
          },
          qualityTier,
          engineUsed: activeEngine,
          generationMs: Math.round(performance.now() - tStart),
        };

        setGenProgress(100);
        setGenStage('Complete');
        setHasLoadedModel(true);
        setCustomModelGenerated(true);
        setHasCustomPhoto(false);
        setSessionAssets((prev) => [
          {
            id: cloudBp.id,
            title: cloudBp.title,
            thumbUrl: prep.cutoutUrl ?? cutoutPreview ?? editedFrontImage ?? rawFront,
            triangles: 180000,
            blueprint: cloudBp,
          },
          ...prev.filter((a) => a.id !== cloudBp.id),
        ]);
        pushBlueprint(cloudBp);
        setIsGenerating(false);
        return;
      } catch (err) {
        const isQuotaExhausted = err instanceof Error && err.message === '__FALLBACK_LOCAL__';
        // Never silently generate a low-quality 2.5D fallback mesh when Cloud GPU was requested —
        // surface an honest error with 1-click Colab / Kaggle GPU setup (4-View SDF remains available explicitly).
        if (isQuotaExhausted) {
          setGenError(
            'Free Hugging Face ZeroGPU 3D quota is exhausted (0s left). Connect your free Google Colab (no phone needed) or Kaggle T4×2 GPU notebook below for full Hunyuan3D-2 PBR .GLB generation.',
          );
        } else {
          setGenError(
            `${err instanceof Error ? err.message : 'Cloud GPU 3D generation failed.'} Connect your free Google Colab / Kaggle GPU notebook below for reliable neural .GLB models.`,
          );
        }
        setIsGenerating(false);
        return;
      }
    }

    // PATH B: Built-in 4-View AI Turnaround + Multi-Depth Volumetric SDF + 4-View PBR Engine
    if (genMode !== 'text' && rawFront && activeEngine !== 'structural') {
      try {
        let activeSettings = { ...imgSettings };
        if (!activeSettings.neuralCutoutUrl && !overrideImageUrl) {
          setGenProgress(16);
          setGenStage('Running RMBG-1.4 neural segmentation...');
          const rmbg = await runNeuralRemoveBgRequest(rawFront);
          if (rmbg) {
            activeSettings = {
              ...activeSettings,
              bgRemoved: true,
              maskMode: 'ai_foreground',
              neuralCutoutUrl: rmbg.cutoutDataUrl,
              cropRect:
                activeSettings.cropRect.left === 0 &&
                activeSettings.cropRect.top === 0 &&
                activeSettings.cropRect.right === 1 &&
                activeSettings.cropRect.bottom === 1
                  ? rmbg.autoCropRect
                  : activeSettings.cropRect,
            };
            setImgSettings(activeSettings);
          }
        }

        setGenProgress(24);
        setGenStage('Preparing canonical Front cutout...');
        const prep = await generatePreparedImageSet(rawFront, activeSettings, 1024);
        const frontCutoutFor3D = prep.cutoutUrl;

        // Use any user-uploaded or explicitly synthesized turnaround views without forcing hidden Gemini calls ($0 default!)
        setGenProgress(48);

        // Run Depth-Anything-V2 in parallel across ALL ready turnaround views
        setGenProgress(68);
        setGenStage('Estimating multi-view neural depth fields...');
        const fetchDepth = async (imgUrl: string | undefined): Promise<string | null> => {
          if (!imgUrl) return null;
          try {
            const dRes = await fetch('/api/depth-map', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ dataUrl: imgUrl }),
            });
            const dJson = await safeJsonResponse<{ depthMapDataUrl?: string }>(dRes);
            if (dRes.ok && dJson?.depthMapDataUrl) return String(dJson.depthMapDataUrl);
            if (!dJson) {
              // Static GitHub Pages mode: run real Depth-Anything-V2 directly in-browser!
              const bDepth = await runBrowserDepthMap(imgUrl);
              return bDepth.depthMapDataUrl;
            }
            return null;
          } catch {
            return null;
          }
        };

        // Only use side views for visual-hull carving when they are real AI-synthesized (MV-Adapter/Gemini)
        // or user-uploaded orthographic profiles — never let estimated side views carve away heads/limbs!
        const hasTrueSideLeft =
          Boolean(sharedViews.left) &&
          (turnaround.left.source === 'ai_synthesized' || turnaround.left.source === 'uploaded');
        const hasTrueSideRight =
          Boolean(sharedViews.right) &&
          (turnaround.right.source === 'ai_synthesized' || turnaround.right.source === 'uploaded');
        const safeLeftUrl = hasTrueSideLeft ? sharedViews.left : undefined;
        const safeRightUrl = hasTrueSideRight ? sharedViews.right : undefined;

        const [frontDepthUrl, backDepthUrl, leftDepthUrl, rightDepthUrl] = await Promise.all([
          activeSettings.neuralDepthUrl
            ? Promise.resolve(activeSettings.neuralDepthUrl)
            : fetchDepth(prep.cutoutUrl || prep.preparedFor3DUrl),
          fetchDepth(sharedViews.back),
          fetchDepth(safeLeftUrl),
          fetchDepth(safeRightUrl),
        ]);

        const finalSettings: ImagePreprocessSettings = {
          ...activeSettings,
          neuralDepthUrl: frontDepthUrl,
        };
        setImgSettings(finalSettings);

        setGenProgress(88);
        setGenStage('Carving watertight 4-View SDF mesh & 4-direction PBR atlas...');

        const sdfBp: Blueprint3D = {
          id: `sdf360_${Date.now()}`,
          title: recognition?.subjectName || targetPrompt.trim() || '360° Neural 3D Model',
          category: subjectType === 'auto' ? recognition?.category ?? 'object' : subjectType,
          summary:
            recognition?.anatomyAndStructure ||
            'Watertight 360° volumetric mesh carved across 4-view turnaround silhouettes and multi-view neural depth fields.',
          symmetry: 'none',
          boundingDimensionsMm: { width: 140, height: 180, depth: 92 },
          depthProfile: {
            frontBulge: finalSettings.reliefDepth,
            thicknessRatio: recognition?.estimatedDepthRatio ?? 0.58,
            silhouetteSharpness: 0.9,
            smoothness: 0.6,
          },
          depthLayers: recognition?.depthLayers,
          parts: [],
          sourceImageUrl: rawFront,
          neuralCutoutUrl: finalSettings.neuralCutoutUrl ?? null,
          neuralDepthUrl: frontDepthUrl,
          turnaroundViews: {
            frontCutoutUrl: frontCutoutFor3D,
            backCutoutUrl: sharedViews.back ?? null,
            leftCutoutUrl: safeLeftUrl ?? null,
            rightCutoutUrl: safeRightUrl ?? null,
            frontDepthUrl,
            backDepthUrl,
            leftDepthUrl,
            rightDepthUrl,
            estimatedDepthRatio: recognition?.estimatedDepthRatio ?? 0.58,
          },
          qualityTier,
          engineUsed: 'multiview_sdf',
          generationMs: Math.round(performance.now() - tStart),
        };

        setGenProgress(100);
        setGenStage('Complete');
        setHasLoadedModel(true);
        setCustomModelGenerated(true);
        setHasCustomPhoto(false);
        setSessionAssets((prev) => [
          {
            id: sdfBp.id,
            title: sdfBp.title,
            thumbUrl: prep.cutoutUrl ?? cutoutPreview ?? editedFrontImage ?? rawFront,
            triangles: qualityTier === 'cinema' ? 420000 : qualityTier === 'balanced' ? 88000 : 32000,
            blueprint: sdfBp,
          },
          ...prev.filter((a) => a.id !== sdfBp.id),
        ]);
        pushBlueprint(sdfBp);
        setIsGenerating(false);
        return;
      } catch (err) {
        setGenError(err instanceof Error ? err.message : '3D reconstruction failed.');
        setIsGenerating(false);
        return;
      }
    }

    // PATH C: AI CAD Structural / Text-to-3D Reconstruction via Gemini 4 Hydrogen
    try {
      const imagesPayload: Array<{ view: string; dataUrl: string }> = [];
      let preparedFrontUrl: string | undefined;
      if (genMode !== 'text' && rawFront) {
        setGenProgress(28);
        setGenStage('Extracting cropped cutout for AI CAD...');
        if (overrideImageUrl) {
          preparedFrontUrl = await urlToDataUrl(overrideImageUrl);
        } else {
          const prep = await generatePreparedImageSet(rawFront, imgSettings, 1024);
          preparedFrontUrl = prep.preparedFor3DUrl;
        }
        imagesPayload.push({ view: 'front', dataUrl: preparedFrontUrl });
        if (genMode === 'multiview') {
          if (backImage) imagesPayload.push({ view: 'back', dataUrl: await urlToDataUrl(backImage) });
          if (leftImage) imagesPayload.push({ view: 'left', dataUrl: await urlToDataUrl(leftImage) });
          if (rightImage) imagesPayload.push({ view: 'right', dataUrl: await urlToDataUrl(rightImage) });
        }
      }

      setGenProgress(52);
      setGenStage('Inferring parametric 3D geometry...');

      const res = await fetch('/api/generate-3d', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          images: imagesPayload,
          prompt: targetPrompt,
          mode: genMode,
          subjectType,
          detail,
          engine: activeEngine,
          seed,
        }),
      });

      const data = await res.json();
      if (!res.ok || !data.blueprint) {
        const rawErr = String(data.error || `Server responded with ${res.status}`);
        throw new Error(rawErr);
      }

      setGenProgress(88);
      setGenStage('Constructing procedural 3D mesh...');

      const bp: Blueprint3D = {
        ...data.blueprint,
        depthLayers: recognition?.depthLayers ?? data.blueprint.depthLayers,
        sourceImageUrl: rawFront ?? targetImg ?? undefined,
        engineUsed: 'structural',
      };

      setHasLoadedModel(true);
      setCustomModelGenerated(true);
      setHasCustomPhoto(false);
      setSessionAssets((prev) => [
        {
          id: bp.id,
          title: bp.title,
          thumbUrl: cutoutPreview ?? editedFrontImage ?? rawFront ?? undefined,
          triangles: bp.parts.length * 1400,
          blueprint: bp,
        },
        ...prev.filter((a) => a.id !== bp.id),
      ]);
      pushBlueprint(bp);
      setGenProgress(100);
      setGenStage('Done');
    } catch (err) {
      setGenError(err instanceof Error ? err.message : '3D generation failed.');
    } finally {
      setIsGenerating(false);
    }
  };

  const handleLoadPreset = (preset: SamplePreset) => {
    setFrontImage(preset.imageUrl);
    setEditedFrontImage(preset.imageUrl);
    setHasCustomPhoto(false);
    setHasLoadedModel(true);
    setCustomModelGenerated(false);
    setImagePrepConfirmed(true);
    setRecognition(null);
    setNeuralAutoCropRect(null);
    setAnalyzeError(null);
    resetPhotoEdits(false);
    setEngine('structural');
    setGenError(null);
    pushBlueprint({ ...preset.blueprint, engineUsed: 'structural' });
  };

  const handleRunAiOnPreset = (preset: SamplePreset) => {
    setFrontImage(preset.imageUrl);
    setEditedFrontImage(preset.imageUrl);
    setHasCustomPhoto(false);
    setHasLoadedModel(true);
    setCustomModelGenerated(false);
    setImagePrepConfirmed(true);
    setRecognition(null);
    setNeuralAutoCropRect(null);
    setAnalyzeError(null);
    resetPhotoEdits(false);
    setSubjectType(preset.category);
    setGenMode('single');
    setEngine('structural');
    runGeneration(preset.imageUrl, preset.title, 'structural');
  };

  const handleToggleVisibility = (id: string) => {
    setSoloPartId(null);
    setPartOverrides((prev) => {
      const currentVis =
        prev[id]?.visible ?? partStates.find((p) => p.id === id)?.visible ?? true;
      return {
        ...prev,
        [id]: { ...prev[id], visible: !currentVis },
      };
    });
  };

  const handleToggleSolo = (id: string) => {
    if (soloPartId === id) {
      setSoloPartId(null);
      setPartOverrides((prev) => {
        const next = { ...prev };
        for (const p of partStates) {
          next[p.id] = { ...next[p.id], visible: true };
        }
        return next;
      });
    } else {
      setSoloPartId(id);
      setSelectedPartId(id);
      setPartOverrides((prev) => {
        const next = { ...prev };
        for (const p of partStates) {
          next[p.id] = { ...next[p.id], visible: p.id === id };
        }
        return next;
      });
    }
  };

  const handleUpdatePartMaterial = (
    id: string,
    patch: Partial<Pick<PartRuntimeState, 'colorHex' | 'roughness' | 'metalness' | 'finish'>>,
  ) => {
    setPartOverrides((prev) => ({
      ...prev,
      [id]: { ...prev[id], ...patch },
    }));
  };

  const handleSegmentByPrompt = async () => {
    if (!segmentPrompt.trim() || partStates.length === 0) return;
    setIsSegmenting(true);
    try {
      const res = await fetch('/api/segment-3d', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: segmentPrompt,
          partsList: partStates.map((p) => ({ id: p.id, name: p.name })),
        }),
      });
      const data = await res.json();
      if (res.ok && Array.isArray(data.assignments)) {
        setPartOverrides((prev) => {
          const next = { ...prev };
          for (const item of data.assignments) {
            if (item.id && item.groupLabel) {
              next[item.id] = { ...next[item.id], groupLabel: item.groupLabel };
            }
          }
          return next;
        });
      }
    } finally {
      setIsSegmenting(false);
    }
  };

  const handleIsolateGroup = (groupName: string) => {
    setSoloPartId(null);
    setPartOverrides((prev) => {
      const next = { ...prev };
      for (const p of partStates) {
        next[p.id] = { ...next[p.id], visible: p.groupLabel === groupName };
      }
      return next;
    });
  };

  const handleExport = async (format: 'glb' | 'obj' | 'stl' | 'png') => {
    if (!viewportRef.current) return;
    const rawTitle = hasCustomPhoto
      ? prompt.trim() || 'uploaded_photo_3d'
      : activeBlueprint.title || 'forma3d_model';
    const baseName = rawTitle
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_|_$/g, '');
    setExportBusy(format);
    try {
      const scaledHeightMm = Math.max(10, Math.round(targetHeightMm * modelTransform.scale[1]));
      if (format === 'glb') await viewportRef.current.exportGLB(baseName);
      if (format === 'obj') viewportRef.current.exportOBJ(baseName);
      if (format === 'stl') viewportRef.current.exportSTL(baseName, scaledHeightMm);
      if (format === 'png') viewportRef.current.exportPNG(baseName);
    } finally {
      setExportBusy(null);
    }
  };

  const handleCheckPrintability = () => {
    if (meshStats.isWatertight) {
      setPrintCheckNote(
        `Printability Check Passed · Watertight manifold (${meshStats.dimensionsMm.width} × ${meshStats.dimensionsMm.height} × ${meshStats.dimensionsMm.depth} mm · ${meshStats.volumeCm3} cm³)`,
      );
    } else {
      setPrintCheckNote(
        `Printability Warning · ${meshStats.openEdges} open boundary edges detected — review in 3D Print inspector.`,
      );
      setActiveTool('print');
      setDrawerOpen(true);
    }
  };

  const handleSelectAsset = (asset: SessionAssetItem) => {
    const src = asset.blueprint.sourceImageUrl ?? asset.thumbUrl ?? null;
    setFrontImage(src);
    setEditedFrontImage(src);
    setHasCustomPhoto(false);
    setHasLoadedModel(true);
    setCustomModelGenerated(true);
    setImagePrepConfirmed(true);
    setRecognition(null);
    setNeuralAutoCropRect(null);
    setAnalyzeError(null);
    setEngine(asset.blueprint.engineUsed ?? 'hybrid');
    setImgSettings((s) => ({
      ...s,
      neuralCutoutUrl: asset.blueprint.neuralCutoutUrl ?? null,
      neuralDepthUrl: asset.blueprint.neuralDepthUrl ?? null,
    }));
    setGenError(null);
    pushBlueprint(asset.blueprint);
  };

  const uniqueGroups = useMemo(() => {
    return Array.from(new Set(partStates.map((p) => p.groupLabel)));
  }, [partStates]);

  return (
    <div className="h-screen w-full flex flex-col bg-[#0d0f13] text-[#eceef2] overflow-hidden">
      {/* Top Bar — Strict 3-Zone Contract */}
      <header className="h-14 shrink-0 px-5 border-b border-white/8 bg-[#11141c] flex items-center justify-between gap-8">
        {/* Zone 1: Single-line Wordmark */}
        <a
          href="#workspace"
          onClick={(e) => {
            e.preventDefault();
            setTopSection('workspace');
          }}
          className="font-display text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0"
        >
          Forma3D Studio
        </a>

        {/* Zone 2: 4 Single-line Navigation Links */}
        <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-400">
          <button
            type="button"
            onClick={() => {
              setTopSection('workspace');
              setSamplesOpen(false);
              setPipelineOpen(false);
            }}
            className={`hover:text-white transition-colors whitespace-nowrap shrink-0 ${
              topSection === 'workspace' && !samplesOpen && !pipelineOpen ? 'text-white' : ''
            }`}
          >
            Workspace
          </button>
          <button
            type="button"
            onClick={() => {
              setTopSection('samples');
              setSamplesOpen(true);
              setPipelineOpen(false);
            }}
            className={`hover:text-white transition-colors whitespace-nowrap shrink-0 ${
              samplesOpen ? 'text-white' : ''
            }`}
          >
            Samples
          </button>
          <button
            type="button"
            onClick={() => {
              setTopSection('print');
              setSamplesOpen(false);
              setPipelineOpen(false);
              setActiveTool('print');
              setDrawerOpen(true);
            }}
            className={`hover:text-white transition-colors whitespace-nowrap shrink-0 ${
              topSection === 'print' && activeTool === 'print' ? 'text-white' : ''
            }`}
          >
            3D Print
          </button>
          <button
            type="button"
            onClick={() => {
              setTopSection('pipeline');
              setPipelineOpen(true);
              setSamplesOpen(false);
            }}
            className={`hover:text-white transition-colors whitespace-nowrap shrink-0 ${
              pipelineOpen ? 'text-white' : ''
            }`}
          >
            Pipeline
          </button>
        </nav>

        {/* Zone 3: Settings & Primary Action */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            title="Configure free Gemini, Hugging Face, and Kaggle GPU keys"
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#181c27] hover:bg-[#222838] border border-white/10 text-slate-200 text-xs font-medium transition-colors whitespace-nowrap shrink-0"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                apiReady ? 'bg-teal-400' : 'bg-amber-400'
              }`}
            />
            <KeyRound className="w-3.5 h-3.5 text-teal-300" />
            <span className="hidden sm:inline">API Keys</span>
          </button>
          <button
            type="button"
            onClick={() => handleExport('glb')}
            disabled={!!exportBusy}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-teal-500 hover:bg-teal-400 text-[#071312] text-xs font-semibold transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            {exportBusy === 'glb' ? 'Exporting...' : 'Export GLB'}
          </button>
        </div>
      </header>

      {/* Main Studio Body */}
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
        {/* Left Icon Rail */}
        <nav
          aria-label="Studio tools"
          className="lg:w-16 shrink-0 bg-[#11141c] border-b lg:border-b-0 lg:border-r border-white/8 flex lg:flex-col items-center justify-start lg:py-3 px-2 lg:px-0 gap-1 overflow-x-auto lg:overflow-x-visible"
        >
          {RAIL_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTool === item.id && drawerOpen;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  if (activeTool === item.id && drawerOpen) {
                    setDrawerOpen(false);
                  } else {
                    setActiveTool(item.id);
                    setDrawerOpen(true);
                  }
                }}
                className={`flex flex-col items-center justify-center gap-1 w-14 py-2 rounded-lg text-[10px] font-medium transition-colors shrink-0 ${
                  active
                    ? 'bg-teal-500/15 text-teal-300 border border-teal-500/35'
                    : 'text-slate-400 hover:text-white hover:bg-white/5 border border-transparent'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span className="whitespace-nowrap">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Left Collapsible Tool Drawer */}
        {drawerOpen && (
          <aside className="w-full lg:w-[304px] shrink-0 bg-[#13161f] border-b lg:border-b-0 lg:border-r border-white/8 flex flex-col max-h-[42vh] lg:max-h-full overflow-hidden">
            {/* Drawer Header */}
            <div className="px-4 py-3 border-b border-white/8 flex items-center justify-between">
              <h2 className="text-xs font-semibold text-white uppercase tracking-wider">
                {RAIL_ITEMS.find((r) => r.id === activeTool)?.label ?? 'Model'}
              </h2>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  disabled={historyIdx <= 0}
                  onClick={() => setHistoryIdx((i) => Math.max(0, i - 1))}
                  title="Undo (Ctrl+Z)"
                  className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/5 disabled:opacity-30"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={historyIdx >= history.length - 1}
                  onClick={() => setHistoryIdx((i) => Math.min(history.length - 1, i + 1))}
                  title="Redo (Ctrl+Y)"
                  className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/5 disabled:opacity-30"
                >
                  <Redo2 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setDrawerOpen(false)}
                  title="Collapse panel"
                  className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/5"
                >
                  <PanelLeftClose className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {/* Drawer Scroll Body */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {activeTool === 'model' && (
                <>
                  {/* Engine Mode Switcher */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-medium text-slate-400">3D Engine</span>
                      {hasCloudProviderReady && (
                        <span className="text-[10px] text-teal-400 flex items-center gap-1">
                          <Cloud className="w-3 h-3" />
                          Cloud GPU Ready
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#0d0f15] border border-white/8">
                      {(
                        [
                          {
                            id: 'auto',
                            label:
                              capabilities?.cloudProviders.kaggle && capabilities?.cloudProviders.hf
                                ? 'Colab/Kaggle + HF'
                                : hasCloudProviderReady
                                  ? 'Auto Cloud'
                                  : 'Auto 360°',
                          },
                          { id: 'multiview_sdf', label: '4-View SDF' },
                          { id: 'structural', label: 'AI CAD' },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setEngine(opt.id)}
                          className={`py-1.5 px-1.5 rounded-md text-[10px] font-medium transition-colors whitespace-nowrap ${
                            engine === opt.id
                              ? 'bg-teal-500/20 text-teal-300 border border-teal-500/35'
                              : 'text-slate-400 hover:text-white border border-transparent'
                          }`}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                    {hasCloudProviderReady && (
                      <div className="grid grid-cols-2 gap-1 pt-0.5">
                        {capabilities?.cloudProviders.kaggle && (
                          <button
                            type="button"
                            onClick={() => setEngine('kaggle_cloud')}
                            className={`py-1 px-1.5 rounded-md text-[10px] font-medium border transition-colors ${
                              engine === 'kaggle_cloud'
                                ? 'bg-teal-500/20 text-teal-300 border-teal-500/40'
                                : 'bg-[#0e1118] text-slate-400 border-white/8 hover:text-white'
                            }`}
                          >
                            Colab / Kaggle GPU
                          </button>
                        )}
                        {capabilities?.cloudProviders.hf && (
                          <button
                            type="button"
                            onClick={() => setEngine('hf_cloud')}
                            className={`py-1 px-1.5 rounded-md text-[10px] font-medium border transition-colors ${
                              engine === 'hf_cloud'
                                ? 'bg-teal-500/20 text-teal-300 border-teal-500/40'
                                : 'bg-[#0e1118] text-slate-400 border-white/8 hover:text-white'
                            }`}
                          >
                            HF Free GPU
                          </button>
                        )}
                      </div>
                    )}
                    {!capabilities?.cloudProviders.kaggle && (
                      <a
                        href={`${import.meta.env.BASE_URL}notebooks/forma3d_gpu_worker.ipynb`}
                        download="forma3d_gpu_worker.ipynb"
                        className="mt-1 flex items-center justify-between px-2.5 py-1.5 rounded-md bg-[#0e141b] border border-teal-500/25 text-[10px] text-teal-300 hover:bg-teal-500/10 transition-colors"
                      >
                        <span>+ Pair Free Colab / Kaggle GPU (Hunyuan3D-2)</span>
                        <span className="font-mono text-[9px] text-teal-400">.ipynb</span>
                      </a>
                    )}
                  </div>

                  {/* Quality & Speed Tier */}
                  <div className="space-y-1.5">
                    <span className="text-[11px] font-medium text-slate-400">
                      Quality &amp; Turnaround Tier
                    </span>
                    <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#0d0f15] border border-white/8">
                      {(
                        [
                          { id: 'fast', label: 'Fast', sub: '<10s' },
                          { id: 'balanced', label: 'Balanced', sub: '4-View' },
                          { id: 'cinema', label: 'Cinema', sub: 'High-Res' },
                        ] as const
                      ).map((tier) => (
                        <button
                          key={tier.id}
                          type="button"
                          onClick={() => setQualityTier(tier.id)}
                          className={`py-1.5 px-1 rounded-md text-[10px] font-medium transition-colors flex flex-col items-center leading-tight ${
                            qualityTier === tier.id
                              ? 'bg-[#1c2231] text-teal-300 border border-teal-500/35'
                              : 'text-slate-400 hover:text-white border border-transparent'
                          }`}
                        >
                          <span>{tier.label}</span>
                          <span className="text-[9px] text-slate-500 font-mono">{tier.sub}</span>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Input Mode */}
                  <div className="grid grid-cols-4 gap-1 p-1 rounded-lg bg-[#0d0f15] border border-white/8">
                    {(
                      [
                        { id: 'single', label: 'Single' },
                        { id: 'multiview', label: 'Multi' },
                        { id: 'group', label: 'Group' },
                        { id: 'text', label: 'Text' },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setGenMode(m.id)}
                        className={`py-1.5 rounded-md text-[11px] font-medium transition-colors whitespace-nowrap ${
                          genMode === m.id
                            ? 'bg-[#1c212e] text-white'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>

                  {/* Image Dropzone */}
                  {genMode !== 'text' && (
                    <div className="space-y-2.5">
                      <label
                        onDragOver={(e) => e.preventDefault()}
                        onDrop={handleDropFront}
                        className="relative flex flex-col items-center justify-center h-40 rounded-xl border border-dashed border-white/15 bg-[#0e1118] hover:border-teal-500/50 transition-colors cursor-pointer overflow-hidden"
                      >
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/webp"
                          onChange={(e) => handleFileUpload(e, 'front')}
                          className="sr-only"
                        />
                        {(editedFrontImage ?? frontImage) ? (
                          <>
                            <img
                              src={imgSettings.bgRemoved && cutoutPreview ? cutoutPreview : (editedFrontImage ?? frontImage ?? '')}
                              alt="Reference input"
                              referrerPolicy="no-referrer"
                              className="w-full h-full object-contain p-2"
                            />
                            <div className="absolute top-2 right-2 flex items-center gap-1">
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.preventDefault();
                                  setActiveTool('image');
                                  setDrawerOpen(true);
                                }}
                                title="Remove Background & Crop"
                                className="flex items-center gap-1 px-2 py-1 rounded-lg bg-black/80 text-[10px] font-medium text-teal-300 hover:text-white border border-white/15"
                              >
                                <SlidersHorizontal className="w-3 h-3" />
                                BG &amp; Crop
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.preventDefault();
                                  setFrontImage(null);
                                  setEditedFrontImage(null);
                                  setCutoutPreview(null);
                                  setHasCustomPhoto(false);
                                  setImagePrepConfirmed(true);
                                  setRecognition(null);
                                }}
                                aria-label="Remove image"
                                className="p-1.5 rounded-lg bg-black/80 text-slate-300 hover:text-white border border-white/15"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          </>
                        ) : (
                          <div className="flex flex-col items-center text-center px-4">
                            <Upload className="w-6 h-6 text-slate-400 mb-2" />
                            <span className="text-xs font-medium text-slate-200">
                              Drop or click to upload image
                            </span>
                            <span className="text-[11px] text-slate-500 mt-0.5">
                              Person, bow &amp; arrow, chair, toy, object
                            </span>
                          </div>
                        )}
                      </label>

                      {/* Recognition & Prep Card when a custom photo is uploaded */}
                      {hasCustomPhoto && (
                        <div className="rounded-lg bg-[#161a24] border border-teal-500/30 p-2.5 space-y-2 text-[11px]">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-teal-300 flex items-center gap-1.5 truncate">
                              {isAnalyzingImage ? (
                                <>
                                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                                  Recognizing uploaded photo...
                                </>
                              ) : recognition ? (
                                <>
                                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                                  <span className="truncate">{recognition.subjectName}</span>
                                </>
                              ) : (
                                'Uploaded Photo Ready'
                              )}
                            </span>
                            <span className="text-[10px] text-slate-400 shrink-0">
                              {customModelGenerated
                                ? '3D Generated'
                                : imgSettings.bgRemoved
                                  ? 'Cutout Ready'
                                  : '2D Prep'}
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-1.5">
                            <button
                              type="button"
                              disabled={isRemovingBg}
                              onClick={() => void handleNeuralRemoveBackground()}
                              className={`py-1.5 px-2 rounded-md border font-medium whitespace-nowrap disabled:opacity-50 ${
                                imgSettings.bgRemoved
                                  ? 'bg-teal-500/20 border-teal-500/40 text-teal-200'
                                  : 'bg-[#0e1118] hover:bg-white/5 border-white/15 text-slate-200'
                              }`}
                            >
                              {isRemovingBg
                                ? 'Removing BG...'
                                : imgSettings.bgRemoved
                                  ? 'BG Removed ✓'
                                  : 'Remove BG'}
                            </button>
                            <button
                              type="button"
                              disabled={isRemovingBg}
                              onClick={() => void handleApplyAutoCrop()}
                              className="py-1.5 px-2 rounded-md bg-teal-500/20 hover:bg-teal-500/30 border border-teal-500/40 text-teal-200 font-semibold whitespace-nowrap disabled:opacity-50"
                            >
                              Auto-Crop
                            </button>
                          </div>
                        </div>
                      )}

                      {/* Multi-view extra angle slots */}
                      {genMode === 'multiview' && (
                        <div className="grid grid-cols-3 gap-2">
                          {(
                            [
                              { slot: 'back' as const, label: 'Back', val: backImage, set: setBackImage },
                              { slot: 'left' as const, label: 'Left', val: leftImage, set: setLeftImage },
                              { slot: 'right' as const, label: 'Right', val: rightImage, set: setRightImage },
                            ]
                          ).map((v) => (
                            <label
                              key={v.slot}
                              className="relative h-20 rounded-lg border border-dashed border-white/15 bg-[#0e1118] hover:border-teal-500/50 flex flex-col items-center justify-center cursor-pointer overflow-hidden"
                            >
                              <input
                                type="file"
                                accept="image/png,image/jpeg,image/webp"
                                onChange={(e) => handleFileUpload(e, v.slot)}
                                className="sr-only"
                              />
                              {v.val ? (
                                <>
                                  <img
                                    src={v.val}
                                    alt={`${v.label} view`}
                                    referrerPolicy="no-referrer"
                                    className="w-full h-full object-cover"
                                  />
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.preventDefault();
                                      v.set(null);
                                    }}
                                    className="absolute top-1 right-1 px-1 rounded bg-black/75 text-[10px] text-white"
                                  >
                                    ×
                                  </button>
                                </>
                              ) : (
                                <span className="text-[11px] text-slate-400">{v.label}</span>
                              )}
                            </label>
                          ))}
                        </div>
                      )}

                      {/* Quick Sample Strip + Direct .GLB Import */}
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>Quick samples</span>
                          <div className="flex items-center gap-2.5">
                            <label className="text-slate-300 hover:text-teal-300 cursor-pointer font-medium">
                              <input
                                type="file"
                                accept=".glb,.gltf"
                                onChange={handleGlbImport}
                                className="sr-only"
                              />
                              Import .GLB
                            </label>
                            <button
                              type="button"
                              onClick={() => setSamplesOpen(true)}
                              className="text-teal-400 hover:text-teal-300"
                            >
                              View all
                            </button>
                          </div>
                        </div>
                        <div className="grid grid-cols-5 gap-1.5">
                          {SAMPLE_PRESETS.map((sample) => (
                            <button
                              key={sample.id}
                              type="button"
                              onClick={() => handleLoadPreset(sample)}
                              title={sample.title}
                              className={`aspect-square rounded-lg overflow-hidden border transition-colors ${
                                activeBlueprint.id === sample.blueprint.id
                                  ? 'border-teal-400'
                                  : 'border-white/10 hover:border-white/30'
                              }`}
                            >
                              <img
                                src={sample.imageUrl}
                                alt={sample.title}
                                referrerPolicy="no-referrer"
                                className="w-full h-full object-cover"
                              />
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Guidance / Text-to-3D Prompt */}
                  <div className="space-y-1.5">
                    <label className="text-[11px] font-medium text-slate-400 block">
                      {genMode === 'text' ? '3D Object Prompt' : 'Guidance Note (optional)'}
                    </label>
                    <textarea
                      rows={2}
                      value={prompt}
                      onChange={(e) => setPrompt(e.target.value)}
                      placeholder={
                        genMode === 'text'
                          ? 'e.g. Medieval oak longbow with steel-tipped arrow and leather grip'
                          : 'e.g. Keep curved bow limbs, bowstring, and separate arrow'
                      }
                      className="w-full rounded-lg bg-[#0e1118] border border-white/10 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-teal-500/60"
                    />
                  </div>

                  {/* Subject & Geometry Settings */}
                  <div className="rounded-xl bg-[#181c27] border border-white/8 p-3 space-y-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-400">Subject</span>
                      <select
                        value={subjectType}
                        onChange={(e) => setSubjectType(e.target.value as SubjectCategory)}
                        className="bg-[#0e1118] border border-white/10 rounded-md px-2 py-1 text-xs text-slate-200"
                      >
                        <option value="auto">Auto-detect (AI)</option>
                        <option value="anime">Anime Character</option>
                        <option value="game_character">Game Character</option>
                        <option value="person">Real Person</option>
                        <option value="toy">Toy / Figurine</option>
                        <option value="animal">Animal / Creature</option>
                        <option value="weapon">Weapon / Prop</option>
                        <option value="furniture">Furniture</option>
                        <option value="vehicle">Vehicle / Mech</option>
                        <option value="material">Material / Surface</option>
                        <option value="object">General Object</option>
                        <option value="group">Multi-Character Group</option>
                      </select>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-400">Mesh Detail</span>
                      <select
                        value={detail}
                        onChange={(e) => setDetail(e.target.value as DetailLevel)}
                        className="bg-[#0e1118] border border-white/10 rounded-md px-2 py-1 text-xs text-slate-200"
                      >
                        <option value="draft">Draft · 30K faces</option>
                        <option value="standard">Standard · 120K faces</option>
                        <option value="high">High · 400K faces</option>
                        <option value="ultra">H3.5 Ultra · 1M+ faces</option>
                        <option value="cinema">H3.5 Cinema · 5M+ faces</option>
                      </select>
                    </div>

                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">PBR Textures</span>
                      <input
                        type="checkbox"
                        checked={useTextures}
                        onChange={(e) => setUseTextures(e.target.checked)}
                        className="w-4 h-4 accent-teal-400 cursor-pointer"
                      />
                    </div>

                    <div
                      className="flex items-center justify-between gap-2"
                      title="Off by default ($0 Gemini cost). Enable only if you want Gemini AI to split multi-person photos into separate 3D meshes."
                    >
                      <span className="text-slate-400">Split People (AI)</span>
                      <div className="flex items-center gap-2">
                        {(editedFrontImage || frontImage) && (
                          <button
                            type="button"
                            onClick={async () => {
                              setSplitSubjectsWithAi(true);
                              setCheckPeopleOpen(true);
                              const rawSrc = editedFrontImage || frontImage;
                              if (!rawSrc) return;
                              const isFullCrop = (r?: CropRect) =>
                                !r || (r.left <= 0.005 && r.top <= 0.005 && r.right >= 0.995 && r.bottom >= 0.995);
                              let cutUrl = (imgSettings.bgRemoved && cutoutPreview) || imgSettings.neuralCutoutUrl;
                              if (!cutUrl) {
                                const rmbg = await runNeuralRemoveBgRequest(rawSrc);
                                if (rmbg?.cutoutDataUrl) {
                                  cutUrl = rmbg.cutoutDataUrl;
                                  setImgSettings((s) => ({
                                    ...s,
                                    bgRemoved: true,
                                    maskMode: 'ai_foreground',
                                    neuralCutoutUrl: rmbg.cutoutDataUrl,
                                    ...(rmbg.autoCropRect && isFullCrop(s.cropRect)
                                      ? { cropRect: rmbg.autoCropRect, cropZoom: 1.0 }
                                      : {}),
                                  }));
                                  setTurnaround((prev) => ({
                                    ...prev,
                                    front: { ...prev.front, cutoutUrl: rmbg.cutoutDataUrl, status: 'ready' },
                                  }));
                                }
                              } else if (neuralAutoCropRect && isFullCrop(imgSettings.cropRect)) {
                                setImgSettings((s) => ({
                                  ...s,
                                  cropRect: neuralAutoCropRect,
                                  cropZoom: 1.0,
                                }));
                              }
                              if ((recognition?.detectedSubjects?.length ?? 0) < 2) {
                                await analyzeUploadedImage(cutUrl || rawSrc);
                              }
                            }}
                            className={`px-2 py-0.5 rounded-md text-[11px] font-medium border transition ${
                              verifiedPersonCutouts && verifiedPersonCutouts.length >= 2
                                ? 'bg-teal-500/20 border-teal-400/50 text-teal-300'
                                : 'bg-[#171c26] border-white/10 text-slate-300 hover:text-white hover:border-cyan-400/50'
                            }`}
                          >
                            {verifiedPersonCutouts && verifiedPersonCutouts.length >= 2
                              ? `Check people (${verifiedPersonCutouts.length} ✓)`
                              : 'Check people'}
                          </button>
                        )}
                        <input
                          type="checkbox"
                          checked={splitSubjectsWithAi}
                          onChange={(e) => setSplitSubjectsWithAi(e.target.checked)}
                          className="w-4 h-4 accent-teal-400 cursor-pointer"
                        />
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-400">Seed</span>
                      <input
                        type="number"
                        value={seed}
                        min={0}
                        onChange={(e) => setSeed(Number(e.target.value))}
                        className="w-20 bg-[#0e1118] border border-white/10 rounded-md px-2 py-1 text-xs text-slate-200 font-mono tabular-nums"
                      />
                    </div>
                  </div>
                </>
              )}

              {activeTool === 'image' && (
                <div className="space-y-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-slate-400">
                      1. Recognize · 2. Remove BG &amp; Crop
                    </span>
                    <button
                      type="button"
                      onClick={() => resetPhotoEdits(true)}
                      className="text-[11px] text-teal-400 hover:text-teal-300 font-medium"
                    >
                      Reset
                    </button>
                  </div>

                  {/* Step 1: AI Recognition Panel */}
                  <div className="rounded-xl bg-[#161a24] border border-white/10 p-2.5 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-white flex items-center gap-1.5">
                        {isAnalyzingImage ? (
                          <>
                            <Loader2 className="w-3.5 h-3.5 text-teal-400 animate-spin" />
                            AI Recognizing Image...
                          </>
                        ) : recognition ? (
                          <>
                            <Wand2 className="w-3.5 h-3.5 text-teal-400" />
                            {recognition.subjectName}
                          </>
                        ) : (
                          <>
                            <Wand2 className="w-3.5 h-3.5 text-slate-400" />
                            Image Recognition
                          </>
                        )}
                      </span>
                      {frontImage && !isAnalyzingImage && (
                        <button
                          type="button"
                          onClick={() => void analyzeUploadedImage(frontImage)}
                          className="text-[10px] text-teal-400 hover:text-teal-300 font-medium whitespace-nowrap"
                        >
                          {recognition ? 'Re-scan' : 'Recognize'}
                        </button>
                      )}
                    </div>

                    {analyzeError && (
                      <p className="text-[10px] text-rose-300 leading-snug">{analyzeError}</p>
                    )}

                    {recognition && (
                      <div className="space-y-1.5 text-[10px]">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`px-1.5 py-0.5 rounded font-medium ${
                              recognition.recognitionSource === 'gemini_vision'
                                ? 'bg-teal-500/20 text-teal-300'
                                : 'bg-indigo-500/20 text-indigo-300'
                            }`}
                          >
                            {recognition.recognitionSource === 'gemini_vision'
                              ? `Gemini AI${recognition.modelUsed ? ` · ${recognition.modelUsed}` : ''}`
                              : `Local CLIP AI${
                                  typeof recognition.confidence === 'number'
                                    ? ` · ${Math.round(recognition.confidence * 100)}%`
                                    : ''
                                }`}
                          </span>
                          <span className="text-teal-300 font-medium">
                            {recognition.subjectClass || recognition.category}
                          </span>
                        </div>
                        {recognition.recognizedElements.length > 0 && (
                          <div className="text-slate-300">
                            {recognition.recognizedElements.slice(0, 4).join(' · ')}
                          </div>
                        )}
                        <p className="text-slate-400 leading-snug">
                          {recognition.anatomyAndStructure || recognition.foregroundDescription}
                        </p>
                        {recognition.backViewDescription && (
                          <p className="text-slate-500 leading-snug">
                            <span className="text-slate-300 font-medium">Predicted Rear: </span>
                            {recognition.backViewDescription}
                          </p>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Step 2: Original + Visual Crop Box vs Clean Transparent Cutout */}
                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-1">
                      <div className="relative aspect-square rounded-lg bg-[#0d1017] border border-white/10 overflow-hidden flex items-center justify-center">
                        {frontImage ? (
                          <div className="relative w-full h-full flex items-center justify-center">
                            <img
                              src={frontImage}
                              alt="Original with crop frame"
                              referrerPolicy="no-referrer"
                              style={{
                                transform: `rotate(${imgSettings.rotationDeg}deg) scaleX(${imgSettings.flipH ? -1 : 1})`,
                                filter: `brightness(${imgSettings.brightness}%) contrast(${imgSettings.contrast}%) saturate(${imgSettings.saturation}%)`,
                              }}
                              className="w-full h-full object-contain"
                            />
                            {(imgSettings.cropRect.left > 0.01 ||
                              imgSettings.cropRect.top > 0.01 ||
                              imgSettings.cropRect.right < 0.99 ||
                              imgSettings.cropRect.bottom < 0.99) && (
                              <div
                                className="absolute border-2 border-teal-400 bg-teal-400/5 pointer-events-none shadow-[0_0_0_999px_rgba(0,0,0,0.55)]"
                                style={{
                                  left: `${imgSettings.cropRect.left * 100}%`,
                                  top: `${imgSettings.cropRect.top * 100}%`,
                                  width: `${(imgSettings.cropRect.right - imgSettings.cropRect.left) * 100}%`,
                                  height: `${(imgSettings.cropRect.bottom - imgSettings.cropRect.top) * 100}%`,
                                }}
                              />
                            )}
                          </div>
                        ) : (
                          <span className="text-[11px] text-slate-500">No photo</span>
                        )}
                      </div>
                      <span className="block text-[10px] text-slate-500 text-center">Crop Frame</span>
                    </div>

                    <div className="space-y-1">
                      <div
                        className="aspect-square rounded-lg border border-white/10 overflow-hidden flex items-center justify-center"
                        style={{
                          backgroundImage:
                            'linear-gradient(45deg, #1b202c 25%, transparent 25%), linear-gradient(-45deg, #1b202c 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #1b202c 75%), linear-gradient(-45deg, transparent 75%, #1b202c 75%)',
                          backgroundSize: '14px 14px',
                          backgroundPosition: '0 0, 0 7px, 7px -7px, -7px 0',
                          backgroundColor: '#12151e',
                        }}
                      >
                        {(imgSettings.bgRemoved ? cutoutPreview : editedFrontImage) ? (
                          <img
                            src={(imgSettings.bgRemoved ? cutoutPreview : editedFrontImage) ?? ''}
                            alt="Cropped cutout preview"
                            referrerPolicy="no-referrer"
                            className="w-full h-full object-contain"
                          />
                        ) : (
                          <span className="text-[11px] text-slate-500 text-center px-2">
                            Preparing cutout...
                          </span>
                        )}
                      </div>
                      <span className="block text-[10px] text-slate-500 text-center">
                        {imgSettings.bgRemoved ? 'Clean Cutout (3D Input)' : 'Cropped (BG Kept)'}
                      </span>
                    </div>
                  </div>

                  {/* Primary Background Removal & Auto-Crop Action Buttons */}
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      disabled={!frontImage || isRemovingBg}
                      onClick={() => void handleNeuralRemoveBackground()}
                      className={`flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg border text-[11px] font-semibold transition-colors whitespace-nowrap disabled:opacity-40 ${
                        imgSettings.bgRemoved
                          ? 'bg-teal-500/20 border-teal-500/45 text-teal-200'
                          : 'bg-[#181d2a] hover:bg-[#22293a] border-white/15 text-white'
                      }`}
                    >
                      {isRemovingBg ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Eraser className="w-3.5 h-3.5" />
                      )}
                      {isRemovingBg
                        ? 'Segmenting...'
                        : imgSettings.bgRemoved
                          ? 'BG Removed ✓'
                          : 'Remove Background'}
                    </button>

                    <button
                      type="button"
                      disabled={!frontImage || isRemovingBg}
                      onClick={() => void handleApplyAutoCrop()}
                      className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg bg-[#181d2a] hover:bg-[#22293a] border border-white/15 text-[11px] font-semibold text-white transition-colors disabled:opacity-40 whitespace-nowrap"
                    >
                      <Crop className="w-3.5 h-3.5" />
                      Auto-Crop Subject
                    </button>
                  </div>

                  {/* Rotate & Flip */}
                  <div className="grid grid-cols-4 gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        setImgSettings((s) => ({
                          ...s,
                          rotationDeg: (((s.rotationDeg + 270) % 360) as 0 | 90 | 180 | 270),
                        }))
                      }
                      className="flex items-center justify-center gap-1 py-1.5 px-1.5 rounded-lg bg-[#0e1118] hover:bg-white/5 border border-white/10 text-[11px] text-slate-200 whitespace-nowrap"
                    >
                      <RotateCcw className="w-3 h-3" />
                      -90°
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setImgSettings((s) => ({
                          ...s,
                          rotationDeg: (((s.rotationDeg + 90) % 360) as 0 | 90 | 180 | 270),
                        }))
                      }
                      className="flex items-center justify-center gap-1 py-1.5 px-1.5 rounded-lg bg-[#0e1118] hover:bg-white/5 border border-white/10 text-[11px] text-slate-200 whitespace-nowrap"
                    >
                      <RotateCw className="w-3 h-3" />
                      +90°
                    </button>
                    <button
                      type="button"
                      onClick={() => setImgSettings((s) => ({ ...s, flipH: !s.flipH }))}
                      className={`flex items-center justify-center gap-1 py-1.5 px-1.5 rounded-lg border text-[11px] whitespace-nowrap ${
                        imgSettings.flipH
                          ? 'bg-teal-500/20 border-teal-500/40 text-teal-300'
                          : 'bg-[#0e1118] hover:bg-white/5 border-white/10 text-slate-200'
                      }`}
                    >
                      <FlipHorizontal2 className="w-3 h-3" />
                      Flip
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setImgSettings((s) => ({
                          ...s,
                          cropRect: { left: 0, top: 0, right: 1, bottom: 1 },
                          cropZoom: 1.0,
                        }))
                      }
                      className="py-1.5 px-1.5 rounded-lg bg-[#0e1118] hover:bg-white/5 border border-white/10 text-[11px] text-slate-300 whitespace-nowrap"
                    >
                      Uncrop
                    </button>
                  </div>

                  {/* Manual Crop Bounds (L / R / T / B) */}
                  <div className="rounded-lg bg-[#0e1118] border border-white/8 p-2.5 space-y-2 text-[11px]">
                    <div className="flex justify-between items-center text-slate-400">
                      <span className="font-medium text-slate-300">Manual Crop Bounds</span>
                      <span className="font-mono tabular-nums text-[10px]">
                        {Math.round((imgSettings.cropRect.right - imgSettings.cropRect.left) * 100)}%×
                        {Math.round((imgSettings.cropRect.bottom - imgSettings.cropRect.top) * 100)}%
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1.5">
                      <label className="space-y-0.5">
                        <div className="flex justify-between text-[10px] text-slate-400">
                          <span>Left</span>
                          <span className="font-mono tabular-nums">
                            {Math.round(imgSettings.cropRect.left * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={0.75}
                          step={0.01}
                          value={imgSettings.cropRect.left}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            setImgSettings((s) => ({
                              ...s,
                              cropRect: {
                                ...s.cropRect,
                                left: Math.min(v, s.cropRect.right - 0.12),
                              },
                            }));
                          }}
                          className="w-full accent-teal-400"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <div className="flex justify-between text-[10px] text-slate-400">
                          <span>Right</span>
                          <span className="font-mono tabular-nums">
                            {Math.round(imgSettings.cropRect.right * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0.25}
                          max={1}
                          step={0.01}
                          value={imgSettings.cropRect.right}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            setImgSettings((s) => ({
                              ...s,
                              cropRect: {
                                ...s.cropRect,
                                right: Math.max(v, s.cropRect.left + 0.12),
                              },
                            }));
                          }}
                          className="w-full accent-teal-400"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <div className="flex justify-between text-[10px] text-slate-400">
                          <span>Top</span>
                          <span className="font-mono tabular-nums">
                            {Math.round(imgSettings.cropRect.top * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={0.75}
                          step={0.01}
                          value={imgSettings.cropRect.top}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            setImgSettings((s) => ({
                              ...s,
                              cropRect: {
                                ...s.cropRect,
                                top: Math.min(v, s.cropRect.bottom - 0.12),
                              },
                            }));
                          }}
                          className="w-full accent-teal-400"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <div className="flex justify-between text-[10px] text-slate-400">
                          <span>Bottom</span>
                          <span className="font-mono tabular-nums">
                            {Math.round(imgSettings.cropRect.bottom * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0.25}
                          max={1}
                          step={0.01}
                          value={imgSettings.cropRect.bottom}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            setImgSettings((s) => ({
                              ...s,
                              cropRect: {
                                ...s.cropRect,
                                bottom: Math.max(v, s.cropRect.top + 0.12),
                              },
                            }));
                          }}
                          className="w-full accent-teal-400"
                        />
                      </label>
                    </div>
                  </div>

                  {/* Cutout Strategy */}
                  <div className="space-y-1.5">
                    <span className="text-[11px] font-medium text-slate-400">Cutout Engine</span>
                    <div className="grid grid-cols-4 gap-1 p-1 rounded-lg bg-[#0d0f15] border border-white/8">
                      {(
                        [
                          { id: 'ai_foreground', label: 'AI Subject' },
                          { id: 'auto_flood', label: 'Color Flood' },
                          { id: 'full_relief', label: 'Full' },
                          { id: 'oval_vignette', label: 'Oval' },
                        ] as const
                      ).map((mode) => (
                        <button
                          key={mode.id}
                          type="button"
                          onClick={() =>
                            setImgSettings((s) => ({
                              ...s,
                              maskMode: mode.id,
                              bgRemoved: mode.id !== 'full_relief',
                            }))
                          }
                          className={`py-1.5 px-1 rounded-md text-[10px] font-medium transition-colors whitespace-nowrap ${
                            imgSettings.maskMode === mode.id
                              ? 'bg-teal-500/20 text-teal-300 border border-teal-500/35'
                              : 'text-slate-400 hover:text-white border border-transparent'
                          }`}
                        >
                          {mode.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Zoom, Threshold, Depth, and Tone */}
                  <div className="space-y-2.5 text-xs">
                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Crop Zoom</span>
                        <span className="font-mono tabular-nums text-slate-200">
                          {imgSettings.cropZoom.toFixed(2)}×
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1.0}
                        max={2.4}
                        step={0.05}
                        value={imgSettings.cropZoom}
                        onChange={(e) =>
                          setImgSettings((s) => ({ ...s, cropZoom: Number(e.target.value) }))
                        }
                        className="w-full accent-teal-400"
                      />
                    </div>

                    {(imgSettings.maskMode === 'auto_flood' ||
                      imgSettings.maskMode === 'ai_foreground') && (
                      <div>
                        <div className="flex justify-between text-slate-400 mb-1">
                          <span>Background Edge Tolerance</span>
                          <span className="font-mono tabular-nums text-slate-200">
                            {imgSettings.bgThreshold}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={10}
                          max={110}
                          value={imgSettings.bgThreshold}
                          onChange={(e) =>
                            setImgSettings((s) => ({ ...s, bgThreshold: Number(e.target.value) }))
                          }
                          className="w-full accent-teal-400"
                        />
                      </div>
                    )}

                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Volumetric Depth (H3.5)</span>
                        <span className="font-mono tabular-nums text-slate-200">
                          {imgSettings.reliefDepth.toFixed(2)}×
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.3}
                        max={2.2}
                        step={0.05}
                        value={imgSettings.reliefDepth}
                        onChange={(e) =>
                          setImgSettings((s) => ({ ...s, reliefDepth: Number(e.target.value) }))
                        }
                        className="w-full accent-teal-400"
                      />
                    </div>

                    <div className="grid grid-cols-3 gap-2">
                      <label className="space-y-0.5">
                        <span className="text-[10px] text-slate-400 block">Bright</span>
                        <input
                          type="range"
                          min={50}
                          max={160}
                          value={imgSettings.brightness}
                          onChange={(e) =>
                            setImgSettings((s) => ({ ...s, brightness: Number(e.target.value) }))
                          }
                          className="w-full accent-teal-400"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <span className="text-[10px] text-slate-400 block">Contrast</span>
                        <input
                          type="range"
                          min={50}
                          max={160}
                          value={imgSettings.contrast}
                          onChange={(e) =>
                            setImgSettings((s) => ({ ...s, contrast: Number(e.target.value) }))
                          }
                          className="w-full accent-teal-400"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <span className="text-[10px] text-slate-400 block">Saturate</span>
                        <input
                          type="range"
                          min={0}
                          max={180}
                          value={imgSettings.saturation}
                          onChange={(e) =>
                            setImgSettings((s) => ({ ...s, saturation: Number(e.target.value) }))
                          }
                          className="w-full accent-teal-400"
                        />
                      </label>
                    </div>

                    <label className="flex items-center justify-between pt-1">
                      <span className="text-slate-400">Symmetrical Back Volume</span>
                      <input
                        type="checkbox"
                        checked={imgSettings.mirrorBack}
                        onChange={(e) =>
                          setImgSettings((s) => ({ ...s, mirrorBack: e.target.checked }))
                        }
                        className="w-4 h-4 accent-teal-400"
                      />
                    </label>
                  </div>

                  {/* Quick 1-click Auto BG Remove + Crop */}
                  <div className="space-y-1.5 pt-1 border-t border-white/8">
                    <button
                      type="button"
                      disabled={!frontImage || isRemovingBg}
                      onClick={() => void handleOneClickPrepAndUnlock()}
                      className="w-full py-2 px-3 rounded-lg bg-teal-500/20 hover:bg-teal-500/30 border border-teal-500/40 text-teal-200 text-xs font-semibold transition-colors disabled:opacity-40 whitespace-nowrap"
                    >
                      {isRemovingBg ? 'Removing Background & Cropping...' : 'Auto Remove BG & Tight Crop'}
                    </button>
                    <button
                      type="button"
                      disabled={!frontImage}
                      onClick={handleConfirmImagePrep}
                      className="w-full py-1.5 px-3 rounded-lg bg-[#1c2230] hover:bg-[#252d40] border border-white/15 text-[11px] font-medium text-slate-200 transition-colors whitespace-nowrap"
                    >
                      Done Editing Cutout · Return to Model
                    </button>
                  </div>
                </div>
              )}

              {activeTool === 'segment' && (
                <div className="space-y-4 text-xs">
                  <div>
                    <div className="flex justify-between text-slate-400 mb-1">
                      <span>Exploded View Separation</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {Math.round(explodeAmount * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.02}
                      value={explodeAmount}
                      onChange={(e) => setExplodeAmount(Number(e.target.value))}
                      className="w-full accent-teal-400"
                    />
                  </div>

                  <div className="space-y-2 pt-2 border-t border-white/8">
                    <span className="text-slate-400 block">Semantic Part Groups</span>
                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setPartOverrides((prev) => {
                            const next = { ...prev };
                            for (const p of partStates) next[p.id] = { ...next[p.id], visible: true };
                            return next;
                          });
                        }}
                        className="px-2.5 py-1 rounded-md bg-[#1c212e] hover:bg-[#262d3f] text-slate-200"
                      >
                        Show All
                      </button>
                      {uniqueGroups.map((grp) => (
                        <button
                          key={grp}
                          type="button"
                          onClick={() => handleIsolateGroup(grp)}
                          className="px-2.5 py-1 rounded-md bg-[#0e1118] hover:bg-teal-500/20 border border-white/10 text-slate-300"
                        >
                          {grp}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-2 pt-2 border-t border-white/8">
                    <label className="text-slate-400 block">AI Custom Segmentation</label>
                    <input
                      type="text"
                      value={segmentPrompt}
                      onChange={(e) => setSegmentPrompt(e.target.value)}
                      placeholder="e.g. separate bow frame from arrow"
                      className="w-full rounded-lg bg-[#0e1118] border border-white/10 px-3 py-2 text-xs text-slate-200"
                    />
                    <button
                      type="button"
                      disabled={isSegmenting || !segmentPrompt.trim()}
                      onClick={handleSegmentByPrompt}
                      className="w-full py-2 rounded-lg bg-[#1e2433] hover:bg-[#283044] border border-white/10 font-medium text-white disabled:opacity-40"
                    >
                      {isSegmenting ? 'Grouping parts...' : 'Regroup Parts with AI'}
                    </button>
                  </div>
                </div>
              )}

              {activeTool === 'retopo' && (
                <div className="space-y-4 text-xs">
                  <div className="space-y-2">
                    <span className="text-slate-400 block">Target Mesh Density</span>
                    <div className="grid grid-cols-2 gap-1.5">
                      {(
                        [
                          { id: 'draft', label: 'Draft (30K)' },
                          { id: 'standard', label: 'Standard (120K)' },
                          { id: 'high', label: 'High (400K)' },
                          { id: 'ultra', label: 'H3.5 Ultra (1M+)' },
                          { id: 'cinema', label: 'H3.5 Max (5M+)' },
                        ] as const
                      ).map((lvl) => (
                        <button
                          key={lvl.id}
                          type="button"
                          onClick={() => setDetail(lvl.id)}
                          className={`py-2 px-2 rounded-lg border font-medium transition-colors whitespace-nowrap ${
                            lvl.id === 'cinema' ? 'col-span-2' : ''
                          } ${
                            detail === lvl.id
                              ? 'bg-teal-500/20 border-teal-500/40 text-teal-300'
                              : 'bg-[#0e1118] border-white/10 text-slate-300 hover:text-white'
                          }`}
                        >
                          {lvl.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <label className="flex items-center justify-between pt-2 border-t border-white/8">
                    <span className="text-slate-400">Flat Faceted Shading</span>
                    <input
                      type="checkbox"
                      checked={flatShading}
                      onChange={(e) => setFlatShading(e.target.checked)}
                      className="w-4 h-4 accent-teal-400"
                    />
                  </label>

                  <div className="space-y-2 pt-2 border-t border-white/8">
                    <span className="text-slate-400 block">Topology Inspection</span>
                    <div className="grid grid-cols-3 gap-1.5">
                      {(
                        [
                          { id: 'pbr', label: 'Shaded' },
                          { id: 'quad', label: 'Quad Edge' },
                          { id: 'wireframe', label: 'Wireframe' },
                        ] as const
                      ).map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setRenderStyle(m.id)}
                          className={`py-2 rounded-lg border font-medium ${
                            renderStyle === m.id
                              ? 'bg-teal-500/20 border-teal-500/40 text-teal-300'
                              : 'bg-[#0e1118] border-white/10 text-slate-300'
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="p-3 rounded-lg bg-[#0e1118] border border-white/8 space-y-1.5">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Triangles</span>
                      <span className="font-mono tabular-nums text-white">
                        {meshStats.triangles.toLocaleString()}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Approx. Quads</span>
                      <span className="font-mono tabular-nums text-white">
                        {meshStats.quadsApprox.toLocaleString()}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Vertices</span>
                      <span className="font-mono tabular-nums text-white">
                        {meshStats.vertices.toLocaleString()}
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {activeTool === 'uv' && (
                <div className="space-y-4 text-xs">
                  <div className="grid grid-cols-2 gap-1.5 p-1 rounded-lg bg-[#0d0f15] border border-white/8">
                    <button
                      type="button"
                      onClick={() => setUvMode('atlas')}
                      className={`py-1.5 rounded-md font-medium ${
                        uvMode === 'atlas' ? 'bg-[#1c212e] text-white' : 'text-slate-400'
                      }`}
                    >
                      UV Islands
                    </button>
                    <button
                      type="button"
                      onClick={() => setUvMode('checker')}
                      className={`py-1.5 rounded-md font-medium ${
                        uvMode === 'checker' ? 'bg-[#1c212e] text-white' : 'text-slate-400'
                      }`}
                    >
                      UV Checker
                    </button>
                  </div>

                  <canvas
                    ref={uvCanvasRef}
                    width={280}
                    height={280}
                    className="w-full aspect-square rounded-lg border border-white/10 bg-[#12151c]"
                  />

                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Every parametric and sculpted part carries normalized [0..1] UV coordinates compatible with Blender, Unreal, and Unity.
                  </p>
                </div>
              )}

              {activeTool === 'texture' && (
                <div className="space-y-4 text-xs">
                  <div className="space-y-2">
                    <span className="text-slate-400 block">Studio Environment</span>
                    <div className="grid grid-cols-3 gap-1.5">
                      {(['studio', 'daylight', 'sunset', 'night', 'white'] as const).map((env) => (
                        <button
                          key={env}
                          type="button"
                          onClick={() => setEnvPreset(env)}
                          className={`py-1.5 rounded-md border font-medium ${
                            envPreset === env
                              ? 'bg-teal-500/20 border-teal-500/40 text-teal-300'
                              : 'bg-[#0e1118] border-white/10 text-slate-300'
                          }`}
                        >
                          {env.charAt(0).toUpperCase() + env.slice(1)}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-slate-400 mb-1">
                      <span>Exposure</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {exposure.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.5}
                      max={2.0}
                      step={0.05}
                      value={exposure}
                      onChange={(e) => setExposure(Number(e.target.value))}
                      className="w-full accent-teal-400"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-slate-400 mb-1">
                      <span>Camera FOV</span>
                      <span className="font-mono tabular-nums text-slate-200">{fov}°</span>
                    </div>
                    <input
                      type="range"
                      min={22}
                      max={75}
                      step={1}
                      value={fov}
                      onChange={(e) => setFov(Number(e.target.value))}
                      className="w-full accent-teal-400"
                    />
                  </div>

                  <label className="flex items-center justify-between pt-2 border-t border-white/8">
                    <span className="text-slate-400">Procedural Surface Maps</span>
                    <input
                      type="checkbox"
                      checked={useTextures}
                      onChange={(e) => setUseTextures(e.target.checked)}
                      className="w-4 h-4 accent-teal-400"
                    />
                  </label>

                  <label className="flex items-center justify-between">
                    <span className="text-slate-400">Floor Grid</span>
                    <input
                      type="checkbox"
                      checked={showGrid}
                      onChange={(e) => setShowGrid(e.target.checked)}
                      className="w-4 h-4 accent-teal-400"
                    />
                  </label>

                  <label className="flex items-center justify-between">
                    <span className="text-slate-400">World Axis Gizmo</span>
                    <input
                      type="checkbox"
                      checked={showAxes}
                      onChange={(e) => setShowAxes(e.target.checked)}
                      className="w-4 h-4 accent-teal-400"
                    />
                  </label>
                </div>
              )}

              {activeTool === 'rig' && (
                <div className="space-y-4 text-xs">
                  <p className="text-slate-400 leading-relaxed">
                    Inspect part pivot joints, hierarchical bone links, and turntable rotation.
                  </p>

                  <label className="flex items-center justify-between p-3 rounded-lg bg-[#0e1118] border border-white/8">
                    <span className="text-slate-200 font-medium">Skeleton &amp; Joint Cage</span>
                    <input
                      type="checkbox"
                      checked={showRigCage}
                      onChange={(e) => setShowRigCage(e.target.checked)}
                      className="w-4 h-4 accent-teal-400"
                    />
                  </label>

                  <label className="flex items-center justify-between p-3 rounded-lg bg-[#0e1118] border border-white/8">
                    <span className="text-slate-200 font-medium">Turntable Auto-Rotate</span>
                    <input
                      type="checkbox"
                      checked={autoRotate}
                      onChange={(e) => setAutoRotate(e.target.checked)}
                      className="w-4 h-4 accent-teal-400"
                    />
                  </label>
                </div>
              )}

              {activeTool === 'print' && (
                <div className="space-y-4 text-xs">
                  <div>
                    <div className="flex justify-between text-slate-400 mb-1">
                      <span>Target Print Height</span>
                      <span className="font-mono tabular-nums text-white">{targetHeightMm} mm</span>
                    </div>
                    <input
                      type="range"
                      min={30}
                      max={300}
                      step={5}
                      value={targetHeightMm}
                      onChange={(e) => setTargetHeightMm(Number(e.target.value))}
                      className="w-full accent-teal-400"
                    />
                  </div>

                  <div className="p-3 rounded-xl bg-[#0e1118] border border-white/8 space-y-2">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Bounding Box</span>
                      <span className="font-mono tabular-nums text-white">
                        {meshStats.dimensionsMm.width} × {meshStats.dimensionsMm.height} ×{' '}
                        {meshStats.dimensionsMm.depth} mm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Estimated Volume</span>
                      <span className="font-mono tabular-nums text-white">
                        {meshStats.volumeCm3} cm³
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Surface Area</span>
                      <span className="font-mono tabular-nums text-white">
                        {meshStats.surfaceAreaCm2} cm²
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Open Boundary Edges</span>
                      <span className="font-mono tabular-nums text-teal-300">
                        {meshStats.openEdges} ({meshStats.isWatertight ? 'Watertight' : 'Check seams'})
                      </span>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => handleExport('stl')}
                    className="w-full py-2.5 rounded-lg bg-teal-500 hover:bg-teal-400 text-[#071312] font-semibold transition-colors"
                  >
                    Download Scaled STL ({targetHeightMm} mm)
                  </button>
                </div>
              )}
            </div>

            {/* Pinned Generate Action Footer */}
            <div className="p-4 border-t border-white/8 bg-[#11141c] space-y-2.5">
              {genError && (
                <div className="rounded-lg bg-rose-500/10 border border-rose-500/25 p-2.5 space-y-2">
                  <p className="text-[11px] text-rose-300 leading-snug break-words">{genError}</p>
                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      type="button"
                      onClick={() => setSettingsOpen(true)}
                      className="text-[11px] font-semibold text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
                    >
                      Connect Colab / Kaggle GPU URL
                    </button>
                    <a
                      href={`${import.meta.env.BASE_URL}notebooks/forma3d_gpu_worker.ipynb`}
                      download="forma3d_gpu_worker.ipynb"
                      className="text-[11px] font-semibold text-teal-300 hover:text-teal-200 underline underline-offset-2"
                    >
                      Download Colab / Kaggle Notebook (.ipynb)
                    </a>
                    {frontImage && engine !== 'multiview_sdf' && genMode !== 'text' && (
                      <button
                        type="button"
                        onClick={() => {
                          setEngine('multiview_sdf');
                          runGeneration(undefined, undefined, 'multiview_sdf');
                        }}
                        className="text-[11px] font-medium text-slate-300 hover:text-white underline underline-offset-2"
                      >
                        Try Local 4-View SDF
                      </button>
                    )}
                  </div>
                </div>
              )}

              {(isGenerating || genProgress === 100) && (
                <div className="space-y-1.5">
                  <div className="h-1.5 rounded-full bg-[#1e2330] overflow-hidden">
                    <div
                      className="h-full bg-teal-400 transition-all duration-200"
                      style={{ width: `${genProgress}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-slate-400 font-mono tabular-nums">
                    <span className="truncate">{genStage}</span>
                    <span>
                      {genProgress}% · {elapsedSec.toFixed(1)}s
                    </span>
                  </div>
                </div>
              )}

              <button
                type="button"
                disabled={isGenerating || isRemovingBg || isSynthesizingViews}
                onClick={() => runGeneration()}
                className="w-full flex items-center justify-center gap-2 py-3 px-4 rounded-xl bg-teal-500 hover:bg-teal-400 text-[#071312] font-semibold text-sm transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
              >
                {isGenerating ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Reconstructing 360° 3D...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Generate 3D Model
                  </>
                )}
              </button>
            </div>
          </aside>
        )}

        {/* Center 3D Viewport */}
        <main className="flex-1 min-w-0 relative flex flex-col">
          {/* Quiet unboxed top-left model summary & drawer reopen (truncated so it never collides with top-right HUD) */}
          <div className="absolute top-3 left-3 z-20 flex items-start gap-2 pointer-events-none max-w-[min(360px,42%)]">
            {!drawerOpen && (
              <button
                type="button"
                onClick={() => setDrawerOpen(true)}
                className="pointer-events-auto p-2 rounded-lg bg-[#151821] border border-white/10 text-slate-300 hover:text-white transition-colors shrink-0"
                title="Open generator panel"
              >
                <PanelLeftOpen className="w-4 h-4" />
              </button>
            )}
            <div className="px-3 py-1.5 rounded-lg bg-[#151821]/90 border border-white/8 min-w-0">
              <h1 className="text-sm font-semibold text-white leading-tight truncate">
                {!hasLoadedModel && !hasCustomPhoto
                  ? 'Forma3D Studio'
                  : hasCustomPhoto && !customModelGenerated
                    ? recognition?.subjectName || 'Uploaded Image · Cutout & Crop Stage'
                    : activeBlueprint.title}
              </h1>
              <div className="text-[11px] text-slate-400 mt-0.5 tabular-nums truncate">
                {!hasLoadedModel && !hasCustomPhoto
                  ? 'Upload an image on the left to start your 4-view & 3D workflow'
                  : hasCustomPhoto && !customModelGenerated
                    ? `${imgSettings.bgRemoved ? 'BG Removed' : 'Original BG'} · Click Generate 3D Model when ready`
                    : `${activeBlueprint.category
                        .replace(/_/g, ' ')
                        .replace(/\b\w/g, (c) => c.toUpperCase())} · ${meshStats.partsCount} parts · ${meshStats.triangles.toLocaleString()} tris${
                        activeBlueprint.generationMs
                          ? ` · ${(activeBlueprint.generationMs / 1000).toFixed(1)}s`
                          : ''
                      }`}
              </div>
            </div>
          </div>

          {/* Step-by-step 2D Prep + 4-View Turnaround Studio Overlay before user clicks Generate 3D Model */}
          {hasCustomPhoto && !customModelGenerated && !isGenerating && genMode !== 'text' && frontImage && (
            <div className="absolute inset-0 z-30 bg-[#141720] flex flex-col items-center justify-center p-5 pt-16 pb-10 overflow-y-auto select-none">
              <div className="w-full max-w-[680px] flex flex-col items-center gap-3.5">
                {/* Main Active Angle Preview */}
                <div
                  className="relative w-full max-w-[420px] max-h-[42vh] aspect-square rounded-2xl border border-white/12 overflow-hidden flex items-center justify-center shadow-2xl"
                  style={{
                    backgroundImage:
                      'linear-gradient(45deg, #1b202c 25%, transparent 25%), linear-gradient(-45deg, #1b202c 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #1b202c 75%), linear-gradient(-45deg, transparent 75%, #1b202c 75%)',
                    backgroundSize: '20px 20px',
                    backgroundPosition: '0 0, 0 10px, 10px -10px, -10px 0',
                    backgroundColor: '#10131b',
                  }}
                >
                  {(() => {
                    const frontSrc =
                      (imgSettings.bgRemoved && cutoutPreview
                        ? cutoutPreview
                        : editedFrontImage ?? frontImage) ?? '';
                    const activeSrc =
                      activePreviewAngle === 'front'
                        ? frontSrc
                        : turnaround[activePreviewAngle].cutoutUrl ||
                          turnaround[activePreviewAngle].rawUrl ||
                          frontSrc;
                    const activeBusy =
                      (activePreviewAngle === 'front' && isRemovingBg) ||
                      turnaround[activePreviewAngle].status === 'generating';

                    return (
                      <>
                        <img
                          src={activeSrc}
                          alt={`${activePreviewAngle} turnaround preview`}
                          referrerPolicy="no-referrer"
                          className="max-w-full max-h-full object-contain p-3"
                        />
                        <span className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-black/75 text-[10px] font-medium text-slate-200 uppercase tracking-wider">
                          {activePreviewAngle === 'front'
                            ? 'Front · 0°'
                            : activePreviewAngle === 'back'
                              ? 'Back · 180°'
                              : activePreviewAngle === 'left'
                                ? 'Left · 90°'
                                : 'Right · -90°'}
                        </span>
                        {activeBusy && (
                          <div className="absolute inset-0 bg-black/65 flex flex-col items-center justify-center gap-2 text-xs text-teal-200 font-medium">
                            <Loader2 className="w-6 h-6 animate-spin text-teal-400" />
                            {activePreviewAngle === 'front'
                              ? 'Running RMBG-1.4 neural segmentation...'
                              : `Synthesizing ${activePreviewAngle} turnaround view...`}
                          </div>
                        )}
                      </>
                    );
                  })()}
                </div>

                {/* Unboxed Deep Semantic Summary */}
                {recognition && (
                  <p className="text-[11px] text-slate-400 text-center max-w-xl leading-relaxed">
                    <span className="text-slate-200 font-medium">
                      {recognition.subjectClass || recognition.category}
                    </span>
                    {recognition.materialPalette && recognition.materialPalette.length > 0
                      ? ` · ${recognition.materialPalette.slice(0, 3).join(', ')}`
                      : ''}
                    {recognition.backViewDescription
                      ? ` · Rear AI plan: ${recognition.backViewDescription}`
                      : ''}
                  </p>
                )}

                {/* 4-View Turnaround Preview Strip */}
                <div className="w-full grid grid-cols-4 gap-2.5">
                  {(
                    [
                      { id: 'front' as const, label: 'Front · 0°' },
                      { id: 'back' as const, label: 'Back · 180°' },
                      { id: 'left' as const, label: 'Left · 90°' },
                      { id: 'right' as const, label: 'Right · -90°' },
                    ]
                  ).map((slot) => {
                    const isFront = slot.id === 'front';
                    const state = turnaround[slot.id];
                    const thumbSrc = isFront
                      ? (imgSettings.bgRemoved && cutoutPreview
                          ? cutoutPreview
                          : editedFrontImage ?? frontImage) ?? null
                      : state.cutoutUrl || state.rawUrl;
                    const isSelected = activePreviewAngle === slot.id;
                    const isBusy = isFront ? isRemovingBg : state.status === 'generating';

                    return (
                      <div
                        key={slot.id}
                        className={`rounded-xl border transition-colors overflow-hidden bg-[#10131b] ${
                          isSelected
                            ? 'border-teal-400/70'
                            : 'border-white/10 hover:border-white/25'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => setActivePreviewAngle(slot.id)}
                          className="relative w-full aspect-square flex items-center justify-center overflow-hidden"
                          style={{
                            backgroundImage:
                              'linear-gradient(45deg, #1b202c 25%, transparent 25%), linear-gradient(-45deg, #1b202c 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #1b202c 75%), linear-gradient(-45deg, transparent 75%, #1b202c 75%)',
                            backgroundSize: '12px 12px',
                            backgroundPosition: '0 0, 0 6px, 6px -6px, -6px 0',
                          }}
                        >
                          {thumbSrc ? (
                            <>
                              <img
                                src={thumbSrc}
                                alt={slot.label}
                                referrerPolicy="no-referrer"
                                className="w-full h-full object-contain p-1.5"
                              />
                              {!isFront && state.status === 'ready' && (
                                <span
                                  className={`absolute top-1 left-1 px-1.5 py-0.5 rounded text-[8px] font-semibold uppercase tracking-wide ${
                                    state.source === 'ai_synthesized'
                                      ? 'bg-teal-500/80 text-[#071312]'
                                      : state.source === 'local_estimated'
                                        ? 'bg-indigo-500/80 text-white'
                                        : 'bg-black/75 text-slate-200'
                                  }`}
                                >
                                  {state.source === 'ai_synthesized'
                                    ? state.modelUsed?.includes('MV-Adapter')
                                      ? 'MV-Adapter HD'
                                      : state.modelUsed?.includes('Zero123')
                                        ? 'Zero123++'
                                        : 'Gemini AI'
                                    : state.source === 'local_estimated'
                                      ? 'Local Depth'
                                      : 'Upload'}
                                </span>
                              )}
                            </>
                          ) : (
                            <span className="text-[10px] text-slate-500 px-2 text-center">
                              {state.status === 'error'
                                ? 'Retry needed'
                                : 'Auto on Generate'}
                            </span>
                          )}
                          {isBusy && (
                            <div className="absolute inset-0 bg-black/65 flex items-center justify-center">
                              <Loader2 className="w-4 h-4 animate-spin text-teal-400" />
                            </div>
                          )}
                        </button>

                        <div className="px-2 py-1.5 bg-[#161a24] border-t border-white/8 flex items-center justify-between gap-1">
                          <span className="text-[10px] font-medium text-slate-300 truncate">
                            {slot.label}
                          </span>
                          {!isFront && (
                            <div className="flex items-center gap-1 shrink-0">
                              <button
                                type="button"
                                disabled={isSynthesizingViews || isRemovingBg || isGenerating}
                                onClick={() => void synthesizeTurnaroundAngles([slot.id])}
                                title={`Synthesize / Regenerate ${slot.label}`}
                                className="p-1 rounded hover:bg-white/10 text-teal-300 disabled:opacity-40"
                              >
                                <RefreshCw className="w-3 h-3" />
                              </button>
                              <label
                                title={`Upload custom ${slot.label} image`}
                                className="p-1 rounded hover:bg-white/10 text-slate-300 cursor-pointer"
                              >
                                <input
                                  type="file"
                                  accept="image/png,image/jpeg,image/webp"
                                  onChange={(e) => void handleAngleOverrideUpload(e, slot.id)}
                                  className="sr-only"
                                />
                                <Upload className="w-3 h-3" />
                              </label>
                            </div>
                          )}
                        </div>
                        {!isFront && state.error && (
                          <div className="px-2 pb-1 text-[9px] text-rose-300 truncate" title={state.error}>
                            {state.error}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {/* Primary Step Controls */}
                <div className="flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    disabled={isRemovingBg || isGenerating}
                    onClick={() => void handleNeuralRemoveBackground()}
                    className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg border text-xs font-semibold transition-colors disabled:opacity-45 ${
                      imgSettings.bgRemoved
                        ? 'bg-teal-500/20 border-teal-500/50 text-teal-200'
                        : 'bg-[#1c212e] hover:bg-[#252c3d] border-white/15 text-white'
                    }`}
                  >
                    <Eraser className="w-3.5 h-3.5" />
                    {imgSettings.bgRemoved ? 'BG Removed ✓' : 'Remove Background'}
                  </button>

                  <button
                    type="button"
                    disabled={isRemovingBg || isGenerating}
                    onClick={() => void handleApplyAutoCrop()}
                    className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#1c212e] hover:bg-[#252c3d] border border-white/15 text-xs font-semibold text-white transition-colors disabled:opacity-45"
                  >
                    <Crop className="w-3.5 h-3.5" />
                    Crop Subject
                  </button>

                  <button
                    type="button"
                    disabled={isSynthesizingViews || isRemovingBg || isGenerating}
                    onClick={() => void synthesizeTurnaroundAngles(['back', 'left', 'right'])}
                    className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#1c212e] hover:bg-[#252c3d] border border-teal-500/35 text-xs font-semibold text-teal-200 transition-colors disabled:opacity-45"
                  >
                    {isSynthesizingViews ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Eye className="w-3.5 h-3.5" />
                    )}
                    {isSynthesizingViews ? 'Synthesizing Views...' : 'Synthesize 4 Views'}
                  </button>

                  <button
                    type="button"
                    disabled={isGenerating || isRemovingBg || isSynthesizingViews}
                    onClick={() => runGeneration()}
                    className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-teal-500 hover:bg-teal-400 text-[#071312] text-xs font-semibold transition-colors disabled:opacity-45"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    Generate 3D Model
                  </button>
                </div>

                {synthNotice && (
                  <div className="flex flex-wrap items-center justify-center gap-2 px-3 py-2 rounded-lg bg-indigo-500/12 border border-indigo-400/30 text-[11px] text-indigo-200 max-w-xl text-center">
                    <span>{synthNotice}</span>
                    {!apiReady && (
                      <button
                        type="button"
                        onClick={() => setSettingsOpen(true)}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-teal-500/20 hover:bg-teal-500/30 border border-teal-400/40 text-teal-200 font-semibold text-[10px]"
                      >
                        <KeyRound className="w-3 h-3" />
                        Add Gemini Key
                      </button>
                    )}
                  </div>
                )}

                <p className="text-[11px] text-slate-400 text-center max-w-lg">
                  Remove BG &amp; Crop cleanly, preview or synthesize Back/Left/Right views (or click Generate 3D Model to run the full 360° reconstruction automatically).
                </p>
              </div>
            </div>
          )}

          {printCheckNote && (
            <div className="absolute top-16 left-3 z-20 flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#151821]/95 border border-teal-500/40 text-[11px] text-teal-200 shadow-xl">
              <CheckCircle2 className="w-3.5 h-3.5 text-teal-400 shrink-0" />
              <span>{printCheckNote}</span>
              <button
                type="button"
                onClick={() => setPrintCheckNote(null)}
                className="ml-1 text-slate-400 hover:text-white"
              >
                ×
              </button>
            </div>
          )}

          <Viewport3D
            ref={viewportRef}
            modelGroup={modelGroup}
            renderStyle={renderStyle}
            envPreset={envPreset}
            exposure={exposure}
            fov={fov}
            explodeAmount={explodeAmount}
            showGrid={showGrid}
            showAxes={showAxes}
            showRigCage={showRigCage}
            autoRotate={autoRotate}
            selectedPartId={selectedPartId}
            transformMode={transformMode}
            modelTransform={modelTransform}
            referenceThumbUrl={cutoutPreview ?? editedFrontImage ?? frontImage}
            trianglesCount={meshStats.triangles}
            verticesCount={meshStats.vertices}
            isWatertight={meshStats.isWatertight}
            canUndo={historyIdx > 0}
            canRedo={historyIdx < history.length - 1}
            onSelectPart={setSelectedPartId}
            onChangeRenderStyle={setRenderStyle}
            onChangeEnvPreset={setEnvPreset}
            onToggleGrid={() => setShowGrid((g) => !g)}
            onToggleAutoRotate={() => setAutoRotate((r) => !r)}
            onChangeTransformMode={setTransformMode}
            onTransformChange={setModelTransform}
            onResetTransform={() => setModelTransform(DEFAULT_MODEL_TRANSFORM)}
            onUndo={() => setHistoryIdx((i) => Math.max(0, i - 1))}
            onRedo={() => setHistoryIdx((i) => Math.min(history.length - 1, i + 1))}
            onRegenerate={() => void runGeneration()}
            onEditMesh={() => {
              setActiveTool('retopo');
              setDrawerOpen(true);
            }}
            onOpenPrint={() => {
              setActiveTool('print');
              setDrawerOpen(true);
            }}
            onCheckPrintability={handleCheckPrintability}
            onOpenExport={() => setExportModalOpen(true)}
            isGenerating={isGenerating}
            elapsedSec={Math.floor(elapsedSec)}
            genProgress={genProgress}
            genStage={genStage}
            detectedSubjectNames={(recognition?.detectedSubjects ?? []).map((s) => s.name)}
            generationViewpoints={[
              {
                id: 'front',
                label: 'Front 0°',
                imageUrl: cutoutPreview ?? editedFrontImage ?? frontImage,
                status: 'ready',
                preset: 'front',
              },
              {
                id: 'back',
                label: 'Back 180°',
                imageUrl: turnaround.back.cutoutUrl ?? turnaround.back.rawUrl ?? backImage,
                status: turnaround.back.status === 'idle' && backImage ? 'ready' : turnaround.back.status,
                preset: 'back',
              },
              {
                id: 'left',
                label: 'Left 90°',
                imageUrl: turnaround.left.cutoutUrl ?? turnaround.left.rawUrl ?? leftImage,
                status: turnaround.left.status === 'idle' && leftImage ? 'ready' : turnaround.left.status,
                preset: 'left',
              },
              {
                id: 'right',
                label: 'Right -90°',
                imageUrl: turnaround.right.cutoutUrl ?? turnaround.right.rawUrl ?? rightImage,
                status: turnaround.right.status === 'idle' && rightImage ? 'ready' : turnaround.right.status,
                preset: 'right',
              },
            ]}
          />
        </main>

        {/* Right Inspector */}
        <RightInspector
          parts={partStates}
          selectedPartId={selectedPartId}
          soloPartId={soloPartId}
          stats={meshStats}
          targetHeightMm={targetHeightMm}
          exportBusy={exportBusy}
          modelTransform={modelTransform}
          transformMode={transformMode}
          assets={sessionAssets}
          activeAssetId={activeBlueprint.id}
          onSelectPart={setSelectedPartId}
          onTogglePartVisibility={handleToggleVisibility}
          onToggleSoloPart={handleToggleSolo}
          onUpdatePartMaterial={handleUpdatePartMaterial}
          onResetParts={() => {
            setPartOverrides({});
            setSoloPartId(null);
            setSelectedPartId(null);
          }}
          onChangeTransformMode={setTransformMode}
          onTransformChange={setModelTransform}
          onResetTransform={() => setModelTransform(DEFAULT_MODEL_TRANSFORM)}
          onSelectAsset={handleSelectAsset}
          onOpenExport={() => setExportModalOpen(true)}
          onExport={handleExport}
        />
      </div>

      <SamplesDrawer
        open={samplesOpen}
        onClose={() => {
          setSamplesOpen(false);
          setTopSection('workspace');
        }}
        onLoadPreset={handleLoadPreset}
        onRunAiOnPreset={handleRunAiOnPreset}
      />

      <CheckPeopleModal
        open={checkPeopleOpen}
        isPreparing={isRemovingBg || isAnalyzingImage}
        cutoutDataUrl={
          (imgSettings.bgRemoved && cutoutPreview) ||
          imgSettings.neuralCutoutUrl ||
          editedFrontImage ||
          frontImage
        }
        detectedSubjects={recognition?.detectedSubjects ?? imgSettings.aiRecognition?.detectedSubjects ?? []}
        savedMap={savedPersonMap}
        onClose={() => setCheckPeopleOpen(false)}
        onApply={(isolated, map) => {
          setVerifiedPersonCutouts(isolated);
          setSavedPersonMap(map);
          setSplitSubjectsWithAi(true);
        }}
        onReanalyzeWithGemini={() => {
          const target =
            (imgSettings.bgRemoved && cutoutPreview) ||
            imgSettings.neuralCutoutUrl ||
            editedFrontImage ||
            frontImage;
          if (target) void analyzeUploadedImage(target);
        }}
      />

      <PipelineModal
        open={pipelineOpen}
        onClose={() => {
          setPipelineOpen(false);
          setTopSection('workspace');
        }}
        apiReady={apiReady}
        capabilities={capabilities}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        capabilities={capabilities}
        onSaved={refreshCapabilities}
      />

      <ExportModal
        open={exportModalOpen}
        onClose={() => setExportModalOpen(false)}
        modelTitle={
          hasCustomPhoto ? prompt.trim() || 'Uploaded Photo 3D' : activeBlueprint.title
        }
        stats={meshStats}
        targetHeightMm={targetHeightMm}
        modelTransform={modelTransform}
        exportBusy={exportBusy}
        onChangeTargetHeightMm={(mm) =>
          setTargetHeightMm(Math.max(10, Math.round(mm / Math.max(0.15, modelTransform.scale[1]))))
        }
        onTransformChange={setModelTransform}
        onExport={handleExport}
      />
    </div>
  );
}
