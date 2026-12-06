export type SubjectCategory =
  | 'auto'
  | 'object'
  | 'material'
  | 'anime'
  | 'game_character'
  | 'person'
  | 'animal'
  | 'weapon'
  | 'furniture'
  | 'toy'
  | 'vehicle'
  | 'group';

export type GenerationMode = 'single' | 'multiview' | 'group' | 'text';
export type GenerationEngine =
  | 'auto'
  | 'multiview_sdf'
  | 'tripo_cloud'
  | 'fal_cloud'
  | 'kaggle_cloud'
  | 'hf_cloud'
  | 'structural'
  | 'photosculpt'
  | 'hybrid';
export type DetailLevel = 'draft' | 'standard' | 'high' | 'ultra' | 'cinema';
export type QualityTier = 'fast' | 'balanced' | 'cinema';
export type TurnaroundAngle = 'front' | 'back' | 'left' | 'right';

export type MaterialFinish =
  | 'wood'
  | 'metal'
  | 'skin'
  | 'fabric'
  | 'plastic'
  | 'glass'
  | 'leather'
  | 'snakeskin'
  | 'butterfly_leather'
  | 'stone'
  | 'ceramic';

export type GeometryKind =
  | 'lathe'
  | 'extrude'
  | 'tube'
  | 'torus_arc'
  | 'box'
  | 'cylinder'
  | 'sphere'
  | 'capsule'
  | 'cone';

export interface PartMaterial {
  colorHex: string;
  roughness: number;
  metalness: number;
  clearcoat?: number;
  finish: MaterialFinish;
}

export interface PartGeometryParams {
  width?: number;
  height?: number;
  depth?: number;
  radiusTop?: number;
  radiusBottom?: number;
  bevel?: number;
  arcDeg?: number;
  lathePoints?: Array<[number, number]>;
  extrudePoints?: Array<[number, number]>;
  tubePoints?: Array<[number, number, number]>;
  tubeRadius?: number;
  tubeEndRadius?: number;
}

export interface BlueprintPart {
  id: string;
  name: string;
  groupLabel?: string;
  role: 'primary' | 'secondary' | 'accent';
  geometryType: GeometryKind;
  position: [number, number, number];
  rotationDeg: [number, number, number];
  scale: [number, number, number];
  mirrorX?: boolean;
  params: PartGeometryParams;
  material: PartMaterial;
}

export interface DepthProfile {
  frontBulge: number;
  thicknessRatio: number;
  silhouetteSharpness: number;
  smoothness: number;
}

export interface ForegroundPolygon {
  points: Array<[number, number]>;
  isHole?: boolean;
  depthWeight?: number;
}

export type DepthZone =
  | 'head_hair'
  | 'face'
  | 'torso'
  | 'arms'
  | 'legs'
  | 'weapon'
  | 'frame'
  | 'accessory';

export interface DepthLayerRegion {
  label: string;
  bbox: [number, number, number, number];
  depthBoost: number;
  zOffset?: number;
  zone?: DepthZone;
}

export interface BackSynthesisHints {
  hairOrTopColorHex?: string;
  upperBodyColorHex?: string;
  lowerBodyColorHex?: string;
  backDescription?: string;
}

export interface DetectedSceneSubject {
  id: string;
  name: string;
  role: string;
  bodyBuild?: string;
  hairDescription?: string;
  depthLayer: 'foreground' | 'midground' | 'background';
  bbox: [number, number, number, number];
  xOffset: number;
  zOffset: number;
  relativeScale: number;
}

export interface ImageRecognitionResult {
  subjectName: string;
  category: Exclude<SubjectCategory, 'auto'>;
  subjectClass?: string;
  recognitionSource?: 'gemini_vision' | 'local_clip';
  modelUsed?: string;
  confidence?: number;
  roomContext?: string;
  detectedSubjects?: DetectedSceneSubject[];
  recognizedElements: string[];
  foregroundDescription: string;
  anatomyAndStructure?: string;
  backViewDescription?: string;
  sideProfileDescription?: string;
  materialPalette?: string[];
  estimatedDepthRatio?: number;
  hasBusyBackground: boolean;
  subjectBbox: [number, number, number, number];
  foregroundPolygons: ForegroundPolygon[];
  depthLayers: DepthLayerRegion[];
  bgHintColors: string[];
  fgHintColors: string[];
  backHints?: BackSynthesisHints;
}

export interface TurnaroundViewState {
  rawUrl: string | null;
  cutoutUrl: string | null;
  depthUrl: string | null;
  status: 'idle' | 'generating' | 'ready' | 'error';
  source: 'uploaded' | 'ai_synthesized' | 'local_estimated';
  modelUsed?: string | null;
  error?: string | null;
}

export type TurnaroundViewSet = Record<TurnaroundAngle, TurnaroundViewState>;

export interface TurnaroundAssetData {
  frontCutoutUrl?: string | null;
  backCutoutUrl?: string | null;
  leftCutoutUrl?: string | null;
  rightCutoutUrl?: string | null;
  frontDepthUrl?: string | null;
  backDepthUrl?: string | null;
  leftDepthUrl?: string | null;
  rightDepthUrl?: string | null;
  estimatedDepthRatio?: number;
}

export interface SceneSubjectAsset {
  id: string;
  name: string;
  role?: string;
  glbUrl: string;
  cutoutUrl?: string | null;
  turnaroundViews?: TurnaroundAssetData | null;
  xOffset: number;
  zOffset: number;
  relativeScale: number;
  depthLayer?: 'foreground' | 'midground' | 'background';
}

export interface ServerCapabilities {
  geminiReady: boolean;
  geminiModels?: {
    vision: string;
    fallback: string;
  };
  imageSynthModels: {
    fast: string;
    cinema: string;
  };
  localAiModels?: {
    backgroundRemoval: string;
    depthEstimation: string;
    visionClassifier: string;
    localTurnaround: boolean;
  };
  cloudProviders: {
    tripo: boolean;
    fal: boolean;
    kaggle: boolean;
    hf: boolean;
    hfTokenConfigured?: boolean;
  };
  hfZeroGpuCooldownSec?: number;
}

export interface Blueprint3D {
  id: string;
  title: string;
  category: Exclude<SubjectCategory, 'auto'>;
  summary: string;
  symmetry: 'bilateral_x' | 'radial_y' | 'none';
  boundingDimensionsMm: {
    width: number;
    height: number;
    depth: number;
  };
  depthProfile: DepthProfile;
  depthLayers?: DepthLayerRegion[];
  parts: BlueprintPart[];
  sourceImageUrl?: string;
  neuralCutoutUrl?: string | null;
  neuralDepthUrl?: string | null;
  turnaroundViews?: TurnaroundAssetData | null;
  glbUrl?: string | null;
  sceneSubjects?: SceneSubjectAsset[] | null;
  qualityTier?: QualityTier;
  engineUsed?: GenerationEngine;
  generationMs?: number;
}

export type TransformToolMode = 'none' | 'translate' | 'rotate' | 'scale';
export type ExportUnit = 'mm' | 'cm' | 'm' | 'inch';

export interface ModelTransformState {
  position: [number, number, number];
  rotationDeg: [number, number, number];
  scale: [number, number, number];
  lockScale: boolean;
}

export type RenderStyle =
  | 'pbr'
  | 'solid'
  | 'normal'
  | 'wireframe'
  | 'quad'
  | 'unlit'
  | 'toon'
  | 'sketch'
  | 'hologram';

export type StudioEnvPreset = 'studio' | 'daylight' | 'sunset' | 'night' | 'white';
export type CameraPreset = 'iso' | 'front' | 'back' | 'left' | 'right' | 'top';
export type StudioToolTab = 'model' | 'image' | 'segment' | 'retopo' | 'uv' | 'texture' | 'rig' | 'print';
export type TopSection = 'workspace' | 'samples' | 'print' | 'pipeline';

export interface MultiViewSlot {
  view: 'front' | 'back' | 'left' | 'right';
  dataUrl: string;
  label: string;
}

export interface PartRuntimeState {
  id: string;
  name: string;
  groupLabel: string;
  visible: boolean;
  colorHex: string;
  roughness: number;
  metalness: number;
  finish: MaterialFinish;
  triangleCount: number;
}

export interface MeshStats {
  vertices: number;
  triangles: number;
  quadsApprox: number;
  partsCount: number;
  dimensionsMm: {
    width: number;
    height: number;
    depth: number;
  };
  volumeCm3: number;
  surfaceAreaCm2: number;
  openEdges: number;
  isWatertight: boolean;
}

export type PhotoMaskMode = 'ai_foreground' | 'auto_flood' | 'full_relief' | 'oval_vignette';

export interface CropRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface ImagePreprocessSettings {
  maskMode: PhotoMaskMode;
  bgRemoved: boolean;
  bgThreshold: number;
  feather: number;
  reliefDepth: number;
  mirrorBack: boolean;
  invertMask: boolean;
  rotationDeg: 0 | 90 | 180 | 270;
  flipH: boolean;
  brightness: number;
  contrast: number;
  saturation: number;
  cropZoom: number;
  cropRect: CropRect;
  aiRecognition?: ImageRecognitionResult | null;
  neuralCutoutUrl?: string | null;
  neuralDepthUrl?: string | null;
}

export interface SamplePreset {
  id: string;
  title: string;
  category: Exclude<SubjectCategory, 'auto'>;
  imageUrl: string;
  caption: string;
  blueprint: Blueprint3D;
}
