import { useState } from 'react';
import {
  Camera,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  Focus,
  Layers,
  Lock,
  Maximize2,
  Move,
  RotateCcw,
  RotateCw,
  Unlock,
} from 'lucide-react';
import type {
  Blueprint3D,
  MaterialFinish,
  MeshStats,
  ModelTransformState,
  PartRuntimeState,
  TransformToolMode,
} from '../types/studio';

export interface SessionAssetItem {
  id: string;
  title: string;
  thumbUrl?: string;
  triangles: number;
  blueprint: Blueprint3D;
}

interface RightInspectorProps {
  parts: PartRuntimeState[];
  selectedPartId: string | null;
  soloPartId: string | null;
  stats: MeshStats;
  targetHeightMm: number;
  exportBusy: string | null;
  modelTransform: ModelTransformState;
  transformMode: TransformToolMode;
  assets: SessionAssetItem[];
  activeAssetId: string;
  onSelectPart: (id: string | null) => void;
  onTogglePartVisibility: (id: string) => void;
  onToggleSoloPart: (id: string) => void;
  onUpdatePartMaterial: (
    id: string,
    patch: Partial<Pick<PartRuntimeState, 'colorHex' | 'roughness' | 'metalness' | 'finish'>>,
  ) => void;
  onResetParts: () => void;
  onChangeTransformMode: (mode: TransformToolMode) => void;
  onTransformChange: (next: ModelTransformState) => void;
  onResetTransform: () => void;
  onSelectAsset: (asset: SessionAssetItem) => void;
  onOpenExport: () => void;
  onExport: (format: 'glb' | 'obj' | 'stl' | 'png') => void;
}

const FINISH_OPTIONS: MaterialFinish[] = [
  'wood',
  'metal',
  'leather',
  'snakeskin',
  'butterfly_leather',
  'fabric',
  'plastic',
  'skin',
  'ceramic',
  'stone',
  'glass',
];

const AXIS_META = [
  { label: 'X', color: 'text-red-400', idx: 0 as const },
  { label: 'Y', color: 'text-emerald-400', idx: 1 as const },
  { label: 'Z', color: 'text-blue-400', idx: 2 as const },
];

export function RightInspector({
  parts,
  selectedPartId,
  soloPartId,
  stats,
  targetHeightMm,
  exportBusy,
  modelTransform,
  transformMode,
  assets,
  activeAssetId,
  onSelectPart,
  onTogglePartVisibility,
  onToggleSoloPart,
  onUpdatePartMaterial,
  onResetParts,
  onChangeTransformMode,
  onTransformChange,
  onResetTransform,
  onSelectAsset,
  onOpenExport,
  onExport,
}: RightInspectorProps) {
  const [tab, setTab] = useState<'property' | 'assets'>('property');
  const activePart = parts.find((p) => p.id === selectedPartId) ?? null;

  const updateRotationAxis = (axis: 0 | 1 | 2, deg: number) => {
    if (!Number.isFinite(deg)) return;
    const nextRot = [...modelTransform.rotationDeg] as [number, number, number];
    nextRot[axis] = Math.max(-180, Math.min(180, deg));
    onTransformChange({ ...modelTransform, rotationDeg: nextRot });
  };

  const updateScaleAxis = (axis: 0 | 1 | 2, val: number) => {
    if (!Number.isFinite(val)) return;
    const clamped = Math.max(0.15, Math.min(4, val));
    if (modelTransform.lockScale) {
      onTransformChange({ ...modelTransform, scale: [clamped, clamped, clamped] });
    } else {
      const nextScale = [...modelTransform.scale] as [number, number, number];
      nextScale[axis] = clamped;
      onTransformChange({ ...modelTransform, scale: nextScale });
    }
  };

  const updatePositionAxis = (axis: 0 | 1 | 2, val: number) => {
    if (!Number.isFinite(val)) return;
    const nextPos = [...modelTransform.position] as [number, number, number];
    nextPos[axis] = Math.max(-5, Math.min(5, val));
    onTransformChange({ ...modelTransform, position: nextPos });
  };

  return (
    <aside className="w-full lg:w-[276px] shrink-0 bg-[#13161f] border-t lg:border-t-0 lg:border-l border-white/8 flex flex-col h-full overflow-hidden">
      {/* Top Tripo-Style Assets / Property Tabs */}
      <div className="px-3 pt-2.5 pb-2 border-b border-white/8 flex items-center gap-1">
        <button
          type="button"
          onClick={() => setTab('assets')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
            tab === 'assets'
              ? 'bg-[#1f2432] text-white border border-white/10'
              : 'text-slate-400 hover:text-white border border-transparent'
          }`}
        >
          Assets ({assets.length})
        </button>
        <button
          type="button"
          onClick={() => setTab('property')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
            tab === 'property'
              ? 'bg-[#1f2432] text-white border border-white/10'
              : 'text-slate-400 hover:text-white border border-transparent'
          }`}
        >
          Property
        </button>
      </div>

      {tab === 'assets' ? (
        <div className="flex-1 overflow-y-auto p-3 grid grid-cols-2 gap-2 content-start">
          {assets.map((asset) => {
            const isActive = asset.id === activeAssetId;
            return (
              <button
                key={asset.id}
                type="button"
                onClick={() => onSelectAsset(asset)}
                className={`group rounded-xl overflow-hidden border text-left transition-colors bg-[#0d1017] ${
                  isActive ? 'border-violet-400' : 'border-white/10 hover:border-white/25'
                }`}
              >
                <div className="aspect-square bg-[#181c26] overflow-hidden flex items-center justify-center">
                  {asset.thumbUrl ? (
                    <img
                      src={asset.thumbUrl}
                      alt={asset.title}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform"
                    />
                  ) : (
                    <Layers className="w-6 h-6 text-slate-500" />
                  )}
                </div>
                <div className="p-2">
                  <div className="text-[11px] font-medium text-slate-200 truncate">
                    {asset.title}
                  </div>
                  <div className="text-[10px] text-slate-500 font-mono tabular-nums">
                    {asset.triangles > 0 ? `${asset.triangles.toLocaleString()} tris` : 'Blueprint'}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      ) : (
        <>
          <div className="flex-1 overflow-y-auto divide-y divide-white/8">
            {/* Transform X / Y / Z Angles, Position & Size Controls */}
            <div className="p-3.5 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-slate-200">
                  Transform (X · Y · Z)
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() =>
                      onChangeTransformMode(transformMode === 'translate' ? 'none' : 'translate')
                    }
                    title="Move Gizmo (W)"
                    className={`p-1 rounded ${
                      transformMode === 'translate'
                        ? 'bg-violet-500/25 text-violet-300'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    <Move className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onChangeTransformMode(transformMode === 'rotate' ? 'none' : 'rotate')
                    }
                    title="Rotate Gizmo (E)"
                    className={`p-1 rounded ${
                      transformMode === 'rotate'
                        ? 'bg-violet-500/25 text-violet-300'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    <RotateCw className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onChangeTransformMode(transformMode === 'scale' ? 'none' : 'scale')
                    }
                    title="Scale / Size Gizmo (R)"
                    className={`p-1 rounded ${
                      transformMode === 'scale'
                        ? 'bg-violet-500/25 text-violet-300'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={onResetTransform}
                    title="Reset Position, Angles & Size"
                    className="p-1 rounded text-slate-400 hover:text-white"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Rotation Angle X, Y, Z */}
              <div className="space-y-1.5">
                <span className="text-[10px] font-medium text-slate-400 uppercase tracking-wider">
                  Angle (Degrees)
                </span>
                <div className="grid grid-cols-3 gap-1.5">
                  {AXIS_META.map((a) => (
                    <label
                      key={`rot_${a.label}`}
                      className="flex items-center gap-1 bg-[#0e1017] border border-white/10 rounded-md px-1.5 py-1"
                    >
                      <span className={`text-[10px] font-bold ${a.color}`}>{a.label}</span>
                      <input
                        type="number"
                        step={5}
                        min={-180}
                        max={180}
                        value={Math.round(modelTransform.rotationDeg[a.idx])}
                        onChange={(e) => updateRotationAxis(a.idx, Number(e.target.value))}
                        className="w-full bg-transparent text-[11px] text-white font-mono tabular-nums focus:outline-none text-right"
                      />
                    </label>
                  ))}
                </div>
              </div>

              {/* Size / Scale X, Y, Z */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-medium text-slate-400 uppercase tracking-wider">
                    Size Scale (X / Y / Z)
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      onTransformChange({ ...modelTransform, lockScale: !modelTransform.lockScale })
                    }
                    title={modelTransform.lockScale ? 'Uniform scale locked' : 'Free X/Y/Z resize'}
                    className={`flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded ${
                      modelTransform.lockScale
                        ? 'text-teal-300 bg-teal-500/15'
                        : 'text-slate-400 bg-white/5'
                    }`}
                  >
                    {modelTransform.lockScale ? (
                      <>
                        <Lock className="w-2.5 h-2.5" />
                        Lock
                      </>
                    ) : (
                      <>
                        <Unlock className="w-2.5 h-2.5" />
                        Free
                      </>
                    )}
                  </button>
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  {AXIS_META.map((a) => (
                    <label
                      key={`scl_${a.label}`}
                      className="flex items-center gap-1 bg-[#0e1017] border border-white/10 rounded-md px-1.5 py-1"
                    >
                      <span className={`text-[10px] font-bold ${a.color}`}>{a.label}</span>
                      <input
                        type="number"
                        step={0.05}
                        min={0.15}
                        max={4}
                        value={modelTransform.scale[a.idx]}
                        onChange={(e) => updateScaleAxis(a.idx, Number(e.target.value))}
                        className="w-full bg-transparent text-[11px] text-white font-mono tabular-nums focus:outline-none text-right"
                      />
                    </label>
                  ))}
                </div>
              </div>

              {/* Position X, Y, Z */}
              <div className="space-y-1.5">
                <span className="text-[10px] font-medium text-slate-400 uppercase tracking-wider">
                  Position Offset
                </span>
                <div className="grid grid-cols-3 gap-1.5">
                  {AXIS_META.map((a) => (
                    <label
                      key={`pos_${a.label}`}
                      className="flex items-center gap-1 bg-[#0e1017] border border-white/10 rounded-md px-1.5 py-1"
                    >
                      <span className={`text-[10px] font-bold ${a.color}`}>{a.label}</span>
                      <input
                        type="number"
                        step={0.1}
                        value={modelTransform.position[a.idx]}
                        onChange={(e) => updatePositionAxis(a.idx, Number(e.target.value))}
                        className="w-full bg-transparent text-[11px] text-white font-mono tabular-nums focus:outline-none text-right"
                      />
                    </label>
                  ))}
                </div>
              </div>
            </div>

            {/* Mesh Hierarchy */}
            <div className="px-3 py-2.5 space-y-1.5">
              <div className="flex items-center justify-between px-1 pb-1">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-300">
                  <Layers className="w-3.5 h-3.5 text-teal-400" />
                  <span>Mesh Hierarchy ({parts.length})</span>
                </div>
                <button
                  type="button"
                  onClick={onResetParts}
                  title="Reset part visibility and materials"
                  className="p-1 rounded text-slate-400 hover:text-white"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
              </div>

              {parts.length === 0 ? (
                <p className="text-xs text-slate-500 py-4 text-center">
                  No mesh parts loaded yet.
                </p>
              ) : (
                parts.map((part) => {
                  const isSelected = part.id === selectedPartId;
                  const isSolo = part.id === soloPartId;
                  return (
                    <div
                      key={part.id}
                      className={`flex items-center gap-2 px-2 py-1.5 rounded-lg border text-xs transition-colors ${
                        isSelected
                          ? 'bg-teal-500/12 border-teal-500/40 text-white'
                          : 'bg-transparent border-transparent hover:bg-white/5 text-slate-300'
                      }`}
                    >
                      <span
                        className="w-3 h-3 rounded-sm shrink-0 border border-white/15"
                        style={{ backgroundColor: part.colorHex }}
                      />
                      <button
                        type="button"
                        onClick={() => onSelectPart(isSelected ? null : part.id)}
                        className="flex-1 text-left truncate font-medium"
                        title={`${part.name} · ${part.groupLabel}`}
                      >
                        {part.name}
                      </button>
                      <span className="text-[10px] text-slate-500 font-mono tabular-nums shrink-0">
                        {part.triangleCount.toLocaleString()}
                      </span>
                      <button
                        type="button"
                        onClick={() => onToggleSoloPart(part.id)}
                        title={isSolo ? 'Exit solo' : 'Solo part'}
                        className={`p-1 rounded hover:bg-white/10 transition-colors ${
                          isSolo ? 'text-teal-300' : 'text-slate-500 hover:text-slate-200'
                        }`}
                      >
                        <Focus className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onTogglePartVisibility(part.id)}
                        title={part.visible ? 'Hide part' : 'Show part'}
                        className="p-1 rounded text-slate-400 hover:text-white hover:bg-white/10 transition-colors"
                      >
                        {part.visible ? (
                          <Eye className="w-3.5 h-3.5" />
                        ) : (
                          <EyeOff className="w-3.5 h-3.5 text-slate-600" />
                        )}
                      </button>
                    </div>
                  );
                })
              )}
            </div>

            {/* Selected Part Material Inspector */}
            {activePart && (
              <div className="px-4 py-3 bg-[#161a24] space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-white truncate max-w-[160px]">
                    {activePart.name}
                  </span>
                  <span className="text-[11px] text-slate-400">{activePart.groupLabel}</span>
                </div>

                <div className="grid grid-cols-2 gap-2 items-center">
                  <label className="text-[11px] text-slate-400">Albedo Color</label>
                  <div className="flex items-center justify-end gap-2">
                    <span className="text-[11px] font-mono text-slate-300">{activePart.colorHex}</span>
                    <input
                      type="color"
                      value={activePart.colorHex}
                      onChange={(e) =>
                        onUpdatePartMaterial(activePart.id, { colorHex: e.target.value })
                      }
                      className="w-7 h-6 rounded border border-white/15 bg-transparent cursor-pointer"
                    />
                  </div>

                  <label className="text-[11px] text-slate-400">Surface Finish</label>
                  <select
                    value={activePart.finish}
                    onChange={(e) =>
                      onUpdatePartMaterial(activePart.id, {
                        finish: e.target.value as MaterialFinish,
                      })
                    }
                    className="bg-[#0e1017] border border-white/10 rounded-md px-2 py-1 text-[11px] text-slate-200"
                  >
                    {FINISH_OPTIONS.map((f) => (
                      <option key={f} value={f}>
                        {f.charAt(0).toUpperCase() + f.slice(1)}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-400">
                    <span>Roughness</span>
                    <span className="font-mono tabular-nums text-slate-300">
                      {activePart.roughness.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.04}
                    max={1}
                    step={0.02}
                    value={activePart.roughness}
                    onChange={(e) =>
                      onUpdatePartMaterial(activePart.id, { roughness: Number(e.target.value) })
                    }
                    className="w-full accent-teal-400 h-1.5"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-400">
                    <span>Metalness</span>
                    <span className="font-mono tabular-nums text-slate-300">
                      {activePart.metalness.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={activePart.metalness}
                    onChange={(e) =>
                      onUpdatePartMaterial(activePart.id, { metalness: Number(e.target.value) })
                    }
                    className="w-full accent-teal-400 h-1.5"
                  />
                </div>
              </div>
            )}
          </div>
        </>
      )}

      {/* Mesh Summary & Quick Export Footer */}
      <div className="p-3.5 border-t border-white/8 bg-[#11141c] space-y-2.5">
        <div className="grid grid-cols-2 gap-y-1 text-[11px]">
          <span className="text-slate-400">Print Size</span>
          <span className="text-right font-mono tabular-nums text-slate-200">
            {stats.dimensionsMm.width}×{stats.dimensionsMm.height}×{stats.dimensionsMm.depth} mm
          </span>
          <span className="text-slate-400">Manifold</span>
          <span className="text-right font-mono tabular-nums text-teal-300 flex items-center justify-end gap-1">
            <CheckCircle2 className="w-3 h-3" />
            {stats.isWatertight ? 'Watertight' : `${stats.openEdges} open`}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={!!exportBusy}
            onClick={onOpenExport}
            className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-teal-500 hover:bg-teal-400 text-[#071312] font-semibold text-xs transition-colors whitespace-nowrap disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            Export...
          </button>
          <button
            type="button"
            disabled={!!exportBusy}
            onClick={() => onExport('stl')}
            title={`Export STL scaled to ${targetHeightMm}mm`}
            className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-[#1c212e] hover:bg-[#252b3b] border border-white/10 text-xs font-medium text-slate-200 transition-colors whitespace-nowrap disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            STL
          </button>
          <button
            type="button"
            disabled={!!exportBusy}
            onClick={() => onExport('obj')}
            className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1c212e] hover:bg-[#252b3b] border border-white/10 text-xs font-medium text-slate-200 transition-colors whitespace-nowrap disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            OBJ
          </button>
          <button
            type="button"
            disabled={!!exportBusy}
            onClick={() => onExport('png')}
            className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1c212e] hover:bg-[#252b3b] border border-white/10 text-xs font-medium text-slate-200 transition-colors whitespace-nowrap disabled:opacity-50"
          >
            <Camera className="w-3.5 h-3.5" />
            PNG Shot
          </button>
        </div>
      </div>
    </aside>
  );
}
