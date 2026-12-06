import { useState } from 'react';
import { CheckCircle2, Download, ShieldAlert, X } from 'lucide-react';
import type { ExportUnit, MeshStats, ModelTransformState } from '../types/studio';

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  modelTitle: string;
  stats: MeshStats;
  targetHeightMm: number;
  modelTransform: ModelTransformState;
  exportBusy: string | null;
  onChangeTargetHeightMm: (mm: number) => void;
  onTransformChange: (next: ModelTransformState) => void;
  onExport: (format: 'glb' | 'obj' | 'stl' | 'png') => void;
}

const UNIT_FACTOR_FROM_MM: Record<ExportUnit, number> = {
  mm: 1,
  cm: 0.1,
  m: 0.001,
  inch: 1 / 25.4,
};

export function ExportModal({
  open,
  onClose,
  modelTitle,
  stats,
  targetHeightMm,
  modelTransform,
  exportBusy,
  onChangeTargetHeightMm,
  onTransformChange,
  onExport,
}: ExportModalProps) {
  const [format, setFormat] = useState<'glb' | 'obj' | 'stl' | 'png'>('glb');
  const [unit, setUnit] = useState<ExportUnit>('mm');

  if (!open) return null;

  const factor = UNIT_FACTOR_FROM_MM[unit];
  const dispW = Number((stats.dimensionsMm.width * factor).toFixed(unit === 'm' ? 3 : 1));
  const dispH = Number((stats.dimensionsMm.height * factor).toFixed(unit === 'm' ? 3 : 1));
  const dispD = Number((stats.dimensionsMm.depth * factor).toFixed(unit === 'm' ? 3 : 1));

  const updateDimensionAxis = (axis: 0 | 1 | 2, newVal: number) => {
    if (!Number.isFinite(newVal) || newVal <= 0) return;
    const newMm = newVal / factor;
    if (axis === 1) {
      onChangeTargetHeightMm(Math.max(10, Math.min(1000, Math.round(newMm))));
      return;
    }
    const curMm = axis === 0 ? stats.dimensionsMm.width : stats.dimensionsMm.depth;
    if (curMm <= 0.01) return;
    const ratio = newMm / curMm;
    const nextScale: [number, number, number] = [...modelTransform.scale] as [number, number, number];
    if (modelTransform.lockScale) {
      const uni = Math.max(0.15, Math.min(4, nextScale[axis] * ratio));
      onTransformChange({ ...modelTransform, scale: [uni, uni, uni] });
    } else {
      nextScale[axis] = Math.max(0.15, Math.min(4, Math.round(nextScale[axis] * ratio * 100) / 100));
      onTransformChange({ ...modelTransform, scale: nextScale });
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div className="w-full max-w-md rounded-2xl bg-[#181b24] border border-white/10 shadow-2xl overflow-hidden text-xs">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-white/10">
          <div>
            <h2 className="text-sm font-semibold text-white">Export 3D Asset</h2>
            <p className="text-[11px] text-slate-400 truncate max-w-[300px]">{modelTitle}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/5"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          {/* Format Selector */}
          <div className="space-y-1.5">
            <span className="text-[11px] font-medium text-slate-400 block">Export Format</span>
            <div className="grid grid-cols-4 gap-1.5">
              {(
                [
                  { id: 'glb', label: 'GLB (PBR)' },
                  { id: 'obj', label: 'OBJ' },
                  { id: 'stl', label: 'STL (Print)' },
                  { id: 'png', label: 'PNG Shot' },
                ] as const
              ).map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setFormat(f.id)}
                  className={`py-2 px-2 rounded-lg border font-medium transition-colors whitespace-nowrap ${
                    format === f.id
                      ? 'bg-violet-500/20 border-violet-400 text-violet-200'
                      : 'bg-[#10131b] border-white/10 text-slate-300 hover:text-white'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          {/* Units & Dimensions X × Y × Z */}
          <div className="space-y-2 rounded-xl bg-[#11141c] border border-white/8 p-3.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-slate-300">
                Export Size (X × Y × Z)
              </span>
              <div className="flex items-center gap-1 bg-[#0b0d12] p-0.5 rounded-md border border-white/10">
                {(['m', 'mm', 'cm', 'inch'] as const).map((u) => (
                  <button
                    key={u}
                    type="button"
                    onClick={() => setUnit(u)}
                    className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors ${
                      unit === u ? 'bg-[#252b3b] text-white' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {u}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 pt-1">
              <label className="space-y-1">
                <span className="text-[10px] text-red-400 font-semibold">Width (X)</span>
                <input
                  type="number"
                  step={unit === 'm' ? 0.01 : 1}
                  value={dispW}
                  onChange={(e) => updateDimensionAxis(0, Number(e.target.value))}
                  className="w-full rounded-md bg-[#0b0d12] border border-white/10 px-2 py-1.5 text-xs text-white font-mono tabular-nums"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-emerald-400 font-semibold">Height (Y)</span>
                <input
                  type="number"
                  step={unit === 'm' ? 0.01 : 1}
                  value={dispH}
                  onChange={(e) => updateDimensionAxis(1, Number(e.target.value))}
                  className="w-full rounded-md bg-[#0b0d12] border border-white/10 px-2 py-1.5 text-xs text-white font-mono tabular-nums"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-blue-400 font-semibold">Depth (Z)</span>
                <input
                  type="number"
                  step={unit === 'm' ? 0.01 : 1}
                  value={dispD}
                  onChange={(e) => updateDimensionAxis(2, Number(e.target.value))}
                  className="w-full rounded-md bg-[#0b0d12] border border-white/10 px-2 py-1.5 text-xs text-white font-mono tabular-nums"
                />
              </label>
            </div>
          </div>

          {/* Topology & Printability Summary */}
          <div className="flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-[#11141c] border border-white/8 text-[11px]">
            <div className="space-y-0.5">
              <div className="text-slate-300 font-mono tabular-nums">
                {stats.triangles.toLocaleString()} faces · {stats.vertices.toLocaleString()} verts
              </div>
              <div className="text-slate-500 font-mono tabular-nums">
                Volume ~ {stats.volumeCm3} cm³ · Area {stats.surfaceAreaCm2} cm²
              </div>
            </div>
            <div
              className={`flex items-center gap-1 font-medium ${
                stats.isWatertight ? 'text-emerald-400' : 'text-amber-300'
              }`}
            >
              {stats.isWatertight ? (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Print Ready
                </>
              ) : (
                <>
                  <ShieldAlert className="w-3.5 h-3.5" />
                  {stats.openEdges} seams
                </>
              )}
            </div>
          </div>

          <button
            type="button"
            disabled={!!exportBusy}
            onClick={() => onExport(format)}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-teal-500 hover:bg-teal-400 text-[#071312] font-semibold text-xs transition-colors disabled:opacity-50"
          >
            <Download className="w-4 h-4" />
            {exportBusy ? `Exporting ${exportBusy.toUpperCase()}...` : `Export ${format.toUpperCase()}`}
          </button>
        </div>
      </div>
    </div>
  );
}
