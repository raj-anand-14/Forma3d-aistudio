import React, { useEffect, useRef, useState, useCallback } from 'react';
import { X, Undo2, RotateCcw, Check, ZoomIn, ZoomOut } from 'lucide-react';
import {
  computePersonAssignmentMap,
  buildCutoutsFromPersonMap,
  getBrowserGeminiKey,
  setBrowserGeminiKey,
  type PersonAssignmentMap,
} from '../engine/browserAiEngine';
import type { DetectedSceneSubject } from '../types/studio';

interface CheckPeopleModalProps {
  open: boolean;
  isPreparing?: boolean;
  cutoutDataUrl: string | null;
  detectedSubjects: DetectedSceneSubject[];
  savedMap?: PersonAssignmentMap | null;
  onClose: () => void;
  onApply: (isolated: Array<{ subj: DetectedSceneSubject; cutoutUrl: string }>, map: PersonAssignmentMap) => void;
  onReanalyzeWithGemini?: () => void;
}

const PERSON_COLORS: Array<{ dot: string; rgb: [number, number, number]; label: string }> = [
  { dot: 'bg-cyan-500', rgb: [0, 180, 216], label: 'Person 1' },
  { dot: 'bg-orange-500', rgb: [232, 93, 36], label: 'Person 2' },
  { dot: 'bg-violet-500', rgb: [139, 92, 246], label: 'Person 3' },
];

export const CheckPeopleModal: React.FC<CheckPeopleModalProps> = ({
  open,
  isPreparing = false,
  cutoutDataUrl,
  detectedSubjects,
  savedMap = null,
  onClose,
  onApply,
  onReanalyzeWithGemini,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mapState, setMapState] = useState<PersonAssignmentMap | null>(null);
  const [activePerson, setActivePerson] = useState<number>(1);
  const [undoStack, setUndoStack] = useState<Uint8Array[]>([]);
  const [initialLabels, setInitialLabels] = useState<Uint8Array | null>(null);
  const [loading, setLoading] = useState(false);
  const [inlineGeminiKey, setInlineGeminiKey] = useState('');
  const [hasGeminiKey, setHasGeminiKey] = useState(() => Boolean(getBrowserGeminiKey()));
  const [brushSize, setBrushSize] = useState<number>(6);
  const [zoom, setZoom] = useState<number>(1);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const [boxSize, setBoxSize] = useState<{ w: number; h: number }>({ w: 820, h: 520 });

  const isPaintingRef = useRef(false);
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);
  const labelsRef = useRef<Uint8Array | null>(null);

  useEffect(() => {
    if (!open || isPreparing || !cutoutDataUrl) return;
    let cancelled = false;
    setUndoStack([]);
    setActivePerson(1);
    setZoom(1);

    if (savedMap && savedMap.labels.length === savedMap.width * savedMap.height) {
      const restored: PersonAssignmentMap = {
        ...savedMap,
        labels: new Uint8Array(savedMap.labels),
      };
      labelsRef.current = new Uint8Array(restored.labels);
      setMapState(restored);
      setInitialLabels(new Uint8Array(restored.labels));
      setLoading(false);
      return;
    }

    setLoading(true);
    computePersonAssignmentMap(cutoutDataUrl, detectedSubjects)
      .then((res) => {
        if (cancelled) return;
        labelsRef.current = new Uint8Array(res.labels);
        setMapState(res);
        setInitialLabels(new Uint8Array(res.labels));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, isPreparing, cutoutDataUrl, detectedSubjects, savedMap]);

  useEffect(() => {
    if (!open) return;
    const el = viewportRef.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 40 && r.height > 40) {
        setBoxSize({ w: Math.floor(r.width - 16), h: Math.floor(r.height - 16) });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [open]);

  const drawOverlay = useCallback((m: PersonAssignmentMap) => {
    const cv = canvasRef.current;
    if (!cv) return;
    const { width: w, height: h, rgba, labels } = m;
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
    }
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    const out = ctx.createImageData(w, h);
    const dst = out.data;
    const pal: Array<[number, number, number]> = [
      [0, 180, 216],
      [232, 93, 36],
      [139, 92, 246],
    ];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const p = i * 4;
        const lbl = labels[i];
        const a = rgba[p + 3];
        if (lbl === 0 || a < 40) continue;
        const [cr, cg, cb] = pal[Math.min(pal.length - 1, lbl - 1)];
        const isEdge =
          x === 0 ||
          x === w - 1 ||
          y === 0 ||
          y === h - 1 ||
          labels[i - 1] !== lbl ||
          labels[i + 1] !== lbl ||
          labels[i - w] !== lbl ||
          labels[i + w] !== lbl ||
          (x > 1 && labels[i - 2] !== lbl) ||
          (x < w - 2 && labels[i + 2] !== lbl) ||
          (y > 1 && labels[i - 2 * w] !== lbl) ||
          (y < h - 2 && labels[i + 2 * w] !== lbl);
        if (isEdge) {
          dst[p] = cr;
          dst[p + 1] = cg;
          dst[p + 2] = cb;
          dst[p + 3] = a;
        } else {
          dst[p] = Math.round(rgba[p] * 0.64 + cr * 0.36);
          dst[p + 1] = Math.round(rgba[p + 1] * 0.64 + cg * 0.36);
          dst[p + 2] = Math.round(rgba[p + 2] * 0.64 + cb * 0.36);
          dst[p + 3] = a;
        }
      }
    }
    ctx.putImageData(out, 0, 0);
  }, []);

  useEffect(() => {
    if (mapState) drawOverlay(mapState);
  }, [mapState, drawOverlay]);

  const getCanvasCoords = useCallback(
    (clientX: number, clientY: number) => {
      if (!mapState || !canvasRef.current) return null;
      const rect = canvasRef.current.getBoundingClientRect();
      const x = Math.round(((clientX - rect.left) / Math.max(1, rect.width)) * mapState.width);
      const y = Math.round(((clientY - rect.top) / Math.max(1, rect.height)) * mapState.height);
      return {
        x: Math.max(0, Math.min(mapState.width - 1, x)),
        y: Math.max(0, Math.min(mapState.height - 1, y)),
      };
    },
    [mapState],
  );

  // Pure circular brush paint ONLY inside the user's brush radius along the pointer stroke (no auto flood-fill!)
  const paintStrokeSegment = useCallback(
    (p0: { x: number; y: number }, p1: { x: number; y: number }) => {
      if (!mapState || !labelsRef.current) return;
      const { width: w, height: h, rgba } = mapState;
      const labels = labelsRef.current;
      const r = Math.max(1, Math.round((brushSize / 1000) * Math.max(w, h)));
      const r2 = r * r;

      const dxTotal = p1.x - p0.x;
      const dyTotal = p1.y - p0.y;
      const dist = Math.hypot(dxTotal, dyTotal);
      const steps = Math.max(1, Math.ceil(dist / Math.max(1, r * 0.35)));

      let changed = false;
      for (let s = 0; s <= steps; s++) {
        const t = steps === 0 ? 0 : s / steps;
        const cx = Math.round(p0.x + dxTotal * t);
        const cy = Math.round(p0.y + dyTotal * t);
        for (let dy = -r; dy <= r; dy++) {
          const y = cy + dy;
          if (y < 0 || y >= h) continue;
          for (let dx = -r; dx <= r; dx++) {
            if (dx * dx + dy * dy > r2) continue;
            const x = cx + dx;
            if (x < 0 || x >= w) continue;
            const idx = y * w + x;
            if (rgba[idx * 4 + 3] >= 30 && labels[idx] !== activePerson) {
              labels[idx] = activePerson;
              changed = true;
            }
          }
        }
      }

      if (changed) {
        setMapState((prev) => (prev ? { ...prev, labels: new Uint8Array(labels) } : prev));
      }
    },
    [mapState, activePerson, brushSize],
  );

  if (!open) return null;

  const subjectCount = Math.max(2, mapState?.subjects.length ?? 2);

  const baseScale = mapState
    ? Math.min(boxSize.w / Math.max(1, mapState.width), boxSize.h / Math.max(1, mapState.height), 1.5)
    : 1;
  const displayW = mapState ? Math.max(1, Math.round(mapState.width * baseScale * zoom)) : 0;
  const displayH = mapState ? Math.max(1, Math.round(mapState.height * baseScale * zoom)) : 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-3 sm:p-5">
      <div className="w-[94vw] max-w-5xl max-h-[92vh] flex flex-col rounded-2xl border border-cyan-500/30 bg-[#121620] shadow-2xl overflow-hidden">
        <div className="flex items-start justify-between px-5 pt-4 pb-2">
          <div>
            <h2 className="text-lg font-semibold text-white">People in this photo</h2>
            <p className="text-xs text-slate-400 mt-1">
              Pick a person below and paint directly over any misassigned part using the brush. Zoom in for fine hand/edge details.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 transition"
            aria-label="Close"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-5 py-2 flex flex-wrap items-center justify-between gap-2">
          {!hasGeminiKey && onReanalyzeWithGemini && (
            <div className="w-full mb-1 flex items-center gap-2 rounded-lg bg-amber-500/10 border border-amber-400/30 px-3 py-1.5 text-[11px] text-amber-200">
              <span className="shrink-0">Gemini key not saved in browser:</span>
              <input
                type="password"
                value={inlineGeminiKey}
                onChange={(e) => setInlineGeminiKey(e.target.value)}
                placeholder="Paste Gemini API key..."
                className="flex-1 min-w-0 bg-[#0d1017] border border-white/15 rounded px-2 py-0.5 text-[11px] text-white"
              />
              <button
                type="button"
                onClick={() => {
                  if (!inlineGeminiKey.trim()) return;
                  setBrowserGeminiKey(inlineGeminiKey.trim());
                  setHasGeminiKey(true);
                  onReanalyzeWithGemini();
                }}
                className="px-2 py-0.5 rounded bg-amber-400 text-slate-950 font-semibold hover:bg-amber-300 transition shrink-0"
              >
                Save &amp; Detect
              </button>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            {Array.from({ length: Math.min(3, subjectCount) }).map((_, idx) => {
              const pNum = idx + 1;
              const style = PERSON_COLORS[idx];
              const isSelected = activePerson === pNum;
              const title =
                mapState?.subjects[idx]?.name && mapState.subjects[idx].name !== 'Unknown'
                  ? `${style.label} · ${mapState.subjects[idx].name}`
                  : style.label;
              return (
                <button
                  key={pNum}
                  type="button"
                  onClick={() => setActivePerson(pNum)}
                  className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium border transition ${
                    isSelected
                      ? 'bg-[#1e2638] border-cyan-400/70 text-white shadow-sm'
                      : 'bg-[#161b26] border-white/10 text-slate-300 hover:border-white/25'
                  }`}
                >
                  <span className={`w-2.5 h-2.5 rounded-full ${style.dot}`} />
                  <span>{title}</span>
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-3 text-[11px] text-slate-300">
            <label className="flex items-center gap-1.5">
              <span className="text-slate-400">Brush</span>
              <input
                type="range"
                min={1}
                max={30}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="w-20 accent-cyan-400 cursor-pointer"
              />
              <span className="w-6 text-right tabular-nums text-slate-400">{brushSize}</span>
            </label>

            <div className="flex items-center gap-1 rounded-lg bg-[#161b26] border border-white/10 p-0.5">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                className="p-1 rounded hover:bg-white/10 text-slate-300 hover:text-white transition"
                title="Zoom Out"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setZoom(1)}
                className="px-1.5 text-[11px] font-mono tabular-nums text-slate-200 hover:text-white"
                title="Reset Zoom"
              >
                {Math.round(zoom * 100)}%
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(4, Number((z + 0.5).toFixed(1))))}
                className="p-1 rounded hover:bg-white/10 text-slate-300 hover:text-white transition"
                title="Zoom In"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>

        <div className="px-5 py-2 flex-1 min-h-0 flex flex-col">
          <div
            ref={viewportRef}
            className="relative flex-1 min-h-[420px] h-[62vh] max-h-[68vh] rounded-xl bg-[#0d1017] border border-white/10 overflow-auto p-2 flex"
            style={{
              backgroundImage:
                'linear-gradient(45deg, #161b26 25%, transparent 25%), linear-gradient(-45deg, #161b26 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #161b26 75%), linear-gradient(-45deg, transparent 75%, #161b26 75%)',
              backgroundSize: '18px 18px',
              backgroundPosition: '0 0, 0 9px, 9px -9px, -9px 0',
            }}
            onWheel={(e) => {
              if (e.ctrlKey || Math.abs(e.deltaY) > 0) {
                e.preventDefault();
                setZoom((z) => {
                  const next = e.deltaY < 0 ? z + 0.25 : z - 0.25;
                  return Math.max(1, Math.min(4, Number(next.toFixed(2))));
                });
              }
            }}
          >
            {isPreparing || loading ? (
              <span className="m-auto text-xs text-slate-400">
                {isPreparing ? 'Removing background & detecting people...' : 'Mapping people & depth layers...'}
              </span>
            ) : (
              <div className="m-auto shrink-0">
                <canvas
                  ref={canvasRef}
                  style={displayW > 0 && displayH > 0 ? { width: `${displayW}px`, height: `${displayH}px` } : undefined}
                  onPointerDown={(e) => {
                    const pt = getCanvasCoords(e.clientX, e.clientY);
                    if (!pt || !mapState || !labelsRef.current) return;
                    e.currentTarget.setPointerCapture(e.pointerId);
                    setUndoStack((prev) => [...prev.slice(-24), new Uint8Array(labelsRef.current!)]);
                    isPaintingRef.current = true;
                    lastPtRef.current = pt;
                    paintStrokeSegment(pt, pt);
                  }}
                  onPointerMove={(e) => {
                    if (!isPaintingRef.current || !lastPtRef.current) return;
                    const pt = getCanvasCoords(e.clientX, e.clientY);
                    if (!pt) return;
                    paintStrokeSegment(lastPtRef.current, pt);
                    lastPtRef.current = pt;
                  }}
                  onPointerUp={(e) => {
                    isPaintingRef.current = false;
                    lastPtRef.current = null;
                    try {
                      e.currentTarget.releasePointerCapture(e.pointerId);
                    } catch {
                      // ignore
                    }
                  }}
                  className="block cursor-crosshair touch-none"
                />
              </div>
            )}
          </div>
        </div>

        <div className="px-5 py-3.5 flex items-center gap-2.5 bg-[#0f131c] border-t border-white/10">
          <button
            type="button"
            disabled={undoStack.length === 0}
            onClick={() => {
              if (!mapState || undoStack.length === 0) return;
              const prev = undoStack[undoStack.length - 1];
              labelsRef.current = new Uint8Array(prev);
              setUndoStack((s) => s.slice(0, -1));
              setMapState({ ...mapState, labels: prev });
            }}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg text-xs font-medium bg-[#1d2331] text-slate-200 hover:bg-[#272f42] disabled:opacity-40 transition"
          >
            <Undo2 className="w-3.5 h-3.5" />
            Undo last stroke
          </button>
          <button
            type="button"
            disabled={!initialLabels || !mapState}
            onClick={() => {
              if (!mapState || !initialLabels) return;
              labelsRef.current = new Uint8Array(initialLabels);
              setUndoStack([]);
              setMapState({ ...mapState, labels: new Uint8Array(initialLabels) });
            }}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg text-xs font-medium bg-[#1d2331] text-slate-200 hover:bg-[#272f42] disabled:opacity-40 transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
          <button
            type="button"
            disabled={!mapState}
            onClick={() => {
              if (!mapState) return;
              const finalMap: PersonAssignmentMap = {
                ...mapState,
                labels: new Uint8Array(labelsRef.current ?? mapState.labels),
              };
              const cutouts = buildCutoutsFromPersonMap(finalMap);
              onApply(cutouts, finalMap);
              onClose();
            }}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg text-xs font-semibold bg-white text-slate-900 hover:bg-slate-200 disabled:opacity-40 transition"
          >
            <Check className="w-3.5 h-3.5" />
            Done
          </button>
        </div>
      </div>
    </div>
  );
};
