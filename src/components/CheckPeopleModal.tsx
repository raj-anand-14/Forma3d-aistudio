import React, { useEffect, useRef, useState, useCallback } from 'react';
import { X, Undo2, RotateCcw, Check } from 'lucide-react';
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
  onClose: () => void;
  onApply: (isolated: Array<{ subj: DetectedSceneSubject; cutoutUrl: string }>) => void;
  onReanalyzeWithGemini?: () => void;
}

const PERSON_COLORS: Array<{ dot: string; rgb: [number, number, number]; label: string }> = [
  { dot: 'bg-red-500', rgb: [239, 68, 68], label: 'Person 1' },
  { dot: 'bg-blue-500', rgb: [59, 130, 246], label: 'Person 2' },
  { dot: 'bg-emerald-500', rgb: [16, 185, 129], label: 'Person 3' },
];

export const CheckPeopleModal: React.FC<CheckPeopleModalProps> = ({
  open,
  isPreparing = false,
  cutoutDataUrl,
  detectedSubjects,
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

  useEffect(() => {
    if (!open || isPreparing || !cutoutDataUrl) return;
    let cancelled = false;
    setLoading(true);
    setUndoStack([]);
    setActivePerson(1);
    computePersonAssignmentMap(cutoutDataUrl, detectedSubjects)
      .then((res) => {
        if (cancelled) return;
        setMapState(res);
        setInitialLabels(new Uint8Array(res.labels));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, isPreparing, cutoutDataUrl, detectedSubjects]);

  const drawOverlay = useCallback((m: PersonAssignmentMap) => {
    const cv = canvasRef.current;
    if (!cv) return;
    if (cv.width !== m.width || cv.height !== m.height) {
      cv.width = m.width;
      cv.height = m.height;
    }
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    const out = ctx.createImageData(m.width, m.height);
    const dst = out.data;
    const { rgba, labels } = m;
    const total = m.width * m.height;
    for (let i = 0; i < total; i++) {
      const p = i * 4;
      const a = rgba[p + 3];
      if (a < 30) {
        dst[p] = 17;
        dst[p + 1] = 20;
        dst[p + 2] = 27;
        dst[p + 3] = 255;
        continue;
      }
      const lbl = labels[i];
      const tint = PERSON_COLORS[(lbl - 1) % PERSON_COLORS.length]?.rgb ?? [148, 163, 184];
      const blend = 0.44;
      dst[p] = Math.round(rgba[p] * (1 - blend) + tint[0] * blend);
      dst[p + 1] = Math.round(rgba[p + 1] * (1 - blend) + tint[1] * blend);
      dst[p + 2] = Math.round(rgba[p + 2] * (1 - blend) + tint[2] * blend);
      dst[p + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
  }, []);

  useEffect(() => {
    if (mapState) drawOverlay(mapState);
  }, [mapState, drawOverlay]);

  // Point-click edge-aware region fill: clicking any part reassigns that connected region to activePerson
  const handlePointClick = useCallback(
    (clientX: number, clientY: number) => {
      if (!mapState || !canvasRef.current) return;
      const rect = canvasRef.current.getBoundingClientRect();
      const cx = Math.round(((clientX - rect.left) / Math.max(1, rect.width)) * mapState.width);
      const cy = Math.round(((clientY - rect.top) / Math.max(1, rect.height)) * mapState.height);
      if (cx < 0 || cx >= mapState.width || cy < 0 || cy >= mapState.height) return;

      const { width: w, height: h, rgba, labels } = mapState;
      const seedIdx = cy * w + cx;
      if (rgba[seedIdx * 4 + 3] < 30) return;

      setUndoStack((prev) => [...prev.slice(-24), new Uint8Array(labels)]);
      const nextLabels = new Uint8Array(labels);
      const seedLabel = labels[seedIdx];
      const sr = rgba[seedIdx * 4];
      const sg = rgba[seedIdx * 4 + 1];
      const sb = rgba[seedIdx * 4 + 2];
      const maxR = Math.max(24, Math.round(Math.max(w, h) * 0.08));
      const maxR2 = maxR * maxR;

      const visited = new Uint8Array(w * h);
      const q: number[] = [seedIdx];
      visited[seedIdx] = 1;
      nextLabels[seedIdx] = activePerson;

      for (let qh = 0; qh < q.length; qh++) {
        const cur = q[qh];
        const x = cur % w;
        const y = (cur - x) / w;
        const cp = cur * 4;
        const cr = rgba[cp], cg = rgba[cp + 1], cb = rgba[cp + 2];

        const nbs = [
          x > 0 ? cur - 1 : -1,
          x + 1 < w ? cur + 1 : -1,
          y > 0 ? cur - w : -1,
          y + 1 < h ? cur + w : -1,
        ];
        for (const nb of nbs) {
          if (nb < 0 || visited[nb]) continue;
          const np = nb * 4;
          if (rgba[np + 3] < 30) continue;
          const nx = nb % w;
          const ny = (nb - nx) / w;
          if ((nx - cx) ** 2 + (ny - cy) ** 2 > maxR2) continue;

          // Tight edge-stopping color region fill so clicking a part only flips that anatomical/clothing piece
          const stepDiff = Math.hypot(rgba[np] - cr, rgba[np + 1] - cg, rgba[np + 2] - cb);
          const seedDiff = Math.hypot(rgba[np] - sr, rgba[np + 1] - sg, rgba[np + 2] - sb);
          if (labels[nb] === seedLabel && stepDiff <= 18 && seedDiff <= 28) {
            visited[nb] = 1;
            nextLabels[nb] = activePerson;
            q.push(nb);
          }
        }
      }

      setMapState({ ...mapState, labels: nextLabels });
    },
    [mapState, activePerson],
  );

  if (!open) return null;

  const subjectCount = Math.max(2, mapState?.subjects.length ?? 2);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div className="w-full max-w-2xl rounded-2xl border border-cyan-500/30 bg-[#121620] shadow-2xl overflow-hidden">
        <div className="flex items-start justify-between px-5 pt-4 pb-2">
          <div>
            <h2 className="text-lg font-semibold text-white">People in this photo</h2>
            <p className="text-xs text-slate-400 mt-1">
              Each colour is one person. Each person is built as their own 3D model and placed as in the photo. If part of someone has the wrong colour, pick that person below and click the part.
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

        <div className="px-5 py-2 flex flex-wrap items-center gap-2">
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
          {Array.from({ length: Math.min(3, subjectCount) }).map((_, idx) => {
            const pNum = idx + 1;
            const style = PERSON_COLORS[idx];
            const isSelected = activePerson === pNum;
            const title = mapState?.subjects[idx]?.name && mapState.subjects[idx].name !== 'Unknown'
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

        <div className="px-5 py-2">
          <div className="relative flex items-center justify-center rounded-xl bg-[#0d1017] border border-white/10 overflow-hidden min-h-[300px] max-h-[420px]">
            {isPreparing || loading ? (
              <span className="text-xs text-slate-400">
                {isPreparing ? 'Removing background & detecting people...' : 'Mapping people & depth layers...'}
              </span>
            ) : (
              <canvas
                ref={canvasRef}
                onClick={(e) => handlePointClick(e.clientX, e.clientY)}
                className="max-w-full max-h-[400px] w-auto h-auto cursor-crosshair"
              />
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
              setUndoStack((s) => s.slice(0, -1));
              setMapState({ ...mapState, labels: prev });
            }}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg text-xs font-medium bg-[#1d2331] text-slate-200 hover:bg-[#272f42] disabled:opacity-40 transition"
          >
            <Undo2 className="w-3.5 h-3.5" />
            Undo last click
          </button>
          <button
            type="button"
            disabled={!initialLabels || !mapState}
            onClick={() => {
              if (!mapState || !initialLabels) return;
              setUndoStack([]);
              setMapState({ ...mapState, labels: new Uint8Array(initialLabels) });
            }}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg text-xs font-medium bg-[#1d2331] text-slate-200 hover:bg-[#272f42] disabled:opacity-40 transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Clear clicks
          </button>
          <button
            type="button"
            disabled={!mapState}
            onClick={() => {
              if (!mapState) return;
              const cutouts = buildCutoutsFromPersonMap(mapState);
              onApply(cutouts);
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
