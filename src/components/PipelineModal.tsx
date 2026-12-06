import { CheckCircle2, Cloud, Cpu, Download, KeyRound, Layers, Sparkles, X, Eye } from 'lucide-react';
import type { ServerCapabilities } from '../types/studio';

interface PipelineModalProps {
  open: boolean;
  onClose: () => void;
  apiReady: boolean | null;
  capabilities: ServerCapabilities | null;
  onOpenSettings?: () => void;
}

export function PipelineModal({
  open,
  onClose,
  apiReady,
  capabilities,
  onOpenSettings,
}: PipelineModalProps) {
  if (!open) return null;

  const cloud = capabilities?.cloudProviders;
  const anyCloud = Boolean(cloud?.kaggle || cloud?.hf);

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/75 p-4 sm:p-8">
      <div className="w-full max-w-3xl rounded-xl bg-[#141720] border border-white/10 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-white/10">
          <div>
            <h2 className="text-lg font-semibold text-white">360° 3D Reconstruction Architecture</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Combined Kaggle Free GPU (30h/wk T4×2) + Hugging Face GPU cluster, local RMBG-1.4 cutout, and volumetric PBR reconstruction.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/5 transition-colors"
            aria-label="Close pipeline info"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 space-y-5 text-sm text-slate-300">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl bg-[#191d28] border border-white/8 space-y-2">
              <Sparkles className="w-5 h-5 text-teal-400" />
              <h3 className="font-semibold text-white text-sm">1. Zero-Cost Local Cutout &amp; Crop</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Runs local RMBG-1.4 foreground segmentation directly on the server with automatic subject cropping and edge spill cleanup at $0 API cost.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[#191d28] border border-white/8 space-y-2">
              <Cloud className="w-5 h-5 text-teal-400" />
              <h3 className="font-semibold text-white text-sm">2. Combined Kaggle + Hugging Face GPU</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Routes native 3D .glb diffusion across your free Kaggle GPU T4×2 worker (30 hrs/week) and Hugging Face GPU Spaces (TRELLIS, TripoSG, Hunyuan3D-2.1).
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[#191d28] border border-white/8 space-y-2">
              <Eye className="w-5 h-5 text-teal-400" />
              <h3 className="font-semibold text-white text-sm">3. Optional 4-View Turnaround</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                When explicitly requested, synthesizes anatomically consistent Back (180°), Left (90°), and Right (-90°) studio views with zero unintended background Gemini charges.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[#191d28] border border-white/8 space-y-2">
              <Layers className="w-5 h-5 text-teal-400" />
              <h3 className="font-semibold text-white text-sm">4. Interactive PBR Studio &amp; Export</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Inspect per-part segmentation, retopology, smart UVs, auto-rigging, and millimeter-scaled watertight STL/GLB/OBJ export directly in WebGL.
              </p>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#0f161d] border border-teal-500/25 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-1">
              <h4 className="text-xs font-semibold text-white">
                Connect Free Kaggle GPU Worker (30 hrs/week NVIDIA T4×2)
              </h4>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                1) Upload the notebook to Kaggle with GPU T4×2 + Internet enabled · 2) Click Run All · 3) Set the printed HTTPS tunnel URL as <code className="text-teal-300 font-mono">KAGGLE_3D_URL</code> in Settings &gt; Secrets.
              </p>
            </div>
            <a
              href="/api/kaggle-worker/notebook"
              download="forma3d_kaggle_gpu_worker.ipynb"
              className="shrink-0 inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-teal-500 hover:bg-teal-400 text-[#071312] font-semibold text-xs transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              Download .ipynb
            </a>
          </div>

          <div className="p-4 rounded-xl bg-[#11141c] border border-white/8 space-y-2.5 text-xs">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-teal-400 shrink-0" />
                <span>
                  Multimodal &amp; 4-View Synthesis:{' '}
                  <strong className="text-white font-medium">
                    {apiReady === null
                      ? 'Checking...'
                      : apiReady
                        ? 'Gemini AI Connected'
                        : 'Local CLIP + Depth Fallback Active'}
                  </strong>
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-slate-400 font-mono tabular-nums text-[11px]">
                  {apiReady && capabilities
                    ? `${capabilities.imageSynthModels.fast} · ${capabilities.imageSynthModels.cinema}`
                    : capabilities?.localAiModels?.visionClassifier ?? 'Xenova/clip-vit-base-patch32'}
                </span>
                {onOpenSettings && (
                  <button
                    type="button"
                    onClick={() => {
                      onClose();
                      onOpenSettings();
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-teal-500/15 hover:bg-teal-500/25 border border-teal-500/35 text-teal-300 font-medium text-[11px] transition-colors"
                  >
                    <KeyRound className="w-3 h-3" />
                    API Keys
                  </button>
                )}
              </div>
            </div>

            <div className="pt-2 border-t border-white/8 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div className="text-slate-400">
                Free Cloud GPU Cluster:{' '}
                <span className={cloud?.kaggle ? 'text-teal-300 font-medium' : 'text-slate-500'}>
                  Kaggle T4×2 {cloud?.kaggle ? 'Active' : 'Off'}
                </span>
                {' · '}
                <span className={cloud?.hf ? 'text-teal-300 font-medium' : 'text-slate-500'}>
                  HF Free GPU (TRELLIS / TripoSG / Hunyuan3D) {cloud?.hf ? 'Active' : 'Off'}
                </span>
              </div>
              <div className="flex items-center gap-1.5 text-teal-300 font-mono tabular-nums text-[11px]">
                <CheckCircle2 className="w-3.5 h-3.5" />
                {anyCloud ? 'Cloud GPU + Local Studio Ready' : 'Local 3D Studio Ready'}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
