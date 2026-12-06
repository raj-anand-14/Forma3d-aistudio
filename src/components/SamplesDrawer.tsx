import { ArrowRight, Sparkles, X } from 'lucide-react';
import { SAMPLE_PRESETS } from '../data/presets';
import type { SamplePreset } from '../types/studio';

interface SamplesDrawerProps {
  open: boolean;
  onClose: () => void;
  onLoadPreset: (preset: SamplePreset) => void;
  onRunAiOnPreset: (preset: SamplePreset) => void;
}

export function SamplesDrawer({
  open,
  onClose,
  onLoadPreset,
  onRunAiOnPreset,
}: SamplesDrawerProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/75 p-4 sm:p-8">
      <div className="w-full max-w-5xl max-h-[88vh] flex flex-col rounded-xl bg-[#141720] border border-white/10 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-white/10">
          <div>
            <h2 className="text-lg font-semibold text-white">Studio Reference Samples</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Load any multi-part 3D assembly instantly or run live AI image-to-3D reconstruction on the photo.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/5 transition-colors"
            aria-label="Close samples"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
          {SAMPLE_PRESETS.map((preset) => (
            <div
              key={preset.id}
              className="flex flex-col rounded-xl bg-[#1a1e29] border border-white/8 overflow-hidden hover:border-teal-500/40 transition-colors"
            >
              <div className="aspect-square bg-[#11141c] overflow-hidden relative">
                <img
                  src={preset.imageUrl}
                  alt={preset.title}
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-4 flex flex-col flex-1 justify-between gap-3">
                <div>
                  <div className="text-xs text-slate-400 mb-1">
                    {preset.category.charAt(0).toUpperCase() + preset.category.slice(1)}
                    {' · '}
                    <span className="tabular-nums">{preset.blueprint.parts.length} parts</span>
                  </div>
                  <h3 className="text-sm font-semibold text-white">{preset.title}</h3>
                  <p className="text-xs text-slate-400 mt-1 line-clamp-2">{preset.blueprint.summary}</p>
                </div>

                <div className="flex items-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => {
                      onLoadPreset(preset);
                      onClose();
                    }}
                    className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-[#232836] hover:bg-[#2c3345] text-xs font-medium text-white transition-colors whitespace-nowrap"
                  >
                    Load 3D
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onRunAiOnPreset(preset);
                      onClose();
                    }}
                    className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-teal-500/15 hover:bg-teal-500/25 border border-teal-500/35 text-xs font-medium text-teal-300 transition-colors whitespace-nowrap"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    Reconstruct AI
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
