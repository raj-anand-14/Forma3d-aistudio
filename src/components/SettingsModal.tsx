import { useEffect, useState } from 'react';
import { CheckCircle2, Cloud, Cpu, KeyRound, Loader2, Save, Trash2, X } from 'lucide-react';
import {
  getBrowserGeminiKey,
  getBrowserHfToken,
  setBrowserGeminiKey,
  setBrowserHfToken,
} from '../engine/browserAiEngine';
import type { ServerCapabilities } from '../types/studio';

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  capabilities: ServerCapabilities | null;
  onSaved: () => Promise<void> | void;
}

type SecretKeyName =
  | 'GEMINI_API_KEY'
  | 'HF_TOKEN'
  | 'KAGGLE_3D_URL'
  | 'KAGGLE_3D_TOKEN';

interface KeyFieldSpec {
  key: SecretKeyName;
  label: string;
  badge: string;
  placeholder: string;
  help: string;
  isUrl?: boolean;
}

const KEY_FIELDS: KeyFieldSpec[] = [
  {
    key: 'GEMINI_API_KEY',
    label: 'Gemini API Key',
    badge: 'Vision + AI 4-View + Text-to-3D',
    placeholder: 'AIzaSy...',
    help: 'Enables rich character/object recognition, photorealistic AI Back/Left/Right 4-View synthesis, and AI CAD / Text-to-3D.',
  },
  {
    key: 'HF_TOKEN',
    label: 'Hugging Face Token',
    badge: 'Free Cloud 3D GPU',
    placeholder: 'hf_...',
    help: 'Unlocks native .GLB diffusion via TRELLIS, TripoSG, and Hunyuan3D-2.1 Spaces.',
  },
  {
    key: 'KAGGLE_3D_URL',
    label: 'Kaggle GPU Worker URL',
    badge: 'Free 30h/wk T4×2',
    placeholder: 'https://xxxx.trycloudflare.com',
    help: 'Live tunnel URL printed by the downloadable Kaggle Hunyuan3D-2 notebook.',
    isUrl: true,
  },
  {
    key: 'KAGGLE_3D_TOKEN',
    label: 'Kaggle Worker Token (Optional)',
    badge: 'Free Auth Header',
    placeholder: 'Optional bearer token',
    help: 'Only needed if you set KAGGLE_3D_TOKEN in your Kaggle notebook secrets.',
  },
];

export function SettingsModal({ open, onClose, capabilities, onSaved }: SettingsModalProps) {
  const [statusMap, setStatusMap] = useState<Record<string, { configured: boolean; masked: string }>>({});
  const [drafts, setDrafts] = useState<Partial<Record<SecretKeyName, string>>>({});
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [staticMode, setStaticMode] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const maskBrowserVal = (v: string) => (v.length <= 8 ? '••••' : `${v.slice(0, 4)}••••${v.slice(-4)}`);

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setError(null);
    setSavedMsg(null);
    setDrafts({});
    fetch('/api/settings')
      .then(async (r) => {
        const ct = r.headers.get('content-type') || '';
        if (!r.ok || !ct.includes('application/json')) throw new Error('STATIC_MODE');
        return r.json();
      })
      .then((d) => {
        setStaticMode(false);
        if (d?.settings) setStatusMap(d.settings);
      })
      .catch(() => {
        setStaticMode(true);
        const hfTok = getBrowserHfToken();
        const gemKey = getBrowserGeminiKey();
        setStatusMap({
          GEMINI_API_KEY: { configured: Boolean(gemKey), masked: gemKey ? maskBrowserVal(gemKey) : '' },
          HF_TOKEN: { configured: Boolean(hfTok), masked: hfTok ? maskBrowserVal(hfTok) : '' },
        });
      })
      .finally(() => setLoading(false));
  }, [open]);

  if (!open) return null;

  const handleSave = async () => {
    if (staticMode) {
      const hfVal = drafts.HF_TOKEN?.trim();
      const gemVal = drafts.GEMINI_API_KEY?.trim();
      if (!hfVal && !gemVal) {
        setSavedMsg('Enter your free Gemini API key or Hugging Face token to save in this browser.');
        return;
      }
      if (gemVal) setBrowserGeminiKey(gemVal);
      if (hfVal) setBrowserHfToken(hfVal);
      const nextGem = getBrowserGeminiKey();
      const nextHf = getBrowserHfToken();
      setStatusMap({
        GEMINI_API_KEY: { configured: Boolean(nextGem), masked: nextGem ? maskBrowserVal(nextGem) : '' },
        HF_TOKEN: { configured: Boolean(nextHf), masked: nextHf ? maskBrowserVal(nextHf) : '' },
      });
      setDrafts({});
      setSavedMsg('Saved in browser storage and activated immediately for Gemini Vision + Free HF GPU 3D.');
      await onSaved();
      return;
    }

    const payload: Record<string, string> = {};
    for (const field of KEY_FIELDS) {
      const val = drafts[field.key]?.trim();
      if (val) {
        payload[field.key] = val;
      }
    }
    if (Object.keys(payload).length === 0) {
      setSavedMsg('No new keys entered.');
      return;
    }

    setSaving(true);
    setError(null);
    setSavedMsg(null);
    try {
      const res = await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ settings: payload }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(String(data?.error || `Failed to save settings (${res.status})`));
      }
      if (data?.settings) setStatusMap(data.settings);
      setDrafts({});
      setSavedMsg('Saved to local .env and activated immediately.');
      await onSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save API keys.');
    } finally {
      setSaving(false);
    }
  };

  const handleClearKey = async (key: SecretKeyName) => {
    if (staticMode) {
      if (key === 'HF_TOKEN') setBrowserHfToken(null);
      if (key === 'GEMINI_API_KEY') setBrowserGeminiKey(null);
      const nextGem = getBrowserGeminiKey();
      const nextHf = getBrowserHfToken();
      setStatusMap({
        GEMINI_API_KEY: { configured: Boolean(nextGem), masked: nextGem ? maskBrowserVal(nextGem) : '' },
        HF_TOKEN: { configured: Boolean(nextHf), masked: nextHf ? maskBrowserVal(nextHf) : '' },
      });
      setSavedMsg(`Cleared browser ${key}.`);
      await onSaved();
      return;
    }
    setSaving(true);
    setError(null);
    setSavedMsg(null);
    try {
      const res = await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ settings: { [key]: null } }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(String(data?.error || 'Failed to clear key.'));
      }
      if (data?.settings) setStatusMap(data.settings);
      setSavedMsg(`Cleared ${key}.`);
      await onSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not clear key.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div className="w-full max-w-2xl max-h-[90vh] flex flex-col rounded-xl bg-[#141720] border border-white/10 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-white/10 shrink-0">
          <div className="flex items-center gap-2.5">
            <KeyRound className="w-5 h-5 text-teal-400" />
            <div>
              <h2 className="text-base font-semibold text-white">AI Models &amp; API Key Settings</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Keys are saved only to your local gitignored <code className="text-teal-300 font-mono">.env</code> file and take effect immediately.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/5 transition-colors"
            aria-label="Close settings"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-6 space-y-5 text-xs">
          {/* Local Built-in AI Models (Always Ready) */}
          <div className="rounded-xl bg-[#0f161d] border border-teal-500/25 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-white flex items-center gap-1.5">
                <Cpu className="w-4 h-4 text-teal-400" />
                Built-in Local Neural Models (Always Active · $0 Cost)
              </span>
              <span className="px-2 py-0.5 rounded-full bg-teal-500/20 text-teal-300 font-medium text-[10px]">
                Offline Ready
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1 text-[11px] text-slate-300">
              <div className="rounded-lg bg-[#141b24] border border-white/8 p-2.5">
                <div className="font-semibold text-teal-300">Subject Recognition</div>
                <div className="text-slate-400 font-mono text-[10px] mt-0.5 truncate">
                  {capabilities?.localAiModels?.visionClassifier ?? 'Xenova/clip-vit-base-patch32'}
                </div>
              </div>
              <div className="rounded-lg bg-[#141b24] border border-white/8 p-2.5">
                <div className="font-semibold text-teal-300">BG Removal &amp; Crop</div>
                <div className="text-slate-400 font-mono text-[10px] mt-0.5 truncate">
                  {capabilities?.localAiModels?.backgroundRemoval ?? 'briaai/RMBG-1.4'}
                </div>
              </div>
              <div className="rounded-lg bg-[#141b24] border border-white/8 p-2.5">
                <div className="font-semibold text-teal-300">Depth &amp; 4-View SDF</div>
                <div className="text-slate-400 font-mono text-[10px] mt-0.5 truncate">
                  {capabilities?.localAiModels?.depthEstimation ?? 'depth-anything-v2-small'}
                </div>
              </div>
            </div>
          </div>

          {/* Cloud API Keys */}
          <div className="space-y-3">
            <div className="flex items-center gap-1.5 text-slate-300 font-semibold">
              <Cloud className="w-4 h-4 text-teal-400" />
              100% Free Cloud AI Upgrades (True 360° 3D Diffusion &amp; Vision)
            </div>

            {loading ? (
              <div className="flex items-center justify-center py-6 text-slate-400 gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-teal-400" />
                Loading provider status...
              </div>
            ) : (
              <div className="space-y-3">
                {(staticMode
                  ? KEY_FIELDS.filter((f) => f.key === 'GEMINI_API_KEY' || f.key === 'HF_TOKEN')
                  : KEY_FIELDS
                ).map((field) => {
                  const st = statusMap[field.key];
                  return (
                    <div
                      key={field.key}
                      className="rounded-xl bg-[#181c27] border border-white/8 p-3.5 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-white">{field.label}</span>
                          <span className="px-1.5 py-0.5 rounded bg-white/5 text-slate-400 text-[10px]">
                            {field.badge}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          {st?.configured ? (
                            <>
                              <span className="inline-flex items-center gap-1 text-[11px] text-teal-300 font-mono">
                                <CheckCircle2 className="w-3.5 h-3.5" />
                                {st.masked}
                              </span>
                              <button
                                type="button"
                                disabled={saving}
                                onClick={() => void handleClearKey(field.key)}
                                title={`Clear ${field.key}`}
                                className="p-1 rounded hover:bg-rose-500/20 text-slate-400 hover:text-rose-300 transition-colors"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </>
                          ) : (
                            <span className="text-[10px] text-slate-500">Not configured</span>
                          )}
                        </div>
                      </div>
                      <input
                        type={field.isUrl ? 'url' : 'password'}
                        value={drafts[field.key] ?? ''}
                        onChange={(e) =>
                          setDrafts((prev) => ({ ...prev, [field.key]: e.target.value }))
                        }
                        placeholder={
                          st?.configured ? 'Enter new value to replace...' : field.placeholder
                        }
                        className="w-full bg-[#0e1118] border border-white/10 focus:border-teal-500/50 rounded-lg px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 font-mono outline-none"
                      />
                      <p className="text-[11px] text-slate-400 leading-snug">{field.help}</p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {error && (
            <div className="rounded-lg bg-rose-500/15 border border-rose-500/35 px-3.5 py-2.5 text-rose-200 text-xs">
              {error}
            </div>
          )}
          {savedMsg && (
            <div className="rounded-lg bg-teal-500/15 border border-teal-500/35 px-3.5 py-2.5 text-teal-200 text-xs">
              {savedMsg}
            </div>
          )}
        </div>

        <div className="px-6 py-3.5 border-t border-white/10 bg-[#11141c] flex items-center justify-end gap-2 shrink-0">
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-lg bg-white/5 hover:bg-white/10 text-slate-300 text-xs font-medium transition-colors"
          >
            Close
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleSave()}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-teal-500 hover:bg-teal-400 text-[#071312] font-semibold text-xs transition-colors disabled:opacity-50"
          >
            {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            Save &amp; Activate
          </button>
        </div>
      </div>
    </div>
  );
}
