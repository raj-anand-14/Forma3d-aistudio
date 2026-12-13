import { useEffect, useState } from 'react';
import { CheckCircle2, Cloud, Cpu, Download, KeyRound, Loader2, Power, Save, Trash2, Wifi, X } from 'lucide-react';
import {
  checkBrowserWorkerHealth,
  getBrowserGeminiKey,
  getBrowserHfToken,
  getBrowserTripoKey,
  getBrowserWorkerToken,
  getBrowserWorkerUrl,
  setBrowserGeminiKey,
  setBrowserHfToken,
  setBrowserTripoKey,
  setBrowserWorkerToken,
  setBrowserWorkerUrl,
  shutdownBrowserWorker,
} from '../engine/browserAiEngine';
import type { GpuWorkerHealth } from '../engine/browserAiEngine';
import type { ServerCapabilities } from '../types/studio';

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  capabilities: ServerCapabilities | null;
  onSaved: () => Promise<void> | void;
}

type SecretKeyName =
  | 'TRIPO_API_KEY'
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
    key: 'TRIPO_API_KEY',
    label: 'Tripo3D API Key',
    badge: 'Tripo3D v3.1 · Free Eval Credits',
    placeholder: 'tsk_...',
    help: 'Uses Tripo3D v3.1 (single or multi-view) for crisp character topology & PBR textures. Get free evaluation credits at developers.tripo3d.ai.',
  },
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
    label: 'Colab / Kaggle GPU Worker URL',
    badge: 'Free T4 GPU · No Shared Quota',
    placeholder: 'https://xxxx.trycloudflare.com',
    help: 'Live tunnel URL printed by the Forma3D Colab/Kaggle Hunyuan3D-2 notebook (auto-stops after 15m idle).',
    isUrl: true,
  },
  {
    key: 'KAGGLE_3D_TOKEN',
    label: 'GPU Worker Token (Optional)',
    badge: 'Optional Auth Header',
    placeholder: 'Optional bearer token',
    help: 'Only needed if you set KAGGLE_3D_TOKEN in your Colab/Kaggle notebook.',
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
  const [workerHealth, setWorkerHealth] = useState<GpuWorkerHealth | null>(null);
  const [testingWorker, setTestingWorker] = useState(false);

  const notebookUrl = `${import.meta.env.BASE_URL}notebooks/forma3d_gpu_worker.ipynb`;
  const maskBrowserVal = (v: string) => (v.length <= 8 ? '••••' : `${v.slice(0, 4)}••••${v.slice(-4)}`);

  const buildBrowserStatusMap = () => {
    const tripoKey = getBrowserTripoKey();
    const gemKey = getBrowserGeminiKey();
    const hfTok = getBrowserHfToken();
    const wUrl = getBrowserWorkerUrl();
    const wTok = getBrowserWorkerToken();
    return {
      TRIPO_API_KEY: { configured: Boolean(tripoKey), masked: tripoKey ? maskBrowserVal(tripoKey) : '' },
      GEMINI_API_KEY: { configured: Boolean(gemKey), masked: gemKey ? maskBrowserVal(gemKey) : '' },
      HF_TOKEN: { configured: Boolean(hfTok), masked: hfTok ? maskBrowserVal(hfTok) : '' },
      KAGGLE_3D_URL: { configured: Boolean(wUrl), masked: wUrl },
      KAGGLE_3D_TOKEN: { configured: Boolean(wTok), masked: wTok ? maskBrowserVal(wTok) : '' },
    };
  };

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setError(null);
    setSavedMsg(null);
    setWorkerHealth(null);
    setDrafts({});
    fetch('/api/settings')
      .then(async (r) => {
        const ct = r.headers.get('content-type') || '';
        if (!r.ok || !ct.includes('application/json')) throw new Error('STATIC_MODE');
        return r.json();
      })
      .then((d) => {
        setStaticMode(false);
        setBrowserTripoKey(null);
        if (d?.settings) setStatusMap(d.settings);
      })
      .catch(() => {
        setStaticMode(true);
        setStatusMap(buildBrowserStatusMap());
      })
      .finally(() => setLoading(false));
  }, [open]);

  if (!open) return null;

  const handleTestWorker = async () => {
    setTestingWorker(true);
    setError(null);
    const h = await checkBrowserWorkerHealth(drafts.KAGGLE_3D_URL?.trim() || undefined, drafts.KAGGLE_3D_TOKEN?.trim() || undefined);
    setWorkerHealth(h);
    setTestingWorker(false);
  };

  const handleStopWorker = async () => {
    setTestingWorker(true);
    const ok = await shutdownBrowserWorker(drafts.KAGGLE_3D_URL?.trim() || undefined, drafts.KAGGLE_3D_TOKEN?.trim() || undefined);
    setWorkerHealth(ok ? { ok: false, error: 'Worker stopped cleanly to save GPU quota.' } : { ok: false, error: 'Could not reach worker.' });
    setTestingWorker(false);
  };

  const handleSave = async () => {
    const tripoVal = drafts.TRIPO_API_KEY?.trim();
    const wUrlVal = drafts.KAGGLE_3D_URL?.trim();
    const wTokVal = drafts.KAGGLE_3D_TOKEN?.trim();
    const hfVal = drafts.HF_TOKEN?.trim();
    const gemVal = drafts.GEMINI_API_KEY?.trim();

    if (staticMode) {
      if (!tripoVal && !hfVal && !gemVal && !wUrlVal && !wTokVal) {
        setSavedMsg('Enter a Tripo3D API key, Gemini API key, Hugging Face token, or Colab/Kaggle GPU Worker URL to save.');
        return;
      }
      if (tripoVal) setBrowserTripoKey(tripoVal);
      if (gemVal) setBrowserGeminiKey(gemVal);
      if (hfVal) setBrowserHfToken(hfVal);
      if (wUrlVal) setBrowserWorkerUrl(wUrlVal);
      if (wTokVal) setBrowserWorkerToken(wTokVal);
      setStatusMap(buildBrowserStatusMap());
      setDrafts({});
      setSavedMsg('Saved in browser storage and activated immediately.');
      await onSaved();
      return;
    }

    // Mirror worker URL/token in browser localStorage for Colab direct calls; keep Tripo server-side on localhost
    if (wUrlVal) setBrowserWorkerUrl(wUrlVal);
    if (wTokVal) setBrowserWorkerToken(wTokVal);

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
    if (key === 'TRIPO_API_KEY') setBrowserTripoKey(null);
    if (key === 'KAGGLE_3D_URL') setBrowserWorkerUrl(null);
    if (key === 'KAGGLE_3D_TOKEN') setBrowserWorkerToken(null);
    if (staticMode) {
      if (key === 'HF_TOKEN') setBrowserHfToken(null);
      if (key === 'GEMINI_API_KEY') setBrowserGeminiKey(null);
      setStatusMap(buildBrowserStatusMap());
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
                {/* 1-Click Free Google Colab / Kaggle GPU Setup Card */}
                <div className="rounded-xl bg-[#0e1920] border border-cyan-500/30 p-3.5 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-cyan-200">
                      Free Google Colab / Kaggle GPU Worker (Hunyuan3D-2 PBR)
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <a
                        href="https://colab.research.google.com/github/raj-anand-14/Forma3d-aistudio/blob/main/public/notebooks/forma3d_gpu_worker.ipynb"
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-100 text-[11px] font-semibold transition-colors"
                      >
                        Open in Google Colab ↗
                      </a>
                      <a
                        href={notebookUrl}
                        download="forma3d_gpu_worker.ipynb"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-cyan-100 text-[11px] font-semibold transition-colors"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download .ipynb
                      </a>
                    </div>
                  </div>
                  <p className="text-[11px] text-slate-300 leading-relaxed">
                    Open in <strong>Google Colab</strong> (Runtime → T4 GPU, no phone needed) or <strong>Kaggle</strong> (T4×2 + Internet), click <strong>Run All</strong>, and paste the printed <code className="text-cyan-300">trycloudflare.com</code> URL below. Auto-stops after 15m idle.
                  </p>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={testingWorker}
                      onClick={() => void handleTestWorker()}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/8 hover:bg-white/15 border border-white/15 text-slate-100 text-[11px] font-medium transition-colors disabled:opacity-50"
                    >
                      <Wifi className="w-3 h-3 text-teal-300" />
                      Test GPU Connection
                    </button>
                    <button
                      type="button"
                      disabled={testingWorker}
                      onClick={() => void handleStopWorker()}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-rose-200 text-[11px] font-medium transition-colors disabled:opacity-50"
                    >
                      <Power className="w-3 h-3" />
                      Stop GPU (Save Quota)
                    </button>
                    {workerHealth && (
                      <span className={`text-[11px] font-mono ${workerHealth.ok ? 'text-teal-300' : 'text-amber-300'}`}>
                        {workerHealth.ok
                          ? `Connected: ${workerHealth.gpu || 'GPU'} · Auto-stop in ${Math.ceil((workerHealth.idleSecondsRemaining ?? 900) / 60)}m`
                          : workerHealth.error}
                      </span>
                    )}
                  </div>
                </div>

                {KEY_FIELDS.map((field) => {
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
