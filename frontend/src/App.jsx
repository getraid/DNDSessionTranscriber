import React, { useState, useEffect, useRef, useCallback } from 'react';

const API_BASE = '/api';

// ─── Utility ───────────────────────────────────────────────────
function formatTime(sec) {
  if (sec == null) return '??:??:??';
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

const STEP_LABELS = {
  queued: 'Queued',
  extract_audio: 'Extracting Audio',
  normalize: 'Normalizing',
  compress: 'Compressing',
  demucs: 'Vocal Separation (Demucs)',
  filter: 'Filtering',
  transcribe: 'Transcribing',
  align: 'Aligning',
  diarize: 'Speaker Diarization',
  export: 'Exporting',
  done: 'Done',
  error: 'Error',
  cancelled: 'Cancelled',
};

// ─── Main App ───────────────────────────────────────────────────
export default function App() {
  const [view, setView] = useState('upload'); // upload | progress | result | jobs
  const [jobId, setJobId] = useState(null);
  const [job, setJob] = useState(null);
  const [jobs, setJobs] = useState([]);

  // Upload form state
  const [localFiles, setLocalFiles] = useState([]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [inputDir, setInputDir] = useState('');
  const [language, setLanguage] = useState('de');
  const [diarization, setDiarization] = useState(true);
  const [expectedSpeakers, setExpectedSpeakers] = useState(6);
  const [dynamicSpeakers, setDynamicSpeakers] = useState(false);
  const [normalize, setNormalize] = useState(true);
  const [compressor, setCompressor] = useState(true);
  const [demucs, setDemucs] = useState(true);
  const [highpass, setHighpass] = useState(false);
  const [lowpass, setLowpass] = useState(false);
  const [starting, setStarting] = useState(false);

  // Speaker profiles state
  const [speakers, setSpeakers] = useState([]);
  const [newSpeakerName, setNewSpeakerName] = useState('');
  const [generatingEmbedding, setGeneratingEmbedding] = useState({});
  const [useSpeakerProfiles, setUseSpeakerProfiles] = useState(false);
  const [speakerThreshold, setSpeakerThreshold] = useState(0.75);
  const [speakerMargin, setSpeakerMargin] = useState(0.10);
  const [speakerGreedy, setSpeakerGreedy] = useState(true);

  // Progress state
  const [logs, setLogs] = useState([]);
  const [progress, setProgress] = useState(0);
  const [currentStep, setCurrentStep] = useState('queued');
  const [eta, setEta] = useState(null); // seconds remaining
  const [pipelineStartTime, setPipelineStartTime] = useState(null);

  // Smooth progress interpolation refs
  const progressRef = useRef(0);
  const targetProgressRef = useRef(0);
  const stepEtaRef = useRef(0);
  const stepStartTimeRef = useRef(null);
  const stepStartPctRef = useRef(0);
  const animFrameRef = useRef(null);

  // Result state
  const [search, setSearch] = useState('');
  const [speakerMap, setSpeakerMap] = useState({});
  const [editingSpeakers, setEditingSpeakers] = useState(false);

  const logRef = useRef(null);
  const wsRef = useRef(null);

  // ─── Smooth progress animation ─────────────────────────────
  useEffect(() => {
    let lastTime = performance.now();
    const tick = (now) => {
      const dt = (now - lastTime) / 1000; // seconds
      lastTime = now;
      const target = targetProgressRef.current;
      const stepEta = stepEtaRef.current;
      const current = progressRef.current;

      if (target > current && stepEta > 0) {
        // Interpolate: creep toward target based on eta
        const range = target - stepStartPctRef.current;
        const elapsed = (now - (stepStartTimeRef.current || now)) / 1000;
        const frac = Math.min(elapsed / stepEta, 0.95); // cap at 95% of step to avoid overshoot
        const newPct = stepStartPctRef.current + range * frac;
        if (newPct > current) {
          progressRef.current = newPct;
          setProgress(Math.round(newPct * 10) / 10);
        }
      }
      animFrameRef.current = requestAnimationFrame(tick);
    };
    animFrameRef.current = requestAnimationFrame(tick);
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, []);

  // Tick ETA and elapsed every second to keep display live
  useEffect(() => {
    const timer = setInterval(() => {
      setEta((prev) => (prev != null && prev > 0 ? prev - 1 : prev));
      // Force re-render for elapsed time display
      if (pipelineStartTime) setPipelineStartTime((t) => t);
    }, 1000);
    return () => clearInterval(timer);
  }, [pipelineStartTime]);

  // Format ETA for display
  const formatEta = (seconds) => {
    if (seconds == null || seconds <= 0) return null;
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    if (m > 0) return `~${m}m ${s}s remaining`;
    return `~${s}s remaining`;
  };

  // ─── WebSocket ──────────────────────────────────────────────
  const connectWS = useCallback((jid) => {
    if (wsRef.current) {
      wsRef.current.close();
    }
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${window.location.host}/api/jobs/${jid}/ws`;
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.event === 'ping') return;

      if (data.event === 'log' && data.message) {
        setLogs((prev) => [...prev, data.message]);
      }
      if (data.event === 'step') {
        setCurrentStep(data.step);
        if (data.progress != null) {
          // Snap progress to server value
          progressRef.current = data.progress;
          setProgress(data.progress);
        }
        // Setup smooth interpolation for this step
        if (data.target_progress != null && data.step_eta != null) {
          stepStartPctRef.current = data.progress || 0;
          targetProgressRef.current = data.target_progress;
          stepEtaRef.current = data.step_eta;
          stepStartTimeRef.current = performance.now();
        }
        if (data.eta != null) setEta(data.eta);
        if (!pipelineStartTime && data.step === 'running') {
          setPipelineStartTime(Date.now());
        }
      }
      if (data.event === 'state') {
        setCurrentStep(data.step);
        if (data.progress != null) {
          progressRef.current = data.progress;
          setProgress(data.progress);
        }
      }
      if (data.event === 'done') {
        progressRef.current = 100;
        targetProgressRef.current = 100;
        setProgress(100);
        setCurrentStep('done');
        setEta(0);
        fetchJob(jid);
      }
      if (data.event === 'error') {
        setCurrentStep('error');
        setEta(null);
        setLogs((prev) => [...prev, `ERROR: ${data.message}`]);
        fetchJob(jid);
      }
      if (data.event === 'cancelled') {
        setCurrentStep('cancelled');
        setEta(null);
        setLogs((prev) => [...prev, data.message || 'Job cancelled by user.']);
      }
    };

    ws.onerror = () => {
      console.error('WebSocket error');
    };

    ws.onclose = () => {
      wsRef.current = null;
    };
  }, []);

  // ─── API calls ──────────────────────────────────────────────
  const fetchJob = async (jid) => {
    const res = await fetch(`${API_BASE}/jobs/${jid}`);
    if (res.ok) {
      const data = await res.json();
      setJob(data);
      setProgress(data.progress);
      setCurrentStep(data.current_step);
      if (data.speaker_map) setSpeakerMap(data.speaker_map);
      if (data.status === 'done' || data.status === 'error') {
        setView('result');
      }
    }
  };

  const fetchJobs = async () => {
    const res = await fetch(`${API_BASE}/jobs`);
    if (res.ok) {
      setJobs(await res.json());
    }
  };

  // ─── Upload handler ─────────────────────────────────────────
  const fetchFiles = async () => {
    const res = await fetch(`${API_BASE}/files`);
    if (res.ok) {
      const data = await res.json();
      setLocalFiles(data.files || []);
      setInputDir(data.input_dir || '');
    }
  };

  const handleStart = async () => {
    if (!selectedFile) return;
    setStarting(true);
    setLogs([]);
    setProgress(0);
    setCurrentStep('queued');
    setEta(null);
    setPipelineStartTime(null);
    progressRef.current = 0;
    targetProgressRef.current = 0;
    stepEtaRef.current = 0;
    stepStartTimeRef.current = null;
    stepStartPctRef.current = 0;

    try {
      const res = await fetch(`${API_BASE}/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: selectedFile,
          language,
          diarization,
          expected_speakers: expectedSpeakers,
          dynamic_speakers: dynamicSpeakers,
          normalize,
          compressor,
          demucs,
          highpass,
          lowpass,
          use_speaker_profiles: useSpeakerProfiles,
          speaker_similarity_threshold: speakerThreshold,
          speaker_match_margin: speakerMargin,
          speaker_greedy_match: speakerGreedy,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setJobId(data.job_id);
        setView('progress');
        connectWS(data.job_id);
      } else {
        const err = await res.text();
        alert(`Start failed: ${err}`);
      }
    } catch (e) {
      alert(`Start error: ${e.message}`);
    } finally {
      setStarting(false);
    }
  };

  // ─── Speaker rename ─────────────────────────────────────────
  const [cancelling, setCancelling] = useState(false);

  const handleCancel = async () => {
    if (!jobId || cancelling) return;
    setCancelling(true);
    try {
      const res = await fetch(`${API_BASE}/jobs/${jobId}/cancel`, { method: 'POST' });
      if (!res.ok) {
        const err = await res.text();
        alert(`Cancel failed: ${err}`);
      }
    } catch (e) {
      alert(`Cancel error: ${e.message}`);
    } finally {
      setCancelling(false);
    }
  };

  const saveSpeakerMap = async () => {
    if (!jobId) return;
    await fetch(`${API_BASE}/jobs/${jobId}/speakers`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speaker_map: speakerMap }),
    });
    fetchJob(jobId);
    setEditingSpeakers(false);
  };

  // ─── Delete job ─────────────────────────────────────────────
  const deleteJob = async (jid) => {
    if (!confirm('Delete this job and all its files?')) return;
    await fetch(`${API_BASE}/jobs/${jid}`, { method: 'DELETE' });
    fetchJobs();
    if (jid === jobId) {
      setView('upload');
      setJobId(null);
      setJob(null);
    }
  };

  // ─── Auto-scroll logs ──────────────────────────────────────
  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs]);

  // Speaker API calls
  const fetchSpeakers = async () => {
    const res = await fetch(`${API_BASE}/speakers`);
    if (res.ok) setSpeakers(await res.json());
  };

  // Mirror backend _safe_name: replace anything that's not word chars, dash, underscore, dot, or space with _
  const safeSpeakerName = (name) => name.replace(/[^\w\-_. ]/g, '_').trim();

  const createSpeaker = async () => {
    const name = safeSpeakerName(newSpeakerName.trim());
    if (!name) return;
    const res = await fetch(`${API_BASE}/speakers/${encodeURIComponent(name)}`, { method: 'POST' });
    if (res.ok) { setNewSpeakerName(''); fetchSpeakers(); }
    else alert(`Failed: ${await res.text()}`);
  };

  const deleteSpeaker = async (name) => {
    if (!confirm(`Delete speaker "${name}" and all their clips/embeddings?`)) return;
    await fetch(`${API_BASE}/speakers/${encodeURIComponent(name)}`, { method: 'DELETE' });
    fetchSpeakers();
  };

  const uploadClip = async (name, file) => {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${API_BASE}/speakers/${encodeURIComponent(name)}/clips`, {
      method: 'POST',
      body: formData,
    });
    if (res.ok) fetchSpeakers();
    else alert(`Upload failed: ${await res.text()}`);
  };

  const deleteClip = async (name, clipName) => {
    await fetch(
      `${API_BASE}/speakers/${encodeURIComponent(name)}/clips/${encodeURIComponent(clipName)}`,
      { method: 'DELETE' }
    );
    fetchSpeakers();
  };

  const generateEmbedding = async (name) => {
    setGeneratingEmbedding((prev) => ({ ...prev, [name]: true }));
    try {
      const res = await fetch(
        `${API_BASE}/speakers/${encodeURIComponent(name)}/generate`,
        { method: 'POST' }
      );
      if (res.ok) fetchSpeakers();
      else alert(`Embedding generation failed: ${await res.text()}`);
    } finally {
      setGeneratingEmbedding((prev) => ({ ...prev, [name]: false }));
    }
  };

  // Load jobs and files on mount
  useEffect(() => {
    fetchJobs();
    fetchFiles();
    fetchSpeakers();
  }, []);

  // ─── Helper: unique speakers ───────────────────────────────
  const getUniqueSpeakers = () => {
    if (!job?.segments) return [];
    const speakers = new Set();
    job.segments.forEach((s) => {
      if (s.speaker) speakers.add(s.speaker);
    });
    return Array.from(speakers).sort();
  };

  // ─── Helper: resolve speaker name ─────────────────────────
  const resolveSpeaker = (s) => {
    if (!s) return 'UNKNOWN';
    return speakerMap[s] || s;
  };

  // ─── Helper: filtered segments ─────────────────────────────
  const filteredSegments = () => {
    if (!job?.segments) return [];
    const sorted = [...job.segments].sort((a, b) => a.start - b.start);
    if (!search.trim()) return sorted;
    const q = search.toLowerCase();
    return sorted.filter(
      (s) =>
        s.text.toLowerCase().includes(q) ||
        resolveSpeaker(s.speaker).toLowerCase().includes(q)
    );
  };

  // ─── Copy transcript ──────────────────────────────────────
  const copyTranscript = () => {
    if (!job?.segments) return;
    const text = job.segments
      .map((s) => `[${formatTime(s.start)}] ${resolveSpeaker(s.speaker)}: ${s.text}`)
      .join('\n');
    navigator.clipboard.writeText(text);
  };

  // ═══════════════════════════════════════════════════════════
  // RENDER
  // ═══════════════════════════════════════════════════════════

  return (
    <div className="max-w-5xl mx-auto p-6">
      {/* ── Header ── */}
      <header className="flex items-center justify-between mb-8">
        <div className="flex items-center gap-3">
          <span className="text-3xl">🎲</span>
          <h1 className="text-2xl font-bold bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent">
            D&D Session Transcriber
          </h1>
        </div>
        <nav className="flex gap-2">
          <button
            onClick={() => setView('upload')}
            className={`px-3 py-1.5 rounded text-sm font-medium transition ${
              view === 'upload'
                ? 'bg-purple-600 text-white'
                : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
            }`}
          >
            New Job
          </button>
          <button
            onClick={() => {
              fetchJobs();
              setView('jobs');
            }}
            className={`px-3 py-1.5 rounded text-sm font-medium transition ${
              view === 'jobs'
                ? 'bg-purple-600 text-white'
                : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
            }`}
          >
            All Jobs
          </button>
          <button
            onClick={() => { fetchSpeakers(); setView('speakers'); }}
            className={`px-3 py-1.5 rounded text-sm font-medium transition ${
              view === 'speakers'
                ? 'bg-purple-600 text-white'
                : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
            }`}
          >
            Speakers
          </button>
        </nav>
      </header>

      {/* ═══ UPLOAD VIEW ═══ */}
      {view === 'upload' && (
        <div className="space-y-6">
          {/* Local file browser */}
          <div className="bg-gray-900 rounded-lg p-4">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-semibold text-gray-300 text-sm uppercase tracking-wide">
                Local Files
              </h3>
              <div className="flex items-center gap-2">
                <span className="text-xs text-gray-600 font-mono">{inputDir}</span>
                <button
                  onClick={fetchFiles}
                  className="text-xs px-2 py-1 bg-gray-800 hover:bg-gray-700 rounded text-gray-400 transition"
                >
                  ↻ Refresh
                </button>
              </div>
            </div>
            {localFiles.length === 0 ? (
              <div className="text-center py-8 text-gray-500">
                <p>No video/audio files found.</p>
                <p className="text-xs mt-1">
                  Place files in: <span className="font-mono text-gray-400">{inputDir}</span>
                </p>
              </div>
            ) : (
              <div className="space-y-1 max-h-64 overflow-y-auto">
                {localFiles.map((f) => (
                  <div
                    key={f.name}
                    onClick={() => setSelectedFile(f.name)}
                    className={`flex items-center justify-between px-3 py-2 rounded cursor-pointer transition ${
                      selectedFile === f.name
                        ? 'bg-purple-900/40 border border-purple-500/50'
                        : 'hover:bg-gray-800 border border-transparent'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className="text-lg">
                        {f.name.match(/\.(mp4|mkv|avi|webm|mov|flv)$/i) ? '🎬' : '🎵'}
                      </span>
                      <span className={`text-sm ${selectedFile === f.name ? 'text-purple-300 font-medium' : 'text-gray-300'}`}>
                        {f.name}
                      </span>
                    </div>
                    <span className="text-xs text-gray-500">{f.size_mb} MB</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Options */}
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-gray-900 rounded-lg p-4 space-y-3">
              <h3 className="font-semibold text-gray-300 text-sm uppercase tracking-wide">
                Transcription
              </h3>
              <label className="flex items-center gap-2 text-sm">
                <span className="w-32 text-gray-400">Language</span>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  className="bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm flex-1"
                >
                  <option value="de">Deutsch</option>
                  <option value="en">English</option>
                  <option value="fr">Français</option>
                  <option value="es">Español</option>
                  <option value="it">Italiano</option>
                  <option value="ja">日本語</option>
                </select>
              </label>
              <label className="flex items-center gap-2 text-sm">
                <span className="w-32 text-gray-400">Diarization</span>
                <input
                  type="checkbox"
                  checked={diarization}
                  onChange={(e) => setDiarization(e.target.checked)}
                  className="accent-purple-500"
                />
                <span className="text-gray-500 text-xs">(auto-detected from HF login)</span>
              </label>
              <label className="flex items-center gap-2 text-sm">
                <span className="w-32 text-gray-400">Expected Speakers</span>
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={expectedSpeakers}
                  onChange={(e) => setExpectedSpeakers(parseInt(e.target.value) || 6)}
                  className="bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm w-20"
                />
              </label>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={dynamicSpeakers}
                  onChange={(e) => setDynamicSpeakers(e.target.checked)}
                  className="accent-purple-500"
                />
                <span className="text-gray-400">Dynamic speaker count</span>
                <span className="text-gray-600 text-xs">
                  {dynamicSpeakers
                    ? `(will search ${Math.max(1, expectedSpeakers - 2)}–${expectedSpeakers + 2} speakers)`
                    : `(exactly ${expectedSpeakers} speakers)`}
                </span>
              </label>              {diarization && (
                <>
                  <label className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={useSpeakerProfiles}
                      onChange={(e) => setUseSpeakerProfiles(e.target.checked)}
                      className="accent-purple-500"
                    />
                    <span className="text-gray-400">Use Speaker Profiles</span>
                    <span className="text-gray-600 text-xs">
                      ({speakers.filter((s) => s.has_embedding).length} ready)
                    </span>
                  </label>
                  {useSpeakerProfiles && (
                    <>
                      <label className="flex items-center gap-2 text-sm pl-5">
                        <input
                          type="checkbox"
                          checked={speakerGreedy}
                          onChange={(e) => setSpeakerGreedy(e.target.checked)}
                          className="accent-purple-500"
                        />
                        <span className="text-gray-400">Always pick highest score</span>
                        <span className="text-gray-600 text-xs">(direct per-segment mapping, no clustering)</span>
                      </label>
                      {!speakerGreedy && (
                        <>
                          <label className="flex items-center gap-2 text-sm pl-5">
                            <span className="w-28 text-gray-500 text-xs">Match threshold</span>
                            <input
                              type="range"
                              min="0.2"
                              max="0.9"
                              step="0.05"
                              value={speakerThreshold}
                              onChange={(e) => setSpeakerThreshold(parseFloat(e.target.value))}
                              className="flex-1 accent-purple-500"
                            />
                            <span className="text-purple-400 font-mono text-xs w-8 text-right">{speakerThreshold.toFixed(2)}</span>
                          </label>
                          <label className="flex items-center gap-2 text-sm pl-5">
                            <span className="w-28 text-gray-500 text-xs">Min margin</span>
                            <input
                              type="range"
                              min="0.0"
                              max="0.4"
                              step="0.05"
                              value={speakerMargin}
                              onChange={(e) => setSpeakerMargin(parseFloat(e.target.value))}
                              className="flex-1 accent-purple-500"
                            />
                            <span className="text-purple-400 font-mono text-xs w-8 text-right">{speakerMargin.toFixed(2)}</span>
                          </label>
                        </>
                      )}
                    </>
                  )}
                </>
              )}            </div>

            <div className="bg-gray-900 rounded-lg p-4 space-y-3">
              <h3 className="font-semibold text-gray-300 text-sm uppercase tracking-wide">
                Preprocessing
              </h3>
              {[
                ['Normalize (loudnorm)', normalize, setNormalize],
                ['Compressor', compressor, setCompressor],
                ['Demucs Vocals', demucs, setDemucs],
                ['Highpass Filter', highpass, setHighpass],
                ['Lowpass Filter', lowpass, setLowpass],
              ].map(([label, val, setter]) => (
                <label key={label} className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={val}
                    onChange={(e) => setter(e.target.checked)}
                    className="accent-purple-500"
                  />
                  <span className="text-gray-300">{label}</span>
                </label>
              ))}
            </div>
          </div>

          {/* Start button */}
          <button
            disabled={!selectedFile || starting}
            onClick={handleStart}
            className={`w-full py-3 rounded-lg font-semibold text-lg transition ${
              !selectedFile || starting
                ? 'bg-gray-700 text-gray-500 cursor-not-allowed'
                : 'bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 text-white shadow-lg'
            }`}
          >
            {starting ? 'Starting…' : `🚀 Transcribe ${selectedFile || '...'}`}
          </button>
        </div>
      )}

      {/* ═══ PROGRESS VIEW ═══ */}
      {view === 'progress' && (
        <div className="space-y-4">
          <div className="bg-gray-900 rounded-lg p-6">
            <div className="flex items-center justify-between mb-3">
              <span className="text-sm font-medium text-gray-300">
                {STEP_LABELS[currentStep] || currentStep}
              </span>
              <div className="flex items-center gap-3">
                {formatEta(eta) && currentStep !== 'done' && currentStep !== 'error' && (
                  <span className="text-xs text-gray-500">{formatEta(eta)}</span>
                )}
                <span className="text-sm text-purple-400 font-mono">
                  {Math.round(progress)}%
                </span>
              </div>
            </div>
            {/* Progress bar */}
            <div className="w-full bg-gray-800 rounded-full h-3 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-1000 ease-linear ${
                  currentStep === 'error'
                    ? 'bg-red-500'
                    : currentStep === 'cancelled'
                    ? 'bg-yellow-500'
                    : currentStep === 'done'
                    ? 'bg-green-500'
                    : 'bg-gradient-to-r from-purple-500 to-pink-500'
                }`}
                style={{ width: `${Math.min(progress, 100)}%` }}
              />
            </div>
            {/* Elapsed time */}
            {pipelineStartTime && currentStep !== 'done' && currentStep !== 'error' && (
              <div className="text-xs text-gray-600 mt-1">
                Elapsed: {formatTime(Math.floor((Date.now() - pipelineStartTime) / 1000))}
              </div>
            )}
            {/* Step indicators */}
            <div className="flex gap-1 mt-3 flex-wrap">
              {Object.entries(STEP_LABELS)
                .filter(([k]) => !['queued', 'done', 'error', 'cancelled'].includes(k))
                .map(([key, label]) => {
                  const stepOrder = [
                    'extract_audio',
                    'normalize',
                    'compress',
                    'demucs',
                    'filter',
                    'transcribe',
                    'align',
                    'diarize',
                    'export',
                  ];
                  const currentIdx = stepOrder.indexOf(currentStep);
                  const thisIdx = stepOrder.indexOf(key);
                  const isDone = currentStep === 'done' || thisIdx < currentIdx;
                  const isActive = thisIdx === currentIdx;
                  return (
                    <span
                      key={key}
                      className={`text-xs px-2 py-0.5 rounded ${
                        isDone
                          ? 'bg-green-900/50 text-green-400'
                          : isActive
                          ? 'bg-purple-900/50 text-purple-300 animate-pulse'
                          : 'bg-gray-800 text-gray-600'
                      }`}
                    >
                      {label}
                    </span>
                  );
                })}
            </div>
          </div>

          {/* Log output */}
          <div className="bg-gray-900 rounded-lg p-4">
            <h3 className="text-sm font-semibold text-gray-400 mb-2">Log Output</h3>
            <div
              ref={logRef}
              className="bg-black/50 rounded p-3 h-64 overflow-y-auto font-mono text-xs text-gray-400 space-y-0.5"
            >
              {logs.map((line, i) => (
                <div
                  key={i}
                  className={
                    line.startsWith('ERROR')
                      ? 'text-red-400'
                      : line.startsWith('WARNING')
                      ? 'text-yellow-400'
                      : line.startsWith('$')
                      ? 'text-blue-400'
                      : ''
                  }
                >
                  {line}
                </div>
              ))}
              {currentStep !== 'done' && currentStep !== 'error' && (
                <div className="text-purple-400 animate-pulse">▌</div>
              )}
            </div>
          </div>

          {/* Navigate to result when done */}
          {(currentStep === 'done' || currentStep === 'error' || currentStep === 'cancelled') && (
            <button
              onClick={() => currentStep === 'done' ? fetchJob(jobId) : setView('upload')}
              className="w-full py-2 bg-purple-600 hover:bg-purple-500 rounded-lg font-medium transition"
            >
              {currentStep === 'done' ? 'View Results →' : currentStep === 'cancelled' ? '← Back' : 'View Details →'}
            </button>
          )}

          {/* Stop button while running */}
          {currentStep !== 'done' && currentStep !== 'error' && currentStep !== 'cancelled' && (
            <button
              onClick={handleCancel}
              disabled={cancelling}
              className="w-full py-2 bg-red-700 hover:bg-red-600 disabled:bg-red-900 disabled:text-gray-500 rounded-lg font-medium transition flex items-center justify-center gap-2"
            >
              <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                <rect x="4" y="4" width="12" height="12" rx="1" />
              </svg>
              {cancelling ? 'Cancelling...' : 'Stop Transcription'}
            </button>
          )}
        </div>
      )}

      {/* ═══ RESULT VIEW ═══ */}
      {view === 'result' && job && (
        <div className="space-y-4">
          {/* Job info bar */}
          <div className="bg-gray-900 rounded-lg p-4 flex items-center justify-between">
            <div>
              <span className="text-sm text-gray-400">Job: </span>
              <span className="font-mono text-sm text-purple-400">{job.job_id}</span>
              <span className="text-sm text-gray-600 ml-3">{job.filename}</span>
            </div>
            <div className="flex items-center gap-2">
              <span
                className={`text-xs px-2 py-0.5 rounded font-medium ${
                  job.status === 'done'
                    ? 'bg-green-900/50 text-green-400'
                    : job.status === 'error'
                    ? 'bg-red-900/50 text-red-400'
                    : 'bg-yellow-900/50 text-yellow-400'
                }`}
              >
                {job.status.toUpperCase()}
              </span>
              <span className="text-xs text-gray-500">
                {job.segments?.length || 0} segments
              </span>
            </div>
          </div>

          {/* Error display */}
          {job.error && (
            <div className="bg-red-900/20 border border-red-800 rounded-lg p-4 text-red-300 text-sm">
              {job.error}
            </div>
          )}

          {/* Export & tools */}
          {job.status === 'done' && (
            <>
              <div className="flex gap-2 flex-wrap">
                {Object.entries(job.output_files || {}).map(([fmt, fname]) => (
                  <a
                    key={fmt}
                    href={`${API_BASE}/jobs/${job.job_id}/files/${fname}`}
                    download
                    className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 rounded text-sm font-medium text-purple-300 transition"
                  >
                    ⬇ {fmt.toUpperCase()}
                  </a>
                ))}
                <button
                  onClick={copyTranscript}
                  className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 rounded text-sm font-medium text-gray-300 transition"
                >
                  📋 Copy
                </button>
                <button
                  onClick={() => setEditingSpeakers(!editingSpeakers)}
                  className={`px-3 py-1.5 rounded text-sm font-medium transition ${
                    editingSpeakers
                      ? 'bg-purple-700 text-white'
                      : 'bg-gray-800 hover:bg-gray-700 text-gray-300'
                  }`}
                >
                  🏷 Rename Speakers
                </button>
              </div>

              {/* Speaker rename */}
              {editingSpeakers && (
                <div className="bg-gray-900 rounded-lg p-4 space-y-2">
                  <h3 className="text-sm font-semibold text-gray-400 mb-2">
                    Speaker Mapping
                  </h3>
                  {getUniqueSpeakers().map((spk) => (
                    <div key={spk} className="flex items-center gap-2">
                      <span className="text-xs font-mono text-gray-500 w-28">{spk}</span>
                      <span className="text-gray-600">→</span>
                      <input
                        type="text"
                        placeholder={spk}
                        value={speakerMap[spk] || ''}
                        onChange={(e) =>
                          setSpeakerMap((prev) => ({
                            ...prev,
                            [spk]: e.target.value,
                          }))
                        }
                        className="bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm flex-1"
                      />
                    </div>
                  ))}
                  <button
                    onClick={saveSpeakerMap}
                    className="mt-2 px-4 py-1.5 bg-purple-600 hover:bg-purple-500 rounded text-sm font-medium transition"
                  >
                    Save & Re-export
                  </button>
                </div>
              )}

              {/* Search */}
              <div className="relative">
                <input
                  type="text"
                  placeholder="Search transcript..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="w-full bg-gray-900 border border-gray-700 rounded-lg px-4 py-2 text-sm focus:border-purple-500 focus:outline-none"
                />
                {search && (
                  <span className="absolute right-3 top-2 text-xs text-gray-500">
                    {filteredSegments().length} results
                  </span>
                )}
              </div>

              {/* Segments */}
              <div className="bg-gray-900 rounded-lg divide-y divide-gray-800/50 max-h-[60vh] overflow-y-auto">
                {filteredSegments().map((seg, i) => (
                  <div key={i} className="px-4 py-2 hover:bg-gray-800/50 transition">
                    <div className="flex items-center gap-2 mb-0.5">
                      <span className="text-xs font-mono text-gray-500">
                        {formatTime(seg.start)}
                      </span>
                      <span
                        className={`text-xs font-semibold px-1.5 py-0.5 rounded ${
                          speakerColors(resolveSpeaker(seg.speaker))
                        }`}
                      >
                        {resolveSpeaker(seg.speaker)}
                      </span>
                    </div>
                    <p className="text-sm text-gray-200 leading-relaxed">{seg.text}</p>
                  </div>
                ))}
              </div>
            </>
          )}

          {/* Back button */}
          <button
            onClick={() => {
              setView('upload');
              setJob(null);
              setJobId(null);
            }}
            className="text-sm text-gray-500 hover:text-gray-300 transition"
          >
            ← New Transcription
          </button>
        </div>
      )}

      {/* ═══ SPEAKERS VIEW ═══ */}
      {view === 'speakers' && (
        <div className="space-y-6">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-gray-300">Speaker Profiles</h2>
            <button
              onClick={fetchSpeakers}
              className="text-xs px-2 py-1 bg-gray-800 hover:bg-gray-700 rounded text-gray-400 transition"
            >
              ↻ Refresh
            </button>
          </div>

          {/* Add new speaker */}
          <div className="bg-gray-900 rounded-lg p-4">
            <h3 className="text-sm font-semibold text-gray-400 mb-3 uppercase tracking-wide">
              Add Speaker
            </h3>
            <div className="flex gap-2">
              <input
                type="text"
                value={newSpeakerName}
                onChange={(e) => setNewSpeakerName(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && createSpeaker()}
                placeholder="Player name (e.g. Thorin)"
                className="flex-1 bg-gray-800 border border-gray-700 rounded px-3 py-2 text-sm focus:border-purple-500 focus:outline-none"
              />
              <button
                onClick={createSpeaker}
                disabled={!newSpeakerName.trim()}
                className="px-4 py-2 bg-purple-600 hover:bg-purple-500 disabled:bg-gray-700 disabled:text-gray-500 rounded text-sm font-medium transition"
              >
                + Add
              </button>
            </div>
          </div>

          {/* Speaker list */}
          {speakers.length === 0 ? (
            <p className="text-gray-500 text-sm text-center py-8">
              No speaker profiles yet. Add one above.
            </p>
          ) : (
            speakers.map((speaker) => (
              <div key={speaker.name} className="bg-gray-900 rounded-lg p-4 space-y-3">
                {/* Speaker header */}
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <span className="font-semibold text-gray-200">{speaker.name}</span>
                    {speaker.has_embedding ? (
                      <span className="text-xs px-2 py-0.5 rounded bg-green-900/50 text-green-400">
                        ● Ready
                      </span>
                    ) : (
                      <span className="text-xs px-2 py-0.5 rounded bg-gray-800 text-gray-500">
                        No embedding
                      </span>
                    )}
                  </div>
                  <button
                    onClick={() => deleteSpeaker(speaker.name)}
                    className="text-gray-600 hover:text-red-400 transition text-sm px-2"
                    title="Delete speaker"
                  >
                    🗑
                  </button>
                </div>

                {/* Clip list */}
                {speaker.clips.length > 0 && (
                  <div className="space-y-1">
                    {speaker.clips.map((clip) => (
                      <div
                        key={clip}
                        className="flex items-center justify-between bg-gray-800/60 rounded px-3 py-1.5"
                      >
                        <span className="text-xs font-mono text-gray-400">🎵 {clip}</span>
                        <button
                          onClick={() => deleteClip(speaker.name, clip)}
                          className="text-gray-600 hover:text-red-400 transition text-xs ml-3"
                          title="Remove clip"
                        >
                          ✕
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                {/* Actions */}
                <div className="flex gap-2 flex-wrap">
                  <label className="cursor-pointer">
                    <span className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 rounded text-xs font-medium text-gray-300 transition inline-block">
                      + Upload Clip
                    </span>
                    <input
                      type="file"
                      accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac"
                      className="hidden"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) { uploadClip(speaker.name, file); e.target.value = ''; }
                      }}
                    />
                  </label>
                  <button
                    onClick={() => generateEmbedding(speaker.name)}
                    disabled={speaker.clips.length === 0 || !!generatingEmbedding[speaker.name]}
                    className="px-3 py-1.5 bg-purple-700 hover:bg-purple-600 disabled:bg-gray-700 disabled:text-gray-500 rounded text-xs font-medium transition"
                  >
                    {generatingEmbedding[speaker.name] ? '⏳ Generating…' : '⚡ Generate Embeddings'}
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {/* ═══ JOBS LIST VIEW ═══ */}
      {view === 'jobs' && (
        <div className="space-y-3">
          <h2 className="text-lg font-semibold text-gray-300">All Jobs</h2>
          {jobs.length === 0 ? (
            <p className="text-gray-500 text-sm">No jobs yet.</p>
          ) : (
            jobs.map((j) => (
              <div
                key={j.job_id}
                className="bg-gray-900 rounded-lg p-4 flex items-center justify-between hover:bg-gray-800/70 transition"
              >
                <div
                  className="flex-1 cursor-pointer"
                  onClick={() => {
                    setJobId(j.job_id);
                    fetchJob(j.job_id).then(() => {
                      if (j.status === 'running' || j.status === 'queued') {
                        setView('progress');
                        connectWS(j.job_id);
                      } else {
                        setView('result');
                      }
                    });
                  }}
                >
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-sm text-purple-400">{j.job_id}</span>
                    <span
                      className={`text-xs px-2 py-0.5 rounded font-medium ${
                        j.status === 'done'
                          ? 'bg-green-900/50 text-green-400'
                          : j.status === 'error'
                          ? 'bg-red-900/50 text-red-400'
                          : j.status === 'running'
                          ? 'bg-purple-900/50 text-purple-300'
                          : 'bg-gray-800 text-gray-500'
                      }`}
                    >
                      {j.status}
                    </span>
                    <span className="text-xs text-gray-500">{Math.round(j.progress)}%</span>
                  </div>
                  <div className="text-xs text-gray-500 mt-1">
                    {j.filename} — {new Date(j.created_at).toLocaleString('de-DE')}
                  </div>
                </div>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    deleteJob(j.job_id);
                  }}
                  className="text-gray-600 hover:text-red-400 transition text-sm px-2"
                  title="Delete job"
                >
                  🗑
                </button>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

// ─── Speaker color utility ────────────────────────────────────
const SPEAKER_COLORS = [
  'bg-blue-900/50 text-blue-300',
  'bg-green-900/50 text-green-300',
  'bg-yellow-900/50 text-yellow-300',
  'bg-pink-900/50 text-pink-300',
  'bg-cyan-900/50 text-cyan-300',
  'bg-orange-900/50 text-orange-300',
  'bg-violet-900/50 text-violet-300',
  'bg-rose-900/50 text-rose-300',
  'bg-teal-900/50 text-teal-300',
  'bg-lime-900/50 text-lime-300',
];
const speakerColorMap = {};
function speakerColors(name) {
  if (!name) return 'bg-gray-800 text-gray-400';
  if (!speakerColorMap[name]) {
    const idx = Object.keys(speakerColorMap).length % SPEAKER_COLORS.length;
    speakerColorMap[name] = SPEAKER_COLORS[idx];
  }
  return speakerColorMap[name];
}
