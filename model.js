import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  Settings2,
  BrainCircuit,
  Activity,
  Type,
  ChevronRight,
  Info,
  Terminal,
  Zap,
  MessageSquare,
  Sliders
} from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer
} from 'recharts';

// --- N-gram inference (Marcus Aurelius) ---
const FALLBACK_VOCAB = ['the', 'soul', 'nature', 'reason', 'man', 'things', 'mind', 'life', 'good', 'evil', 'death', 'god', 'thy', 'thou', 'virtue', 'justice', 'truth', 'body', 'spirit', 'present'];

function tokenize(text) {
  return String(text)
    .replace(/[^\w\s']/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
}

function sampleWithTempAndTopP(counts, vocab, temperature, topP) {
  const entries = Object.entries(counts).map(([idx, c]) => ({ idx: parseInt(idx, 10), count: c }));
  if (entries.length === 0) return vocab[Math.floor(Math.random() * vocab.length)];
  const invT = 1 / Math.max(0.01, temperature);
  const scores = entries.map(({ idx, count }) => ({ idx, score: Math.pow(count, invT) }));
  const sum = scores.reduce((s, x) => s + x.score, 0);
  scores.forEach(x => { x.prob = x.score / sum; });
  scores.sort((a, b) => b.prob - a.prob);
  let cum = 0;
  const cutoff = [];
  for (const x of scores) {
    cum += x.prob;
    cutoff.push(x);
    if (cum >= topP) break;
  }
  const r = Math.random();
  let acc = 0;
  for (const x of cutoff) {
    acc += x.prob;
    if (r <= acc) return vocab[x.idx];
  }
  return vocab[cutoff[cutoff.length - 1].idx];
}

const App = () => {
  // Model Parameters
  const [params, setParams] = useState({
    temperature: 0.8,
    topP: 0.9,
    learningRate: 0.001,
    batchSize: 32,
    contextSize: 64,
    predictionLength: 10, // New parameter for dynamic token count
  });

  // Simulation State
  const [isTraining, setIsTraining] = useState(false);
  const [progress, setProgress] = useState(0);
  const [lossHistory, setLossHistory] = useState([]);
  const [userInput, setUserInput] = useState("The soul becomes");
  const [generatedText, setGeneratedText] = useState("");
  const [activeTab, setActiveTab] = useState('overview');
  const [logs, setLogs] = useState(["[System] Marcus Aurelius initialized.", "[System] Loading Meditations (marcus-model.json)..."]);
  const [modelData, setModelData] = useState(null);
  const [modelError, setModelError] = useState(null);

  // Attention Visualization State
  const [attentionMap, setAttentionMap] = useState([]);

  const trainingRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    fetch('marcus-model.json')
      .then(r => { if (!r.ok) throw new Error(r.statusText); return r.json(); })
      .then(data => {
        if (cancelled) return;
        setModelData(data);
        setModelError(null);
        setLogs(prev => [`[${new Date().toLocaleTimeString()}] Loaded: ${(data.stats?.totalTokens || 0).toLocaleString()} tokens, vocab ${data.stats?.vocabSize || 0}.`, ...prev].slice(0, 12));
      })
      .catch(err => {
        if (cancelled) return;
        setModelError(err.message);
        setLogs(prev => [`[${new Date().toLocaleTimeString()}] Model load failed: ${err.message}. Using fallback.`, ...prev].slice(0, 12));
      });
    return () => { cancelled = true; };
  }, []);

  // Simulation of Training step
  const runTrainingStep = () => {
    setProgress(prev => {
      if (prev >= 100) {
        setIsTraining(false);
        addLog("[Training] Complete. N-gram model ready for inference.");
        return 100;
      }

      const currentEpoch = prev;
      const newLoss = 4.5 * Math.exp(-currentEpoch / 30) + (Math.random() * 0.1);
      setLossHistory(h => [...h, { epoch: currentEpoch, loss: newLoss }].slice(-50));

      // Update Attention Visual (8x8 grid)
      const size = 8;
      const newMap = Array(size).fill(0).map(() =>
        Array(size).fill(0).map(() => Math.random())
      );
      setAttentionMap(newMap);

      return prev + 1;
    });
  };

  useEffect(() => {
    if (isTraining) {
      trainingRef.current = setInterval(runTrainingStep, 150);
    } else {
      clearInterval(trainingRef.current);
    }
    return () => clearInterval(trainingRef.current);
  }, [isTraining]);

  const addLog = (msg) => {
    setLogs(prev => [`[${new Date().toLocaleTimeString()}] ${msg}`, ...prev].slice(0, 10));
  };

  const startTraining = () => {
    if (progress >= 100) {
      setProgress(0);
      setLossHistory([]);
    }
    setIsTraining(true);
    addLog(`[Config] LR: ${params.learningRate}, Temp: ${params.temperature}`);
    addLog(modelData ? "[Training] Fine-tuning on Meditations (n-gram)..." : "[Training] Load marcus-model.json for corpus.");
  };

  const handleGenerateNextWords = () => {
    const vocab = modelData ? modelData.vocab : FALLBACK_VOCAB;
    const bigrams = modelData?.bigrams ?? null;
    const trigrams = modelData?.trigrams ?? null;
    if (!modelData) addLog("[Warning] marcus-model.json not loaded; using fallback vocab.");
    else if (progress < 10 && !isTraining) addLog("[Warning] Model not trained; output may be less coherent.");
    addLog(`[Inference] Processing: "${userInput}"`);
    addLog(`[Inference] Length: ${params.predictionLength} tokens, temp=${params.temperature}, topP=${params.topP}`);
    const vocabIdx = new Map(vocab.map((w, i) => [w, i]));
    const tokens = tokenize(userInput);
    const out = [...tokens];
    const temp = Math.max(0.01, params.temperature);
    const topP = Math.max(0.01, Math.min(1, params.topP));
    for (let step = 0; step < params.predictionLength; step++) {
      let counts = {};
      const last2 = out.length >= 2 ? [out[out.length - 2], out[out.length - 1]] : null;
      const last1 = out.length >= 1 ? out[out.length - 1] : null;
      const key2 = last2 && vocabIdx.has(last2[0]) && vocabIdx.has(last2[1]) ? `${vocabIdx.get(last2[0])} ${vocabIdx.get(last2[1])}` : null;
      const key1 = last1 && vocabIdx.has(last1) ? String(vocabIdx.get(last1)) : null;
      if (key2 && trigrams?.[key2]) counts = trigrams[key2];
      else if (key1 && bigrams?.[key1]) counts = bigrams[key1];
      const nextWord = counts && Object.keys(counts).length ? sampleWithTempAndTopP(counts, vocab, temp, topP) : vocab[Math.floor(Math.random() * vocab.length)];
      out.push(nextWord);
    }
    const generated = out.slice(tokens.length).join(' ');
    setGeneratedText(generated);
    addLog(`[Inference] Generated ${params.predictionLength} tokens.`);
  };

  return (
    <div className="flex flex-col h-screen bg-slate-950 text-slate-200 font-sans overflow-hidden">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-slate-900/50 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-indigo-500 rounded-lg shadow-[0_0_15px_rgba(99,102,241,0.5)]">
            <BrainCircuit className="w-6 h-6 text-white" />
          </div>
          <h1 className="text-xl font-bold tracking-tight">Marcus Aurelius <span className="text-indigo-400 font-medium text-sm">Complete the sentence</span></h1>
        </div>

        <div className="flex items-center gap-4">
          <div className="flex bg-slate-800 rounded-full p-1">
            <button
              onClick={() => setActiveTab('overview')}
              className={`px-4 py-1.5 rounded-full text-sm transition-all ${activeTab === 'overview' ? 'bg-indigo-500 text-white shadow-lg' : 'hover:text-white font-medium text-slate-400'}`}
            >
              Dashboard
            </button>
            <button
              onClick={() => setActiveTab('internals')}
              className={`px-4 py-1.5 rounded-full text-sm transition-all ${activeTab === 'internals' ? 'bg-indigo-500 text-white shadow-lg' : 'hover:text-white font-medium text-slate-400'}`}
            >
              Attention Map
            </button>
          </div>

          <div className="h-6 w-[1px] bg-slate-700 mx-2" />

          {isTraining ? (
            <button onClick={() => setIsTraining(false)} className="flex items-center gap-2 px-4 py-2 bg-amber-500/10 text-amber-500 border border-amber-500/50 rounded-lg hover:bg-amber-500 hover:text-white transition-all font-semibold">
              <Pause className="w-4 h-4" /> Pause
            </button>
          ) : (
            <button onClick={startTraining} className="flex items-center gap-2 px-6 py-2 bg-indigo-600 text-white rounded-lg hover:bg-indigo-500 shadow-lg shadow-indigo-500/20 transition-all active:scale-95 font-semibold">
              <Play className="w-4 h-4 fill-current" /> {progress > 0 ? 'Resume' : 'Start Training'}
            </button>
          )}
        </div>
      </header>

      <main className="flex-1 flex overflow-hidden">
        {/* Sidebar Controls */}
        <aside className="w-80 border-r border-slate-800 bg-slate-900 p-6 overflow-y-auto custom-scrollbar">
          <div className="flex items-center gap-2 mb-6 text-indigo-400">
            <Settings2 className="w-5 h-5" />
            <h2 className="font-semibold uppercase text-xs tracking-wider">Parameters</h2>
          </div>

          <div className="space-y-6">
            <ParamSlider
              label="Temperature"
              desc="Creativity vs Accuracy"
              value={params.temperature}
              min={0.1} max={2.0} step={0.1}
              onChange={v => setParams(p => ({ ...p, temperature: v }))}
            />
            <ParamSlider
              label="Top-P Confidence"
              desc="Next word probability filter"
              value={params.topP}
              min={0.5} max={1.0} step={0.01}
              onChange={v => setParams(p => ({ ...p, topP: v }))}
            />
            <ParamSlider
              label="Learning Rate"
              desc="Training speed (step size)"
              value={params.learningRate}
              min={0.0001} max={0.01} step={0.0001}
              onChange={v => setParams(p => ({ ...p, learningRate: v }))}
              format={v => v.toFixed(4)}
            />

            <div className="pt-4 border-t border-slate-800">
              <div className="flex items-center gap-2 mb-3">
                <Sliders className="w-3 h-3 text-slate-500" />
                <label className="text-xs font-semibold text-slate-500 uppercase tracking-tighter">Model Generation Config</label>
              </div>

              <ParamSlider
                label="Prediction Length"
                desc="Tokens to generate"
                value={params.predictionLength}
                min={1} max={100} step={1}
                onChange={v => setParams(p => ({ ...p, predictionLength: v }))}
                format={v => `${v} tokens`}
              />

              <div className="grid grid-cols-2 gap-2 mt-4">
                <div className="bg-slate-800/50 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500">Heads</div>
                  <div className="text-md font-mono font-bold">8</div>
                </div>
                <div className="bg-slate-800/50 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500">Block Depth</div>
                  <div className="text-md font-mono font-bold">8 Layers</div>
                </div>
              </div>
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <section className="flex-1 flex flex-col p-6 bg-slate-950 gap-6 overflow-y-auto">

          {activeTab === 'overview' ? (
            <>
              {/* Training Progress Card */}
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-6">
                  <div className="flex items-center justify-between mb-6">
                    <div className="flex items-center gap-2">
                      <Activity className="w-5 h-5 text-emerald-400" />
                      <h3 className="font-semibold">Training Loss</h3>
                    </div>
                  </div>
                  <div className="h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={lossHistory}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                        <XAxis dataKey="epoch" hide />
                        <YAxis stroke="#475569" fontSize={10} tickFormatter={(v) => v.toFixed(1)} />
                        <Tooltip
                          contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px' }}
                          itemStyle={{ color: '#818cf8' }}
                        />
                        <Line type="monotone" dataKey="loss" stroke="#6366f1" strokeWidth={2} dot={false} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col items-center justify-center text-center">
                  <div className="relative w-28 h-28 flex items-center justify-center">
                    <svg className="w-full h-full transform -rotate-90">
                      <circle cx="56" cy="56" r="50" stroke="currentColor" strokeWidth="6" fill="transparent" className="text-slate-800" />
                      <circle
                        cx="56" cy="56" r="50" stroke="currentColor" strokeWidth="6" fill="transparent"
                        strokeDasharray={314.159}
                        strokeDashoffset={314.159 - (314.159 * progress) / 100}
                        className="text-indigo-500 transition-all duration-300"
                        strokeLinecap="round"
                      />
                    </svg>
                    <div className="absolute text-xl font-mono font-bold">{progress}%</div>
                  </div>
                  <p className="mt-3 text-xs text-slate-500 font-medium">Model Trained Capacity</p>
                </div>
              </div>

              {/* Inference Box */}
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 space-y-6 shadow-xl">
                <div className="flex items-center justify-between border-b border-slate-800 pb-4">
                  <div className="flex items-center gap-2 text-indigo-400">
                    <MessageSquare className="w-5 h-5" />
                    <h3 className="font-semibold uppercase text-xs tracking-widest">Interactive Inference</h3>
                  </div>
                  <div className="bg-indigo-500/10 text-indigo-400 px-3 py-1 rounded-full text-[10px] font-bold border border-indigo-500/20">
                    Target: {params.predictionLength} tokens
                  </div>
                </div>

                <div className="space-y-4">
                  <div>
                    <label className="text-xs font-bold text-slate-500 uppercase mb-2 block">Seed Prompt</label>
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={userInput}
                        onChange={(e) => setUserInput(e.target.value)}
                        placeholder="e.g. The soul becomes..."
                        className="flex-1 bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 text-sm font-mono focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition-all"
                      />
                      <button
                        onClick={handleGenerateNextWords}
                        disabled={isTraining}
                        className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white px-6 py-3 rounded-xl font-bold text-sm transition-all shadow-lg active:scale-95 flex items-center gap-2"
                      >
                        <Zap className="w-4 h-4" /> Generate
                      </button>
                    </div>
                  </div>

                  <div className="pt-4">
                    <label className="text-xs font-bold text-slate-500 uppercase mb-2 block">Completion Results</label>
                    <div className="bg-black/40 rounded-xl p-6 border border-slate-800 min-h-[120px] relative overflow-hidden">
                      <div className="absolute top-0 right-0 w-32 h-32 bg-indigo-500/5 rounded-full -mr-16 -mt-16 blur-3xl"></div>
                      <div className="absolute bottom-0 left-0 w-32 h-32 bg-emerald-500/5 rounded-full -ml-16 -mb-16 blur-3xl"></div>

                      <p className="font-mono text-lg leading-relaxed text-indigo-100/90 relative z-10">
                        <span className="text-slate-500 opacity-60">"{userInput} </span>
                        {generatedText ? (
                          <span className="text-indigo-400 font-bold underline decoration-indigo-500/30 underline-offset-8">
                            {generatedText}
                          </span>
                        ) : (
                          <span className="animate-pulse text-slate-700">...</span>
                        )}
                        <span className="text-slate-500 opacity-60">"</span>
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            </>
          ) : (
            /* Attention Visualizer */
            <div className="flex flex-col h-full bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl">
              <div className="p-6 border-b border-slate-800 flex justify-between items-center">
                <div>
                  <h3 className="font-semibold">Self-Attention Matrix</h3>
                  <p className="text-xs text-slate-500">Showing weights across {params.predictionLength} prospective tokens.</p>
                </div>
                <div className="flex gap-2">
                  {[1, 2, 3, 4].map(i => (
                    <button key={i} className={`w-8 h-8 rounded-lg flex items-center justify-center text-[10px] font-bold border transition-all ${i === 1 ? 'bg-indigo-500 border-indigo-400 text-white shadow-lg shadow-indigo-500/20' : 'bg-slate-800 border-slate-700 text-slate-500 hover:border-slate-500'}`}>
                      H{i}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex-1 p-8 flex flex-col items-center justify-center">
                <div className="grid grid-cols-8 gap-1.5 bg-slate-800 p-3 rounded-2xl border border-slate-700 shadow-inner">
                  {attentionMap.flat().map((val, idx) => (
                    <div
                      key={idx}
                      className="w-10 h-10 lg:w-14 lg:h-14 rounded-md transition-all duration-300 flex items-center justify-center overflow-hidden group"
                      style={{
                        backgroundColor: `rgba(99, 102, 241, ${val})`,
                        opacity: val > 0.05 ? 1 : 0.1
                      }}
                    >
                      <span className="text-[8px] opacity-0 group-hover:opacity-100 font-mono text-white/50">{val.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
                <div className="mt-8 flex gap-8 items-center">
                  <div className="flex items-center gap-2">
                    <div className="w-3 h-3 rounded-full bg-slate-800 border border-slate-700"></div>
                    <span className="text-[10px] text-slate-500 uppercase font-bold tracking-widest">No Attention</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-3 h-3 rounded-full bg-indigo-500"></div>
                    <span className="text-[10px] text-slate-500 uppercase font-bold tracking-widest">Max Attention</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Terminal/Log Panel */}
        <aside className="w-80 border-l border-slate-800 bg-slate-900 p-6 flex flex-col">
          <div className="flex items-center gap-2 mb-4">
            <Terminal className="w-4 h-4 text-emerald-400" />
            <h3 className="text-xs font-bold uppercase text-slate-500 tracking-widest">Inference Logs</h3>
          </div>
          <div className="flex-1 bg-black/60 rounded-xl p-4 font-mono text-[10px] leading-relaxed overflow-y-auto custom-scrollbar space-y-2 border border-slate-800">
            {logs.map((log, i) => (
              <div key={i} className={log.includes('Inference') ? 'text-indigo-400' : 'text-slate-500'}>
                {log}
              </div>
            ))}
            {isTraining && (
              <div className="text-emerald-500 flex items-center gap-2 mt-2">
                <ChevronRight className="w-3 h-3 animate-pulse" /> Running AdamW...
              </div>
            )}
          </div>
        </aside>
      </main>

      <style dangerouslySetInnerHTML={{
        __html: `
        .custom-scrollbar::-webkit-scrollbar { width: 4px; }
        .custom-scrollbar::-webkit-scrollbar-track { background: transparent; }
        .custom-scrollbar::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 10px; }
        .custom-scrollbar::-webkit-scrollbar-thumb:hover { background: #334155; }
      `}} />
    </div>
  );
};

const ParamSlider = ({ label, desc, value, min, max, step, onChange, format = (v) => v }) => (
  <div className="space-y-3">
    <div className="flex justify-between items-end">
      <div>
        <label className="text-sm font-medium text-slate-200 block">{label}</label>
        <span className="text-[10px] text-slate-500 leading-none">{desc}</span>
      </div>
      <span className="font-mono text-indigo-400 text-xs font-bold bg-indigo-500/10 px-2 py-0.5 rounded border border-indigo-500/20">
        {format(value)}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
    />
  </div>
);

export default App;