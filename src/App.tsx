import React, { useState, useEffect, useRef, Component, ReactNode, ErrorInfo } from 'react';
import { Navbar } from './components/Navbar';
import { VoiceRecorder } from './components/VoiceRecorder';
import { StrategySelector } from './components/StrategySelector';
import { AnswerCard } from './components/AnswerCard';
import {
  RAGQueryResponse,
  BenchmarkMetrics,
  HealthInfo,
  ChunkItem,
} from './types';
import {
  Activity,
  AlertCircle,
  BarChart2,
  Clock,
  Database,
  Layers,
  Play,
  RefreshCw,
  ShieldCheck,
  Zap,
  Search,
  Filter,
  CheckCircle2,
  XCircle,
  Cpu,
} from 'lucide-react';

interface ErrorBoundaryProps {
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
}

class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  declare props: ErrorBoundaryProps;
  declare state: ErrorBoundaryState;

  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.error('Uncaught React Error:', error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-slate-950 text-white flex items-center justify-center p-6">
          <div className="max-w-md w-full bg-slate-900 border border-slate-800 rounded-2xl p-6 text-center shadow-2xl">
            <AlertCircle className="w-12 h-12 text-rose-500 mx-auto mb-4 animate-bounce" />
            <h2 className="text-xl font-bold mb-2">Application Encountered An Error</h2>
            <p className="text-xs text-slate-400 mb-6 font-mono bg-slate-950 p-3 rounded-lg border border-slate-800 text-left overflow-x-auto">
              {this.state.error?.message || 'Unknown render error'}
            </p>
            <button
              onClick={() => window.location.reload()}
              className="px-5 py-2.5 bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold rounded-xl text-sm transition-all"
            >
              Reload Application
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  return (
    <ErrorBoundary>
      <MainApp />
    </ErrorBoundary>
  );
}

function MainApp() {
  const [activeTab, setActiveTab] = useState<'search' | 'benchmark' | 'dataset'>('search');
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [selectedStrategy, setSelectedStrategy] = useState<string>('sentence');

  // Query State
  const [isLoadingQuery, setIsLoadingQuery] = useState(false);
  const [queryResponse, setQueryResponse] = useState<RAGQueryResponse | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);

  // Benchmark State
  const [benchmarkData, setBenchmarkData] = useState<BenchmarkMetrics | null>(null);
  const [isRunningBenchmark, setIsRunningBenchmark] = useState(false);
  const [benchmarkProgress, setBenchmarkProgress] = useState<{
    mode: 'retrieval' | 'llm_generation';
    current: number;
    total: number;
    query: string;
    elapsed_ms: number;
  } | null>(null);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  // Dataset State
  const [chunks, setChunks] = useState<ChunkItem[]>([]);
  const [datasetFilter, setDatasetFilter] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [isLoadingDataset, setIsLoadingDataset] = useState(false);

  // Fetch Health
  const fetchHealth = async () => {
    try {
      const res = await fetch('/api/health');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setHealth(data);
      setBackendError(null);
    } catch (err: any) {
      console.warn('Backend health check failed:', err);
      setBackendError('Backend unavailable — start the API server.');
    }
  };

  // Fetch Metrics
  const fetchMetrics = async () => {
    try {
      const res = await fetch('/api/metrics');
      if (res.ok) {
        const data = await res.json();
        if (data.percentiles) {
          setBenchmarkData(data);
        }
      }
    } catch (err) {
      console.warn('Failed to fetch benchmark metrics:', err);
    }
  };

  // Fetch Chunks
  const fetchChunks = async () => {
  setIsLoadingDataset(true);

  try {
    const res = await fetch(
      '/api/chunks?page=1&limit=50'
    );

    if (!res.ok) {
      throw new Error(
        `HTTP ${res.status}`
      );
    }

    const data = await res.json();

    setChunks(data.chunks || []);
  } catch (err) {
    console.warn(
      'Failed to fetch chunks:',
      err
    );
  } finally {
    setIsLoadingDataset(false);
  }
};

 useEffect(() => {
  fetchHealth();
  fetchMetrics();

  const interval = setInterval(
    fetchHealth,
    10000
  );

  return () =>
    clearInterval(interval);
}, []);
useEffect(() => {
  if (
    activeTab === 'dataset' &&
    chunks.length === 0
  ) {
    fetchChunks();
  }
}, [activeTab]);
  // Handle Query Submission
  const handleQuerySubmit = async (queryText: string, audioFile?: File) => {
    setIsLoadingQuery(true);
    setQueryError(null);

    try {
      let res: Response;
      if (audioFile) {
        const formData = new FormData();
        formData.append('file', audioFile);
        formData.append('chunk_strategy', selectedStrategy);
        if (queryText) formData.append('query', queryText);

        res = await fetch('/api/voice-query', {
          method: 'POST',
          body: formData,
        });
      } else {
        res = await fetch('/api/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query: queryText,
            chunk_strategy: selectedStrategy,
          }),
        });
      }

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || errData.details || `Server returned HTTP ${res.status}`);
      }

      const data: RAGQueryResponse = await res.json();
      setQueryResponse(data);
    } catch (err: any) {
      console.error('Query execution error:', err);
      setQueryError(err.message || 'Failed to execute query');
    } finally {
      setIsLoadingQuery(false);
    }
  };

  // Run Benchmark via SSE stream
  const handleRunBenchmark = async () => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    setIsRunningBenchmark(true);
    setBenchmarkError(null);
    setBenchmarkProgress({
      mode: 'retrieval',
      current: 0,
      total: 100,
      query: 'Initializing 100-query benchmark harness...',
      elapsed_ms: 0,
    });

    try {
      const es = new EventSource('/api/benchmark/stream');
      eventSourceRef.current = es;

      es.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === 'progress') {
            setBenchmarkProgress({
              mode: data.mode,
              current: data.current,
              total: data.total,
              query: data.query,
              elapsed_ms: data.elapsed_ms,
            });
          } else if (data.type === 'complete') {
            setBenchmarkData(data.benchmarkData);
            setIsRunningBenchmark(false);
            setBenchmarkProgress(null);
            es.close();
            eventSourceRef.current = null;
          } else if (data.type === 'error') {
            setBenchmarkError(data.error || 'Benchmark execution failed.');
            setIsRunningBenchmark(false);
            setBenchmarkProgress(null);
            es.close();
            eventSourceRef.current = null;
          }
        } catch (err: any) {
          console.error('Failed to parse SSE event:', err);
        }
      };

      es.onerror = () => {
        // Fallback to POST fetch if EventSource fails or closes
        if (eventSourceRef.current) {
          eventSourceRef.current.close();
          eventSourceRef.current = null;
        }
        fetchFallbackBenchmark();
      };
    } catch (err: any) {
      fetchFallbackBenchmark();
    }
  };

  const fetchFallbackBenchmark = async () => {
    try {
      const res = await fetch('/api/benchmark/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ count: 100 }),
      });
      if (!res.ok) throw new Error('Benchmark request failed');
      const data = await res.json();
      setBenchmarkData(data);
    } catch (err: any) {
      setBenchmarkError(err.message || 'Failed to complete benchmark');
    } finally {
      setIsRunningBenchmark(false);
      setBenchmarkProgress(null);
    }
  };

  const handleCancelBenchmark = () => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
    setIsRunningBenchmark(false);
    setBenchmarkProgress(null);
  };

  const filteredChunks = chunks.filter((c) => {
    const matchesFilter = datasetFilter === 'all' || c.strategy === datasetFilter;
    const matchesSearch =
      !searchQuery ||
      c.text.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (c.metadata?.title || '').toLowerCase().includes(searchQuery.toLowerCase());
    return matchesFilter && matchesSearch;
  });

  return (
    <div className="min-h-screen bg-[#02261c] text-[#f8f5ec] font-sans selection:bg-[#ffd000] selection:text-[#022218] flex flex-col">
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} health={health} />

      {/* Backend Unavailable Banner */}
      {backendError && (
        <div className="bg-[#ff007a] text-white border-b-2 border-[#022218] px-4 py-2.5 text-center text-xs font-mono font-bold flex items-center justify-center gap-2 uppercase tracking-wider">
          <AlertCircle className="w-4 h-4 text-white" />
          <span>{backendError}</span>
          <button
            onClick={fetchHealth}
            className="underline text-[#ffd000] hover:text-white font-black ml-2"
          >
            RETRY CONNECTION
          </button>
        </div>
      )}

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 lg:px-8 py-6">
        {/* TAB 1: VOICE RAG SEARCH */}
        {activeTab === 'search' && (
          <div className="space-y-6">
            <StrategySelector
              selectedStrategy={selectedStrategy}
              setSelectedStrategy={setSelectedStrategy}
            />

            <VoiceRecorder onQuerySubmit={handleQuerySubmit} isLoading={isLoadingQuery} />

            {/* Error Message if Query Fails */}
            {queryError && (
              <div className="p-4 rounded-xl bg-[#ff007a] text-white border-2 border-[#022218] text-xs font-mono font-bold flex items-center gap-3 shadow-[4px_4px_0px_#ffd000]">
                <XCircle className="w-5 h-5 text-white shrink-0" />
                <div>
                  <span className="font-black uppercase">Query Error:</span> {queryError}
                </div>
              </div>
            )}

            {/* Answer Display */}
            {queryResponse && (
              <div className="space-y-6">
                <AnswerCard response={queryResponse} />

                {/* Stage Execution Latencies */}
                <div className="bg-[#042e22] border-2 border-[#0d5c45] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12]">
                  <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 mb-4 pb-3 border-b-2 border-[#0d5c45]">
                    <h3 className="text-base font-black font-serif-editorial text-[#ffd000] flex items-center gap-2">
                      <Clock className="w-5 h-5 text-[#ff007a]" />
                      <span>STAGE-LEVEL EXECUTION LATENCY</span>
                    </h3>
                    <span className="text-xs font-mono font-black text-[#022218] bg-[#ffd000] border-2 border-[#022218] px-3 py-1 rounded shadow-[2px_2px_0px_#ff007a]">
                      TOTAL: {queryResponse.latencies.total} MS
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3 text-center font-mono">
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">STT</span>
                      <span className="text-sm font-bold text-[#ffd000]">
                        {queryResponse.latencies.stt} ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">Processing</span>
                      <span className="text-sm font-bold text-[#f8f5ec]">
                        {queryResponse.latencies.query_processing} ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">FAISS Dense</span>
                      <span className="text-sm font-bold text-[#ffd000]">
                        {queryResponse.latencies.dense_retrieval} ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">BM25 Sparse</span>
                      <span className="text-sm font-bold text-[#ffd000]">
                        {queryResponse.latencies.bm25_retrieval} ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">RRF Fusion</span>
                      <span className="text-sm font-bold text-[#ff007a]">
                        {queryResponse.latencies.hybrid_retrieval} ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">Groq Llama 3.3 70B</span>
                      <span className="text-sm font-bold text-[#ffd000]">
                        {queryResponse.latencies.llm_generation} ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase font-black block">Grounding</span>
                      <span className="text-sm font-bold text-[#f8f5ec]">
                        {queryResponse.latencies.grounding} ms
                      </span>
                    </div>
                  </div>
                </div>

                {/* Grounded Sources */}
                <div className="bg-[#042e22] border-2 border-[#0d5c45] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12]">
                  <h3 className="text-base font-black font-serif-editorial text-[#ffd000] mb-4 flex items-center gap-2 pb-2 border-b-2 border-[#0d5c45]">
                    <Database className="w-5 h-5 text-[#ff007a]" />
                    <span>RETRIEVED MSMARCO-XI CONTEXT CHUNKS ({queryResponse.sources.length})</span>
                  </h3>

                  <div className="space-y-3">
                    {queryResponse.sources.map((src, idx) => (
                      <div
                        key={idx}
                        className="p-4 rounded-xl bg-[#022218] border-2 border-[#0d5c45] hover:border-[#ffd000] transition-all"
                      >
                        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-2">
                          <span className="text-xs font-black font-serif-editorial text-[#ffd000]">
                            {src.metadata?.title || `Chunk ${src.chunk_id}`}
                          </span>
                          <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
                            <span className="px-2 py-0.5 rounded bg-[#ffd000] text-[#022218] font-bold border border-[#022218]">
                              RRF: {src.combined_score}
                            </span>
                            <span className="px-2 py-0.5 rounded bg-[#042e22] text-[#f8f5ec] border border-[#0d5c45]">
                              BM25: {src.bm25_score}
                            </span>
                            <span className="px-2 py-0.5 rounded bg-[#042e22] text-[#f8f5ec] border border-[#0d5c45]">
                              FAISS: {src.similarity_score}
                            </span>
                          </div>
                        </div>
                        <p className="text-xs text-[#f8f5ec]/90 leading-relaxed font-mono bg-[#042e22]/80 p-3 rounded-lg border border-[#0d5c45]">
                          {src.text}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: BENCHMARK & LATENCY */}
        {activeTab === 'benchmark' && (
          <div className="space-y-6">
            <div className="bg-[#042e22] border-2 border-[#ffd000] rounded-2xl p-6 lg:p-8 shadow-[6px_6px_0px_#021a12] flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
              <div>
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded bg-[#ff007a] text-white text-xs font-mono font-black uppercase tracking-wider mb-2 border border-[#022218]">
                  <Zap className="w-3.5 h-3.5 text-white" />
                  <span>Dual-Mode Evaluation Harness</span>
                </div>
                <h2 className="text-3xl font-black font-serif-editorial text-[#ffd000]">BENCHMARK DASHBOARD</h2>
                <p className="text-xs text-[#f8f5ec]/80 mt-1 font-sans">
                  Mode 1: 100-query retrieval benchmark (FAISS + BM25 + RRF + Grounding) | Mode 2: 5-query LLM generation
                </p>
              </div>

              <div className="flex items-center gap-3">
                {isRunningBenchmark ? (
                  <button
                    onClick={handleCancelBenchmark}
                    className="px-5 py-3 rounded-xl bg-[#ff007a] hover:bg-[#e0006c] text-white font-black text-sm border-2 border-[#022218] shadow-[4px_4px_0px_#021a12] flex items-center gap-2 transition-all uppercase tracking-wider"
                  >
                    <XCircle className="w-4 h-4 text-white" />
                    <span>Cancel Run</span>
                  </button>
                ) : (
                  <button
                    onClick={handleRunBenchmark}
                    className="px-6 py-3 rounded-xl bg-[#ffd000] hover:bg-[#ffe14d] text-[#022218] font-black text-sm border-2 border-[#022218] shadow-[4px_4px_0px_#ff007a] flex items-center gap-2 transition-all shrink-0 uppercase tracking-wider"
                  >
                    <Play className="w-4 h-4 fill-current text-[#022218]" />
                    <span>Run 100-Query Benchmark</span>
                  </button>
                )}
              </div>
            </div>

            {/* Live Progress Banner */}
            {isRunningBenchmark && benchmarkProgress && (
              <div className="bg-[#022218] border-2 border-[#ffd000] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12] space-y-4">
                <div className="flex items-center justify-between gap-4 font-mono">
                  <div className="flex items-center gap-3">
                    <RefreshCw className="w-5 h-5 text-[#ffd000] animate-spin" />
                    <span className="text-base font-black text-[#ffd000]">
                      RUNNING BENCHMARK: {benchmarkProgress.current} / {benchmarkProgress.total}
                    </span>
                    <span className="px-2 py-0.5 rounded text-xs font-black uppercase bg-[#ff007a] text-white border border-[#022218]">
                      {benchmarkProgress.mode === 'retrieval' ? 'MODE 1: RETRIEVAL' : 'MODE 2: GENERATION'}
                    </span>
                  </div>
                  <span className="text-xs text-[#f8f5ec]/80 font-bold">
                    Elapsed: {benchmarkProgress.elapsed_ms} ms
                  </span>
                </div>

                {/* Progress Bar */}
                <div className="w-full bg-[#042e22] h-3 rounded-full overflow-hidden border border-[#0d5c45]">
                  <div
                    className="bg-[#ffd000] h-full transition-all duration-150"
                    style={{
                      width: `${Math.min(
                        100,
                        Math.max(0, (benchmarkProgress.current / benchmarkProgress.total) * 100)
                      )}%`,
                    }}
                  />
                </div>

                <div className="p-3 bg-[#042e22] rounded-lg border border-[#0d5c45] text-xs font-mono text-[#f8f5ec]/90 truncate">
                  <span className="text-[#ffd000] font-bold mr-2">Current Query:</span>
                  {benchmarkProgress.query}
                </div>
              </div>
            )}

            {/* Error Banner */}
            {benchmarkError && (
              <div className="p-4 rounded-xl bg-[#ff007a]/20 border-2 border-[#ff007a] text-white text-xs font-mono flex items-center justify-between">
                <span>Benchmark Error: {benchmarkError}</span>
                <button
                  onClick={() => setBenchmarkError(null)}
                  className="px-2 py-1 rounded bg-[#ff007a] text-white text-[10px] uppercase font-bold"
                >
                  Dismiss
                </button>
              </div>
            )}

            {/* MODE 1: RETRIEVAL BENCHMARK DISPLAY */}
            {benchmarkData && (
              <div className="space-y-4">
                <div className="flex items-center justify-between border-b-2 border-[#0d5c45] pb-2">
                  <h3 className="text-lg font-black font-serif-editorial text-[#ffd000] flex items-center gap-2">
                    <Database className="w-5 h-5 text-[#ff007a]" />
                    <span>RETRIEVAL BENCHMARK (100 QUERIES)</span>
                  </h3>
                  <div className="flex items-center gap-2 text-xs font-mono">
                    <span className="px-2.5 py-1 rounded bg-[#ff007a] text-white font-bold border border-[#022218]">
                      0 GROQ Calls
                    </span>
                    <span className="px-2.5 py-1 rounded bg-[#ffd000] text-[#022218] font-bold border border-[#022218]">
                      FAISS + BM25 + RRF
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
                  <div className="p-4 rounded-xl bg-[#042e22] border-2 border-[#0d5c45] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-mono font-black text-[#f8f5ec]/70 uppercase tracking-wider block mb-1">
                      P50 (Median)
                    </span>
                    <span className="text-2xl font-black font-mono text-[#ffd000]">
                      {(benchmarkData.retrieval_benchmark?.percentiles || benchmarkData.percentiles).P50} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#042e22] border-2 border-[#0d5c45] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-mono font-black text-[#f8f5ec]/70 uppercase tracking-wider block mb-1">
                      P70 Latency
                    </span>
                    <span className="text-2xl font-black font-mono text-[#ffd000]">
                      {(benchmarkData.retrieval_benchmark?.percentiles || benchmarkData.percentiles).P70} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#042e22] border-2 border-[#ff007a] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-mono font-black text-[#f8f5ec]/70 uppercase tracking-wider block mb-1">
                      P100 (Max)
                    </span>
                    <span className="text-2xl font-black font-mono text-[#ff007a]">
                      {(benchmarkData.retrieval_benchmark?.percentiles || benchmarkData.percentiles).P100} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#042e22] border-2 border-[#0d5c45] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-mono font-black text-[#f8f5ec]/70 uppercase tracking-wider block mb-1">
                      Mean Latency
                    </span>
                    <span className="text-2xl font-black font-mono text-[#f8f5ec]">
                      {(benchmarkData.retrieval_benchmark?.percentiles || benchmarkData.percentiles).mean} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#042e22] border-2 border-[#0d5c45] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-mono font-black text-[#f8f5ec]/70 uppercase tracking-wider block mb-1">
                      Min Latency
                    </span>
                    <span className="text-2xl font-black font-mono text-[#ffd000]">
                      {(benchmarkData.retrieval_benchmark?.percentiles || benchmarkData.percentiles).min} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#042e22] border-2 border-[#0d5c45] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-mono font-black text-[#f8f5ec]/70 uppercase tracking-wider block mb-1">
                      Total Queries
                    </span>
                    <span className="text-2xl font-black font-mono text-[#ff007a]">
                      {benchmarkData.retrieval_benchmark?.total_queries || benchmarkData.total_queries}
                    </span>
                  </div>
                </div>

                {/* Stage Averages Breakdown */}
                <div className="bg-[#042e22] border-2 border-[#0d5c45] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12]">
                  <h4 className="text-sm font-black font-mono text-[#ffd000] mb-3 flex items-center gap-2 uppercase tracking-wider">
                    <BarChart2 className="w-4 h-4 text-[#ff007a]" />
                    <span>RETRIEVAL STAGE AVERAGES</span>
                  </h4>

                  <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-center font-mono">
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase block font-black">Preprocessing</span>
                      <span className="text-sm font-bold text-[#f8f5ec]">
                        {benchmarkData.retrieval_benchmark?.stage_averages.query_processing ||
                          benchmarkData.stage_averages.query_processing}{' '}
                        ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase block font-black">FAISS Dense</span>
                      <span className="text-sm font-bold text-[#ffd000]">
                        {benchmarkData.retrieval_benchmark?.stage_averages.dense_retrieval ||
                          benchmarkData.stage_averages.dense_retrieval}{' '}
                        ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase block font-black">BM25 Sparse</span>
                      <span className="text-sm font-bold text-[#ffd000]">
                        {benchmarkData.retrieval_benchmark?.stage_averages.bm25_retrieval ||
                          benchmarkData.stage_averages.bm25_retrieval}{' '}
                        ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase block font-black">RRF Fusion</span>
                      <span className="text-sm font-bold text-[#ff007a]">
                        {benchmarkData.retrieval_benchmark?.stage_averages.hybrid_retrieval ||
                          benchmarkData.stage_averages.hybrid_retrieval}{' '}
                        ms
                      </span>
                    </div>
                    <div className="p-3 bg-[#022218] rounded-lg border-2 border-[#0d5c45]">
                      <span className="text-[10px] text-[#f8f5ec]/70 uppercase block font-black">Grounding</span>
                      <span className="text-sm font-bold text-[#f8f5ec]">
                        {benchmarkData.retrieval_benchmark?.stage_averages.grounding ||
                          benchmarkData.stage_averages.grounding}{' '}
                        ms
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* MODE 2: LLM GENERATION BENCHMARK DISPLAY */}
            {benchmarkData && (
              <div className="bg-[#042e22] border-2 border-[#ff007a] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12] space-y-4">
                <div className="flex items-center justify-between border-b-2 border-[#ff007a]/40 pb-2">
                  <h3 className="text-lg font-black font-serif-editorial text-[#ffd000] flex items-center gap-2">
                    <Cpu className="w-5 h-5 text-[#ff007a]" />
                    <span>LLM GENERATION (5 QUERIES)</span>
                  </h3>
                  <span className="px-2.5 py-1 rounded bg-[#ff007a] text-white text-xs font-mono font-bold border border-[#022218]">
                    Groq Llama 3.3 70B
                  </span>
                </div>

                <p className="text-xs text-[#f8f5ec]/80 font-mono">
                  Separate measurement for LLM answer synthesis latency. Never mixed into retrieval latency.
                </p>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 font-mono">
                  <div className="p-4 rounded-xl bg-[#022218] border-2 border-[#ff007a] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-black text-[#f8f5ec]/70 uppercase block mb-1">
                      Groq P50 (Median)
                    </span>
                    <span className="text-2xl font-black text-[#ffd000]">
                      {(benchmarkData.llm_generation_benchmark?.percentiles || { P50: benchmarkData.stage_averages.llm_generation }).P50} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#022218] border-2 border-[#ff007a] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-black text-[#f8f5ec]/70 uppercase block mb-1">
                      Groq P100 (Max)
                    </span>
                    <span className="text-2xl font-black text-[#ff007a]">
                      {(benchmarkData.llm_generation_benchmark?.percentiles || { P100: benchmarkData.stage_averages.llm_generation }).P100} ms
                    </span>
                  </div>

                  <div className="p-4 rounded-xl bg-[#022218] border-2 border-[#ff007a] text-center shadow-[4px_4px_0px_#021a12]">
                    <span className="text-[10px] font-black text-[#f8f5ec]/70 uppercase block mb-1">
                      Mean Groq Latency
                    </span>
                    <span className="text-2xl font-black text-[#f8f5ec]">
                      {(benchmarkData.llm_generation_benchmark?.percentiles || { mean: benchmarkData.stage_averages.llm_generation }).mean} ms
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Sample Benchmark Queries Log */}
            {benchmarkData?.retrieval_benchmark?.sample_queries && (
              <div className="bg-[#042e22] border-2 border-[#0d5c45] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12]">
                <h3 className="text-base font-black font-serif-editorial text-[#ffd000] mb-4 pb-2 border-b-2 border-[#0d5c45]">
                  SAMPLE RETRIEVAL EXECUTION LOG
                </h3>
                <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
                  {benchmarkData.retrieval_benchmark.sample_queries.map((sq, i) => (
                    <div
                      key={i}
                      className="p-3 rounded-lg bg-[#022218] border-2 border-[#0d5c45] flex items-center justify-between text-xs font-mono"
                    >
                      <span className="font-medium text-[#f8f5ec] font-sans">{sq.query}</span>
                      <div className="flex items-center gap-3">
                        <span className="text-[#ffd000] font-bold">{sq.total_ms} ms</span>
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-black uppercase ${sq.status === 'PASSED'
                              ? 'bg-[#ffd000] text-[#022218] border border-[#022218]'
                              : 'bg-[#ff007a] text-white border border-[#022218]'
                            }`}
                        >
                          {sq.status}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 3: DATASET EXPLORER */}
        {activeTab === 'dataset' && (
          <div className="space-y-6">
            <div className="bg-[#042e22] border-2 border-[#ffd000] rounded-2xl p-6 shadow-[6px_6px_0px_#021a12] flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
              <div>
                <h2 className="text-3xl font-black font-serif-editorial text-[#ffd000]">
                  MSMARCO-XI KNOWLEDGE BASE EXPLORER
                </h2>
                <p className="text-xs text-[#f8f5ec]/80 mt-1 font-sans">
                  Indexed passages and chunks generated across 4 distinct chunking strategies.
                </p>
              </div>

              <div className="flex items-center gap-2 text-xs font-mono font-black bg-[#ffd000] text-[#022218] px-3.5 py-2 rounded-lg border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a]">
                <Database className="w-4 h-4 text-[#022218]" />
                <span>{filteredChunks.length} / {chunks.length} CHUNKS SHOWN</span>
              </div>
            </div>

            {/* Filters & Search */}
            <div className="flex flex-col sm:flex-row items-center justify-between gap-3 bg-[#042e22] p-4 rounded-xl border-2 border-[#0d5c45]">
              <div className="relative flex-1 w-full">
                <Search className="w-4 h-4 text-[#ffd000] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search chunk text or document title..."
                  className="w-full bg-[#022218] border-2 border-[#0d5c45] focus:border-[#ffd000] rounded-lg pl-9 pr-4 py-2 text-xs text-[#f8f5ec] placeholder-[#f8f5ec]/40 focus:outline-none font-sans"
                />
              </div>

              <div className="flex items-center gap-1.5 shrink-0 overflow-x-auto w-full sm:w-auto">
                {['all', 'fixed', 'sentence', 'semantic', 'metadata'].map((strat) => (
                  <button
                    key={strat}
                    onClick={() => setDatasetFilter(strat)}
                    className={`px-3 py-1.5 rounded text-xs font-mono font-black uppercase transition-all ${datasetFilter === strat
                        ? 'bg-[#ffd000] text-[#022218] border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a]'
                        : 'bg-[#022218] text-[#f8f5ec]/80 border border-[#0d5c45] hover:border-[#ffd000]'
                      }`}
                  >
                    {strat}
                  </button>
                ))}
              </div>
            </div>

            {/* Chunk List */}
            {isLoadingDataset ? (
              <div className="p-12 text-center text-[#ffd000] font-mono text-sm uppercase tracking-wider">
                Loading MSMARCO-XI dataset chunks...
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {filteredChunks.slice(0, 50).map((c, i) => (
                  <div
                    key={i}
                    className="p-5 rounded-xl bg-[#042e22] border-2 border-[#0d5c45] hover:border-[#ffd000] transition-all flex flex-col justify-between shadow-[4px_4px_0px_#021a12]"
                  >
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs font-black font-serif-editorial text-[#ffd000] truncate max-w-[250px]">
                          {c.metadata?.title || `Doc ${c.doc_id}`}
                        </span>
                        <span className="text-[10px] uppercase font-mono font-black px-2 py-0.5 rounded bg-[#022218] text-[#ff007a] border border-[#ff007a]">
                          {c.strategy}
                        </span>
                      </div>
                      <p className="text-xs text-[#f8f5ec]/90 font-mono leading-relaxed bg-[#022218] p-3 rounded-lg border border-[#0d5c45] mb-3">
                        {c.text}
                      </p>
                    </div>

                    <div className="text-[11px] text-[#f8f5ec]/70 font-mono flex items-center justify-between border-t border-[#0d5c45] pt-2">
                      <span>Chunk ID: {c.chunk_id}</span>
                      <span>Doc: {c.doc_id}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
