export interface ChunkMetadata {
  source_doc?: string;
  title?: string;
  language?: string;
  sentence_count?: number;
  has_metadata_prefix?: boolean;
}

export interface ChunkItem {
  chunk_id: string;
  doc_id: string;
  text: string;
  strategy: 'fixed' | 'sentence' | 'semantic' | 'metadata' | string;
  metadata?: ChunkMetadata;
  bm25_score?: number;
  similarity_score?: number;
  combined_score?: number;
}

export interface StageLatencies {
  stt: number;
  query_processing: number;
  dense_retrieval: number;
  bm25_retrieval: number;
  hybrid_retrieval: number;
  reranking: number;
  llm_generation: number;
  grounding: number;
  total: number;
}

export interface RAGQueryResponse {
  request_id: string;
  query: string;
  answer: string;
  grounded: boolean;
  confidence: number;
  sources: ChunkItem[];
  guardrail_status: 'PASSED' | 'FLAGGED_UNSAFE' | 'OFF_TOPIC' | 'GROUNDING_FAILED';
  latencies: StageLatencies;
}

export interface RetrievalBenchmarkMetrics {
  total_queries: number;
  gemini_calls_made?: number;
  percentiles: {
    P50: number;
    P70: number;
    P100: number;
    mean: number;
    min: number;
    max: number;
  };
  stage_averages: {
    query_processing: number;
    dense_retrieval: number;
    bm25_retrieval: number;
    hybrid_retrieval: number;
    grounding: number;
    total: number;
  };
  sample_queries: Array<{
    query: string;
    total_ms: number;
    grounded: boolean;
    status: string;
  }>;
}

export interface GenerationBenchmarkMetrics {
  total_queries: number;
  gemini_calls_made?: number;
  percentiles: {
    P50: number;
    P100: number;
    mean: number;
  };
  stage_averages: {
    llm_generation: number;
  };
  sample_queries: Array<{
    query: string;
    llm_ms: number;
  }>;
}

export interface BenchmarkMetrics {
  timestamp: string;
  total_queries: number;
  total_duration_ms?: number;
  retrieval_benchmark?: RetrievalBenchmarkMetrics;
  llm_generation_benchmark?: GenerationBenchmarkMetrics;
  percentiles: {
    P50: number;
    P70: number;
    P100: number;
    mean: number;
    min: number;
    max: number;
  };
  stage_averages: StageLatencies;
  sample_queries: Array<{
    query: string;
    total_ms: number;
    grounded: boolean;
    status: string;
  }>;
}

export interface HealthInfo {
  status: string;
  service: string;
  dataset_chunks_indexed: number;
  stt_provider: string;
  gemini_status: string;
}
