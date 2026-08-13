import fs from 'fs';
import path from 'path';
import { RAGPipelineService } from './rag';

export const TEST_QUERIES_100 = [
  'What is Hacker House Goa 2026?',
  'Tell me about Voice-Enabled RAG pipeline.',
  'What is the retrieval latency target?',
  'How does Sarvam STT work for Indian languages?',
  'What is hybrid retrieval and RRF score fusion?',
  'Explain MSMARCO-XI dataset.',
  'What chunking strategies are supported?',
  'What guardrails are implemented in this app?',
  'Why use Google Gemini 3.6 Flash?',
  'What is Goa known for in tech?',
  'Explain P50 P70 and P100 latency benchmarks.',
  'How does sentence-aware chunking work?',
  'How does semantic chunking group sentences?',
  'What metadata is preserved in metadata-aware chunking?',
  'What happens when a query is off-topic?',
  'How does grounding check prevent hallucinations?',
  'How fast is FAISS dense vector search?',
  'What is BM25 keyword search used for?',
  'Where is Hacker House Goa hosted?',
  'How does Sarvam handle Indic speech recognition?',
  'What are the core technical tracks at Hacker House Goa?',
  'How does FastEmbed generate vector embeddings?',
  'What is the formula for Reciprocal Rank Fusion?',
  'Why combine BM25 and vector search?',
  'What is the chunk size limit for fixed chunking?',
  'How is vector similarity computed in FAISS?',
  'What is the role of Express backend in this app?',
  'How does Sarvam AI saaras:v3 perform on speech recognition?',
  'What language models are supported for voice query generation?',
  'How are off-topic queries flagged by guardrails?',
  'What is the grounding confidence threshold?',
  'How many documents are in the MSMARCO-XI dataset?',
  'How many total chunks are indexed across all strategies?',
  'What is the advantage of sentence-aware chunking over fixed-size chunking?',
  'How does metadata prefixing improve retrieval accuracy?',
  'What are the top evaluation metrics for RAG systems?',
  'How does latency scale with chunk count?',
  'Why is sub-20ms retrieval important for voice search?',
  'How does the browser capture microphone audio for STT?',
  'What is the payload format sent to Sarvam STT API?',
  'What header is required for Sarvam API authentication?',
  'How are audio blobs converted to WAV format?',
  'What is the sampling rate used for audio recordings?',
  'How does RRF weight BM25 vs dense vector ranks?',
  'What is the default value of k in RRF scoring?',
  'How is grounding score calculated from token overlaps?',
  'What happens if no chunks pass the retrieval threshold?',
  'How does the system handle unsafe or malicious prompt injections?',
  'What is the purpose of the dataset explorer tab?',
  'How can users filter chunks by strategy in the UI?',
  'What is the difference between P50 and P99 latency?',
  'Why measure P70 latency in voice AI applications?',
  'How does Vite integrate with the Express dev server?',
  'What port does the Cloud Run container run on?',
  'How does the app protect API keys from client exposure?',
  'What is the role of Google GenAI SDK in server/rag.ts?',
  'How does Gemini 3.6 Flash handle concise grounding prompts?',
  'What is the role of React 18 in the user interface?',
  'How are Tailwind CSS styles configured in this project?',
  'What icons library is imported for UI controls?',
  'How does the audio recorder visualizer render waveform bars?',
  'What happens during a voice query end-to-end execution?',
  'What is the difference between voice-query and text-query API endpoints?',
  'How are latencies tracked across pipeline stages?',
  'What is the latency breakdown of query processing?',
  'What is the latency breakdown of dense vector retrieval?',
  'What is the latency breakdown of BM25 keyword retrieval?',
  'What is the latency breakdown of RRF score fusion?',
  'What is the latency breakdown of LLM answer generation?',
  'What is the latency breakdown of grounding verification?',
  'How is dataset JSON loaded on server startup?',
  'How are FAISS indexes cached in memory?',
  'How does BM25 calculate inverted document frequency (IDF)?',
  'What is term frequency normalization in BM25?',
  'How does semantic chunking detect topic boundaries?',
  'What metadata fields are included in MSMARCO-XI chunks?',
  'How is document ID linked to chunk ID?',
  'What is the default strategy when chunk_strategy is sentence?',
  'How does the search input handle enter key submit?',
  'What visual indicator shows active tab selection?',
  'How does the app handle backend server offline states?',
  'What health status fields are returned by /api/health?',
  'How are benchmark results stored on disk?',
  'Where is benchmark_results.json saved?',
  'How does the UI display sample benchmark execution logs?',
  'What color palette is used for the Goa-themed UI design?',
  'How does dark green contrast with yellow accents in the UI?',
  'What font family is used for editorial headings?',
  'How does the UI render status badges for passed queries?',
  'What is the total duration of a 100-query retrieval benchmark?',
  'Why is retrieval-only benchmarking faster than full pipeline LLM benchmark?',
  'How many queries are sampled in the LLM generation benchmark?',
  'How does Groq P50 compare to retrieval P50?',
  'Why separate LLM generation latency from retrieval latency?',
  'What is the impact of network latency on voice RAG applications?',
  'How does the system support offline fallback mode?',
  'How does the app verify zero Groq calls during retrieval benchmark?',
  'What is the main goal of Hacker House Goa 2026 build track?',
  'How does this app showcase production-ready low-latency Voice RAG?',
  'What are the key performance metrics tracked in low-latency voice RAG benchmarking?'
];

export async function runServerBenchmark(
  numRetrievalQueries: number = 100,
  numLlmQueries: number = 5,
  onProgress?: (progress: {
    mode: 'retrieval' | 'llm_generation';
    current: number;
    total: number;
    query: string;
    elapsed_ms: number;
  }) => void
) {
  const service = new RAGPipelineService();
  const benchmarkStart = performance.now();

  // ==========================================
  // MODE 1: RETRIEVAL BENCHMARK (100 Queries)
  // No LLM calls, No STT calls
  // ==========================================
  const retrievalTimes: number[] = [];
  const retrievalStageSums = {
    query_processing: 0,
    dense_retrieval: 0,
    bm25_retrieval: 0,
    hybrid_retrieval: 0,
    grounding: 0,
    total: 0,
  };
  const retrievalSampleResults = [];
  const failedRetrievalQueries: { query: string; error: string }[] = [];

  const actualRetrievalCount = Math.min(numRetrievalQueries, TEST_QUERIES_100.length);

  for (let i = 0; i < actualRetrievalCount; i++) {
    const q = TEST_QUERIES_100[i];
    let res;
    let attempts = 0;

    while (attempts < 2) {
      try {
        attempts++;
        res = await service.executeRetrievalOnlyQuery(q, 'sentence');
        break;
      } catch (err: any) {
        console.error(`[Benchmark] Retrieval query "${q}" failed (attempt ${attempts}):`, err);
        if (attempts >= 2) {
          failedRetrievalQueries.push({ query: q, error: String(err?.message || err) });
        }
      }
    }

    if (!res) {
      retrievalTimes.push(0);
      continue;
    }

    const l = res.latencies;

    retrievalTimes.push(l.total);
    retrievalStageSums.query_processing += l.query_processing;
    retrievalStageSums.dense_retrieval += l.dense_retrieval;
    retrievalStageSums.bm25_retrieval += l.bm25_retrieval;
    retrievalStageSums.hybrid_retrieval += l.hybrid_retrieval;
    retrievalStageSums.grounding += l.grounding;
    retrievalStageSums.total += l.total;

    if (i < 10) {
      retrievalSampleResults.push({
        query: res.query,
        total_ms: l.total,
        grounded: res.grounded,
        status: res.guardrail_status,
      });
    }

    if (onProgress) {
      onProgress({
        mode: 'retrieval',
        current: i + 1,
        total: actualRetrievalCount,
        query: q,
        elapsed_ms: Number((performance.now() - benchmarkStart).toFixed(2)),
      });
    }
  }

  const sortedRetrieval = [...retrievalTimes].sort((a, b) => a - b);
  const validRetrievalCount = sortedRetrieval.length || 1;
  const p50 = Number(sortedRetrieval[Math.floor(validRetrievalCount * 0.5)].toFixed(2));
  const p70 = Number(sortedRetrieval[Math.floor(validRetrievalCount * 0.7)].toFixed(2));
  const p100 = Number(sortedRetrieval[sortedRetrieval.length - 1].toFixed(2));
  const meanLat = Number((retrievalStageSums.total / validRetrievalCount).toFixed(2));
  const minLat = Number(sortedRetrieval[0].toFixed(2));
  const maxLat = Number(sortedRetrieval[sortedRetrieval.length - 1].toFixed(2));

  const retrievalBenchmark = {
    total_queries: actualRetrievalCount,
    failed_queries: failedRetrievalQueries,
    groq_calls_made: 0,
    percentiles: {
      P50: p50,
      P70: p70,
      P100: p100,
      mean: meanLat,
      min: minLat,
      max: maxLat,
    },
    stage_averages: {
      query_processing: Number((retrievalStageSums.query_processing / validRetrievalCount).toFixed(2)),
      dense_retrieval: Number((retrievalStageSums.dense_retrieval / validRetrievalCount).toFixed(2)),
      bm25_retrieval: Number((retrievalStageSums.bm25_retrieval / validRetrievalCount).toFixed(2)),
      hybrid_retrieval: Number((retrievalStageSums.hybrid_retrieval / validRetrievalCount).toFixed(2)),
      grounding: Number((retrievalStageSums.grounding / validRetrievalCount).toFixed(2)),
      total: meanLat,
    },
    sample_queries: retrievalSampleResults,
  };

  // ==========================================
  // MODE 2: GENERATION BENCHMARK (5 Queries)
  // Evaluates Groq Llama 3.3 70B Generation
  // ==========================================
  const llmTimes: number[] = [];
  const llmSampleResults = [];
  const actualLlmCount = Math.min(numLlmQueries, 5);

  for (let j = 0; j < actualLlmCount; j++) {
    const q = TEST_QUERIES_100[j];
    const genRes = await service.executeLLMGenerationOnlyQuery(q, 'sentence');
    llmTimes.push(genRes.llm_ms);

    llmSampleResults.push({
      query: genRes.query,
      llm_ms: genRes.llm_ms,
    });

    if (onProgress) {
      onProgress({
        mode: 'llm_generation',
        current: j + 1,
        total: actualLlmCount,
        query: q,
        elapsed_ms: Number((performance.now() - benchmarkStart).toFixed(2)),
      });
    }
  }

  const sortedLlm = [...llmTimes].sort((a, b) => a - b);
  const llmP50 = Number(sortedLlm[Math.floor(actualLlmCount * 0.5)].toFixed(2));
  const llmP100 = Number(sortedLlm[sortedLlm.length - 1].toFixed(2));
  const llmMean = Number((llmTimes.reduce((a, b) => a + b, 0) / actualLlmCount).toFixed(2));

  const generationBenchmark = {
    total_queries: actualLlmCount,
    groq_calls_made: actualLlmCount,
    percentiles: {
      P50: llmP50,
      P100: llmP100,
      mean: llmMean,
    },
    stage_averages: {
      llm_generation: llmMean,
    },
    sample_queries: llmSampleResults,
  };

  const totalDurationMs = Number((performance.now() - benchmarkStart).toFixed(2));

  const benchmarkData = {
    timestamp: new Date().toISOString(),
    total_queries: actualRetrievalCount,
    total_duration_ms: totalDurationMs,
    retrieval_benchmark: retrievalBenchmark,
    llm_generation_benchmark: generationBenchmark,
    // Top level backwards compatibility
    percentiles: {
      P50: p50,
      P70: p70,
      P100: p100,
      mean: meanLat,
      min: minLat,
      max: maxLat,
    },
    stage_averages: {
      stt: 0,
      query_processing: retrievalBenchmark.stage_averages.query_processing,
      dense_retrieval: retrievalBenchmark.stage_averages.dense_retrieval,
      bm25_retrieval: retrievalBenchmark.stage_averages.bm25_retrieval,
      hybrid_retrieval: retrievalBenchmark.stage_averages.hybrid_retrieval,
      llm_generation: llmMean,
      grounding: retrievalBenchmark.stage_averages.grounding,
      total: meanLat,
    },
    sample_queries: retrievalSampleResults,
  };

  const rootDir = process.cwd();
  const dataDir = path.join(rootDir, 'data');
  if (!fs.existsSync(dataDir)) {
    fs.mkdirSync(dataDir, { recursive: true });
  }

  const outFile = path.join(dataDir, 'benchmark_results.json');
  fs.writeFileSync(outFile, JSON.stringify(benchmarkData, null, 2), 'utf-8');

  return benchmarkData;
}

