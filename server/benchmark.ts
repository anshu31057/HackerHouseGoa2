import fs from 'fs';
import path from 'path';
import { RAGPipelineService } from './rag';

type BenchmarkProgress = {
  mode: 'retrieval' | 'llm_generation';
  current: number;
  total: number;
  query: string;
  elapsed_ms: number;
};

type BenchmarkResult = {
  timestamp: string;
  total_queries: number;
  total_duration_ms: number;

  retrieval_benchmark: {
    total_queries: number;
    successful_queries: number;
    failed_queries: {
      query: string;
      error: string;
    }[];
    groq_calls_made: number;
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
    sample_queries: {
      query: string;
      total_ms: number;
      grounded: boolean;
      status: string;
    }[];
  };

  llm_generation_benchmark: {
    total_queries: number;
    successful_queries: number;
    failed_queries: number;
    groq_calls_made: number;
    percentiles: {
      P50: number;
      P100: number;
      mean: number;
    };
    stage_averages: {
      llm_generation: number;
    };
    sample_queries: {
      query: string;
      llm_ms: number;
    }[];
  };

  percentiles: {
    P50: number;
    P70: number;
    P100: number;
    mean: number;
    min: number;
    max: number;
  };

  stage_averages: {
    stt: number;
    query_processing: number;
    dense_retrieval: number;
    bm25_retrieval: number;
    hybrid_retrieval: number;
    llm_generation: number;
    grounding: number;
    total: number;
  };

  sample_queries: {
    query: string;
    total_ms: number;
    grounded: boolean;
    status: string;
  }[];
};

/**
 * Get real benchmark queries from the indexed MSMARCO-XI corpus.
 *
 * We intentionally use metadata.query instead of hard-coded questions.
 * This keeps the benchmark tied to the actual indexed dataset.
 */
function buildBenchmarkQueries(
  service: RAGPipelineService,
  count: number
): string[] {
  const chunks = service.getChunks('sentence');

  const queries: string[] = [];
  const seen = new Set<string>();

  for (const chunk of chunks) {
    const query = String(
      chunk?.metadata?.query ?? ''
    ).trim();

    if (!query) {
      continue;
    }

    const normalized = query.toLowerCase();

    if (seen.has(normalized)) {
      continue;
    }

    seen.add(normalized);
    queries.push(query);

    if (queries.length >= count) {
      break;
    }
  }

  return queries;
}

/**
 * Calculate percentile safely.
 */
function percentile(
  values: number[],
  p: number
): number {
  if (!values.length) {
    return 0;
  }

  const sorted = [...values].sort(
    (a, b) => a - b
  );

  const index = Math.min(
    sorted.length - 1,
    Math.max(
      0,
      Math.ceil((p / 100) * sorted.length) - 1
    )
  );

  return Number(
    sorted[index].toFixed(2)
  );
}

/**
 * Calculate arithmetic mean safely.
 */
function mean(values: number[]): number {
  if (!values.length) {
    return 0;
  }

  const total = values.reduce(
    (sum, value) => sum + value,
    0
  );

  return Number(
    (total / values.length).toFixed(2)
  );
}

/**
 * Small delay used between retry attempts.
 */
function sleep(ms: number): Promise<void> {
  return new Promise(resolve =>
    setTimeout(resolve, ms)
  );
}

export async function runServerBenchmark(
  numRetrievalQueries: number = 100,
  numLlmQueries: number = 5,
  onProgress?: (
    progress: BenchmarkProgress
  ) => void
): Promise<BenchmarkResult> {

  const benchmarkStart =
    performance.now();

  console.log(
    '[Benchmark] Starting benchmark...'
  );

  const service =
    new RAGPipelineService();

  /**
   * ========================================
   * BUILD REAL DATASET QUERIES
   * ========================================
   */

  const requestedRetrievalCount =
    Math.min(
      Math.max(
        1,
        Number(numRetrievalQueries) || 100
      ),
      100
    );

  const benchmarkQueries =
    buildBenchmarkQueries(
      service,
      requestedRetrievalCount
    );

  if (!benchmarkQueries.length) {
    throw new Error(
      'No benchmark queries found in the indexed corpus.'
    );
  }

  const actualRetrievalCount =
    benchmarkQueries.length;

  console.log(
    `[Benchmark] Using ${actualRetrievalCount} real MSMARCO-XI queries.`
  );

  /**
   * ========================================
   * MODE 1
   * RETRIEVAL BENCHMARK
   *
   * FAISS + BM25 + RRF + Grounding
   *
   * NO GROQ
   * NO STT
   *
   * Sequential execution prevents
   * FAISS :8765 from being flooded.
   * ========================================
   */

  const retrievalTimes: number[] = [];

  const retrievalStageSums = {
    query_processing: 0,
    dense_retrieval: 0,
    bm25_retrieval: 0,
    hybrid_retrieval: 0,
    grounding: 0,
    total: 0,
  };

  const retrievalSampleResults: {
    query: string;
    total_ms: number;
    grounded: boolean;
    status: string;
  }[] = [];

  const failedRetrievalQueries: {
    query: string;
    error: string;
  }[] = [];

  for (
    let i = 0;
    i < actualRetrievalCount;
    i++
  ) {

    const query =
      benchmarkQueries[i];

    let result: any = null;
    let lastError =
      'Unknown retrieval error';

    /**
     * Retry once if FAISS temporarily
     * refuses the connection.
     */
    for (
      let attempt = 1;
      attempt <= 2;
      attempt++
    ) {

      try {

        result =
          await service.executeRetrievalOnlyQuery(
            query,
            'sentence'
          );

        break;

      } catch (error: any) {

        lastError =
          error?.message ||
          String(error);

        console.error(
          `[Benchmark] Retrieval query "${query}" failed (attempt ${attempt}):`,
          error
        );

        if (attempt === 1) {
          await sleep(150);
        }
      }
    }

    /**
     * If both attempts fail,
     * record the failure.
     *
     * IMPORTANT:
     * We DO NOT insert 0ms.
     * That would corrupt P50/P100.
     */
    if (!result) {

      failedRetrievalQueries.push({
        query,
        error: lastError,
      });

      if (onProgress) {
        onProgress({
          mode: 'retrieval',
          current: i + 1,
          total: actualRetrievalCount,
          query,
          elapsed_ms: Number(
            (
              performance.now() -
              benchmarkStart
            ).toFixed(2)
          ),
        });
      }

      continue;
    }

    const latency =
      result.latencies || {};

    const total =
      Number(latency.total) || 0;

    const queryProcessing =
      Number(
        latency.query_processing
      ) || 0;

    const denseRetrieval =
      Number(
        latency.dense_retrieval
      ) || 0;

    const bm25Retrieval =
      Number(
        latency.bm25_retrieval
      ) || 0;

    const hybridRetrieval =
      Number(
        latency.hybrid_retrieval
      ) || 0;

    const grounding =
      Number(
        latency.grounding
      ) || 0;

    retrievalTimes.push(total);

    retrievalStageSums.query_processing +=
      queryProcessing;

    retrievalStageSums.dense_retrieval +=
      denseRetrieval;

    retrievalStageSums.bm25_retrieval +=
      bm25Retrieval;

    retrievalStageSums.hybrid_retrieval +=
      hybridRetrieval;

    retrievalStageSums.grounding +=
      grounding;

    retrievalStageSums.total +=
      total;

    /**
     * Keep first 10 successful
     * queries for the dashboard.
     */
    if (
      retrievalSampleResults.length < 10
    ) {

      retrievalSampleResults.push({
        query:
          result.query || query,

        total_ms: total,

        grounded:
          Boolean(result.grounded),

        status:
          String(
            result.guardrail_status ||
            'UNKNOWN'
          ),
      });
    }

    if (onProgress) {
      onProgress({
        mode: 'retrieval',
        current: i + 1,
        total: actualRetrievalCount,
        query,
        elapsed_ms: Number(
          (
            performance.now() -
            benchmarkStart
          ).toFixed(2)
        ),
      });
    }
  }

  /**
   * ========================================
   * RETRIEVAL STATISTICS
   * ========================================
   */

  const sortedRetrieval =
    [...retrievalTimes].sort(
      (a, b) => a - b
    );

  const successfulRetrievalCount =
    retrievalTimes.length;

  const retrievalDivisor =
    successfulRetrievalCount || 1;

  const p50 =
    percentile(
      sortedRetrieval,
      50
    );

  const p70 =
    percentile(
      sortedRetrieval,
      70
    );

  const p100 =
    sortedRetrieval.length
      ? Number(
        sortedRetrieval[
          sortedRetrieval.length - 1
        ].toFixed(2)
      )
      : 0;

  const minLatency =
    sortedRetrieval.length
      ? Number(
        sortedRetrieval[0].toFixed(2)
      )
      : 0;

  const meanLatency =
    mean(retrievalTimes);

  const retrievalBenchmark = {
    total_queries:
      actualRetrievalCount,

    successful_queries:
      successfulRetrievalCount,

    failed_queries:
      failedRetrievalQueries,

    /**
     * Retrieval benchmark must
     * never call Groq.
     */
    groq_calls_made: 0,

    percentiles: {
      P50: p50,
      P70: p70,
      P100: p100,
      mean: meanLatency,
      min: minLatency,
      max: p100,
    },

    stage_averages: {
      query_processing:
        Number(
          (
            retrievalStageSums.query_processing /
            retrievalDivisor
          ).toFixed(2)
        ),

      dense_retrieval:
        Number(
          (
            retrievalStageSums.dense_retrieval /
            retrievalDivisor
          ).toFixed(2)
        ),

      bm25_retrieval:
        Number(
          (
            retrievalStageSums.bm25_retrieval /
            retrievalDivisor
          ).toFixed(2)
        ),

      hybrid_retrieval:
        Number(
          (
            retrievalStageSums.hybrid_retrieval /
            retrievalDivisor
          ).toFixed(2)
        ),

      grounding:
        Number(
          (
            retrievalStageSums.grounding /
            retrievalDivisor
          ).toFixed(2)
        ),

      total:
        meanLatency,
    },

    sample_queries:
      retrievalSampleResults,
  };

  /**
   * ========================================
   * MODE 2
   * LLM GENERATION BENCHMARK
   *
   * Groq Llama 3.3 70B
   *
   * Separate from retrieval benchmark.
   * ========================================
   */

  const llmTimes: number[] = [];

  const llmSampleResults: {
    query: string;
    llm_ms: number;
  }[] = [];

  const actualLlmCount =
    Math.min(
      Math.max(
        1,
        Number(numLlmQueries) || 5
      ),
      5,
      benchmarkQueries.length
    );

  for (
    let j = 0;
    j < actualLlmCount;
    j++
  ) {

    const query =
      benchmarkQueries[j];

    try {

      const generationResult =
        await service.executeLLMGenerationOnlyQuery(
          query,
          'sentence'
        );

      const llmMs =
        Number(
          generationResult.llm_ms
        ) || 0;

      llmTimes.push(llmMs);

      llmSampleResults.push({
        query:
          generationResult.query ||
          query,

        llm_ms: llmMs,
      });

    } catch (error: any) {

      console.error(
        `[Benchmark] LLM generation query "${query}" failed:`,
        error
      );
    }

    if (onProgress) {
      onProgress({
        mode: 'llm_generation',
        current: j + 1,
        total: actualLlmCount,
        query,
        elapsed_ms: Number(
          (
            performance.now() -
            benchmarkStart
          ).toFixed(2)
        ),
      });
    }
  }

  /**
   * ========================================
   * LLM STATISTICS
   * ========================================
   */

  const sortedLlm =
    [...llmTimes].sort(
      (a, b) => a - b
    );

  const llmP50 =
    percentile(
      sortedLlm,
      50
    );

  const llmP100 =
    sortedLlm.length
      ? Number(
        sortedLlm[
          sortedLlm.length - 1
        ].toFixed(2)
      )
      : 0;

  const llmMean =
    mean(llmTimes);

  const generationBenchmark = {
    total_queries:
      actualLlmCount,

    successful_queries:
      llmTimes.length,

    failed_queries:
      actualLlmCount -
      llmTimes.length,

    groq_calls_made:
      llmTimes.length,

    percentiles: {
      P50: llmP50,
      P100: llmP100,
      mean: llmMean,
    },

    stage_averages: {
      llm_generation:
        llmMean,
    },

    sample_queries:
      llmSampleResults,
  };

  /**
   * ========================================
   * FINAL BENCHMARK RESULT
   * ========================================
   */

  const totalDurationMs =
    Number(
      (
        performance.now() -
        benchmarkStart
      ).toFixed(2)
    );

  const benchmarkData: BenchmarkResult = {

    timestamp:
      new Date().toISOString(),

    total_queries:
      actualRetrievalCount,

    total_duration_ms:
      totalDurationMs,

    retrieval_benchmark:
      retrievalBenchmark,

    llm_generation_benchmark:
      generationBenchmark,

    /**
     * Top-level fields kept for
     * existing frontend compatibility.
     */
    percentiles: {
      P50: p50,
      P70: p70,
      P100: p100,
      mean: meanLatency,
      min: minLatency,
      max: p100,
    },

    stage_averages: {
      stt: 0,

      query_processing:
        retrievalBenchmark
          .stage_averages
          .query_processing,

      dense_retrieval:
        retrievalBenchmark
          .stage_averages
          .dense_retrieval,

      bm25_retrieval:
        retrievalBenchmark
          .stage_averages
          .bm25_retrieval,

      hybrid_retrieval:
        retrievalBenchmark
          .stage_averages
          .hybrid_retrieval,

      llm_generation:
        llmMean,

      grounding:
        retrievalBenchmark
          .stage_averages
          .grounding,

      total:
        meanLatency,
    },

    sample_queries:
      retrievalSampleResults,
  };

  /**
   * ========================================
   * SAVE RESULT
   * ========================================
   */

  const rootDir =
    process.cwd();

  const dataDir =
    path.join(
      rootDir,
      'data'
    );

  if (!fs.existsSync(dataDir)) {
    fs.mkdirSync(
      dataDir,
      {
        recursive: true,
      }
    );
  }

  const outputFile =
    path.join(
      dataDir,
      'benchmark_results.json'
    );

  fs.writeFileSync(
    outputFile,
    JSON.stringify(
      benchmarkData,
      null,
      2
    ),
    'utf-8'
  );

  console.log(
    `[Benchmark] Complete. Retrieval: ${successfulRetrievalCount}/${actualRetrievalCount} successful. LLM: ${llmTimes.length}/${actualLlmCount} successful.`
  );

  return benchmarkData;
}