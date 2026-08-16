import express from 'express';
import path from 'path';
import fs from 'fs';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import { RAGPipelineService, getGroqApiKey } from './server/rag';
import { transcribeAudioBuffer } from './server/stt';
import { runServerBenchmark } from './server/benchmark';

const upload = multer({
  limits: {
    fileSize: 10 * 1024 * 1024,
  },
});

async function startServer() {
  const app = express();

  // Render provides PORT automatically
  const PORT = Number(process.env.PORT) || 3000;

  app.use(express.json({ limit: '10mb' }));
  app.use(express.urlencoded({ extended: true, limit: '10mb' }));

  const ragService = new RAGPipelineService();

  // =========================
  // HEALTH
  // =========================

  app.get('/api/health', (req, res) => {
    const isLoaded = ragService.isLoaded();
    const docs = ragService.getDocumentsCount();
    const chunks = ragService.getChunksCount('all');

    const groqConfigured = Boolean(getGroqApiKey());

    const sarvamConfigured = Boolean(
      process.env.SARVAM_API_KEY &&
        process.env.SARVAM_API_KEY.trim() !== ''
    );

    res.json({
      status: isLoaded ? 'ok' : 'error',
      service: 'Voice RAG Engine (Express + Vite)',

      dataset_loaded: isLoaded,
      documents: docs,
      chunks,

      faiss_loaded: isLoaded,
      bm25_loaded: isLoaded,
      embedding_model_loaded: isLoaded,

      groq_configured: groqConfigured,
      sarvam_configured: sarvamConfigured,

      dataset_chunks_indexed: chunks,

      stt_provider: sarvamConfigured
        ? 'Sarvam AI'
        : 'Not Configured',

      groq_status: groqConfigured
        ? 'Enabled (Groq Llama 3.3 70B)'
        : 'Not Configured',
    });
  });

  // =========================
// CHUNKS — PAGINATED
// =========================

app.get('/api/chunks', (req, res) => {
  try {
    const strategy =
      (req.query.strategy as string) || 'all';

    const page = Math.max(
      1,
      Number(req.query.page) || 1
    );

    const limit = Math.min(
      50,
      Math.max(
        1,
        Number(req.query.limit) || 50
      )
    );

    const allChunks =
      ragService.getChunks(strategy);

    const total = allChunks.length;

    const start =
      (page - 1) * limit;

    const end =
      start + limit;

    const chunks =
      allChunks.slice(start, end);

    res.json({
      total,
      page,
      limit,
      total_pages: Math.ceil(
        total / limit
      ),
      documents:
        ragService.getDocumentsCount(),
      strategy,
      chunks,
    });
  } catch (err: any) {
    res.status(500).json({
      error: 'Failed to load chunks',
      details:
        err?.message || String(err),
    });
  }
});
  // =========================
  // TRANSCRIBE
  // =========================

  app.post(
    '/api/transcribe',
    upload.single('file'),
    async (req, res) => {
      try {
        if (!req.file || !req.file.buffer) {
          res.status(400).json({
            error: 'Audio file is required.',
          });
          return;
        }

        const filename =
          req.file.originalname || 'audio.wav';

        const result = await transcribeAudioBuffer(
          req.file.buffer,
          filename
        );

        res.json(result);
      } catch (err: any) {
        res.status(500).json({
          error: 'STT Transcription failed',
          details: err?.message || String(err),
        });
      }
    }
  );

  // =========================
  // TEXT QUERY
  // =========================

  app.post('/api/query', async (req, res) => {
    try {
      const { query, chunk_strategy } = req.body;

      if (
        !query ||
        typeof query !== 'string' ||
        !query.trim()
      ) {
        res.status(400).json({
          error: 'Query parameter is required.',
        });
        return;
      }

      const response = await ragService.executeQuery(
        query.trim(),
        chunk_strategy || 'sentence',
        0
      );

      res.json(response);
    } catch (err: any) {
      res.status(500).json({
        error: 'Query execution failed',
        details: err?.message || String(err),
      });
    }
  });

  // =========================
  // VOICE QUERY
  // =========================

  app.post(
    '/api/voice-query',
    upload.single('file'),
    async (req, res) => {
      try {
        let transcript = req.body.query || '';
        let sttLatency = 0;

        if (req.file) {
          const sttRes = await transcribeAudioBuffer(
            req.file.buffer,
            req.file.originalname || 'voice.wav'
          );

          transcript = sttRes.transcript;
          sttLatency = sttRes.latencyMs;
        }

        if (!transcript || !transcript.trim()) {
          res.status(400).json({
            error:
              'No audio recording or query text provided.',
          });
          return;
        }

        const strategy =
          req.body.chunk_strategy || 'sentence';

        const response = await ragService.executeQuery(
          transcript.trim(),
          strategy,
          sttLatency
        );

        res.json(response);
      } catch (err: any) {
        res.status(500).json({
          error:
            err?.message ||
            'Voice Query execution failed',
          details: err?.message || String(err),
        });
      }
    }
  );

  // =========================
  // METRICS
  // =========================

  app.get('/api/metrics', (req, res) => {
    try {
      const benchPath = path.join(
        process.cwd(),
        'data',
        'benchmark_results.json'
      );

      if (fs.existsSync(benchPath)) {
        const data = fs.readFileSync(
          benchPath,
          'utf-8'
        );

        res.json(JSON.parse(data));
      } else {
        res.json({
          status: 'No benchmark run executed yet.',
        });
      }
    } catch (err: any) {
      res.status(500).json({
        error: 'Failed to read benchmark metrics',
        details: err?.message || String(err),
      });
    }
  });

  // =========================
  // BENCHMARK
  // =========================

  app.post('/api/benchmark/run', async (req, res) => {
    try {
      const count = Number(req.body.count) || 100;

      const benchmarkData =
        await runServerBenchmark(count, 5);

      res.json(benchmarkData);
    } catch (err: any) {
      res.status(500).json({
        error: 'Benchmark execution failed',
        details: err?.message || String(err),
      });
    }
  });

  // =========================
  // BENCHMARK STREAM
  // =========================

  app.get(
    '/api/benchmark/stream',
    async (req, res) => {
      res.setHeader(
        'Content-Type',
        'text/event-stream'
      );

      res.setHeader(
        'Cache-Control',
        'no-cache'
      );

      res.setHeader(
        'Connection',
        'keep-alive'
      );

      try {
        const benchmarkData =
          await runServerBenchmark(
            100,
            5,
            (progress) => {
              res.write(
                `data: ${JSON.stringify({
                  type: 'progress',
                  ...progress,
                })}\n\n`
              );
            }
          );

        res.write(
          `data: ${JSON.stringify({
            type: 'complete',
            benchmarkData,
          })}\n\n`
        );

        res.end();
      } catch (err: any) {
        res.write(
          `data: ${JSON.stringify({
            type: 'error',
            error:
              err?.message || String(err),
          })}\n\n`
        );

        res.end();
      }
    }
  );

  // =========================
  // FRONTEND
  // =========================

  if (process.env.NODE_ENV === 'production') {
    const distPath = path.join(
      process.cwd(),
      'dist'
    );

    app.use(
      express.static(distPath, {
        setHeaders: (res, filePath) => {
          if (filePath.endsWith('.css')) {
            res.setHeader(
              'Content-Type',
              'text/css; charset=utf-8'
            );
          }

          if (filePath.endsWith('.js')) {
            res.setHeader(
              'Content-Type',
              'application/javascript; charset=utf-8'
            );
          }
        },
      })
    );

    app.get('*', (req, res) => {
      res.sendFile(
        path.join(distPath, 'index.html')
      );
    });
  } else {
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
      },
      appType: 'spa',
    });

    app.use(vite.middlewares);
  }

  // =========================
  // START SERVER
  // =========================

  app.listen(PORT, '0.0.0.0', () => {
    console.log(
      `[RAG In Goa] Full-Stack Server running on http://0.0.0.0:${PORT}`
    );
  });
}

startServer().catch((err) => {
  console.error(
    '[RAG In Goa] Failed to start server:',
    err
  );

  process.exit(1);
});