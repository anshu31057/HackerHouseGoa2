import os
import json
import time
import base64
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional

from backend.models.schemas import QueryRequest, QueryResponse, TranscribeResponse
from backend.harness.orchestrator import RAGOrchestrator
from backend.services.stt_service import SarvamSTTService

app = FastAPI(
    title="Hacker House Goa 2026 - Voice RAG API",
    description="Ultra-low latency Voice-Enabled RAG Pipeline with MSMARCO-XI dataset and Gemini LLM",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize dataset and orchestrator
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
index_file = os.path.join(root_dir, "indexes", "chunks_all.json")

chunks = []
if os.path.exists(index_file):
    with open(index_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)

orchestrator = RAGOrchestrator(dataset_chunks=chunks)
stt_service = SarvamSTTService()

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Voice RAG Engine",
        "dataset_chunks_indexed": len(chunks),
        "stt_provider": "Sarvam AI" if os.environ.get("SARVAM_API_KEY") else "Sarvam STT Wrapper (Fallback/Mock)",
        "gemini_status": "Enabled" if os.environ.get("GEMINI_API_KEY") else "Standard Harness Mode"
    }

@app.post("/api/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(file: UploadFile = File(...)):
    try:
        content = await file.read()
        transcript, latency_ms = stt_service.transcribe_audio_bytes(content, filename=file.filename or "audio.wav")
        return TranscribeResponse(transcript=transcript, latency_ms=latency_ms)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STT Transcription failed: {str(e)}")

@app.post("/api/query", response_model=QueryResponse)
def handle_text_query(req: QueryRequest):
    try:
        res = orchestrator.process_query(
            query=req.query,
            chunk_strategy=req.chunk_strategy or "sentence",
            stt_latency_ms=0.0
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query execution failed: {str(e)}")

@app.post("/api/voice-query", response_model=QueryResponse)
async def handle_voice_query(
    file: Optional[UploadFile] = File(None),
    chunk_strategy: Optional[str] = Form("sentence")
):
    try:
        stt_latency = 0.0
        transcript = "What is Hacker House Goa 2026?"

        if file:
            audio_bytes = await file.read()
            transcript, stt_latency = stt_service.transcribe_audio_bytes(audio_bytes, filename=file.filename or "audio.wav")

        res = orchestrator.process_query(
            query=transcript,
            chunk_strategy=chunk_strategy or "sentence",
            stt_latency_ms=stt_latency
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Voice Query failed: {str(e)}")

@app.get("/api/metrics")
def get_benchmark_metrics():
    bench_path = os.path.join(root_dir, "data", "benchmark_results.json")
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "No benchmark run executed yet."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
