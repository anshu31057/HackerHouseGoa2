from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class QueryRequest(BaseModel):
    query: str = Field(..., description="The search query text")
    chunk_strategy: Optional[str] = Field("sentence", description="Chunking strategy: fixed, sentence, semantic, metadata")

class VoiceQueryRequest(BaseModel):
    audio_base64: Optional[str] = None
    chunk_strategy: Optional[str] = "sentence"

class LatencyBreakdown(BaseModel):
    stt: float
    query_processing: float
    dense_retrieval: float
    bm25_retrieval: float
    hybrid_retrieval: float
    reranking: float
    llm_generation: float
    grounding: float
    total: float

class ChunkSource(BaseModel):
    chunk_id: str
    doc_id: str
    strategy: str
    text: str
    bm25_score: float
    similarity_score: float
    combined_score: float
    title: Optional[str] = ""

class QueryResponse(BaseModel):
    request_id: str
    query: str
    answer: str
    grounded: bool
    confidence: float
    sources: List[ChunkSource]
    guardrail_status: str
    latencies: LatencyBreakdown

class TranscribeResponse(BaseModel):
    transcript: str
    latency_ms: float
