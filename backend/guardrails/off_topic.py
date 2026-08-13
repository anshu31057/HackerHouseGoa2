from typing import List, Dict, Any, Tuple

class OffTopicGuardrail:
    """Off-topic query detector verifying domain relevance against available dataset concepts."""
    
    def __init__(self, confidence_threshold: float = 0.05):
        self.confidence_threshold = confidence_threshold

    def check(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Tuple[bool, str]:
        if not retrieved_chunks:
            return True, "I couldn't find relevant information in the provided dataset."

        top_score = retrieved_chunks[0].get("combined_score", 0.0)
        bm25_score = retrieved_chunks[0].get("bm25_score", 0.0)
        sim_score = retrieved_chunks[0].get("similarity_score", 0.0)

        max_score = max(top_score, bm25_score, sim_score)

        if max_score < self.confidence_threshold:
            return True, "I couldn't find relevant information in the provided dataset."

        return False, ""
