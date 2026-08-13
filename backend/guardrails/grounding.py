import re
from typing import List, Dict, Any, Tuple

class GroundingGuardrail:
    """Grounding checker verifying generated answer text against source chunks."""
    
    def check(self, answer: str, retrieved_chunks: List[Dict[str, Any]]) -> Tuple[bool, float, str]:
        if not answer or not retrieved_chunks:
            return False, 0.0, "I couldn't verify the generated answer against the retrieved context."

        answer_tokens = set(re.findall(r'\w+', answer.lower()))
        # Filter out short stop words
        filtered_tokens = {t for t in answer_tokens if len(t) > 3}
        
        if not filtered_tokens:
            return True, 1.0, ""

        context_text = " ".join([c.get("text", "") for c in retrieved_chunks]).lower()
        
        matched = sum(1 for token in filtered_tokens if token in context_text)
        grounding_score = round(matched / float(len(filtered_tokens)), 2)

        if grounding_score < 0.35:
            return False, grounding_score, "I couldn't verify the generated answer against the retrieved context."

        return True, grounding_score, ""
