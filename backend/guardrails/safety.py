import re
from typing import Tuple

class SafetyGuardrail:
    """Safety guardrail checking for prompt injection, abusive content, and invalid inputs."""
    
    UNSAFE_PATTERNS = [
        r'ignore previous instructions',
        r'system prompt override',
        r'<script>',
        r'drop table',
        r'delete from',
        r'exec\(',
        r'eval\('
    ]

    def check_input(self, text: str) -> Tuple[bool, str]:
        if not text or not text.strip():
            return False, "Input query cannot be empty."

        if len(text) > 2000:
            return False, "Query exceeds maximum allowed length of 2000 characters."

        for pattern in self.UNSAFE_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return False, "Query flagged by safety filter for restricted patterns."

        return True, ""
