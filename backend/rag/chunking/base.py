from abc import ABC, abstractmethod
from typing import List, Dict, Any

class Chunker(ABC):
    """Base interface for document chunking strategies."""
    
    @abstractmethod
    def chunk(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Takes a document dictionary containing text and metadata,
        returns a list of chunk dictionaries.
        """
        pass
