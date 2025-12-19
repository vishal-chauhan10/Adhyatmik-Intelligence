"""
Simple embedding generator using sentence transformers.
Handles text-to-vector conversion for semantic similarity search.
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Optional
import logging
import os

from config import config

logger = logging.getLogger(__name__)

class SimpleEmbeddingGenerator:
    """
    Simple embedding generator using sentence transformers.
    Provides text-to-vector conversion for semantic search capabilities.
    """
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize embedding generator with specified model.
        
        Args:
            model_name: Name of the sentence transformer model to use
        """
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.model = None
        self.embedding_dimension = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            
            # Create cache directory if it doesn't exist
            cache_dir = os.path.join(os.path.dirname(__file__), '../../.cache')
            os.makedirs(cache_dir, exist_ok=True)
            
            # Load model with caching
            self.model = SentenceTransformer(
                self.model_name,
                cache_folder=cache_dir
            )
            
            # Get embedding dimension
            self.embedding_dimension = self.model.get_sentence_embedding_dimension()
            
            logger.info(f"Embedding model loaded successfully. Dimension: {self.embedding_dimension}")
            
        except Exception as e:
            logger.error(f"Error loading embedding model: {str(e)}")
            raise RuntimeError(f"Failed to load embedding model: {str(e)}")
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            NumPy array of embeddings with shape (len(texts), embedding_dimension)
            
        Raises:
            RuntimeError: If model is not loaded or embedding generation fails
        """
        if not self.model:
            raise RuntimeError("Embedding model not loaded")
        
        if not texts:
            return np.array([])
        
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            
            # Generate embeddings
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 10  # Show progress for large batches
            )
            
            logger.info(f"Generated embeddings shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise RuntimeError(f"Failed to generate embeddings: {str(e)}")
    
    def generate_single_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed
            
        Returns:
            NumPy array embedding with shape (embedding_dimension,)
        """
        if not text.strip():
            raise ValueError("Cannot generate embedding for empty text")
        
        embeddings = self.generate_embeddings([text])
        return embeddings[0]
    
    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "is_loaded": self.model is not None,
            "max_sequence_length": getattr(self.model, 'max_seq_length', 'unknown') if self.model else None
        }
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        try:
            embeddings = self.generate_embeddings([text1, text2])
            
            # Compute cosine similarity
            embedding1 = embeddings[0]
            embedding2 = embeddings[1]
            
            # Normalize embeddings
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {str(e)}")
            raise RuntimeError(f"Failed to compute similarity: {str(e)}")

# Global instance for easy access
_embedding_generator = None

def get_embedding_generator() -> SimpleEmbeddingGenerator:
    """
    Get global embedding generator instance (singleton pattern).
    
    Returns:
        SimpleEmbeddingGenerator instance
    """
    global _embedding_generator
    
    if _embedding_generator is None:
        _embedding_generator = SimpleEmbeddingGenerator()
    
    return _embedding_generator
