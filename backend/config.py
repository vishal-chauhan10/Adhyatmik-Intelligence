"""
Configuration settings for the RAG chatbot system.
Centralized configuration management with environment variable support.
"""
import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables (handle permission errors gracefully)
try:
    load_dotenv()
except (PermissionError, OSError) as e:
    print(f"Warning: Could not load .env file: {e}")
    print("Using environment variables or defaults")

class Config:
    """
    Centralized configuration class for RAG chatbot.
    Manages all system settings including API keys, model parameters, and paths.
    """
    
    # API Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
# Model Configuration
# Using multilingual model that supports Hindi, Gujarati, and English
EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL: str = "gpt-4o-mini"  # Newer, faster, cheaper model

# Chunking Configuration
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200

# Retrieval Configuration
SIMILARITY_TOP_K: int = 5
SIMILARITY_THRESHOLD: float = 0.0  # Accept all results for now

# Vector Store Configuration
VECTOR_STORE_PATH: str = "./data/vector_store"

# Collection Configuration
COLLECTIONS = {
    "spiritual_books": {
        "name": "spiritual_books",
        "description": "Collection for spiritual books and texts",
        "metadata": {"type": "books", "category": "spiritual"}
    },
    "glossary": {
        "name": "glossary", 
        "description": "Collection for spiritual terms and definitions",
        "metadata": {"type": "glossary", "category": "spiritual"}
    },
    "documents": {
        "name": "documents",
        "description": "General documents collection (legacy)",
        "metadata": {"type": "general", "category": "documents"}
    }
}

# Default collection for backward compatibility
DEFAULT_COLLECTION: str = "documents"

# Document Processing
SUPPORTED_EXTENSIONS: list = ['.txt', '.pdf', '.docx', '.md']
MAX_FILE_SIZE_MB: int = 50

# System Configuration
BATCH_SIZE: int = 32
MAX_WORKERS: int = 4

class ConfigValidator:
    @staticmethod
    def validate_config() -> Dict[str, Any]:
        """
        Validate configuration settings and return status.
        
        Returns:
            Dict containing validation results and any missing configurations.
        """
        issues = []
        
        if not Config.OPENAI_API_KEY:
            issues.append("OPENAI_API_KEY not set")
        
        if CHUNK_SIZE <= CHUNK_OVERLAP:
            issues.append("CHUNK_SIZE must be greater than CHUNK_OVERLAP")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues
        }

# Create a config object with all the constants for backward compatibility
class ConfigObject:
    def __init__(self):
        # Copy all module-level constants to this object
        self.OPENAI_API_KEY = Config.OPENAI_API_KEY
        self.EMBEDDING_MODEL = EMBEDDING_MODEL
        self.LLM_MODEL = LLM_MODEL
        self.CHUNK_SIZE = CHUNK_SIZE
        self.CHUNK_OVERLAP = CHUNK_OVERLAP
        self.SIMILARITY_TOP_K = SIMILARITY_TOP_K
        self.SIMILARITY_THRESHOLD = SIMILARITY_THRESHOLD
        self.VECTOR_STORE_PATH = VECTOR_STORE_PATH
        self.COLLECTIONS = COLLECTIONS
        self.DEFAULT_COLLECTION = DEFAULT_COLLECTION
        self.SUPPORTED_EXTENSIONS = SUPPORTED_EXTENSIONS
        self.MAX_FILE_SIZE_MB = MAX_FILE_SIZE_MB
        self.BATCH_SIZE = BATCH_SIZE
        self.MAX_WORKERS = MAX_WORKERS
    
    def validate_config(self):
        return ConfigValidator.validate_config()

# Global config instance for backward compatibility
config = ConfigObject()
