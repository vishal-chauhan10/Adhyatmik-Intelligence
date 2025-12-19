"""
Document loading and preprocessing module.
Handles multiple file formats with robust error handling and content extraction.
"""
import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import PyPDF2
from docx import Document
from bs4 import BeautifulSoup
import requests

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentMetadata:
    """
    Structured metadata for processed documents.
    Contains essential information for document tracking and retrieval.
    """
    filename: str
    file_path: str
    file_size: int
    file_type: str
    created_at: str
    processed_at: str
    content_length: int
    language: Optional[str] = None
    source_url: Optional[str] = None

class DocumentLoader:
    """
    Comprehensive document loader supporting multiple file formats.
    Provides unified interface for document ingestion with metadata extraction.
    """
    
    def __init__(self):
        """Initialize document loader with supported file handlers."""
        self.supported_extensions = config.SUPPORTED_EXTENSIONS
        self.max_file_size = config.MAX_FILE_SIZE_MB * 1024 * 1024  # Convert to bytes
        
        # File type handlers mapping
        self.handlers = {
            '.txt': self._load_text_file,
            '.pdf': self._load_pdf_file,
            '.docx': self._load_docx_file,
            '.md': self._load_text_file,
        }
    
    def load_document(self, file_path: str) -> Dict[str, Any]:
        """
        Load and process a single document.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing document content and metadata
            
        Raises:
            ValueError: If file format is not supported or file is too large
            FileNotFoundError: If file does not exist
        """
        path = Path(file_path)
        
        # Validate file existence
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Validate file extension
        if path.suffix.lower() not in self.supported_extensions:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        
        # Validate file size
        file_size = path.stat().st_size
        if file_size > self.max_file_size:
            raise ValueError(f"File too large: {file_size / (1024*1024):.2f}MB > {config.MAX_FILE_SIZE_MB}MB")
        
        try:
            # Load content using appropriate handler
            content = self.handlers[path.suffix.lower()](file_path)
            
            # Create metadata
            metadata = DocumentMetadata(
                filename=path.name,
                file_path=str(path.absolute()),
                file_size=file_size,
                file_type=path.suffix.lower(),
                created_at=str(path.stat().st_ctime),
                processed_at=str(path.stat().st_mtime),
                content_length=len(content)
            )
            
            logger.info(f"Successfully loaded document: {path.name} ({len(content)} characters)")
            
            return {
                'content': content,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise
    
    def load_directory(self, directory_path: str, recursive: bool = True) -> List[Dict[str, Any]]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of document dictionaries with content and metadata
        """
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        # Get file pattern based on recursive flag
        pattern = "**/*" if recursive else "*"
        
        for file_path in directory.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                try:
                    document = self.load_document(str(file_path))
                    documents.append(document)
                except Exception as e:
                    logger.warning(f"Skipping file {file_path}: {str(e)}")
                    continue
        
        logger.info(f"Loaded {len(documents)} documents from {directory_path}")
        return documents
    
    def _load_text_file(self, file_path: str) -> str:
        """Load content from text-based files (.txt, .md)."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            return file.read()
    
    def _load_pdf_file(self, file_path: str) -> str:
        """Load content from PDF files."""
        content = []
        
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text.strip():  # Only add non-empty pages
                        content.append(f"[Page {page_num + 1}]\n{page_text}")
                except Exception as e:
                    logger.warning(f"Error extracting page {page_num + 1} from {file_path}: {str(e)}")
        
        return "\n\n".join(content)
    
    def _load_docx_file(self, file_path: str) -> str:
        """Load content from Word documents."""
        doc = Document(file_path)
        content = []
        
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                content.append(paragraph.text)
        
        return "\n\n".join(content)

class WebDocumentLoader:
    """
    Web document loader for URLs and web content.
    Extends document loading capabilities to web sources.
    """
    
    def __init__(self):
        """Initialize web document loader with session management."""
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'RAG-Chatbot/1.0 (Document Ingestion Bot)'
        })
    
    def load_url(self, url: str) -> Dict[str, Any]:
        """
        Load content from a web URL.
        
        Args:
            url: Web URL to load content from
            
        Returns:
            Dictionary containing web content and metadata
        """
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            # Parse HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract text content (remove scripts, styles, etc.)
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            content = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in content.splitlines())
            content = '\n'.join(line for line in lines if line)
            
            # Create metadata
            metadata = DocumentMetadata(
                filename=f"web_content_{hash(url)}.html",
                file_path=url,
                file_size=len(content),
                file_type='.html',
                created_at=str(response.headers.get('date', '')),
                processed_at=str(response.headers.get('last-modified', '')),
                content_length=len(content),
                source_url=url
            )
            
            logger.info(f"Successfully loaded web content from: {url} ({len(content)} characters)")
            
            return {
                'content': content,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Error loading URL {url}: {str(e)}")
            raise
