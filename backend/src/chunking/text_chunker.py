"""
Advanced text chunking strategies for optimal information retrieval.
Implements multiple chunking approaches with overlap and context preservation.
"""
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

from config import config

logger = logging.getLogger(__name__)

@dataclass
class TextChunk:
    """
    Structured representation of a text chunk with metadata.
    Contains the chunk content and contextual information for retrieval.
    """
    content: str
    start_index: int
    end_index: int
    chunk_id: str
    metadata: Dict[str, Any]
    overlap_with_previous: int = 0
    overlap_with_next: int = 0

class ChunkingStrategy(ABC):
    """Abstract base class for chunking strategies."""
    
    @abstractmethod
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """Chunk text according to the strategy."""
        pass

class FixedSizeChunker(ChunkingStrategy):
    """
    Fixed-size chunking with configurable overlap.
    Splits text into chunks of specified size with overlap for context preservation.
    """
    
    def __init__(self, 
                 chunk_size: int = None,
                 overlap_size: int = None,
                 respect_sentence_boundaries: bool = True):
        """
        Initialize fixed-size chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            overlap_size: Number of characters to overlap between chunks
            respect_sentence_boundaries: Whether to avoid breaking sentences
        """
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.overlap_size = overlap_size or config.CHUNK_OVERLAP
        self.respect_sentence_boundaries = respect_sentence_boundaries
        
        # Sentence boundary detection pattern
        self.sentence_pattern = re.compile(r'[.!?]+\s+')
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        Split text into fixed-size chunks with overlap.
        
        Args:
            text: Text to chunk
            metadata: Additional metadata to include with chunks
            
        Returns:
            List of TextChunk objects
        """
        if not text.strip():
            return []
        
        chunks = []
        metadata = metadata or {}
        
        # If text is smaller than chunk size, create single chunk
        if len(text) <= self.chunk_size:
            chunk = TextChunk(
                content=text.strip(),
                start_index=0,
                end_index=len(text),
                chunk_id="chunk_0000",
                metadata={
                    **metadata,
                    'chunk_type': 'fixed_size',
                    'chunk_size': len(text.strip()),
                    'position_in_document': 0.0,
                    'total_chunks': 1
                },
                overlap_with_previous=0,
                overlap_with_next=0
            )
            chunks.append(chunk)
            logger.info(f"Created 1 chunk (text smaller than chunk size: {len(text)} <= {self.chunk_size})")
            return chunks
        
        start_index = 0
        chunk_counter = 0
        
        while start_index < len(text):
            # Calculate end index for this chunk
            end_index = min(start_index + self.chunk_size, len(text))
            
            # Adjust for sentence boundaries if enabled
            if self.respect_sentence_boundaries and end_index < len(text):
                end_index = self._find_sentence_boundary(text, start_index, end_index)
            
            # Extract chunk content
            chunk_content = text[start_index:end_index].strip()
            
            if chunk_content:  # Only create non-empty chunks
                # Calculate overlaps
                overlap_prev = min(self.overlap_size, start_index) if start_index > 0 else 0
                overlap_next = min(self.overlap_size, len(text) - end_index) if end_index < len(text) else 0
                
                # Create chunk
                chunk = TextChunk(
                    content=chunk_content,
                    start_index=start_index,
                    end_index=end_index,
                    chunk_id=f"chunk_{chunk_counter:04d}",
                    metadata={
                        **metadata,
                        'chunk_type': 'fixed_size',
                        'chunk_size': len(chunk_content),
                        'position_in_document': start_index / len(text),
                        'total_chunks': None  # Will be set after all chunks are created
                    },
                    overlap_with_previous=overlap_prev,
                    overlap_with_next=overlap_next
                )
                
                chunks.append(chunk)
                chunk_counter += 1
            
            # FIXED: Move to next chunk position properly
            if end_index >= len(text):
                break  # We've reached the end of the text
            
            # Move start_index forward by (chunk_size - overlap_size)
            next_start = start_index + self.chunk_size - self.overlap_size
            
            # Ensure we don't go backwards or create infinite loop
            if next_start <= start_index:
                next_start = end_index
            
            start_index = next_start
        
        # Update total chunks count in metadata
        for chunk in chunks:
            chunk.metadata['total_chunks'] = len(chunks)
        
        logger.info(f"Created {len(chunks)} fixed-size chunks (size: {self.chunk_size}, overlap: {self.overlap_size})")
        return chunks
    
    def _find_sentence_boundary(self, text: str, start: int, preferred_end: int) -> int:
        """
        Find the nearest sentence boundary before the preferred end position.
        
        Args:
            text: Full text
            start: Start position of current chunk
            preferred_end: Preferred end position
            
        Returns:
            Adjusted end position at sentence boundary
        """
        # Look for sentence boundaries in the last portion of the chunk
        search_start = max(start, preferred_end - 200)  # Search in last 200 chars
        search_text = text[search_start:preferred_end]
        
        # Find all sentence boundaries
        boundaries = list(self.sentence_pattern.finditer(search_text))
        
        if boundaries:
            # Use the last sentence boundary found
            last_boundary = boundaries[-1]
            return search_start + last_boundary.end()
        
        # If no sentence boundary found, return preferred end
        return preferred_end

class SemanticChunker(ChunkingStrategy):
    """
    Semantic chunking based on content structure and meaning.
    Attempts to preserve semantic coherence by identifying natural breakpoints.
    """
    
    def __init__(self, 
                 max_chunk_size: int = None,
                 min_chunk_size: int = 200):
        """
        Initialize semantic chunker.
        
        Args:
            max_chunk_size: Maximum allowed chunk size
            min_chunk_size: Minimum chunk size to avoid too small chunks
        """
        self.max_chunk_size = max_chunk_size or config.CHUNK_SIZE
        self.min_chunk_size = min_chunk_size
        
        # Patterns for semantic boundaries
        self.paragraph_pattern = re.compile(r'\n\s*\n')
        self.section_pattern = re.compile(r'\n\s*(?:#+\s+|\d+\.\s+|[A-Z][A-Z\s]+:|\*\*[^*]+\*\*)')
        self.sentence_pattern = re.compile(r'[.!?]+\s+')
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        Split text into semantically coherent chunks.
        
        Args:
            text: Text to chunk
            metadata: Additional metadata to include with chunks
            
        Returns:
            List of TextChunk objects
        """
        if not text.strip():
            return []
        
        chunks = []
        metadata = metadata or {}
        
        # First, try to split by sections
        sections = self._split_by_sections(text)
        
        chunk_counter = 0
        
        for section_start, section_end, section_text in sections:
            # If section is small enough, make it a single chunk
            if len(section_text) <= self.max_chunk_size:
                if len(section_text.strip()) >= self.min_chunk_size:
                    chunk = TextChunk(
                        content=section_text.strip(),
                        start_index=section_start,
                        end_index=section_end,
                        chunk_id=f"semantic_chunk_{chunk_counter:04d}",
                        metadata={
                            **metadata,
                            'chunk_type': 'semantic_section',
                            'chunk_size': len(section_text.strip())
                        }
                    )
                    chunks.append(chunk)
                    chunk_counter += 1
            else:
                # Section too large, split by paragraphs
                para_chunks = self._split_section_by_paragraphs(
                    section_text, section_start, chunk_counter, metadata
                )
                chunks.extend(para_chunks)
                chunk_counter += len(para_chunks)
        
        logger.info(f"Created {len(chunks)} semantic chunks")
        return chunks
    
    def _split_by_sections(self, text: str) -> List[Tuple[int, int, str]]:
        """Split text by sections (headers, numbered items, etc.)."""
        sections = []
        section_boundaries = list(self.section_pattern.finditer(text))
        
        if not section_boundaries:
            # No sections found, return entire text as one section
            return [(0, len(text), text)]
        
        # Add start of text as first boundary
        start_pos = 0
        
        for boundary in section_boundaries:
            if boundary.start() > start_pos:
                section_text = text[start_pos:boundary.start()]
                if section_text.strip():
                    sections.append((start_pos, boundary.start(), section_text))
            start_pos = boundary.start()
        
        # Add final section
        if start_pos < len(text):
            section_text = text[start_pos:]
            if section_text.strip():
                sections.append((start_pos, len(text), section_text))
        
        return sections
    
    def _split_section_by_paragraphs(self, 
                                   section_text: str, 
                                   section_start: int,
                                   chunk_counter: int,
                                   metadata: Dict[str, Any]) -> List[TextChunk]:
        """Split a large section by paragraphs."""
        chunks = []
        paragraphs = self.paragraph_pattern.split(section_text)
        
        current_chunk = ""
        current_start = section_start
        local_counter = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Check if adding this paragraph exceeds max size
            if current_chunk and len(current_chunk + "\n\n" + para) > self.max_chunk_size:
                # Save current chunk if it meets minimum size
                if len(current_chunk) >= self.min_chunk_size:
                    chunk = TextChunk(
                        content=current_chunk,
                        start_index=current_start,
                        end_index=current_start + len(current_chunk),
                        chunk_id=f"semantic_chunk_{chunk_counter + local_counter:04d}",
                        metadata={
                            **metadata,
                            'chunk_type': 'semantic_paragraph',
                            'chunk_size': len(current_chunk)
                        }
                    )
                    chunks.append(chunk)
                    local_counter += 1
                
                # Start new chunk
                current_chunk = para
                current_start = section_start + section_text.find(para)
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
                    current_start = section_start + section_text.find(para)
        
        # Add final chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunk = TextChunk(
                content=current_chunk,
                start_index=current_start,
                end_index=current_start + len(current_chunk),
                chunk_id=f"semantic_chunk_{chunk_counter + local_counter:04d}",
                metadata={
                    **metadata,
                    'chunk_type': 'semantic_paragraph',
                    'chunk_size': len(current_chunk)
                }
            )
            chunks.append(chunk)
        
        return chunks

class TextChunker:
    """
    Main text chunking orchestrator supporting multiple strategies.
    Provides unified interface for different chunking approaches.
    """
    
    def __init__(self, strategy: str = 'fixed_size'):
        """
        Initialize text chunker with specified strategy.
        
        Args:
            strategy: Chunking strategy ('fixed_size', 'semantic', 'hybrid')
        """
        self.strategy = strategy
        
        # Initialize chunking strategies
        self.strategies = {
            'fixed_size': FixedSizeChunker(),
            'semantic': SemanticChunker(),
        }
        
        if strategy not in self.strategies:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
        
        self.chunker = self.strategies[strategy]
    
    def chunk_document(self, document: Dict[str, Any]) -> List[TextChunk]:
        """
        Chunk a document using the configured strategy.
        
        Args:
            document: Document dictionary with 'content' and 'metadata'
            
        Returns:
            List of TextChunk objects
        """
        content = document.get('content', '')
        metadata = document.get('metadata', {})
        
        if not content.strip():
            logger.warning("Empty document content, skipping chunking")
            return []
        
        # Add document metadata to chunk metadata
        chunk_metadata = {
            'source_document': metadata.filename if hasattr(metadata, 'filename') else 'unknown',
            'document_type': metadata.file_type if hasattr(metadata, 'file_type') else 'unknown',
            'chunking_strategy': self.strategy
        }
        
        chunks = self.chunker.chunk_text(content, chunk_metadata)
        
        logger.info(f"Document '{chunk_metadata['source_document']}' chunked into {len(chunks)} chunks")
        return chunks
    
    def chunk_multiple_documents(self, documents: List[Dict[str, Any]]) -> List[TextChunk]:
        """
        Chunk multiple documents and return all chunks.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of all TextChunk objects from all documents
        """
        all_chunks = []
        
        for i, document in enumerate(documents):
            try:
                chunks = self.chunk_document(document)
                
                # Add document index to chunk metadata
                for chunk in chunks:
                    chunk.metadata['document_index'] = i
                
                all_chunks.extend(chunks)
                
            except Exception as e:
                logger.error(f"Error chunking document {i}: {str(e)}")
                continue
        
        logger.info(f"Total chunks created from {len(documents)} documents: {len(all_chunks)}")
        return all_chunks
    
    def get_chunk_statistics(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """
        Generate statistics about the chunking results.
        
        Args:
            chunks: List of TextChunk objects
            
        Returns:
            Dictionary containing chunking statistics
        """
        if not chunks:
            return {'total_chunks': 0}
        
        chunk_sizes = [len(chunk.content) for chunk in chunks]
        
        return {
            'total_chunks': len(chunks),
            'avg_chunk_size': sum(chunk_sizes) / len(chunk_sizes),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes),
            'total_characters': sum(chunk_sizes),
            'chunking_strategy': self.strategy,
            'chunks_by_type': self._count_chunks_by_type(chunks)
        }
    
    def _count_chunks_by_type(self, chunks: List[TextChunk]) -> Dict[str, int]:
        """Count chunks by their type."""
        type_counts = {}
        for chunk in chunks:
            chunk_type = chunk.metadata.get('chunk_type', 'unknown')
            type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
        return type_counts
