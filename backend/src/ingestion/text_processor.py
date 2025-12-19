"""
Text preprocessing and cleaning utilities.
Handles text normalization, cleaning, and preparation for chunking.
"""
import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ProcessingStats:
    """Statistics from text processing operations."""
    original_length: int
    processed_length: int
    lines_removed: int
    characters_cleaned: int
    processing_time: float

class TextProcessor:
    """
    Comprehensive text processor for document content preparation.
    Handles cleaning, normalization, and preprocessing for optimal chunking.
    """
    
    def __init__(self, 
                 remove_extra_whitespace: bool = True,
                 normalize_unicode: bool = True,
                 remove_special_chars: bool = False,
                 min_line_length: int = 10):
        """
        Initialize text processor with configuration options.
        
        Args:
            remove_extra_whitespace: Remove excessive whitespace and empty lines
            normalize_unicode: Normalize unicode characters
            remove_special_chars: Remove special characters (keep alphanumeric and basic punctuation)
            min_line_length: Minimum length for lines to be retained
        """
        self.remove_extra_whitespace = remove_extra_whitespace
        self.normalize_unicode = normalize_unicode
        self.remove_special_chars = remove_special_chars
        self.min_line_length = min_line_length
        
        # Compile regex patterns for efficiency
        self.whitespace_pattern = re.compile(r'\s+')
        self.special_chars_pattern = re.compile(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\']+')
        self.multiple_newlines_pattern = re.compile(r'\n{3,}')
        self.page_break_pattern = re.compile(r'\[Page \d+\]')
    
    def process_text(self, text: str) -> Dict[str, Any]:
        """
        Process and clean text content.
        
        Args:
            text: Raw text content to process
            
        Returns:
            Dictionary containing processed text and processing statistics
        """
        import time
        start_time = time.time()
        
        original_length = len(text)
        processed_text = text
        lines_removed = 0
        characters_cleaned = 0
        
        # Step 1: Unicode normalization
        if self.normalize_unicode:
            import unicodedata
            processed_text = unicodedata.normalize('NFKD', processed_text)
        
        # Step 2: Remove or normalize special characters
        if self.remove_special_chars:
            original_chars = len(processed_text)
            processed_text = self.special_chars_pattern.sub(' ', processed_text)
            characters_cleaned += original_chars - len(processed_text)
        
        # Step 3: Handle whitespace
        if self.remove_extra_whitespace:
            # Replace multiple spaces with single space
            processed_text = self.whitespace_pattern.sub(' ', processed_text)
            
            # Replace multiple newlines with double newline
            processed_text = self.multiple_newlines_pattern.sub('\n\n', processed_text)
        
        # Step 4: Clean up lines
        lines = processed_text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            
            # Skip very short lines (likely noise)
            if len(line) < self.min_line_length:
                lines_removed += 1
                continue
            
            # Skip page markers (from PDF processing)
            if self.page_break_pattern.match(line):
                lines_removed += 1
                continue
            
            cleaned_lines.append(line)
        
        processed_text = '\n'.join(cleaned_lines)
        
        # Step 5: Final cleanup
        processed_text = processed_text.strip()
        
        processing_time = time.time() - start_time
        
        # Create processing statistics
        stats = ProcessingStats(
            original_length=original_length,
            processed_length=len(processed_text),
            lines_removed=lines_removed,
            characters_cleaned=characters_cleaned,
            processing_time=processing_time
        )
        
        logger.info(f"Text processing completed: {original_length} -> {len(processed_text)} characters "
                   f"({lines_removed} lines removed, {processing_time:.2f}s)")
        
        return {
            'text': processed_text,
            'stats': stats
        }
    
    def extract_metadata_from_text(self, text: str) -> Dict[str, Any]:
        """
        Extract metadata from text content.
        
        Args:
            text: Text content to analyze
            
        Returns:
            Dictionary containing extracted metadata
        """
        # Basic text statistics
        word_count = len(text.split())
        sentence_count = len(re.findall(r'[.!?]+', text))
        paragraph_count = len([p for p in text.split('\n\n') if p.strip()])
        
        # Language detection (simple heuristic)
        language = self._detect_language_simple(text)
        
        # Content type detection
        content_type = self._detect_content_type(text)
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'paragraph_count': paragraph_count,
            'estimated_language': language,
            'content_type': content_type,
            'avg_sentence_length': word_count / max(sentence_count, 1),
            'avg_paragraph_length': word_count / max(paragraph_count, 1)
        }
    
    def _detect_language_simple(self, text: str) -> str:
        """Simple language detection based on character patterns."""
        # This is a basic implementation - for production, use langdetect library
        sample = text[:1000].lower()
        
        # English indicators
        english_words = ['the', 'and', 'is', 'in', 'to', 'of', 'a', 'that', 'it', 'with']
        english_score = sum(1 for word in english_words if word in sample)
        
        if english_score >= 3:
            return 'en'
        else:
            return 'unknown'
    
    def _detect_content_type(self, text: str) -> str:
        """Detect the type of content based on patterns."""
        sample = text[:2000].lower()
        
        # Code indicators
        code_patterns = ['def ', 'class ', 'import ', 'function', '#!/', 'var ', 'const ']
        if any(pattern in sample for pattern in code_patterns):
            return 'code'
        
        # Academic paper indicators
        academic_patterns = ['abstract', 'introduction', 'methodology', 'references', 'doi:', 'arxiv:']
        if any(pattern in sample for pattern in academic_patterns):
            return 'academic'
        
        # Legal document indicators
        legal_patterns = ['whereas', 'hereby', 'pursuant', 'clause', 'section', 'article']
        if any(pattern in sample for pattern in legal_patterns):
            return 'legal'
        
        return 'general'
