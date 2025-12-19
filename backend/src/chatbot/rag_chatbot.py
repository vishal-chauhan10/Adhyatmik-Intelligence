"""
RAG Chatbot implementation with OpenAI integration.
Combines document retrieval with language model generation for intelligent responses.
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import openai
from openai import OpenAI

from config import config

logger = logging.getLogger(__name__)

@dataclass
class ChatMessage:
    """Represents a chat message with role and content."""
    role: str  # 'user', 'assistant', 'system'
    content: str

@dataclass
class RetrievedChunk:
    """Represents a retrieved document chunk with metadata."""
    content: str
    metadata: Dict[str, Any]
    similarity_score: float
    chunk_id: str

@dataclass
class RAGResponse:
    """Complete RAG response with answer and sources."""
    answer: str
    sources: List[RetrievedChunk]
    context_used: str
    confidence_score: float
    total_chunks_retrieved: int

class RAGChatbot:
    """
    RAG Chatbot that combines document retrieval with OpenAI generation.
    Provides intelligent responses based on stored document knowledge.
    """
    
    def __init__(self, vector_store, openai_api_key: Optional[str] = None):
        """
        Initialize RAG chatbot with vector store and OpenAI client.
        
        Args:
            vector_store: Vector store instance for document retrieval
            openai_api_key: OpenAI API key (uses config if not provided)
        """
        self.vector_store = vector_store
        self.openai_api_key = openai_api_key or config.OPENAI_API_KEY
        
        if not self.openai_api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY in environment or config.")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=self.openai_api_key)
        
        # Chat configuration
        self.model = config.LLM_MODEL
        self.fallback_models = ["gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o", "gpt-4"]  # Model fallback order
        self.max_context_length = 4000  # Max characters for context
        self.max_chunks = config.SIMILARITY_TOP_K
        self.similarity_threshold = config.SIMILARITY_THRESHOLD
        
        logger.info(f"RAG Chatbot initialized with model: {self.model}")
    
    def chat(self, 
             user_message: str, 
             chat_history: Optional[List[ChatMessage]] = None,
             max_chunks: Optional[int] = None,
             include_sources: bool = True,
             collections: Optional[List[str]] = None) -> RAGResponse:
        """
        Generate a response to user message using RAG approach.
        
        Args:
            user_message: User's question or message
            chat_history: Previous conversation history
            max_chunks: Maximum number of chunks to retrieve
            include_sources: Whether to include source information
            collections: Optional list of collections to search in
            
        Returns:
            RAGResponse with answer and source information
        """
        try:
            logger.info(f"Processing chat message: '{user_message[:100]}...'")
            
            # Step 1: Preprocess the query for better retrieval
            processed_query = self._preprocess_query(user_message)
            
            # Step 2: Retrieve relevant chunks
            retrieved_chunks = self._retrieve_relevant_chunks(
                processed_query, 
                max_chunks or self.max_chunks,
                collections
            )
            
            # Step 3: Assemble context from retrieved chunks
            context = self._assemble_context(retrieved_chunks)
            
            # Step 4: Generate response using OpenAI
            answer = self._generate_response(
                user_message,  # Use original message for generation
                context, 
                chat_history or []
            )
            
            # Step 5: Calculate confidence score
            confidence = self._calculate_confidence(retrieved_chunks, answer)
            
            # Step 6: Prepare response
            response = RAGResponse(
                answer=answer,
                sources=retrieved_chunks if include_sources else [],
                context_used=context,
                confidence_score=confidence,
                total_chunks_retrieved=len(retrieved_chunks)
            )
            
            logger.info(f"Generated response with {len(retrieved_chunks)} sources, confidence: {confidence:.2f}")
            return response
            
        except Exception as e:
            logger.error(f"Error in RAG chat: {str(e)}")
            raise RuntimeError(f"Failed to generate response: {str(e)}")
    
    def _preprocess_query(self, query: str) -> str:
        """
        Preprocess user query to improve retrieval for personal questions.
        
        Args:
            query: Original user query
            
        Returns:
            Processed query for better retrieval
        """
        query_lower = query.lower().strip()
        
        # Handle personal questions by expanding them for better retrieval
        personal_mappings = {
            "what is my name?": "my name is name",
            "what's my name?": "my name is name", 
            "who am i?": "my name is I am",
            "what do i do?": "I work I am job",
            "where do i work?": "I work at company job",
            "what are my skills?": "I know skills programming",
            "what do i know?": "I know skills experience",
            "tell me about myself": "my name I am work skills",
            "what are my interests?": "I like I enjoy interests hobbies"
        }
        
        # Check for exact matches first
        for personal_q, expanded in personal_mappings.items():
            if query_lower == personal_q:
                logger.info(f"Expanded personal query: '{query}' -> '{expanded}'")
                return expanded
        
        # Check for partial matches
        if "my name" in query_lower:
            return "my name is name"
        elif "what do i" in query_lower or "what am i" in query_lower:
            return "I am I work job skills"
        elif "where do i" in query_lower:
            return "I work I live location"
        
        # Return original query if no personal patterns found
        return query
    
    def _retrieve_relevant_chunks(self, query: str, max_chunks: int, collections: Optional[List[str]] = None) -> List[RetrievedChunk]:
        """
        Retrieve relevant document chunks for the query.
        
        Args:
            query: User query
            max_chunks: Maximum number of chunks to retrieve
            collections: Optional list of collections to search in
            
        Returns:
            List of relevant chunks with similarity scores
        """
        try:
            # Always use multi-collection search for better user experience
            # If collections is None, search_across_collections will search all collections
            if collections:
                logger.info(f"Searching across specified collections: {collections}")
            else:
                logger.info("Searching across all collections (no collections specified)")
            
            search_results = self.vector_store.search_across_collections(
                query=query,
                collection_names=collections,  # None means search all collections
                n_results=max_chunks
            )
            
            retrieved_chunks = []
            
            if search_results['documents'] and search_results['documents'][0]:
                for i, doc in enumerate(search_results['documents'][0]):
                    # Calculate similarity score (ChromaDB returns distances, convert to similarity)
                    distance = search_results['distances'][0][i] if search_results['distances'] else 1.0
                    similarity = max(0.0, 1.0 - distance)  # Convert distance to similarity
                    
                    # Only include chunks above similarity threshold
                    if similarity >= self.similarity_threshold:
                        chunk = RetrievedChunk(
                            content=doc,
                            metadata=search_results['metadatas'][0][i] if search_results['metadatas'] else {},
                            similarity_score=similarity,
                            chunk_id=search_results['ids'][0][i] if search_results['ids'] else f"chunk_{i}"
                        )
                        retrieved_chunks.append(chunk)
            
            logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks (threshold: {self.similarity_threshold})")
            return retrieved_chunks
            
        except Exception as e:
            logger.error(f"Error retrieving chunks: {str(e)}")
            return []
    
    def _assemble_context(self, chunks: List[RetrievedChunk]) -> str:
        """
        Assemble context from retrieved chunks, avoiding redundancy.
        
        Args:
            chunks: Retrieved document chunks
            
        Returns:
            Assembled context string
        """
        if not chunks:
            return "No relevant information found in the knowledge base."
        
        context_parts = []
        total_length = 0
        
        # Sort chunks by similarity score (highest first)
        sorted_chunks = sorted(chunks, key=lambda x: x.similarity_score, reverse=True)
        
        for i, chunk in enumerate(sorted_chunks):
            # Add source information
            source_info = chunk.metadata.get('source_document', 'Unknown Source')
            chunk_text = f"[Source: {source_info}]\n{chunk.content.strip()}"
            
            # Check if adding this chunk would exceed context limit
            if total_length + len(chunk_text) > self.max_context_length:
                logger.info(f"Context limit reached, using {i} chunks")
                break
            
            context_parts.append(chunk_text)
            total_length += len(chunk_text)
        
        context = "\n\n---\n\n".join(context_parts)
        
        logger.info(f"Assembled context from {len(context_parts)} chunks ({total_length} characters)")
        return context
    
    def _generate_response(self, 
                         user_message: str, 
                         context: str, 
                         chat_history: List[ChatMessage]) -> str:
        """
        Generate response using OpenAI with retrieved context.
        
        Args:
            user_message: User's question
            context: Retrieved document context
            chat_history: Previous conversation
            
        Returns:
            Generated response
        """
        try:
            # Build system prompt
            system_prompt = self._build_system_prompt(context)
            
            # Build message history
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add chat history (last 5 messages to avoid token limit)
            for msg in chat_history[-5:]:
                messages.append({"role": msg.role, "content": msg.content})
            
            # Add current user message
            messages.append({"role": "user", "content": user_message})
            
            logger.info(f"Sending request to OpenAI with {len(messages)} messages")
            
            # Try primary model first, then fallback models
            models_to_try = [self.model] + [m for m in self.fallback_models if m != self.model]
            
            for model_name in models_to_try:
                try:
                    logger.info(f"Trying model: {model_name}")
                    
                    # Generate response
                    response = self.client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        max_tokens=1000,
                        temperature=0.7,
                        top_p=0.9
                    )
                    
                    answer = response.choices[0].message.content.strip()
                    
                    logger.info(f"OpenAI response generated with {model_name} ({len(answer)} characters)")
                    
                    # Update successful model for future use
                    if model_name != self.model:
                        logger.info(f"Switching to working model: {model_name}")
                        self.model = model_name
                    
                    return answer
                    
                except Exception as model_error:
                    logger.warning(f"Model {model_name} failed: {str(model_error)}")
                    if model_name == models_to_try[-1]:  # Last model in list
                        raise model_error
                    continue
            
            # This shouldn't be reached, but just in case
            raise RuntimeError("All models failed")
            
        except Exception as e:
            logger.error(f"Error generating OpenAI response: {str(e)}")
            raise RuntimeError(f"Failed to generate response: {str(e)}")
    
    def _build_system_prompt(self, context: str) -> str:
        """
        Build system prompt with context and instructions.
        
        Args:
            context: Retrieved document context
            
        Returns:
            System prompt string
        """
        return f"""You are a helpful AI assistant that answers questions based on the user's personal documents and knowledge base.

CONTEXT FROM USER'S DOCUMENTS:
{context}

INSTRUCTIONS:
1. Answer questions directly and confidently when the context contains clear information
2. When the context contains personal information (like "my name is John", "I work at...", "I live in..."), treat it as information about the user asking the question
3. For personal questions:
   - "What is my name?" + context "my name is John" → "Your name is John"
   - "Where do I work?" + context "I work at Google" → "You work at Google"
   - "What are my skills?" + context "I know Python" → "You know Python"
4. Be direct and natural in your responses - avoid overly cautious language when the answer is clear
5. If the context doesn't contain the specific information needed, then say so clearly
6. Keep responses conversational and helpful
7. When referencing information, you can mention it came from your documents if relevant

Remember: These are the user's own documents, so personal references in the context refer to the person asking the question. Be helpful and direct."""
    
    def _calculate_confidence(self, chunks: List[RetrievedChunk], answer: str) -> float:
        """
        Calculate confidence score for the generated response.
        
        Args:
            chunks: Retrieved chunks used for context
            answer: Generated answer
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not chunks:
            return 0.0
        
        # Base confidence on average similarity of retrieved chunks
        # If similarity scores are 0 (due to calculation issues), use a reasonable default
        similarities = [chunk.similarity_score for chunk in chunks]
        avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0
        
        # If all similarities are 0, but we have chunks, assume moderate relevance
        if avg_similarity == 0.0 and chunks:
            avg_similarity = 0.5  # Reasonable default when similarity calculation has issues
        
        # Adjust based on number of chunks (more chunks = higher confidence)
        chunk_factor = min(1.0, len(chunks) / 3.0)  # Normalize to 3 chunks
        
        # Adjust based on answer length (very short answers might be less confident)
        length_factor = min(1.0, len(answer) / 50.0)  # Normalize to 50 characters
        
        # Check if answer indicates uncertainty
        uncertainty_phrases = ["don't know", "not sure", "unclear", "doesn't contain", "cannot determine"]
        uncertainty_penalty = 0.3 if any(phrase in answer.lower() for phrase in uncertainty_phrases) else 0.0
        
        confidence = (avg_similarity * 0.5 + chunk_factor * 0.3 + length_factor * 0.2) - uncertainty_penalty
        
        return max(0.0, min(1.0, confidence))
    
    def get_chat_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the chatbot configuration.
        
        Returns:
            Dictionary with chatbot statistics
        """
        collection_info = self.vector_store.get_collection_info()
        
        return {
            "model": self.model,
            "max_context_length": self.max_context_length,
            "max_chunks": self.max_chunks,
            "similarity_threshold": self.similarity_threshold,
            "documents_in_store": collection_info.get('count', 0),
            "collection_name": collection_info.get('name', 'unknown')
        }
