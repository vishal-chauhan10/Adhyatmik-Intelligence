"""
FastAPI server for RAG Chatbot
Simple server with text upload and processing capabilities
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import logging
import os
import sys

# Language detection
try:
    from langdetect import detect, DetectorFactory
    # Set seed for consistent results
    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    logger.warning("langdetect not available - language detection disabled")

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.ingestion.text_processor import TextProcessor
from src.chunking.text_chunker import TextChunker
from src.retrieval.simple_vector_store import SimpleVectorStore
from src.chatbot.rag_chatbot import RAGChatbot, ChatMessage, RAGResponse
from config import COLLECTIONS, DEFAULT_COLLECTION, config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Chatbot API",
    description="Simple RAG chatbot with document upload and processing",
    version="1.0.0"
)

# Add CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
text_processor = TextProcessor()
text_chunker = TextChunker(strategy='fixed_size')
vector_store = SimpleVectorStore()
rag_chatbot = RAGChatbot(vector_store)

# Helper functions
def detect_language(text: str) -> tuple[str, float]:
    """
    Detect the language of the given text.
    
    Returns:
        tuple: (language_code, confidence)
    """
    if not LANGDETECT_AVAILABLE:
        return "unknown", 0.0
    
    try:
        # Clean text for better detection
        clean_text = text.strip()[:1000]  # Use first 1000 chars for detection
        if len(clean_text) < 10:
            return "unknown", 0.0
        
        detected_lang = detect(clean_text)
        
        # Map some common language codes
        lang_mapping = {
            'hi': 'hindi',
            'gu': 'gujarati', 
            'en': 'english',
            'mr': 'marathi',
            'bn': 'bengali',
            'ta': 'tamil',
            'te': 'telugu',
            'kn': 'kannada',
            'ml': 'malayalam',
            'pa': 'punjabi',
            'or': 'odia',
            'as': 'assamese'
        }
        
        language_name = lang_mapping.get(detected_lang, detected_lang)
        confidence = 0.8  # langdetect doesn't provide confidence, so we use a default
        
        logger.info(f"Detected language: {language_name} ({detected_lang})")
        return language_name, confidence
        
    except Exception as e:
        logger.warning(f"Language detection failed: {str(e)}")
        return "unknown", 0.0

# Pydantic models for request/response
class TextUpload(BaseModel):
    text: str
    title: str = "Untitled Document"
    collection: str = DEFAULT_COLLECTION  # Allow specifying collection
    language: Optional[str] = None  # Auto-detect if not provided

class ProcessingResponse(BaseModel):
    success: bool
    message: str
    document_id: Optional[str] = None
    chunks_created: int = 0
    processing_stats: Optional[Dict[str, Any]] = None

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class SearchResponse(BaseModel):
    success: bool
    results: List[Dict[str, Any]]
    total_found: int

class ChatRequest(BaseModel):
    message: str
    max_chunks: int = 5
    include_sources: bool = True
    chat_history: List[Dict[str, str]] = []
    collections: Optional[List[str]] = None  # Search specific collections

class ChatResponse(BaseModel):
    success: bool
    answer: str
    sources: List[Dict[str, Any]] = []
    confidence_score: float
    total_chunks_retrieved: int
    context_length: int

class CollectionInfo(BaseModel):
    name: str
    count: int
    metadata: Dict[str, Any]
    description: Optional[str] = None

class CollectionsResponse(BaseModel):
    success: bool
    collections: List[CollectionInfo]
    total_collections: int

class MultiSearchRequest(BaseModel):
    query: str
    collections: Optional[List[str]] = None  # Search specific collections
    top_k: int = 5

class LanguageDetectionResponse(BaseModel):
    detected_language: str
    confidence: float
    supported_languages: List[str]

# Basic endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "RAG Chatbot API is running!",
        "status": "healthy",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    try:
        # Check vector store connection
        collection_info = vector_store.get_collection_info()
        
        return {
            "status": "healthy",
            "service": "RAG Chatbot Backend",
            "version": "1.0.0",
            "components": {
                "text_processor": "ready",
                "text_chunker": "ready",
                "vector_store": "connected",
                "collection_info": collection_info
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.post("/upload/text", response_model=ProcessingResponse)
async def upload_text(text_data: TextUpload):
    """Upload and process text content with collection and language support"""
    try:
        logger.info(f"Received text upload: '{text_data.title}' ({len(text_data.text)} characters) -> Collection: {text_data.collection}")
        
        # Step 1: Detect language if not provided
        detected_language = text_data.language
        language_confidence = 1.0
        
        if not detected_language:
            detected_language, language_confidence = detect_language(text_data.text)
            logger.info(f"Auto-detected language: {detected_language} (confidence: {language_confidence:.2f})")
        
        # Step 2: Process the text
        processed_result = text_processor.process_text(text_data.text)
        processed_text = processed_result['text']
        processing_stats = processed_result['stats']
        
        logger.info(f"Text processed: {len(processed_text)} characters after cleaning")
        
        # Step 3: Create chunks
        document = {
            'content': processed_text,
            'metadata': type('obj', (object,), {
                'filename': text_data.title,
                'file_type': '.txt',
                'language': detected_language,
                'collection': text_data.collection
            })()
        }
        
        chunks = text_chunker.chunk_document(document)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Step 4: Store in vector database (specific collection)
        if chunks:
            chunk_texts = [chunk.content for chunk in chunks]
            chunk_metadatas = [
                {
                    "source_document": text_data.title,
                    "chunk_id": chunk.chunk_id,
                    "chunk_type": chunk.metadata.get('chunk_type', 'unknown'),
                    "chunk_size": len(chunk.content),
                    "language": detected_language,
                    "language_confidence": language_confidence,
                    "collection": text_data.collection
                }
                for chunk in chunks
            ]
            
            # Use collection-specific storage
            chunk_ids = vector_store.add_texts_to_collection(
                collection_name=text_data.collection,
                texts=chunk_texts,
                metadatas=chunk_metadatas
            )
            
            logger.info(f"Stored {len(chunk_ids)} chunks in collection '{text_data.collection}'")
        
        # Generate document ID
        document_id = f"doc_{hash(text_data.text)}"
        
        return ProcessingResponse(
            success=True,
            message=f"Text '{text_data.title}' processed and stored successfully in collection '{text_data.collection}'",
            document_id=document_id,
            chunks_created=len(chunks),
            processing_stats={
                "original_length": processing_stats.original_length,
                "processed_length": processing_stats.processed_length,
                "lines_removed": processing_stats.lines_removed,
                "processing_time": processing_stats.processing_time,
                "detected_language": detected_language,
                "language_confidence": language_confidence,
                "collection": text_data.collection
            }
        )
    
    except Exception as e:
        logger.error(f"Error processing text upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search", response_model=SearchResponse)
async def search_documents(search_request: SearchRequest):
    """Search for similar text chunks"""
    try:
        logger.info(f"Searching for: '{search_request.query}' (top {search_request.top_k})")
        
        # Search in vector store
        results = vector_store.search(
            query=search_request.query,
            n_results=search_request.top_k
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    "content": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else None,
                    "id": results['ids'][0][i] if results['ids'] else None
                })
        
        return SearchResponse(
            success=True,
            results=formatted_results,
            total_found=len(formatted_results)
        )
    
    except Exception as e:
        logger.error(f"Error searching documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def list_documents():
    """List information about stored documents"""
    try:
        collection_info = vector_store.get_collection_info()
        
        return {
            "success": True,
            "collection_info": collection_info,
            "message": f"Found {collection_info.get('count', 0)} chunks in the database"
        }
    
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chunks")
async def list_chunks():
    """List all chunks with their content for inspection"""
    try:
        logger.info("Retrieving all chunks for inspection")
        
        # Get collection info first
        collection_info = vector_store.get_collection_info()
        
        if collection_info['count'] == 0:
            return {
                "success": True,
                "chunks": [],
                "total": 0,
                "message": "No chunks found in the database"
            }
        
        # Get all documents from the collection
        results = vector_store.collection.get()
        
        chunks = []
        for i, doc in enumerate(results['documents']):
            chunk_data = {
                "id": results['ids'][i],
                "content": doc,
                "content_length": len(doc),
                "metadata": results['metadatas'][i] if results['metadatas'] else {},
            }
            
            # Add content preview for long chunks
            if len(doc) > 100:
                chunk_data["content_preview"] = doc[:100] + "..."
            else:
                chunk_data["content_preview"] = doc
            
            chunks.append(chunk_data)
        
        # Sort chunks by metadata if available
        try:
            chunks.sort(key=lambda x: x['metadata'].get('source_document', '') + str(x['metadata'].get('chunk_id', '')))
        except:
            pass  # If sorting fails, keep original order
        
        return {
            "success": True,
            "chunks": chunks,
            "total": len(chunks),
            "collection_info": collection_info,
            "message": f"Retrieved {len(chunks)} chunks successfully"
        }
    
    except Exception as e:
        logger.error(f"Error listing chunks: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat_with_documents(chat_request: ChatRequest):
    """
    Main RAG chat endpoint - ask questions about your documents!
    """
    try:
        logger.info(f"Chat request: '{chat_request.message[:100]}...'")
        
        # Convert chat history to ChatMessage objects
        chat_history = []
        for msg in chat_request.chat_history:
            chat_history.append(ChatMessage(
                role=msg.get('role', 'user'),
                content=msg.get('content', '')
            ))
        
        # Generate RAG response with collection support
        rag_response = rag_chatbot.chat(
            user_message=chat_request.message,
            chat_history=chat_history,
            max_chunks=chat_request.max_chunks,
            include_sources=chat_request.include_sources,
            collections=chat_request.collections  # Pass collection filter
        )
        
        # Format sources for API response
        sources = []
        if chat_request.include_sources:
            for chunk in rag_response.sources:
                sources.append({
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "similarity_score": chunk.similarity_score,
                    "chunk_id": chunk.chunk_id
                })
        
        return ChatResponse(
            success=True,
            answer=rag_response.answer,
            sources=sources,
            confidence_score=rag_response.confidence_score,
            total_chunks_retrieved=rag_response.total_chunks_retrieved,
            context_length=len(rag_response.context_used)
        )
    
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chat/stats")
async def get_chat_statistics():
    """Get chatbot statistics and configuration"""
    try:
        stats = rag_chatbot.get_chat_statistics()
        return {
            "success": True,
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"Error getting chat stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/debug")
async def debug_search(search_request: SearchRequest):
    """Debug search to see all similarity scores"""
    try:
        logger.info(f"Debug search for: '{search_request.query}'")
        
        # Get raw search results with all scores
        results = vector_store.search(
            query=search_request.query,
            n_results=search_request.top_k
        )
        
        debug_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                distance = results['distances'][0][i] if results['distances'] else 1.0
                similarity = max(0.0, 1.0 - distance)  # Convert distance to similarity
                
                debug_results.append({
                    "content": doc,
                    "similarity_score": similarity,
                    "distance": distance,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "passes_threshold": similarity >= config.SIMILARITY_THRESHOLD,
                    "id": results['ids'][0][i] if results['ids'] else None
                })
        
        return {
            "success": True,
            "query": search_request.query,
            "similarity_threshold": config.SIMILARITY_THRESHOLD,
            "results": debug_results,
            "total_found": len(debug_results)
        }
        
    except Exception as e:
        logger.error(f"Error in debug search: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/test")
async def test_chat_models():
    """Test which OpenAI models are available"""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=config.OPENAI_API_KEY)
        
        test_models = ["gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o", "gpt-4"]
        available_models = []
        
        for model in test_models:
            try:
                # Simple test request
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "Hi"}],
                    max_tokens=5
                )
                available_models.append({
                    "model": model,
                    "status": "available",
                    "test_response": response.choices[0].message.content
                })
                logger.info(f"Model {model} is available")
                
            except Exception as e:
                available_models.append({
                    "model": model,
                    "status": "unavailable",
                    "error": str(e)
                })
                logger.warning(f"Model {model} unavailable: {str(e)}")
        
        return {
            "success": True,
            "available_models": available_models,
            "current_model": config.LLM_MODEL
        }
        
    except Exception as e:
        logger.error(f"Error testing models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/clear")
async def clear_documents():
    """Clear all documents from the vector store"""
    try:
        logger.warning("Clearing all documents from vector store")
        
        # Reset the collection properly
        success = vector_store.reset_collection()
        
        if success:
            # Reinitialize chatbot with reset vector store
            global rag_chatbot
            rag_chatbot = RAGChatbot(vector_store)
            
            return {
                "success": True,
                "message": "All documents cleared from the database"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to clear database")
    
    except Exception as e:
        logger.error(f"Error clearing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Collection Management Endpoints
@app.get("/collections", response_model=CollectionsResponse)
async def list_collections():
    """List all available collections"""
    try:
        collections_info = vector_store.list_collections()
        
        collection_objects = []
        for collection in collections_info:
            collection_objects.append(CollectionInfo(
                name=collection["name"],
                count=collection["count"],
                metadata=collection["metadata"],
                description=collection["metadata"].get("description", "")
            ))
        
        return CollectionsResponse(
            success=True,
            collections=collection_objects,
            total_collections=len(collection_objects)
        )
        
    except Exception as e:
        logger.error(f"Error listing collections: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/multi", response_model=SearchResponse)
async def search_multiple_collections(search_request: MultiSearchRequest):
    """Search across multiple collections"""
    try:
        logger.info(f"Multi-collection search: '{search_request.query}' in collections: {search_request.collections}")
        
        # Use cross-collection search
        results = vector_store.search_across_collections(
            query=search_request.query,
            collection_names=search_request.collections,
            n_results=search_request.top_k
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    "content": doc,
                    "metadata": results['metadatas'][0][i],
                    "similarity_score": 1 - results['distances'][0][i],  # Convert distance to similarity
                    "document_id": results['ids'][0][i],
                    "collection": results['metadatas'][0][i].get('source_collection', 'unknown')
                })
        
        return SearchResponse(
            success=True,
            results=formatted_results,
            total_found=len(formatted_results)
        )
        
    except Exception as e:
        logger.error(f"Error in multi-collection search: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/language/detect", response_model=LanguageDetectionResponse)
async def detect_text_language(text_data: dict):
    """Detect the language of provided text"""
    try:
        text = text_data.get("text", "")
        if not text.strip():
            raise HTTPException(status_code=400, detail="Text is required")
        
        detected_language, confidence = detect_language(text)
        
        supported_languages = [
            "english", "hindi", "gujarati", "marathi", "bengali", 
            "tamil", "telugu", "kannada", "malayalam", "punjabi",
            "odia", "assamese", "unknown"
        ]
        
        return LanguageDetectionResponse(
            detected_language=detected_language,
            confidence=confidence,
            supported_languages=supported_languages
        )
        
    except Exception as e:
        logger.error(f"Error detecting language: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    
    # Validate configuration
    config_validation = config.validate_config()
    if not config_validation["valid"]:
        logger.warning(f"Configuration issues: {config_validation['issues']}")
    
    logger.info("Starting RAG Chatbot API server...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
