"""
Simple vector store using ChromaDB for document storage and retrieval.
Provides semantic search capabilities with metadata filtering.
"""
import chromadb
from chromadb.config import Settings
import uuid
import os
from typing import List, Dict, Any, Optional
import logging

from config import VECTOR_STORE_PATH, COLLECTIONS, DEFAULT_COLLECTION

logger = logging.getLogger(__name__)

class SimpleVectorStore:
    """
    Simple vector store using ChromaDB for semantic search.
    Handles document storage, embedding generation, and similarity search.
    """
    
    def __init__(self, persist_directory: Optional[str] = None, collection_name: Optional[str] = None):
        """
        Initialize ChromaDB vector store.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection to use
        """
        self.persist_directory = persist_directory or VECTOR_STORE_PATH
        self.collection_name = collection_name or DEFAULT_COLLECTION
        self.client = None
        self.collection = None
        
        # Ensure directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self._setup_client()
    
    def _setup_client(self):
        """Setup ChromaDB client and collection."""
        try:
            logger.info(f"Setting up ChromaDB at: {self.persist_directory}")
            
            # Create persistent client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,  # Disable telemetry for privacy
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "description": "RAG chatbot document collection",
                    "created_by": "rag_chatbot_v1.0"
                }
            )
            
            logger.info(f"ChromaDB setup completed. Collection: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Error setting up ChromaDB: {str(e)}")
            raise RuntimeError(f"Failed to setup ChromaDB: {str(e)}")
    
    def add_texts(self, 
                  texts: List[str], 
                  metadatas: Optional[List[Dict]] = None, 
                  ids: Optional[List[str]] = None) -> List[str]:
        """
        Add texts to the vector store.
        
        Args:
            texts: List of text strings to add
            metadatas: Optional list of metadata dictionaries
            ids: Optional list of unique IDs for the texts
            
        Returns:
            List of IDs for the added texts
            
        Raises:
            RuntimeError: If adding texts fails
        """
        try:
            if not texts:
                logger.warning("No texts provided to add")
                return []
            
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in texts]
            
            # Generate default metadata if not provided
            if metadatas is None:
                metadatas = [
                    {
                        "text_length": len(text),
                        "source": "text_upload"
                    } 
                    for text in texts
                ]
            
            # Ensure we have the same number of texts, metadatas, and ids
            if len(texts) != len(metadatas) or len(texts) != len(ids):
                raise ValueError("Texts, metadatas, and ids must have the same length")
            
            logger.info(f"Adding {len(texts)} texts to vector store")
            
            # Add to collection (ChromaDB will generate embeddings automatically)
            self.collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Successfully added {len(texts)} texts with IDs: {ids[:3]}{'...' if len(ids) > 3 else ''}")
            return ids
            
        except Exception as e:
            logger.error(f"Error adding texts to vector store: {str(e)}")
            raise RuntimeError(f"Failed to add texts: {str(e)}")
    
    def search(self, 
               query: str, 
               n_results: int = 5, 
               where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Search for similar texts using semantic similarity.
        
        Args:
            query: Search query string
            n_results: Number of results to return
            where: Optional metadata filter conditions
            
        Returns:
            Dictionary containing search results with documents, metadatas, distances, and ids
            
        Raises:
            RuntimeError: If search fails
        """
        try:
            if not query.strip():
                logger.warning("Empty query provided")
                return {
                    "documents": [[]],
                    "metadatas": [[]],
                    "distances": [[]],
                    "ids": [[]]
                }
            
            logger.info(f"Searching for: '{query[:50]}...' (top {n_results} results)")
            
            # Perform similarity search
            search_kwargs = {
                "query_texts": [query],
                "n_results": min(n_results, self.collection.count())  # Don't request more than available
            }
            
            # Add metadata filter if provided
            if where:
                search_kwargs["where"] = where
            
            results = self.collection.query(**search_kwargs)
            
            num_results = len(results['documents'][0]) if results['documents'] else 0
            logger.info(f"Found {num_results} results")
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {str(e)}")
            raise RuntimeError(f"Search failed: {str(e)}")
    
    def get_by_ids(self, ids: List[str]) -> Dict[str, Any]:
        """
        Get documents by their IDs.
        
        Args:
            ids: List of document IDs to retrieve
            
        Returns:
            Dictionary containing the requested documents
        """
        try:
            logger.info(f"Retrieving {len(ids)} documents by ID")
            
            results = self.collection.get(ids=ids)
            
            logger.info(f"Retrieved {len(results.get('documents', []))} documents")
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving documents by ID: {str(e)}")
            raise RuntimeError(f"Failed to retrieve documents: {str(e)}")
    
    def delete_by_ids(self, ids: List[str]) -> bool:
        """
        Delete documents by their IDs.
        
        Args:
            ids: List of document IDs to delete
            
        Returns:
            True if deletion was successful
        """
        try:
            logger.info(f"Deleting {len(ids)} documents")
            
            self.collection.delete(ids=ids)
            
            logger.info(f"Successfully deleted {len(ids)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting documents: {str(e)}")
            raise RuntimeError(f"Failed to delete documents: {str(e)}")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.
        
        Returns:
            Dictionary containing collection information
        """
        try:
            count = self.collection.count()
            metadata = self.collection.metadata
            
            return {
                "name": self.collection.name,
                "count": count,
                "metadata": metadata,
                "persist_directory": self.persist_directory
            }
            
        except Exception as e:
            logger.error(f"Error getting collection info: {str(e)}")
            return {
                "error": str(e),
                "name": self.collection_name,
                "count": 0
            }
    
    def reset_collection(self) -> bool:
        """
        Reset (clear) the entire collection.
        
        Returns:
            True if reset was successful
        """
        try:
            logger.warning(f"Resetting collection: {self.collection_name}")
            
            # Try to delete the collection
            try:
                self.client.delete_collection(name=self.collection_name)
                logger.info(f"Deleted existing collection: {self.collection_name}")
            except Exception as e:
                logger.warning(f"Could not delete collection (may not exist): {e}")
            
            # Recreate the collection
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={
                    "description": "RAG chatbot document collection",
                    "created_by": "rag_chatbot_v1.0"
                }
            )
            
            logger.info("Collection reset successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting collection: {str(e)}")
            return False
    
    def get_or_create_collection(self, collection_name: str) -> Any:
        """
        Get or create a specific collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            ChromaDB collection object
        """
        try:
            collection_config = COLLECTIONS.get(collection_name, {
                "name": collection_name,
                "description": f"Collection: {collection_name}",
                "metadata": {"type": "custom", "category": "general"}
            })
            
            collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "description": collection_config.get("description", f"Collection: {collection_name}"),
                    "created_by": "rag_chatbot_v1.0",
                    **collection_config.get("metadata", {})
                }
            )
            
            logger.info(f"Collection '{collection_name}' ready")
            return collection
            
        except Exception as e:
            logger.error(f"Error getting/creating collection '{collection_name}': {str(e)}")
            raise RuntimeError(f"Failed to get/create collection: {str(e)}")
    
    def add_texts_to_collection(self, 
                               collection_name: str,
                               texts: List[str], 
                               metadatas: Optional[List[Dict]] = None, 
                               ids: Optional[List[str]] = None) -> List[str]:
        """
        Add texts to a specific collection.
        
        Args:
            collection_name: Name of the target collection
            texts: List of text strings to add
            metadatas: Optional list of metadata dictionaries
            ids: Optional list of unique IDs for the texts
            
        Returns:
            List of IDs for the added texts
        """
        try:
            # Get the target collection
            target_collection = self.get_or_create_collection(collection_name)
            
            if not texts:
                logger.warning("No texts provided to add")
                return []
            
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in texts]
            
            # Generate default metadata if not provided
            if metadatas is None:
                metadatas = [
                    {
                        "text_length": len(text),
                        "source": "text_upload",
                        "collection": collection_name
                    } 
                    for text in texts
                ]
            else:
                # Add collection info to existing metadata
                for metadata in metadatas:
                    metadata["collection"] = collection_name
            
            # Ensure we have the same number of texts, metadatas, and ids
            if len(texts) != len(metadatas) or len(texts) != len(ids):
                raise ValueError("Texts, metadatas, and ids must have the same length")
            
            logger.info(f"Adding {len(texts)} texts to collection '{collection_name}'")
            
            # Add to collection (ChromaDB will generate embeddings automatically)
            target_collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Successfully added {len(texts)} texts to '{collection_name}' with IDs: {ids[:3]}{'...' if len(ids) > 3 else ''}")
            return ids
            
        except Exception as e:
            logger.error(f"Error adding texts to collection '{collection_name}': {str(e)}")
            raise RuntimeError(f"Failed to add texts to collection: {str(e)}")
    
    def search_across_collections(self, 
                                 query: str, 
                                 collection_names: List[str] = None,
                                 n_results: int = 5, 
                                 where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Search across multiple collections and combine results.
        
        Args:
            query: Search query string
            collection_names: List of collection names to search (if None, searches all)
            n_results: Total number of results to return
            where: Optional metadata filter conditions
            
        Returns:
            Combined search results from all collections
        """
        try:
            if collection_names is None:
                collection_names = list(COLLECTIONS.keys())
            
            logger.info(f"Searching across collections: {collection_names}")
            
            all_results = {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "ids": [[]]
            }
            
            results_per_collection = max(1, n_results // len(collection_names))
            
            for collection_name in collection_names:
                try:
                    collection = self.get_or_create_collection(collection_name)
                    
                    # Skip empty collections
                    if collection.count() == 0:
                        logger.info(f"Skipping empty collection: {collection_name}")
                        continue
                    
                    search_kwargs = {
                        "query_texts": [query],
                        "n_results": min(results_per_collection, collection.count())
                    }
                    
                    if where:
                        search_kwargs["where"] = where
                    
                    results = collection.query(**search_kwargs)
                    
                    if results['documents'] and results['documents'][0]:
                        # Add collection info to metadata
                        for metadata in results['metadatas'][0]:
                            metadata['source_collection'] = collection_name
                        
                        # Combine results
                        all_results["documents"][0].extend(results["documents"][0])
                        all_results["metadatas"][0].extend(results["metadatas"][0])
                        all_results["distances"][0].extend(results["distances"][0])
                        all_results["ids"][0].extend(results["ids"][0])
                        
                        logger.info(f"Found {len(results['documents'][0])} results in '{collection_name}'")
                
                except Exception as e:
                    logger.warning(f"Error searching collection '{collection_name}': {str(e)}")
                    continue
            
            # Sort combined results by distance (lower is better)
            if all_results["distances"][0]:
                combined = list(zip(
                    all_results["documents"][0],
                    all_results["metadatas"][0], 
                    all_results["distances"][0],
                    all_results["ids"][0]
                ))
                combined.sort(key=lambda x: x[2])  # Sort by distance
                
                # Take top n_results
                combined = combined[:n_results]
                
                # Unpack back to separate lists
                if combined:
                    docs, metas, dists, ids = zip(*combined)
                    all_results = {
                        "documents": [list(docs)],
                        "metadatas": [list(metas)],
                        "distances": [list(dists)],
                        "ids": [list(ids)]
                    }
            
            total_results = len(all_results["documents"][0])
            logger.info(f"Combined search returned {total_results} total results")
            
            return all_results
            
        except Exception as e:
            logger.error(f"Error in cross-collection search: {str(e)}")
            raise RuntimeError(f"Cross-collection search failed: {str(e)}")
    
    def list_collections(self) -> List[Dict[str, Any]]:
        """
        List all available collections.
        
        Returns:
            List of collection information dictionaries
        """
        try:
            collections_info = []
            
            # Get all collections from ChromaDB
            all_collections = self.client.list_collections()
            
            for collection in all_collections:
                try:
                    count = collection.count()
                    collections_info.append({
                        "name": collection.name,
                        "count": count,
                        "metadata": collection.metadata or {}
                    })
                except Exception as e:
                    logger.warning(f"Error getting info for collection '{collection.name}': {str(e)}")
                    collections_info.append({
                        "name": collection.name,
                        "count": 0,
                        "metadata": {},
                        "error": str(e)
                    })
            
            logger.info(f"Found {len(collections_info)} collections")
            return collections_info
            
        except Exception as e:
            logger.error(f"Error listing collections: {str(e)}")
            return []
