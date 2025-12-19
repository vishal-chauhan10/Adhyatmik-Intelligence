# RAG Chatbot Backend

A sophisticated Retrieval-Augmented Generation (RAG) chatbot backend built with Python, featuring advanced document processing, chunking strategies, and semantic search capabilities.

## 🚀 Features

### Document Processing

- **Multi-format Support**: PDF, DOCX, TXT, MD, and web content
- **Robust Text Processing**: Unicode normalization, cleaning, and metadata extraction
- **Batch Processing**: Efficient handling of multiple documents
- **Error Handling**: Comprehensive error handling and logging

### Advanced Chunking

- **Fixed-Size Chunking**: Configurable chunk size with intelligent overlap
- **Semantic Chunking**: Content-aware chunking preserving meaning
- **Sentence Boundary Respect**: Avoids breaking sentences mid-chunk
- **Metadata Preservation**: Rich metadata tracking for each chunk

### Embeddings & Retrieval

- **Sentence Transformers**: High-quality semantic embeddings
- **Vector Storage**: Efficient similarity search with ChromaDB
- **Hybrid Retrieval**: Multiple retrieval strategies
- **Quality Assessment**: Relevance scoring and filtering

## 📁 Project Structure

```
backend/
├── config.py                 # Centralized configuration
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
├── src/
│   ├── ingestion/           # Document loading and processing
│   │   ├── document_loader.py
│   │   └── text_processor.py
│   ├── chunking/            # Text chunking strategies
│   │   └── text_chunker.py
│   ├── embeddings/          # Embedding generation (to be implemented)
│   ├── retrieval/           # Vector storage and retrieval (to be implemented)
│   └── chatbot/             # Main RAG chatbot (to be implemented)
├── data/
│   └── documents/           # Document storage directory
└── tests/                   # Unit tests
```

## 🛠 Installation

1. **Clone the repository and navigate to backend:**

```bash
cd backend
```

2. **Create virtual environment:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

4. **Set up environment variables:**

```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

## ⚙️ Configuration

The system uses a centralized configuration approach. Key settings:

- **OPENAI_API_KEY**: Your OpenAI API key for LLM functionality
- **EMBEDDING_MODEL**: Sentence transformer model for embeddings
- **CHUNK_SIZE**: Maximum size of text chunks (default: 1000)
- **CHUNK_OVERLAP**: Overlap between chunks (default: 200)
- **SIMILARITY_TOP_K**: Number of similar chunks to retrieve (default: 5)

## 🔧 Usage

### Basic Document Processing

```python
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_processor import TextProcessor
from src.chunking.text_chunker import TextChunker

# Load documents
loader = DocumentLoader()
documents = loader.load_directory("./data/documents")

# Process text
processor = TextProcessor()
for doc in documents:
    processed = processor.process_text(doc['content'])
    doc['content'] = processed['text']

# Chunk documents
chunker = TextChunker(strategy='fixed_size')
all_chunks = chunker.chunk_multiple_documents(documents)

print(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
```

### Advanced Chunking Strategies

```python
# Fixed-size chunking with custom parameters
fixed_chunker = TextChunker(strategy='fixed_size')

# Semantic chunking for better context preservation
semantic_chunker = TextChunker(strategy='semantic')

# Get chunking statistics
stats = chunker.get_chunk_statistics(all_chunks)
print(f"Average chunk size: {stats['avg_chunk_size']:.0f} characters")
```

## 🧪 Testing

Run tests to ensure everything is working correctly:

```bash
python -m pytest tests/ -v
```

## 📊 Monitoring & Logging

The system includes comprehensive logging:

- Document processing statistics
- Chunking performance metrics
- Error tracking and debugging information
- Processing time measurements

## 🔮 Next Steps

The foundation is now complete! Next implementation phases:

1. **Embeddings Module**: Generate vector representations of chunks
2. **Vector Store**: Implement ChromaDB integration for similarity search
3. **Retrieval Engine**: Build hybrid retrieval with ranking
4. **RAG Chatbot**: Combine retrieval with LLM generation
5. **API Layer**: FastAPI endpoints for frontend integration

## 🤝 Contributing

1. Follow the established code structure and patterns
2. Add comprehensive docstrings and comments
3. Include error handling and logging
4. Write tests for new functionality
5. Update documentation as needed

## 📝 License

This project is part of a learning exercise in advanced RAG systems and NLP.
