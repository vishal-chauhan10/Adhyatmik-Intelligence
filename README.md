# 🕉️ Adhyatmik Intelligence (Spiritual Intelligence)

A sophisticated multilingual RAG (Retrieval-Augmented Generation) chatbot designed for spiritual texts and teachings, supporting English, Hindi, and Gujarati languages.

## ✨ Key Features

- **🌍 Multilingual Support**: Process spiritual texts in English, Hindi, and Gujarati
- **🔍 Cross-Language Search**: Ask questions in any language, get relevant answers
- **📚 Multi-Collection Architecture**: Separate collections for spiritual books, glossary, and documents
- **🧠 Semantic Understanding**: Advanced embedding-based similarity search
- **🎯 Spiritual Context**: Optimized for spiritual teachings and religious texts
- **🔄 Language Detection**: Automatic language identification and processing
- **⚡ FastAPI Backend**: High-performance REST API with comprehensive endpoints
- **🔒 Secure Configuration**: Environment-based configuration with secret protection

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API Key

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/vishal-chauhan10/Adhyatmik-Intelligence.git
cd Adhyatmik-Intelligence
```

2. **Set up the backend**
```bash
cd backend
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
# Copy the environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=your_actual_api_key_here
```

5. **Run the server**
```bash
python main.py
```

The API will be available at `http://localhost:8000`

## 📖 Usage Examples

### Upload Spiritual Text (Gujarati Example)
```bash
curl -X 'POST' 'http://localhost:8000/upload/text' \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "પ્રબોધ સ્વામી કેનેડામાં વિચરણમાં હતા અને સાઉથ સાઈડમાં વિચરણ કરી રહ્યા હતા...",
    "title": "પ્રબોધ સ્વામી અને ચાર પગથિયાંનો પ્રસંગ",
    "collection": "spiritual_books"
  }'
```

### Ask Questions (Cross-Language)
```bash
curl -X 'POST' 'http://localhost:8000/chat' \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Where was Prabodh Swamiji doing vichran?",
    "max_chunks": 5,
    "include_sources": true
  }'
```

## 🛠️ Technology Stack

- **Backend Framework**: FastAPI
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence Transformers (Multilingual MiniLM-L12-v2)
- **Language Model**: OpenAI GPT-4o-mini
- **Language Detection**: langdetect
- **Text Processing**: Custom multilingual processors

## 🌟 Spiritual Collections

- **📖 Spiritual Books**: Sacred texts, teachings, and stories
- **📝 Glossary**: Spiritual terms and definitions  
- **📄 Documents**: General spiritual documents

## 🔧 API Endpoints

### Core Endpoints
- `GET /` - Health check
- `GET /health` - Detailed health status
- `POST /upload/text` - Upload spiritual texts
- `POST /chat` - Ask questions about uploaded content

### Collection Management
- `GET /collections` - List all collections
- `POST /search/multi` - Search across collections
- `GET /chunks` - Inspect stored chunks

### Utilities
- `POST /language/detect` - Detect text language
- `DELETE /documents/clear` - Clear all documents

## 📚 Supported Languages

- **English**: Full support for spiritual texts and queries
- **Hindi**: देवनागरी script support with semantic understanding
- **Gujarati**: ગુજરાતી script support with cross-language search

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

Built with devotion for spiritual seekers worldwide.

---

*"આધ્યાત્મિક બુદ્ધિ - જ્ઞાન અને ભક્તિનું સંગમ"*  
*"Spiritual Intelligence - The Union of Knowledge and Devotion"*  
*"आध्यात्मिक बुद्धि - ज्ञान और भक्ति का संगम"*