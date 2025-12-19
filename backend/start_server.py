"""
Server startup script with environment validation.
Use this to start the RAG chatbot server with proper checks.
"""
import os
import sys
import logging
from pathlib import Path

# Add current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from config import config

def validate_environment():
    """Validate environment setup before starting server"""
    print("🔍 Validating environment...")
    
    issues = []
    
    # Check if .env file exists
    env_file = current_dir / '.env'
    if not env_file.exists():
        issues.append("❌ .env file not found. Copy .env.example to .env and configure it.")
    
    # Validate configuration
    config_validation = config.validate_config()
    if not config_validation["valid"]:
        for issue in config_validation["issues"]:
            issues.append(f"❌ Config: {issue}")
    
    # Check data directories
    data_dir = current_dir / 'data'
    vector_store_dir = current_dir / 'data' / 'vector_store'
    
    if not data_dir.exists():
        print("📁 Creating data directory...")
        data_dir.mkdir(exist_ok=True)
    
    if not vector_store_dir.exists():
        print("📁 Creating vector store directory...")
        vector_store_dir.mkdir(exist_ok=True)
    
    # Check required packages
    try:
        import fastapi
        import uvicorn
        import chromadb
        import sentence_transformers
        print("✅ Required packages are installed")
    except ImportError as e:
        issues.append(f"❌ Missing package: {str(e)}")
    
    if issues:
        print("\n🚨 Environment Issues Found:")
        for issue in issues:
            print(f"   {issue}")
        print("\n💡 Fix these issues before starting the server.")
        return False
    
    print("✅ Environment validation passed!")
    return True

def start_server():
    """Start the FastAPI server"""
    print("🚀 Starting RAG Chatbot Server...")
    
    try:
        import uvicorn
        from main import app
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        print("📡 Server will be available at: http://localhost:8000")
        print("📚 API documentation at: http://localhost:8000/docs")
        print("🔍 Health check at: http://localhost:8000/health")
        print("\n⏹️  Press Ctrl+C to stop the server")
        
        # Start server
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    print("🤖 RAG Chatbot Server Startup")
    print("=" * 40)
    
    if validate_environment():
        start_server()
    else:
        sys.exit(1)
