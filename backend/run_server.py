#!/usr/bin/env python3
"""
Simple server runner that works without reload issues
"""
import os
import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def main():
    """Start the server"""
    try:
        # Import after path setup
        import uvicorn
        from main import app
        from config import config
        
        print("🤖 RAG Chatbot Server")
        print("=" * 30)
        
        # Validate configuration
        config_validation = config.validate_config()
        if not config_validation["valid"]:
            print("⚠️  Configuration issues:")
            for issue in config_validation["issues"]:
                print(f"   - {issue}")
            print()
        
        print("🚀 Starting server...")
        print("📡 Server URL: http://localhost:8000")
        print("📚 API Docs: http://localhost:8000/docs")
        print("🔍 Health: http://localhost:8000/health")
        print("\n⏹️  Press Ctrl+C to stop")
        print("-" * 30)
        
        # Start server without reload to avoid import string issues
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            log_level="info",
            access_log=True
        )
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure to install dependencies first:")
        print("   python3 setup.py")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
