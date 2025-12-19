#!/usr/bin/env python3
"""
Setup script for RAG Chatbot Backend
Handles virtual environment creation and dependency installation
"""
import os
import sys
import subprocess
import platform
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"   Command: {command}")
        print(f"   Error: {e.stderr}")
        return False

def main():
    """Main setup function"""
    print("🚀 RAG Chatbot Backend Setup")
    print("=" * 40)
    
    # Get current directory
    backend_dir = Path(__file__).parent
    os.chdir(backend_dir)
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro} detected")
    
    # Create virtual environment
    venv_path = backend_dir / "venv"
    if not venv_path.exists():
        if not run_command("python3 -m venv venv", "Creating virtual environment"):
            sys.exit(1)
    else:
        print("✅ Virtual environment already exists")
    
    # Determine activation command based on OS
    if platform.system() == "Windows":
        activate_cmd = "venv\\Scripts\\activate"
        pip_cmd = "venv\\Scripts\\pip"
        python_cmd = "venv\\Scripts\\python"
    else:
        activate_cmd = "source venv/bin/activate"
        pip_cmd = "venv/bin/pip"
        python_cmd = "venv/bin/python"
    
    # Upgrade pip in virtual environment
    if not run_command(f"{pip_cmd} install --upgrade pip setuptools wheel", "Upgrading pip and tools"):
        print("⚠️  Pip upgrade failed, continuing anyway...")
    
    # Install dependencies
    if not run_command(f"{pip_cmd} install -r requirements.txt", "Installing dependencies"):
        print("❌ Failed to install dependencies")
        print("\n💡 Try running manually:")
        print(f"   {activate_cmd}")
        print(f"   {pip_cmd} install -r requirements.txt")
        sys.exit(1)
    
    # Create .env file if it doesn't exist
    env_file = backend_dir / ".env"
    if not env_file.exists():
        env_example = backend_dir / ".env.example"
        if env_example.exists():
            import shutil
            shutil.copy(env_example, env_file)
            print("✅ Created .env file from template")
            print("⚠️  Please edit .env and add your OpenAI API key")
        else:
            # Create basic .env file
            with open(env_file, 'w') as f:
                f.write("OPENAI_API_KEY=your_openai_api_key_here\n")
            print("✅ Created basic .env file")
            print("⚠️  Please edit .env and add your OpenAI API key")
    else:
        print("✅ .env file already exists")
    
    # Create data directories
    data_dir = backend_dir / "data"
    vector_store_dir = data_dir / "vector_store"
    documents_dir = data_dir / "documents"
    
    for directory in [data_dir, vector_store_dir, documents_dir]:
        directory.mkdir(exist_ok=True)
    
    print("✅ Created data directories")
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print(f"1. Activate virtual environment: {activate_cmd}")
    print("2. Edit .env file and add your OpenAI API key")
    print(f"3. Start server: {python_cmd} main.py")
    print("4. Visit: http://localhost:8000")
    
    # Test import
    try:
        print("\n🧪 Testing imports...")
        test_result = subprocess.run([python_cmd, "-c", "import fastapi, chromadb, sentence_transformers; print('All imports successful')"], 
                                   capture_output=True, text=True, timeout=30)
        if test_result.returncode == 0:
            print("✅ All dependencies imported successfully")
        else:
            print("⚠️  Import test failed, but setup completed")
    except Exception as e:
        print(f"⚠️  Could not test imports: {e}")

if __name__ == "__main__":
    main()
