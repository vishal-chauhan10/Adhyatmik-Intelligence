"""
Simple test script to verify the RAG chatbot server functionality.
Run this after starting the server to test basic operations.
"""
import requests
import json
import time

# Server configuration
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test server health check"""
    print("🔍 Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed: {data['status']}")
            print(f"   Components: {data.get('components', {})}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {str(e)}")
        return False

def test_text_upload():
    """Test text upload functionality"""
    print("\n📤 Testing text upload...")
    
    sample_text = """
    Artificial Intelligence (AI) is a branch of computer science that aims to create 
    intelligent machines that work and react like humans. Some of the activities 
    computers with artificial intelligence are designed for include:
    
    - Speech recognition
    - Learning
    - Planning
    - Problem solving
    
    AI research has been highly successful in developing effective techniques for 
    solving a wide range of problems, from game playing to medical diagnosis.
    """
    
    payload = {
        "text": sample_text,
        "title": "AI Introduction"
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/upload/text",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Text upload successful!")
            print(f"   Document ID: {data['document_id']}")
            print(f"   Chunks created: {data['chunks_created']}")
            print(f"   Processing stats: {data.get('processing_stats', {})}")
            return True
        else:
            print(f"❌ Text upload failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Text upload error: {str(e)}")
        return False

def test_search():
    """Test search functionality"""
    print("\n🔍 Testing search...")
    
    search_payload = {
        "query": "What is artificial intelligence?",
        "top_k": 3
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/search",
            json=search_payload,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Search successful!")
            print(f"   Results found: {data['total_found']}")
            
            for i, result in enumerate(data['results'][:2]):  # Show first 2 results
                print(f"\n   Result {i+1}:")
                print(f"   Content: {result['content'][:100]}...")
                print(f"   Distance: {result.get('distance', 'N/A')}")
                print(f"   Metadata: {result.get('metadata', {})}")
            
            return True
        else:
            print(f"❌ Search failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Search error: {str(e)}")
        return False

def test_list_documents():
    """Test document listing"""
    print("\n📋 Testing document listing...")
    
    try:
        response = requests.get(f"{BASE_URL}/documents")
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Document listing successful!")
            print(f"   Collection info: {data.get('collection_info', {})}")
            return True
        else:
            print(f"❌ Document listing failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Document listing error: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting RAG Chatbot Server Tests")
    print("=" * 50)
    
    # Wait a moment for server to be ready
    print("⏳ Waiting for server to be ready...")
    time.sleep(2)
    
    # Run tests
    tests = [
        test_health_check,
        test_text_upload,
        test_search,
        test_list_documents
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        time.sleep(1)  # Small delay between tests
    
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your RAG chatbot server is working correctly.")
    else:
        print("⚠️  Some tests failed. Check the server logs for details.")

if __name__ == "__main__":
    main()
