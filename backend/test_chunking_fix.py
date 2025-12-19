#!/usr/bin/env python3
"""
Test script to demonstrate the chunking fix
"""
import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_chunking_fix():
    """Test the fixed chunking behavior"""
    print("🧪 Testing Chunking Fix")
    print("=" * 40)
    
    # Test 1: Short text (should create 1 chunk)
    print("\n📝 Test 1: Short text")
    short_text = "This is a sample text"
    print(f"Text: '{short_text}' ({len(short_text)} characters)")
    
    response = requests.post(f"{BASE_URL}/upload/text", json={
        "text": short_text,
        "title": "Short Text Test"
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Chunks created: {data['chunks_created']}")
        print(f"   Expected: 1 chunk (text < 1000 chars)")
        print(f"   Result: {'✅ CORRECT' if data['chunks_created'] == 1 else '❌ INCORRECT'}")
    else:
        print(f"❌ Upload failed: {response.status_code}")
        return
    
    # Test 2: Medium text (should create multiple chunks with proper overlap)
    print("\n📝 Test 2: Medium text")
    medium_text = "Artificial Intelligence (AI) is transforming the world. " * 50  # ~2750 characters
    print(f"Text length: {len(medium_text)} characters")
    print(f"Expected chunks: ~3 (with 1000 char chunks, 200 char overlap)")
    
    response = requests.post(f"{BASE_URL}/upload/text", json={
        "text": medium_text,
        "title": "Medium Text Test"
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Chunks created: {data['chunks_created']}")
        expected_chunks = (len(medium_text) // 800) + 1  # Rough estimate with overlap
        print(f"   Expected: ~{expected_chunks} chunks")
        print(f"   Result: {'✅ REASONABLE' if 2 <= data['chunks_created'] <= 5 else '❌ UNEXPECTED'}")
    else:
        print(f"❌ Upload failed: {response.status_code}")
        return
    
    # View all chunks
    print("\n🔍 Inspecting all chunks...")
    response = requests.get(f"{BASE_URL}/chunks")
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Total chunks in database: {data['total']}")
        
        print("\n📋 Chunk Details:")
        for i, chunk in enumerate(data['chunks'][:5]):  # Show first 5 chunks
            print(f"   Chunk {i+1}:")
            print(f"     ID: {chunk['id']}")
            print(f"     Length: {chunk['content_length']} chars")
            print(f"     Source: {chunk['metadata'].get('source_document', 'Unknown')}")
            print(f"     Preview: {chunk['content_preview']}")
            print()
        
        if len(data['chunks']) > 5:
            print(f"   ... and {len(data['chunks']) - 5} more chunks")
    else:
        print(f"❌ Failed to retrieve chunks: {response.status_code}")

def clear_database():
    """Clear the database for clean testing"""
    print("🧹 Clearing database...")
    response = requests.delete(f"{BASE_URL}/documents/clear")
    if response.status_code == 200:
        print("✅ Database cleared")
    else:
        print(f"⚠️  Clear failed: {response.status_code}")

def main():
    """Run the chunking tests"""
    print("🚀 Chunking Fix Test Suite")
    print("Make sure your server is running at http://localhost:8000")
    print()
    
    # Wait for server
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code != 200:
            print("❌ Server not responding properly")
            return
    except:
        print("❌ Server not reachable. Make sure it's running!")
        return
    
    print("✅ Server is running")
    
    # Clear database first
    clear_database()
    
    # Run tests
    test_chunking_fix()
    
    print("\n" + "=" * 40)
    print("🎯 Test completed!")
    print("\n💡 Key improvements:")
    print("   - Short texts now create 1 chunk instead of many")
    print("   - Proper chunk advancement with overlap")
    print("   - New /chunks endpoint to inspect results")

if __name__ == "__main__":
    main()
