#!/usr/bin/env python3
"""
Comprehensive test script for RAG chat functionality.
Tests the complete flow: upload → store → chat → retrieve answers.
"""
import requests
import json
import time
from typing import Dict, Any

BASE_URL = "http://localhost:8000"

def test_server_health():
    """Test if server is running and healthy"""
    print("🔍 Testing server health...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Server healthy: {data['status']}")
            return True
        else:
            print(f"❌ Server unhealthy: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Server not reachable: {e}")
        return False

def clear_database():
    """Clear existing data for clean testing"""
    print("\n🧹 Clearing database...")
    try:
        response = requests.delete(f"{BASE_URL}/documents/clear")
        if response.status_code == 200:
            print("✅ Database cleared successfully")
            return True
        else:
            print(f"⚠️ Clear failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Clear error: {e}")
        return False

def upload_sample_documents():
    """Upload sample documents for testing"""
    print("\n📤 Uploading sample documents...")
    
    documents = [
        {
            "text": """
            Artificial Intelligence (AI) is a branch of computer science that aims to create 
            intelligent machines that work and react like humans. AI research has been highly 
            successful in developing effective techniques for solving a wide range of problems, 
            from game playing to medical diagnosis. Machine learning is a subset of AI that 
            enables computers to learn without being explicitly programmed.
            """,
            "title": "AI Overview"
        },
        {
            "text": """
            Machine Learning (ML) is a method of data analysis that automates analytical model 
            building. It is a branch of artificial intelligence based on the idea that systems 
            can learn from data, identify patterns and make decisions with minimal human intervention. 
            Deep learning is a subset of machine learning that uses neural networks with multiple 
            layers to model and understand complex patterns in data.
            """,
            "title": "Machine Learning Basics"
        },
        {
            "text": """
            Python is a high-level, interpreted programming language with dynamic semantics. 
            Its high-level built-in data structures, combined with dynamic typing and dynamic 
            binding, make it very attractive for Rapid Application Development, as well as for 
            use as a scripting or glue language to connect existing components together. 
            Python is widely used in data science, web development, and artificial intelligence.
            """,
            "title": "Python Programming"
        }
    ]
    
    uploaded_count = 0
    for doc in documents:
        try:
            response = requests.post(
                f"{BASE_URL}/upload/text",
                json=doc,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Uploaded '{doc['title']}': {data['chunks_created']} chunks")
                uploaded_count += 1
            else:
                print(f"❌ Failed to upload '{doc['title']}': {response.status_code}")
                
        except Exception as e:
            print(f"❌ Upload error for '{doc['title']}': {e}")
    
    print(f"📊 Successfully uploaded {uploaded_count}/{len(documents)} documents")
    return uploaded_count > 0

def test_chat_functionality():
    """Test the RAG chat functionality with various questions"""
    print("\n💬 Testing RAG Chat Functionality")
    print("=" * 50)
    
    test_questions = [
        {
            "question": "What is artificial intelligence?",
            "expected_topics": ["AI", "artificial intelligence", "computer science", "intelligent machines"]
        },
        {
            "question": "How does machine learning work?",
            "expected_topics": ["machine learning", "data analysis", "patterns", "learn from data"]
        },
        {
            "question": "What is Python used for?",
            "expected_topics": ["Python", "programming", "data science", "web development"]
        },
        {
            "question": "What is the relationship between AI and ML?",
            "expected_topics": ["AI", "machine learning", "subset", "artificial intelligence"]
        },
        {
            "question": "Tell me about deep learning",
            "expected_topics": ["deep learning", "neural networks", "machine learning", "patterns"]
        }
    ]
    
    successful_chats = 0
    
    for i, test in enumerate(test_questions, 1):
        print(f"\n🤖 Question {i}: {test['question']}")
        
        try:
            # Send chat request
            chat_request = {
                "message": test['question'],
                "max_chunks": 5,
                "include_sources": True
            }
            
            response = requests.post(
                f"{BASE_URL}/chat",
                json=chat_request,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                
                print(f"✅ Response generated successfully")
                print(f"📝 Answer: {data['answer'][:200]}...")
                print(f"📊 Confidence: {data['confidence_score']:.2f}")
                print(f"📚 Sources used: {data['total_chunks_retrieved']}")
                print(f"📏 Context length: {data['context_length']} chars")
                
                # Check if response contains expected topics
                answer_lower = data['answer'].lower()
                found_topics = [topic for topic in test['expected_topics'] 
                              if topic.lower() in answer_lower]
                
                if found_topics:
                    print(f"🎯 Found expected topics: {found_topics}")
                    successful_chats += 1
                else:
                    print(f"⚠️ Expected topics not found: {test['expected_topics']}")
                
                # Show sources
                if data.get('sources'):
                    print(f"📖 Sources:")
                    for j, source in enumerate(data['sources'][:2]):  # Show first 2 sources
                        source_title = source['metadata'].get('source_document', 'Unknown')
                        similarity = source['similarity_score']
                        print(f"   {j+1}. {source_title} (similarity: {similarity:.2f})")
                
            else:
                print(f"❌ Chat failed: {response.status_code}")
                print(f"   Response: {response.text}")
                
        except Exception as e:
            print(f"❌ Chat error: {e}")
        
        # Small delay between requests
        time.sleep(1)
    
    print(f"\n📊 Chat Test Results: {successful_chats}/{len(test_questions)} successful")
    return successful_chats

def test_chat_statistics():
    """Test chat statistics endpoint"""
    print("\n📈 Testing chat statistics...")
    
    try:
        response = requests.get(f"{BASE_URL}/chat/stats")
        
        if response.status_code == 200:
            data = response.json()
            stats = data['statistics']
            
            print("✅ Chat statistics retrieved:")
            print(f"   Model: {stats['model']}")
            print(f"   Documents in store: {stats['documents_in_store']}")
            print(f"   Max chunks per query: {stats['max_chunks']}")
            print(f"   Similarity threshold: {stats['similarity_threshold']}")
            print(f"   Max context length: {stats['max_context_length']}")
            
            return True
        else:
            print(f"❌ Stats failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Stats error: {e}")
        return False

def test_conversation_flow():
    """Test multi-turn conversation"""
    print("\n🗣️ Testing conversation flow...")
    
    conversation = [
        "What is artificial intelligence?",
        "How is it different from machine learning?",
        "Can you give me an example of how Python is used in AI?"
    ]
    
    chat_history = []
    
    for i, message in enumerate(conversation, 1):
        print(f"\n👤 Turn {i}: {message}")
        
        try:
            chat_request = {
                "message": message,
                "max_chunks": 3,
                "include_sources": False,  # Skip sources for cleaner output
                "chat_history": chat_history
            }
            
            response = requests.post(
                f"{BASE_URL}/chat",
                json=chat_request,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                answer = data['answer']
                
                print(f"🤖 Assistant: {answer[:150]}...")
                
                # Add to chat history
                chat_history.extend([
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": answer}
                ])
                
            else:
                print(f"❌ Conversation turn failed: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Conversation error: {e}")
            return False
    
    print("✅ Conversation flow completed successfully")
    return True

def main():
    """Run comprehensive RAG chat tests"""
    print("🚀 RAG Chat System Test Suite")
    print("=" * 60)
    
    # Test sequence
    tests = [
        ("Server Health", test_server_health),
        ("Database Clear", clear_database),
        ("Document Upload", upload_sample_documents),
        ("Chat Functionality", test_chat_functionality),
        ("Chat Statistics", test_chat_statistics),
        ("Conversation Flow", test_conversation_flow)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        
        try:
            if test_func():
                passed_tests += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")
        
        time.sleep(1)
    
    # Final results
    print("\n" + "=" * 60)
    print(f"🎯 Test Results: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("🎉 All tests passed! Your RAG chatbot is working perfectly!")
        print("\n💡 Try these commands to interact with your chatbot:")
        print("   curl -X POST http://localhost:8000/chat \\")
        print("     -H 'Content-Type: application/json' \\")
        print("     -d '{\"message\": \"What is AI?\", \"include_sources\": true}'")
    else:
        print("⚠️ Some tests failed. Check the logs above for details.")
    
    print(f"\n📚 Your RAG system now supports:")
    print("   ✅ Document upload and chunking")
    print("   ✅ Semantic search and retrieval") 
    print("   ✅ AI-powered question answering")
    print("   ✅ Source attribution and confidence scoring")
    print("   ✅ Multi-turn conversations")

if __name__ == "__main__":
    main()
