#!/usr/bin/env python3
"""
Test client for the Cohere-compatible Rerank API
"""

import requests
import json
from typing import List, Dict, Any

API_BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("\n" + "="*80)
    print("TEST: Health Check")
    print("="*80)

    response = requests.get(f"{API_BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

    return response.status_code == 200


def test_list_models():
    """Test models listing endpoint"""
    print("\n" + "="*80)
    print("TEST: List Models")
    print("="*80)

    response = requests.get(f"{API_BASE_URL}/v2/models")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

    return response.status_code == 200


def test_rerank_simple():
    """Test basic reranking"""
    print("\n" + "="*80)
    print("TEST: Simple Reranking")
    print("="*80)

    data = {
        "model": "rerank-qwen-0.6b",
        "query": "What is machine learning?",
        "documents": [
            "Machine learning is a subset of artificial intelligence focused on learning from data.",
            "The weather today is sunny and warm.",
            "Python is a popular programming language used in data science.",
            "Machine learning algorithms can identify patterns in large datasets.",
            "I enjoy playing tennis on weekends."
        ],
        "top_n": 3
    }

    print(f"\nRequest:")
    print(json.dumps(data, indent=2))

    response = requests.post(
        f"{API_BASE_URL}/v2/rerank",
        json=data
    )

    print(f"\nStatus: {response.status_code}")
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))

    return response.status_code == 200


def test_rerank_with_documents():
    """Test reranking with return_documents=True"""
    print("\n" + "="*80)
    print("TEST: Reranking with Document Return")
    print("="*80)

    data = {
        "model": "rerank-qwen-4b",
        "query": "best wireless headphones under $200",
        "documents": [
            "Sony WH-1000XM4 - $249.99 - Premium noise cancelling",
            "Anker Soundcore Q30 - $79.99 - Budget ANC headphones",
            "Apple MacBook Pro - $2,499 - Laptop computer",
            "Samsung Galaxy Buds Pro - $199.99 - True wireless earbuds"
        ],
        "top_n": 3,
        "return_documents": True
    }

    print(f"\nRequest:")
    print(json.dumps(data, indent=2))

    response = requests.post(
        f"{API_BASE_URL}/v2/rerank",
        json=data
    )

    print(f"\nStatus: {response.status_code}")
    print(f"\nResponse:")
    result = response.json()
    print(json.dumps(result, indent=2))

    # Display results in a nice format
    if response.status_code == 200:
        print("\n" + "-"*80)
        print("RANKED RESULTS:")
        print("-"*80)
        for i, res in enumerate(result['results'], 1):
            print(f"\n{i}. [Score: {res['relevance_score']:.4f}]")
            if 'document' in res:
                print(f"   {res['document']}")
            else:
                print(f"   Document index: {res['index']}")

    return response.status_code == 200


def test_rerank_structured_docs():
    """Test reranking with structured documents (dict format)"""
    print("\n" + "="*80)
    print("TEST: Reranking with Structured Documents")
    print("="*80)

    data = {
        "model": "rerank-qwen-0.6b",
        "query": "authentication in REST APIs",
        "documents": [
            {
                "title": "JWT Authentication Guide",
                "content": "JWT tokens provide stateless authentication for REST APIs",
                "category": "security"
            },
            {
                "title": "Python Tutorial",
                "content": "Learn Python programming basics",
                "category": "programming"
            },
            {
                "title": "OAuth 2.0 Overview",
                "content": "OAuth 2.0 is an authorization framework for REST APIs",
                "category": "security"
            }
        ],
        "return_documents": True
    }

    print(f"\nRequest:")
    print(json.dumps(data, indent=2))

    response = requests.post(
        f"{API_BASE_URL}/v2/rerank",
        json=data
    )

    print(f"\nStatus: {response.status_code}")
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))

    return response.status_code == 200


def test_cohere_compatibility():
    """Test Cohere model aliases"""
    print("\n" + "="*80)
    print("TEST: Cohere Model Compatibility")
    print("="*80)

    data = {
        "model": "rerank-v3.5",  # Cohere model alias
        "query": "climate change impact",
        "documents": [
            "Global temperatures are rising due to greenhouse gas emissions.",
            "The stock market showed gains today.",
            "Arctic ice is melting at an accelerated rate."
        ]
    }

    print(f"\nUsing Cohere model alias: {data['model']}")
    print(f"Request:")
    print(json.dumps(data, indent=2))

    response = requests.post(
        f"{API_BASE_URL}/v2/rerank",
        json=data
    )

    print(f"\nStatus: {response.status_code}")
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))

    return response.status_code == 200


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*80)
    print("QWEN3 RERANKER API - TEST SUITE")
    print("="*80)
    print(f"API Base URL: {API_BASE_URL}")

    tests = [
        ("Health Check", test_health),
        ("List Models", test_list_models),
        ("Simple Reranking", test_rerank_simple),
        ("Reranking with Documents", test_rerank_with_documents),
        ("Structured Documents", test_rerank_structured_docs),
        ("Cohere Compatibility", test_cohere_compatibility)
    ]

    results = {}

    for test_name, test_func in tests:
        try:
            success = test_func()
            results[test_name] = "✓ PASSED" if success else "✗ FAILED"
        except requests.exceptions.ConnectionError:
            results[test_name] = "✗ FAILED (Connection Error - Is the server running?)"
            print(f"\n⚠️  Connection error. Please start the server first:")
            print(f"   python api_server.py")
            break
        except Exception as e:
            results[test_name] = f"✗ FAILED ({str(e)})"

    # Print summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    for test_name, result in results.items():
        print(f"{test_name:.<50} {result}")
    print("="*80)


if __name__ == "__main__":
    run_all_tests()
