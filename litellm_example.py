#!/usr/bin/env python3
"""
Example usage with LiteLLM
Shows how to use the Qwen3 Reranker API through LiteLLM
"""

import litellm
from litellm import rerank

# Configure LiteLLM to use local API
# Make sure api_server.py is running on localhost:8000

def test_litellm_rerank():
    """Test reranking through LiteLLM"""

    print("="*80)
    print("LiteLLM Rerank Example")
    print("="*80)

    # Example 1: Basic reranking
    print("\nExample 1: Basic Reranking")
    print("-"*80)

    response = rerank(
        model="rerank/qwen-reranker-4b",
        query="What is machine learning?",
        documents=[
            "Machine learning is a subset of AI focused on learning from data.",
            "The weather today is sunny and warm.",
            "Python is a programming language used in data science.",
            "Machine learning algorithms identify patterns in datasets."
        ],
        top_n=2,
        api_base="http://localhost:8000/v2",
        api_key="dummy"  # Not required by our API but LiteLLM expects it
    )

    print(f"\nTop {len(response['results'])} results:")
    for i, result in enumerate(response['results'], 1):
        print(f"{i}. Document {result['index']}: Score {result['relevance_score']:.4f}")

    # Example 2: E-commerce search
    print("\n\nExample 2: E-commerce Product Search")
    print("-"*80)

    response = rerank(
        model="rerank/qwen-reranker-8b",
        query="affordable wireless headphones with good battery life",
        documents=[
            "Sony WH-1000XM4 - $249.99 - 30 hour battery - Premium ANC",
            "Anker Soundcore Q30 - $79.99 - 40 hour battery - Budget ANC",
            "Apple MacBook Pro - $2,499 - Laptop computer",
            "Samsung Galaxy Buds Pro - $199.99 - 8 hour battery - True wireless"
        ],
        top_n=3,
        api_base="http://localhost:8000/v2",
        api_key="dummy"
    )

    print(f"\nTop {len(response['results'])} products:")
    for i, result in enumerate(response['results'], 1):
        doc_index = result['index']
        score = result['relevance_score']
        print(f"{i}. [Score: {score:.4f}] Document {doc_index}")

    # Example 3: Different model sizes
    print("\n\nExample 3: Comparing Model Sizes")
    print("-"*80)

    query = "climate change effects on polar regions"
    documents = [
        "Arctic ice is melting at an accelerated rate due to global warming.",
        "The stock market showed gains today with tech leading the rally.",
        "Polar bear populations are declining as their habitat shrinks."
    ]

    models = ["qwen-reranker-0.6b", "qwen-reranker-4b", "qwen-reranker-8b"]

    for model in models:
        response = rerank(
            model=f"rerank/{model}",
            query=query,
            documents=documents,
            api_base="http://localhost:8000/v2",
            api_key="dummy"
        )

        top_result = response['results'][0]
        print(f"\n{model}:")
        print(f"  Top result: Document {top_result['index']} (score: {top_result['relevance_score']:.4f})")

    print("\n" + "="*80)
    print("All examples completed successfully!")
    print("="*80)


if __name__ == "__main__":
    # First check if the API server is running
    import requests

    try:
        health = requests.get("http://localhost:8000/health", timeout=2)
        if health.status_code == 200:
            print("✓ API server is running\n")
            test_litellm_rerank()
        else:
            print("✗ API server returned unexpected status")
    except requests.exceptions.ConnectionError:
        print("✗ API server is not running!")
        print("Please start the server first:")
        print("  python api_server.py")
