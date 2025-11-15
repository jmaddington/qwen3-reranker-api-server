#!/usr/bin/env python3
"""
Test script for Qwen3 Reranker models with vLLM
Tests all three model sizes: 0.6B, 4B, and 8B
"""

from vllm import LLM, SamplingParams
import time

# Test query-document pairs
test_pairs = [
    {
        "query": "What is the capital of France?",
        "documents": [
            "Paris is the capital and largest city of France.",
            "London is the capital of the United Kingdom.",
            "Berlin is the capital of Germany.",
            "The Eiffel Tower is a famous landmark in Paris."
        ]
    },
    {
        "query": "How to train a machine learning model?",
        "documents": [
            "Machine learning models are trained using data and algorithms.",
            "Python is a popular programming language for data science.",
            "Training involves feeding data to the model and adjusting parameters.",
            "The weather today is sunny and warm."
        ]
    }
]

def format_reranker_input(query: str, document: str) -> str:
    """Format query-document pair for Qwen3 Reranker"""
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nQuery: {query}\nDocument: {document}\nRelevant:\n<|im_end|>\n<|im_start|>assistant\n"

def test_reranker_model(model_name: str):
    """Test a specific Qwen3 Reranker model"""
    print(f"\n{'='*80}")
    print(f"Testing: {model_name}")
    print(f"{'='*80}\n")

    try:
        # Initialize model
        print(f"Loading model {model_name}...")
        start_time = time.time()

        llm = LLM(
            model=model_name,
            trust_remote_code=True,
            max_model_len=512,  # Rerankers typically use shorter sequences
            gpu_memory_utilization=0.9
        )

        load_time = time.time() - start_time
        print(f"✓ Model loaded in {load_time:.2f} seconds\n")

        # Test each query-document set
        for idx, test_case in enumerate(test_pairs, 1):
            query = test_case["query"]
            documents = test_case["documents"]

            print(f"Test Case {idx}:")
            print(f"Query: {query}\n")

            # Prepare prompts for all documents
            prompts = [format_reranker_input(query, doc) for doc in documents]

            # Generate scores
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=1
            )

            start_time = time.time()
            outputs = llm.generate(prompts, sampling_params)
            inference_time = time.time() - start_time

            # Process results
            results = []
            for output, document in zip(outputs, documents):
                # Extract logprobs for yes/no tokens
                # This is a simplified version - actual implementation may vary
                score = output.outputs[0].logprobs[0] if output.outputs[0].logprobs else {}
                results.append({
                    "document": document,
                    "score": score
                })

            # Sort by score (descending)
            results.sort(key=lambda x: max(x["score"].values()) if x["score"] else float('-inf'), reverse=True)

            print(f"Results (ranked by relevance):")
            for rank, result in enumerate(results, 1):
                print(f"  {rank}. {result['document'][:80]}...")
                print(f"     Score: {max(result['score'].values()) if result['score'] else 'N/A'}")

            print(f"\nInference time: {inference_time:.2f}s")
            print()

        print(f"✓ {model_name} test completed successfully!\n")
        return True

    except Exception as e:
        print(f"✗ Error testing {model_name}: {str(e)}\n")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Test all three Qwen3 Reranker models"""
    models = [
        "Qwen/Qwen3-Reranker-0.6B",
        "Qwen/Qwen3-Reranker-4B",
        "Qwen/Qwen3-Reranker-8B"
    ]

    print("="*80)
    print("Qwen3 Reranker Model Testing Suite")
    print("="*80)

    results = {}
    for model in models:
        results[model] = test_reranker_model(model)

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    for model, success in results.items():
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{model}: {status}")
    print("="*80)

if __name__ == "__main__":
    main()
