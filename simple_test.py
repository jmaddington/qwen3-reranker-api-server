#!/usr/bin/env python3
"""
Simple test to verify models are downloaded and accessible
"""

import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

def test_model_loading(model_name: str):
    """Test if a model can be loaded with transformers"""
    print(f"\n{'='*80}")
    print(f"Testing: {model_name}")
    print(f"{'='*80}\n")

    try:
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir="./models",
            trust_remote_code=True
        )
        print(f"✓ Tokenizer loaded successfully")

        print("Loading model...")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            cache_dir="./models",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
        print(f"✓ Model loaded successfully")

        # Simple test
        query = "What is machine learning?"
        doc = "Machine learning is a subset of artificial intelligence."

        inputs = tokenizer(
            query,
            doc,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        print("Running inference...")
        with torch.no_grad():
            outputs = model(**inputs)
            score = outputs.logits[0][0].item()

        print(f"✓ Inference successful!")
        print(f"  Sample relevance score: {score:.4f}")

        return True

    except Exception as e:
        print(f"✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Test all three models"""
    models = [
        "Qwen/Qwen3-Reranker-0.6B",
        "Qwen/Qwen3-Reranker-4B",
        "Qwen/Qwen3-Reranker-8B"
    ]

    print("="*80)
    print("Qwen3 Reranker Model Verification")
    print("="*80)

    results = {}
    for model_name in models:
        results[model_name] = test_model_loading(model_name)

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    for model, success in results.items():
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{model}: {status}")
    print("="*80)

    # Check model files
    print("\n" + "="*80)
    print("MODEL FILES")
    print("="*80)
    models_dir = Path("./models")
    if models_dir.exists():
        for model_dir in sorted(models_dir.glob("models--Qwen--*")):
            model_name = model_dir.name.replace("models--", "").replace("--", "/")
            print(f"\n{model_name}:")
            snapshot_dir = model_dir / "snapshots"
            if snapshot_dir.exists():
                for snapshot in snapshot_dir.iterdir():
                    if snapshot.is_dir():
                        files = list(snapshot.glob("*"))
                        total_size = sum(f.stat().st_size for f in files if f.is_file())
                        print(f"  Files: {len(files)}")
                        print(f"  Total size: {total_size / (1024**3):.2f} GB")
    print("="*80)

if __name__ == "__main__":
    main()
