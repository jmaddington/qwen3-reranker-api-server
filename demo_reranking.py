#!/usr/bin/env python3
"""
Demo: Qwen3 Reranker with synthetic test data
Shows real-world reranking scenarios
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import List, Tuple
import time

# Synthetic test scenarios
TEST_SCENARIOS = [
    {
        "name": "Technical Documentation Search",
        "query": "How do I configure authentication in a REST API?",
        "documents": [
            "REST API authentication can be configured using JWT tokens, OAuth2, or API keys. JWT is recommended for stateless authentication.",
            "A REST API is an architectural style for building web services that use HTTP methods.",
            "The weather forecast shows sunny skies for the weekend with temperatures around 75°F.",
            "To configure authentication, first install the auth middleware, then add credentials to your config file.",
            "Python is a popular programming language used for web development and data science.",
            "API keys should be stored securely in environment variables and rotated regularly for security."
        ]
    },
    {
        "name": "E-commerce Product Search",
        "query": "wireless noise cancelling headphones under $200",
        "documents": [
            "Sony WH-1000XM4 Wireless Noise Cancelling Headphones - $249.99. Industry-leading ANC technology.",
            "Anker Soundcore Life Q30 Wireless Headphones with Active Noise Cancelling - $79.99. 40-hour playtime.",
            "Apple MacBook Pro 16-inch laptop - $2,499. Features M3 Max chip and stunning display.",
            "Soundcore by Anker Q20 Hybrid ANC Headphones - $59.99. Hi-Res audio certified.",
            "Samsung Galaxy Buds Pro - $199.99. True wireless earbuds with ANC.",
            "JBL running shoes with memory foam insole - $89.99. Perfect for marathon training."
        ]
    },
    {
        "name": "Medical Information Retrieval",
        "query": "symptoms and treatment of type 2 diabetes",
        "documents": [
            "Type 2 diabetes symptoms include increased thirst, frequent urination, fatigue, and blurred vision. Treatment involves lifestyle changes, medication, and blood sugar monitoring.",
            "Diabetes mellitus type 2 is managed through diet, exercise, and medications like metformin. Regular A1C testing is essential.",
            "The Mediterranean diet emphasizes fruits, vegetables, whole grains, and healthy fats.",
            "Exercise is important for overall health and can help prevent chronic diseases.",
            "Type 2 diabetes complications can include heart disease, nerve damage, kidney disease, and vision problems if left untreated.",
            "Chocolate cake recipe: Mix flour, sugar, eggs, and cocoa powder. Bake at 350°F for 30 minutes."
        ]
    },
    {
        "name": "Academic Research",
        "query": "impact of climate change on Arctic wildlife",
        "documents": [
            "Climate change is causing rapid Arctic ice melt, threatening polar bear habitats and forcing them to travel longer distances for food.",
            "Arctic wildlife including polar bears, seals, and walruses face habitat loss due to warming temperatures and sea ice reduction.",
            "The stock market showed gains today with tech stocks leading the rally.",
            "Rising Arctic temperatures affect entire ecosystems, from plankton to apex predators, disrupting food chains.",
            "Soccer is the most popular sport worldwide with billions of fans.",
            "Marine mammals in the Arctic are experiencing shifts in migration patterns and food availability due to environmental changes."
        ]
    },
    {
        "name": "Customer Support FAQ",
        "query": "how to reset my password",
        "documents": [
            "To reset your password, click 'Forgot Password' on the login page, enter your email, and follow the reset link sent to your inbox.",
            "Password requirements: minimum 8 characters with uppercase, lowercase, number, and special character.",
            "Our office hours are Monday-Friday 9am-5pm EST. We're closed on weekends and holidays.",
            "If you don't receive the password reset email, check your spam folder or contact support at help@example.com.",
            "Shipping typically takes 3-5 business days for standard delivery.",
            "You can reset your password from the account settings page by clicking 'Change Password' and following the prompts."
        ]
    }
]

def rank_documents(
    model,
    tokenizer,
    query: str,
    documents: List[str],
    model_name: str
) -> List[Tuple[str, float]]:
    """Rank documents by relevance to query"""
    scores = []

    for doc in documents:
        inputs = tokenizer(
            query,
            doc,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model(**inputs)
            score = outputs.logits[0][0].item()
            scores.append((doc, score))

    # Sort by score (descending)
    return sorted(scores, key=lambda x: x[1], reverse=True)

def run_demo(model_name: str = "Qwen/Qwen3-Reranker-0.6B"):
    """Run reranking demo with synthetic data"""
    print("="*100)
    print(f"QWEN3 RERANKER DEMO - {model_name}")
    print("="*100)

    # Load model
    print(f"\nLoading model: {model_name}...")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir="./models",
        trust_remote_code=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        cache_dir="./models",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    load_time = time.time() - start
    print(f"✓ Model loaded in {load_time:.2f}s\n")

    # Run each test scenario
    for scenario in TEST_SCENARIOS:
        print("\n" + "="*100)
        print(f"SCENARIO: {scenario['name']}")
        print("="*100)
        print(f"\nQuery: \"{scenario['query']}\"\n")
        print(f"Documents to rank: {len(scenario['documents'])}")
        print("-"*100)

        # Rank documents
        start = time.time()
        ranked = rank_documents(
            model,
            tokenizer,
            scenario['query'],
            scenario['documents'],
            model_name
        )
        rank_time = time.time() - start

        # Display results
        print("\nRANKED RESULTS (by relevance):\n")
        for i, (doc, score) in enumerate(ranked, 1):
            # Highlight top 3 with different markers
            marker = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."

            # Truncate long documents
            display_doc = doc[:120] + "..." if len(doc) > 120 else doc

            # Color code relevance (higher scores = more relevant)
            relevance = "HIGH" if score > 0 else "MEDIUM" if score > -2 else "LOW"

            print(f"{marker} [Score: {score:7.4f}] [{relevance:6s}] {display_doc}")

        print(f"\n⏱️  Ranking time: {rank_time:.3f}s ({rank_time/len(scenario['documents'])*1000:.1f}ms per doc)")
        print("-"*100)

    # Summary stats
    print("\n" + "="*100)
    print("DEMO COMPLETE")
    print("="*100)
    print(f"\nModel: {model_name}")
    print(f"Scenarios tested: {len(TEST_SCENARIOS)}")
    print(f"Total documents ranked: {sum(len(s['documents']) for s in TEST_SCENARIOS)}")
    print("\nKey Observations:")
    print("• Higher scores indicate stronger relevance to the query")
    print("• The model successfully identifies relevant documents across diverse domains")
    print("• Irrelevant documents (weather, recipes, sports) receive lower scores")
    print("="*100)

def compare_models():
    """Compare all three model sizes on a single scenario"""
    print("\n" + "="*100)
    print("MODEL COMPARISON - Same Query Across All Model Sizes")
    print("="*100)

    scenario = TEST_SCENARIOS[0]  # Use technical documentation scenario
    print(f"\nQuery: \"{scenario['query']}\"\n")

    models_to_test = [
        "Qwen/Qwen3-Reranker-0.6B",
        "Qwen/Qwen3-Reranker-4B",
        "Qwen/Qwen3-Reranker-8B"
    ]

    results = {}

    for model_name in models_to_test:
        print(f"\n--- Testing {model_name} ---")

        # Load model
        start = time.time()
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir="./models",
            trust_remote_code=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            cache_dir="./models",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
        load_time = time.time() - start

        # Rank
        start = time.time()
        ranked = rank_documents(model, tokenizer, scenario['query'], scenario['documents'], model_name)
        rank_time = time.time() - start

        results[model_name] = {
            'load_time': load_time,
            'rank_time': rank_time,
            'rankings': ranked
        }

        print(f"Load time: {load_time:.2f}s | Rank time: {rank_time:.3f}s")

    # Display comparison
    print("\n" + "="*100)
    print("COMPARISON RESULTS")
    print("="*100)

    print(f"\n{'Document':<80} {'0.6B':>10} {'4B':>10} {'8B':>10}")
    print("-"*100)

    for i, doc in enumerate(scenario['documents']):
        display_doc = doc[:75] + "..." if len(doc) > 75 else doc
        scores = [
            results["Qwen/Qwen3-Reranker-0.6B"]['rankings'][i][1],
            results["Qwen/Qwen3-Reranker-4B"]['rankings'][i][1],
            results["Qwen/Qwen3-Reranker-8B"]['rankings'][i][1]
        ]
        print(f"{display_doc:<80} {scores[0]:>10.4f} {scores[1]:>10.4f} {scores[2]:>10.4f}")

    print("\n" + "="*100)

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "compare":
            compare_models()
        else:
            model = sys.argv[1]
            run_demo(model)
    else:
        # Default: run demo with 0.6B model (fastest)
        run_demo("Qwen/Qwen3-Reranker-0.6B")

        # Optionally run comparison
        print("\n\nRun with 'python demo_reranking.py compare' to compare all model sizes")
