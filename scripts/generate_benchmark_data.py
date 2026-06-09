import json
import os
import random
from uuid import uuid4

def generate_benchmark_data(num_items: int = 20):
    """
    Generates a synthetic benchmark dataset.
    We avoid using the LLM for generation here to guarantee high-quality, 
    deterministic ground-truth facts for the evaluation suite.
    """
    data = []
    
    topics = [
        ("LangChain", "LangChain provides LCEL (LangChain Expression Language) for building declarative pipelines.", "What does LangChain provide for building declarative pipelines?", "LCEL"),
        ("Chroma", "Chroma is an AI-native open-source vector database used to store embeddings.", "What type of database is Chroma?", "vector database"),
        ("LangGraph", "LangGraph is designed for building stateful, multi-actor applications.", "What is LangGraph designed to build?", "stateful, multi-actor applications"),
        ("Ollama", "Ollama allows users to run large language models locally on macOS, Linux, and Windows.", "Where can you run models using Ollama?", "locally"),
        ("Hybrid RAG", "Hybrid RAG combines dense semantic vectors with sparse BM25 keyword matching.", "What does Hybrid RAG combine with dense semantic vectors?", "sparse BM25 keyword matching"),
        ("CRAG", "Corrective RAG (CRAG) employs an evaluator to grade document relevance before generation.", "What does CRAG employ to grade document relevance?", "an evaluator"),
        ("Adaptive RAG", "Adaptive RAG routes queries based on complexity to save token costs.", "Why does Adaptive RAG route queries based on complexity?", "to save token costs"),
        ("HyDE", "HyDE generates a hypothetical document to perform semantic search instead of using the raw query.", "What does HyDE generate for semantic search?", "hypothetical document"),
        ("Qwen", "Qwen2.5 is a foundational model developed by Alibaba Cloud.", "Who developed Qwen2.5?", "Alibaba Cloud"),
        ("LLaVA", "LLaVA is an open-source large language and vision assistant.", "What does LLaVA stand for?", "large language and vision assistant")
    ]
    
    # We will generate `num_items` by creating variations
    for i in range(num_items):
        topic, context, question, expected_fact = random.choice(topics)
        
        # Make the context slightly unique so Chroma doesn't deduplicate aggressively
        unique_context = f"[Doc-ID: {uuid4().hex[:8]}] {context} This is benchmark document {i+1}."
        
        data.append({
            "id": i + 1,
            "topic": topic,
            "context": unique_context,
            "question": question,
            "expected_fact": expected_fact
        })
        
    os.makedirs("data", exist_ok=True)
    with open("data/benchmark_data.json", "w") as f:
        json.dump(data, f, indent=4)
        
    print(f"✅ Generated {num_items} benchmark items in data/benchmark_data.json")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=20, help="Number of benchmark items to generate")
    args = parser.parse_args()
    
    generate_benchmark_data(args.items)
