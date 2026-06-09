import json
import time
from tqdm import tqdm
from langchain_core.documents import Document

from rag_architectures.base.setup import get_vector_store
from rag_architectures.core.naive_rag import build_naive_rag_chain
from rag_architectures.core.hybrid_rag import build_hybrid_rag_chain
from rag_architectures.core.hyde import build_hyde_rag_chain
from rag_architectures.routing.crag import build_crag_chain
from rag_architectures.routing.adaptive_rag import build_adaptive_rag_chain
from rag_architectures.complex.agentic_rag import build_agentic_rag_chain

from tests.eval_utils import evaluate_accuracy

def load_benchmark_data(filepath="data/benchmark_data.json"):
    with open(filepath, "r") as f:
        return json.load(f)

def run_benchmark():
    print("🚀 Starting RAG Benchmarking Suite...")
    
    # 1. Load Data
    data = load_benchmark_data()
    print(f"Loaded {len(data)} items for benchmarking.")
    
    # 2. Seed Vector Database
    print("Seeding Vector Database...")
    vector_store = get_vector_store()
    
    # Optional: in a real environment we'd clear the DB, but Chroma's `reset()` 
    # needs to be explicitly enabled in settings. We will just add new docs.
    docs = [Document(page_content=item["context"]) for item in data]
    vector_store.add_documents(docs)
    
    # 3. Define the Architectures to Benchmark
    architectures = {
        "Naive RAG": build_naive_rag_chain(),
        "Hybrid RAG": build_hybrid_rag_chain(),
        "HyDE": build_hyde_rag_chain(),
        "CRAG": build_crag_chain(),
        "Adaptive RAG": build_adaptive_rag_chain(),
        "Agentic RAG": build_agentic_rag_chain()
    }
    
    # Note: Graph RAG and Multimodal RAG are excluded because they require 
    # highly specific data structures (NetworkX nodes / Images) that don't fit 
    # generic text-based query benchmarking.
    
    results = {name: {"pass": 0, "fail": 0, "errors": 0} for name in architectures}
    
    # 4. Run Benchmark
    for name, chain in architectures.items():
        print(f"\n--- Benchmarking {name} ---")
        for item in tqdm(data, desc=name):
            question = item["question"]
            expected = item["expected_fact"]
            
            try:
                # Execution logic differs slightly for LangGraph vs LCEL
                if name in ["CRAG", "Adaptive RAG"]:
                    output = None
                    for chunk in chain.stream({"question": question}):
                        for key, value in chunk.items():
                            if "generation" in value:
                                output = value["generation"]
                    answer = output
                elif name == "Agentic RAG":
                    result = chain.invoke({"messages": [("user", question)]})
                    answer = result["messages"][-1].content
                else:
                    answer = chain.invoke(question)
                    
                if not answer:
                    results[name]["errors"] += 1
                    continue
                    
                # LLM as a Judge
                passed = evaluate_accuracy(question, answer, expected)
                if passed:
                    results[name]["pass"] += 1
                else:
                    results[name]["fail"] += 1
                    
            except Exception as e:
                print(f"Error on {name}: {e}")
                results[name]["errors"] += 1

    # 5. Output Report
    print("\n\n🏆 Benchmark Results 🏆")
    print("-" * 50)
    print(f"{'Architecture':<15} | {'Accuracy (%)':<15} | {'Pass':<5} | {'Fail':<5} | {'Error':<5}")
    print("-" * 50)
    
    md_table = "| Architecture | Accuracy (%) | Pass | Fail | Error |\n|---|---|---|---|---|\n"
    
    for name, stats in results.items():
        total = stats["pass"] + stats["fail"] + stats["errors"]
        accuracy = (stats["pass"] / total) * 100 if total > 0 else 0
        
        row = f"{name:<15} | {accuracy:>12.1f}% | {stats['pass']:<5} | {stats['fail']:<5} | {stats['errors']:<5}"
        print(row)
        md_table += f"| {name} | {accuracy:.1f}% | {stats['pass']} | {stats['fail']} | {stats['errors']} |\n"
        
    with open("benchmark_results.md", "w") as f:
        f.write("# RAG Benchmark Results\n\n")
        f.write(md_table)
        
    print("\nResults saved to benchmark_results.md")

if __name__ == "__main__":
    run_benchmark()
