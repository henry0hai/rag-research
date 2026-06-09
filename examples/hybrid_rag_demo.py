from rag_architectures.core.hybrid_rag import build_hybrid_rag_chain

def run_demo():
    print("Initializing Hybrid RAG Chain (Chroma + BM25)...")
    chain = build_hybrid_rag_chain()
    
    question = "How is RAG different from LangChain?"
    print(f"\nQuestion: {question}")
    print("\nGenerating answer...")
    
    # Invoke the chain
    answer = chain.invoke(question)
    
    print("\nAnswer:")
    print("-" * 40)
    print(answer)
    print("-" * 40)

if __name__ == "__main__":
    run_demo()
