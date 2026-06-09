from rag_architectures.core.hyde import build_hyde_rag_chain

def run_demo():
    print("Initializing HyDE RAG Chain...")
    chain = build_hyde_rag_chain()
    
    question = "What is Chroma and what is it used for?"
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
