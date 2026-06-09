from rag_architectures.core.naive_rag import build_naive_rag_chain

def run_demo():
    print("Initializing Naive RAG Chain...")
    chain = build_naive_rag_chain()
    
    question = "What is LangGraph and how is it related to LLMs?"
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
