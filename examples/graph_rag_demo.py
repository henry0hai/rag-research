from rag_architectures.routing.graph_rag import build_graph_rag_chain

def run_demo():
    print("Initializing Graph RAG Chain with NetworkX...")
    chain = build_graph_rag_chain()
    
    question = "What does LangGraph enable?"
    print(f"\nQuestion: {question}")
    print("\nRetrieving from graph and generating answer...")
    
    # Invoke the chain
    answer = chain(question)
    
    print("\nAnswer:")
    print("-" * 40)
    print(answer)
    print("-" * 40)

if __name__ == "__main__":
    run_demo()
