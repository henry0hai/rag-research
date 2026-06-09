from rag_architectures.complex.multimodal_rag import build_multimodal_rag_chain

def run_demo():
    print("Initializing Multimodal RAG Chain with Llava...")
    chain = build_multimodal_rag_chain()
    
    question = "Describe the image you retrieved about the dummy placeholder."
    print(f"\nQuestion: {question}")
    print("\nRetrieving image and generating answer...")
    
    # Invoke the chain
    answer = chain.invoke(question)
    
    print("\nAnswer:")
    print("-" * 40)
    print(answer)
    print("-" * 40)

if __name__ == "__main__":
    run_demo()
