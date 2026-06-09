from rag_architectures.routing.crag import build_crag_chain

def run_demo():
    print("Initializing Corrective RAG (CRAG) Graph...")
    app = build_crag_chain()
    
    question = "Who won the super bowl in 2024?"
    print(f"\nQuestion: {question}")
    print("\nRunning CRAG steps...")
    
    for output in app.stream({"question": question}):
        for key, value in output.items():
            print(f"Finished Node: {key}")
            if key == "grade_documents":
                print(f"  Web Search Needed: {value.get('web_search_needed')}")
    
    print("\nFinal Answer:")
    print("-" * 40)
    print(value.get('generation'))
    print("-" * 40)

if __name__ == "__main__":
    run_demo()
