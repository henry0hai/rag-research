import warnings
warnings.filterwarnings("ignore")

from rag_architectures.routing.adaptive_rag import build_adaptive_rag_chain

def run_demo():
    print("Initializing Adaptive RAG Graph...")
    app = build_adaptive_rag_chain()
    
    questions = [
        "Hello, how are you today?",
        "What is LangGraph used for?",
        "What is the latest news in technology?"
    ]
    
    for q in questions:
        print(f"\nQuestion: {q}")
        for output in app.stream({"question": q}):
            for key, value in output.items():
                print(f"Executed Node: {key}")
        print("\nAnswer:")
        print(value.get("generation"))
        print("-" * 40)

if __name__ == "__main__":
    run_demo()
