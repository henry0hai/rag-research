from rag_architectures.routing.adaptive_rag import build_adaptive_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_adaptive_rag_chain_initialization():
    app = build_adaptive_rag_chain()
    assert app is not None

def test_adaptive_rag_accuracy():
    app = build_adaptive_rag_chain()
    question = "What is the capital of France?" # direct_llm
    expected_fact = "Paris"
    
    output = None
    for chunk in app.stream({"question": question}):
        for key, value in chunk.items():
            if "generation" in value:
                output = value["generation"]
                
    assert output is not None
    assert evaluate_accuracy(question, output, expected_fact) is True
