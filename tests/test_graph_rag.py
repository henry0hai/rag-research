from rag_architectures.routing.graph_rag import build_graph_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_graph_rag_chain_initialization():
    chain = build_graph_rag_chain()
    assert chain is not None

def test_graph_rag_accuracy():
    chain = build_graph_rag_chain()
    question = "What does LangGraph enable?"
    expected_fact = "stateful, multi-actor applications"
    
    answer = chain(question)
    assert evaluate_accuracy(question, answer, expected_fact) is True
