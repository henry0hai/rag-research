from rag_architectures.core.hybrid_rag import build_hybrid_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_hybrid_rag_chain_initialization():
    chain = build_hybrid_rag_chain()
    assert chain is not None

def test_hybrid_rag_accuracy():
    chain = build_hybrid_rag_chain()
    question = "What is LangGraph used for?"
    expected_fact = "It is used for building stateful, multi-actor applications with LLMs."
    
    answer = chain.invoke(question)
    assert evaluate_accuracy(question, answer, expected_fact) is True
