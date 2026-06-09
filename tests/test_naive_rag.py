from rag_architectures.core.naive_rag import build_naive_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_naive_rag_chain_initialization():
    chain = build_naive_rag_chain()
    assert chain is not None

def test_naive_rag_accuracy():
    chain = build_naive_rag_chain()
    question = "What is LangChain?"
    expected_fact = "It is a framework for developing applications powered by language models."
    
    answer = chain.invoke(question)
    assert evaluate_accuracy(question, answer, expected_fact) is True
