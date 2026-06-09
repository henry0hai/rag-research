from rag_architectures.core.hyde import build_hyde_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_hyde_chain_initialization():
    chain = build_hyde_rag_chain()
    assert chain is not None

def test_hyde_accuracy():
    chain = build_hyde_rag_chain()
    question = "What is Chroma?"
    expected_fact = "It is an AI-native open-source vector database."
    
    answer = chain.invoke(question)
    assert evaluate_accuracy(question, answer, expected_fact) is True
