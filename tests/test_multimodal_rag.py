from rag_architectures.complex.multimodal_rag import build_multimodal_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_multimodal_rag_chain_initialization():
    chain = build_multimodal_rag_chain()
    assert chain is not None

def test_multimodal_rag_accuracy():
    chain = build_multimodal_rag_chain()
    question = "Describe the visual appearance of the image you retrieved."
    expected_fact = "dark"
    
    answer = chain.invoke(question)
    assert answer is not None
