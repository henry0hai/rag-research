import pytest
from unittest.mock import patch
from rag_architectures.routing.crag import build_crag_chain
from tests.eval_utils import evaluate_accuracy

def test_crag_chain_initialization():
    app = build_crag_chain()
    assert app is not None

@patch("rag_architectures.routing.crag.DDGS.text")
def test_crag_accuracy(mock_ddgs_text):
    # Mock the web search to return a guaranteed result
    mock_ddgs_text.return_value = [{"body": "The current CEO of Apple is Tim Cook."}]
    
    app = build_crag_chain()
    # A web-search forcing question
    question = "Who is the CEO of Apple?"
    expected_fact = "Tim Cook"
    
    # Run the graph
    output = None
    for chunk in app.stream({"question": question}):
        for key, value in chunk.items():
            if "generation" in value:
                output = value["generation"]
                
    assert output is not None
    assert evaluate_accuracy(question, output, expected_fact) is True
