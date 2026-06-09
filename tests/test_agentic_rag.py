from langchain_core.messages import HumanMessage
from rag_architectures.complex.agentic_rag import build_agentic_rag_chain
from tests.eval_utils import evaluate_accuracy

def test_agentic_rag_chain_initialization():
    agent = build_agentic_rag_chain()
    assert agent is not None

def test_agentic_rag_accuracy():
    agent = build_agentic_rag_chain()
    question = "Calculate 15 * 5."
    expected_fact = "75"
    
    messages = [HumanMessage(content=question)]
    
    output = None
    for event in agent.stream({"messages": messages}, stream_mode="values"):
        output = event["messages"][-1].content
        
    assert output is not None
    assert evaluate_accuracy(question, output, expected_fact) is True
