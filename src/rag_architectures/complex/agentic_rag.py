from langchain_core.tools import tool
from duckduckgo_search import DDGS
from langgraph.prebuilt import create_react_agent
import numexpr

from rag_architectures.base.setup import get_agent_llm, get_vector_store

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        return str(numexpr.evaluate(expression))
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool
def search_local_db(query: str) -> str:
    """Search the local vector database for information about LangChain, LangGraph, RAG, etc."""
    vector_store = get_vector_store()
    docs = vector_store.similarity_search(query, k=2)
    return "\n\n".join(d.page_content for d in docs)

@tool
def web_search(query: str) -> str:
    """Search the internet for real-time or general information."""
    try:
        results = DDGS().text(query, max_results=2)
        return "\n".join([r['body'] for r in results])
    except Exception as e:
        return f"Error searching: {e}"

def build_agentic_rag_chain():
    """Builds an Agentic RAG system using LangGraph and qwen2.5."""
    llm = get_agent_llm()
    
    tools = [
        search_local_db,
        web_search,
        calculate
    ]
    
    # Create the ReAct agent
    agent = create_react_agent(llm, tools)
    
    return agent
