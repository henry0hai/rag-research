from typing import TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from ddgs import DDGS

from rag_architectures.base.setup import get_agent_llm, get_vector_store

class GraphState(TypedDict):
    question: str
    generation: str
    documents: list

def route_query(state: GraphState):
    """Determine routing based on query complexity."""
    question = state["question"]
    llm = get_agent_llm(temperature=0)
    
    prompt = PromptTemplate.from_template(
        "You are an expert router directing user queries to the best data source.\n"
        "Choose one of three routes:\n"
        "1. 'vector_search': For questions about LangChain, LangGraph, RAG, or Chroma.\n"
        "2. 'web_search': For recent events, news, or general real-time information.\n"
        "3. 'direct_llm': For simple conversational questions like greetings or common sense.\n"
        "Question: {question}\n"
        "Just reply with the exact route name."
    )
    chain = prompt | llm | StrOutputParser()
    route = chain.invoke({"question": question}).strip().lower()
    
    if "vector_search" in route:
        return "vector_search"
    elif "web_search" in route:
        return "web_search"
    else:
        return "direct_llm"

def direct_llm_node(state: GraphState):
    question = state["question"]
    llm = get_agent_llm()
    prompt = PromptTemplate.from_template("Answer the following question directly and concisely: {question}")
    generation = (prompt | llm | StrOutputParser()).invoke({"question": question})
    return {"generation": generation}

def vector_search_node(state: GraphState):
    question = state["question"]
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    documents = retriever.invoke(question)
    return {"documents": documents}

def web_search_node(state: GraphState):
    question = state["question"]
    try:
        results = DDGS().text(question, max_results=2)
        web_results = "\n".join([r['body'] for r in results])
    except Exception as e:
        web_results = f"Web search failed: {e}"
        
    from langchain_core.documents import Document
    documents = [Document(page_content=web_results)]
    return {"documents": documents}

def generate_node(state: GraphState):
    question = state["question"]
    documents = state.get("documents", [])
    
    llm = get_agent_llm()
    prompt = PromptTemplate.from_template(
        "Use the following pieces of context to answer the question at the end.\n"
        "Context: {context}\n"
        "Question: {question}\n"
        "Answer:"
    )
    chain = prompt | llm | StrOutputParser()
    context = "\n\n".join([d.page_content for d in documents])
    generation = chain.invoke({"context": context, "question": question})
    
    return {"generation": generation}

def build_adaptive_rag_chain():
    workflow = StateGraph(GraphState)
    
    workflow.add_node("direct_llm", direct_llm_node)
    workflow.add_node("vector_search", vector_search_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)
    
    workflow.set_conditional_entry_point(
        route_query,
        {
            "direct_llm": "direct_llm",
            "vector_search": "vector_search",
            "web_search": "web_search",
        }
    )
    
    workflow.add_edge("vector_search", "generate")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)
    workflow.add_edge("direct_llm", END)
    
    return workflow.compile()
