from typing import Dict, TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from ddgs import DDGS

from rag_architectures.base.setup import get_agent_llm, get_vector_store

# 1. Define Graph State
class GraphState(TypedDict):
    question: str
    generation: str
    documents: list
    web_search_needed: bool

# 2. Define Nodes
def retrieve(state: GraphState):
    """Retrieve documents from the VectorStore."""
    question = state["question"]
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}

def grade_documents(state: GraphState):
    """Grade documents for relevance to the question."""
    question = state["question"]
    documents = state["documents"]
    
    # We use a simple prompt for grading
    llm = get_agent_llm(temperature=0)
    prompt = PromptTemplate.from_template(
        "You are a grader assessing relevance of a retrieved document to a user question.\n"
        "Here is the retrieved document:\n{document}\n"
        "Here is the user question: {question}\n"
        "If the document contains keywords related to the user question, grade it as relevant.\n"
        "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question. Just reply with 'yes' or 'no'."
    )
    chain = prompt | llm | StrOutputParser()
    
    relevant_docs = []
    web_search_needed = False
    
    for d in documents:
        score = chain.invoke({"question": question, "document": d.page_content}).strip().lower()
        if "yes" in score:
            relevant_docs.append(d)
        else:
            web_search_needed = True
            
    # If no docs are relevant, force web search
    if not relevant_docs:
        web_search_needed = True
        
    return {"documents": relevant_docs, "web_search_needed": web_search_needed}

def web_search(state: GraphState):
    """Web search based on the question."""
    question = state["question"]
    documents = state["documents"]
    
    try:
        results = DDGS().text(question, max_results=2)
        web_results = "\n".join([r['body'] for r in results])
    except Exception as e:
        web_results = f"Web search failed: {e}"
        
    from langchain_core.documents import Document
    web_doc = Document(page_content=web_results)
    documents.append(web_doc)
    
    return {"documents": documents}

def generate(state: GraphState):
    """Generate answer."""
    question = state["question"]
    documents = state["documents"]
    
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

# 3. Define Conditional Edges
def decide_to_generate(state: GraphState):
    """Determine whether to generate an answer or fallback to web search."""
    web_search_needed = state.get("web_search_needed", False)
    if web_search_needed:
        return "web_search"
    else:
        return "generate"

def build_crag_chain():
    """Builds the Corrective RAG state graph."""
    workflow = StateGraph(GraphState)
    
    # Add Nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)
    
    # Build Graph
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "web_search": "web_search",
            "generate": "generate",
        }
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)
    
    app = workflow.compile()
    return app
