import networkx as nx
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_architectures.base.setup import get_llm

def build_graph_rag_chain():
    """Builds a Graph RAG system using NetworkX."""
    # 1. Initialize Graph
    graph = NetworkxEntityGraph()
    
    # 2. Add knowledge triples
    triples = [
        ("LangChain", "is", "a framework for building LLM applications"),
        ("LangGraph", "is a library built on top of", "LangChain"),
        ("LangGraph", "enables", "stateful, multi-actor applications"),
        ("RAG", "improves", "Large Language Models"),
        ("RAG", "stands for", "Retrieval-Augmented Generation"),
        ("Chroma", "is", "a vector database used for RAG")
    ]
    for subject, relation, obj in triples:
        graph.add_node(subject)
        graph.add_node(obj)
        graph._graph.add_edge(subject, obj, relation=relation)
        
    # 3. Simple Graph Retrieval Function
    def retrieve_graph_context(query: str) -> str:
        # A simple keyword matcher to find entities
        entities_in_query = [node for node in graph._graph.nodes if str(node).lower() in query.lower()]
        
        if not entities_in_query:
            return "No relevant entities found in the graph."
            
        context_parts = []
        for entity in entities_in_query:
            # get_entity_knowledge returns a string of all facts about the entity
            knowledge = graph.get_entity_knowledge(entity)
            if knowledge:
                context_parts.extend(knowledge)
                
        return "\n".join(context_parts)
    
    # 4. Setup LCEL Generation
    llm = get_llm()
    prompt = PromptTemplate.from_template(
        "Use the following graph relations to answer the question at the end.\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )
    
    chain = prompt | llm | StrOutputParser()
    
    # Wrap in a callable that handles the full flow
    def run_graph_rag(question: str):
        context = retrieve_graph_context(question)
        return chain.invoke({"context": context, "question": question})
        
    return run_graph_rag
