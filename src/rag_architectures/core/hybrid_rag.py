from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

from rag_architectures.base.setup import get_llm, get_vector_store, load_text_documents

def combine_documents(docs_dict):
    """Combines documents from multiple retrievers using simple deduplication."""
    dense_docs = docs_dict.get("dense", [])
    sparse_docs = docs_dict.get("sparse", [])
    
    # Deduplicate by content
    seen = set()
    combined = []
    
    # Interleave to pseudo-RRF
    max_len = max(len(dense_docs), len(sparse_docs))
    for i in range(max_len):
        if i < len(dense_docs):
            content = dense_docs[i].page_content
            if content not in seen:
                seen.add(content)
                combined.append(content)
        if i < len(sparse_docs):
            content = sparse_docs[i].page_content
            if content not in seen:
                seen.add(content)
                combined.append(content)
                
    return "\n\n".join(combined)

def build_hybrid_rag_chain():
    """Builds a Hybrid RAG chain using BM25 and Chroma via LCEL."""
    # 1. Setup Dense Retriever (Chroma)
    vector_store = get_vector_store()
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    
    # 2. Setup Sparse Retriever (BM25)
    docs = load_text_documents()
    sparse_retriever = BM25Retriever.from_documents(docs)
    sparse_retriever.k = 2
    
    # 3. Setup LLM
    llm = get_llm()
    
    # 4. Setup Prompt
    prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}
Answer:"""
    prompt = PromptTemplate.from_template(prompt_template)
    
    # 5. Build LCEL Chain
    # We run both retrievers in parallel, combine their docs, and pass to the prompt
    retriever_chain = (
        RunnableParallel({
            "dense": dense_retriever,
            "sparse": sparse_retriever
        })
        | combine_documents
    )
    
    rag_chain = (
        {"context": retriever_chain, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain
