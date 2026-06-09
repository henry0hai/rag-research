from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from rag_architectures.base.setup import get_llm, get_vector_store

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_hyde_rag_chain():
    """Builds a HyDE (Hypothetical Document Embeddings) RAG chain."""
    llm = get_llm()
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    
    # 1. Hypothetical Document Generation
    hyde_prompt = PromptTemplate.from_template(
        "Please write a short, hypothetical document that could answer the following question. "
        "Do not include the question itself, just the hypothetical answer.\n\n"
        "Question: {question}\n"
        "Hypothetical Document:"
    )
    
    hypothetical_doc_chain = (
        hyde_prompt 
        | llm 
        | StrOutputParser()
    )
    
    # 2. Retrieval using the Hypothetical Document
    # We pass the generated document to the retriever
    retrieval_chain = (
        hypothetical_doc_chain
        | retriever
        | format_docs
    )
    
    # 3. Final Answer Generation
    final_prompt = PromptTemplate.from_template(
        "Use the following pieces of context to answer the question at the end. "
        "If you don't know the answer, just say that you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )
    
    rag_chain = (
        {
            "context": retrieval_chain,
            "question": RunnablePassthrough()
        }
        | final_prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain
