from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from rag_architectures.base.setup import get_llm, get_vector_store

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_naive_rag_chain():
    """Builds a standard Naive RAG chain using LCEL."""
    # 1. Setup VectorStore Retriever
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    
    # 2. Setup LLM
    llm = get_llm()
    
    # 3. Setup Prompt
    prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}
Answer:"""
    prompt = PromptTemplate.from_template(prompt_template)
    
    # 4. Build LCEL Chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain
