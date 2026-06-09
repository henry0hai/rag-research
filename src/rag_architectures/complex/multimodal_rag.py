import base64
import uuid
from pathlib import Path
from typing import Any, List

from langchain_core.stores import InMemoryByteStore
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.retrievers import BaseRetriever

from rag_architectures.base.setup import get_vision_llm, get_vector_store

def encode_image(image_path):
    """Getting the base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

class CustomMultiVectorRetriever(BaseRetriever):
    vectorstore: Any
    byte_store: Any
    id_key: str = "doc_id"
    
    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Any]:
        sub_docs = self.vectorstore.similarity_search(query, k=2)
        ids = [d.metadata.get(self.id_key) for d in sub_docs if d.metadata.get(self.id_key)]
        docs = []
        for doc_id in ids:
            raw_val = self.byte_store.mget([doc_id])[0]
            if raw_val is not None:
                docs.append(raw_val)
        return docs

def build_multimodal_rag_chain():
    """Builds a Multimodal RAG chain using CustomMultiVectorRetriever and Llava."""
    vision_llm = get_vision_llm()
    
    # 1. Setup VectorStore and DocStore
    vector_store = get_vector_store(collection_name="multimodal_rag")
    docstore = InMemoryByteStore()
    
    retriever = CustomMultiVectorRetriever(
        vectorstore=vector_store,
        byte_store=docstore,
        id_key="doc_id"
    )
    
    # 2. Ingest an image with a summary
    image_path = Path("data/dummy_image.png")
    if image_path.exists():
        base64_image = encode_image(image_path)
        doc_id = str(uuid.uuid4())
        
        summary_text = "This is a 1x1 transparent dummy image used as a placeholder."
        summary_doc = Document(page_content=summary_text, metadata={"doc_id": doc_id})
        
        retriever.vectorstore.add_documents([summary_doc])
        retriever.byte_store.mset([(doc_id, base64_image.encode('utf-8'))])
    
    # 3. Build the generation step
    def generate_answer(input_dict):
        question = input_dict["question"]
        docs = input_dict["context"]
        
        content = [{"type": "text", "text": f"Question: {question}\n\nContext:"}]
        
        for d in docs:
            if isinstance(d, bytes):
                img_b64 = d.decode('utf-8')
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_b64}"}
                })
            else:
                content.append({"type": "text", "text": getattr(d, "page_content", str(d))})
                
        message = HumanMessage(content=content)
        response = vision_llm.invoke([message])
        return response.content
        
    from langchain_core.runnables import RunnableLambda
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | RunnableLambda(generate_answer)
    )
    
    return rag_chain
