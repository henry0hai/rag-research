import os
import warnings
warnings.simplefilter("ignore", ResourceWarning)
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

load_dotenv()

def get_embeddings():
    """Initialize and return HuggingFace embeddings."""
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_llm(model_name="llama3:8b-instruct-q4_0", temperature=0):
    """Initialize and return the default Ollama LLM."""
    return ChatOllama(model=model_name, temperature=temperature)

def get_vision_llm(model_name="llava", temperature=0):
    """Initialize and return the Vision Ollama LLM."""
    return ChatOllama(model=model_name, temperature=temperature)

def get_agent_llm(model_name="qwen2.5:7b", temperature=0):
    """Initialize and return the Agent Ollama LLM."""
    return ChatOllama(model=model_name, temperature=temperature)

def load_text_documents(directory_path="data"):
    """Load all text documents from the given directory."""
    loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader)
    return loader.load()

def get_vector_store(collection_name="rag_research", persist_directory="./chroma_db"):
    """Initialize Chroma vector store."""
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory
    )

if __name__ == "__main__":
    docs = load_text_documents()
    print(f"Loaded {len(docs)} documents.")
    
    vector_store = get_vector_store()
    if docs:
        vector_store.add_documents(docs)
        print("Documents added to VectorStore.")
