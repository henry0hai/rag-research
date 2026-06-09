# Local RAG Architectures with LangChain & LangGraph

A demonstration repository showcasing 8 different Retrieval-Augmented Generation (RAG) architectures built entirely using the LangChain ecosystem and run locally via Ollama.

## Setup & Installation

This project is managed by `uv`.

1. Copy `.env.sample` to `.env`. (If using external models, add API keys).
2. Run `make install` to install dependencies.
3. Run `uv run scripts/generate_mock_data.py` to seed mock documents, structured data, and images.

You can run individual demos via:

```bash
make run-demo script=examples/naive_rag_demo.py
```

---

## RAG Architectures Glossary

This repository implements 8 distinct RAG paradigms. Below is a detailed breakdown of how each works and when to use them.

### Core LangChain Implementations

#### 1. Naive RAG

The most standard and fundamental implementation of RAG.

- **How it works**: A user query is converted into a vector embedding. The system performs a similarity search against a vector database (Chroma) to retrieve the top-K most similar text chunks. These chunks are stuffed into a prompt context and passed to the LLM to generate an answer.
- **Best for**: Simple knowledge retrieval over clean, unstructured text.

```mermaid
flowchart LR
    Q[User Query] --> E[Embedding Model]
    E --> V[(Vector DB)]
    V --> R[Retrieved Context]
    Q --> L[LLM]
    R --> L
    L --> A[Final Answer]
```

#### 2. Hybrid RAG

Combines dense and sparse retrieval methods for better recall.

- **How it works**: Uses LangChain's `EnsembleRetriever` to merge results from a semantic Vector Store (Chroma) and a keyword-based Sparse Index (BM25). The results are re-ranked (e.g., via Reciprocal Rank Fusion) so that documents must match both semantically and lexically.
- **Best for**: Technical documentation or datasets where exact keyword matching (like acronyms or IDs) is just as important as semantic meaning.

```mermaid
flowchart LR
    Q[User Query] --> D[Dense Embeddings]
    Q --> S[Sparse BM25]
    D --> V[(Vector DB)]
    S --> K[(Keyword Index)]
    V --> F[Reciprocal Rank Fusion]
    K --> F
    F --> L[LLM]
    Q --> L
    L --> A[Final Answer]
```

#### 3. HyDE (Hypothetical Document Embeddings)

An approach that addresses the semantic gap between short user queries and long document chunks.

- **How it works**: Instead of embedding the user's short query directly, the system first asks the LLM to write a _hypothetical_ (and possibly factually incorrect) answer to the query. The system then embeds this generated paragraph and uses it to search the vector store.
- **Best for**: Highly abstracted queries where the user doesn't know the exact terminology used in the documents.

```mermaid
flowchart LR
    Q[User Query] --> L1[LLM: Generate Hypothetical Answer]
    L1 --> E[Embedding Model]
    E --> V[(Vector DB)]
    V --> R[Retrieved Context]
    Q --> L2[LLM: Final Answer]
    R --> L2
    L2 --> A[Final Answer]
```

---

### Advanced Routing & Graph

#### 4. Corrective RAG (CRAG)

Adds a quality-control layer to ensure the LLM doesn't hallucinate based on bad retrieval.

- **How it works**: Implemented using LangGraph as a `StateGraph`. After retrieving documents, an LLM "Grader" node evaluates if the documents actually contain the answer to the query. If they fail the grade, the system routes to a `Web Search` node to pull external, real-time facts before generating the final answer.
- **Best for**: Systems that require high accuracy and need to dynamically fallback to the internet when local knowledge is insufficient.

```mermaid
flowchart TD
    Q[User Query] --> V[(Vector DB)]
    V --> R[Retrieved Context]
    R --> G{Grader Node}
    G -- "Relevant" --> L[LLM Generator]
    G -- "Irrelevant" --> W[Web Search]
    W --> L
    Q --> L
    L --> A[Final Answer]
```

#### 5. Adaptive RAG

Classifies query complexity upfront to save compute and time.

- **How it works**: A LangGraph conditional entry point uses the LLM to classify the query into three buckets: `direct_llm` (for simple chat), `vector_search` (for domain knowledge), and `web_search` (for recent news). The query is then routed to only the necessary node.
- **Best for**: Production environments serving a wide variety of user requests where latency and cost (token usage) need to be optimized.

```mermaid
flowchart TD
    Q[User Query] --> R{Router}
    R -- "Simple" --> L[Direct LLM]
    R -- "Domain Info" --> V[(Vector DB)]
    R -- "Recent News" --> W[Web Search]
    V --> G[LLM Generator]
    W --> G
    L --> A[Final Answer]
    G --> A
```

#### 6. Graph RAG

Uses a knowledge graph instead of vector distance to retrieve context.

- **How it works**: Extracts entities and relationships into a `NetworkX` graph (e.g., `LangGraph -> enables -> stateful apps`). When queried, it traverses the graph edges to pull explicitly connected facts and feeds them to the LLM.
- **Best for**: Highly relational data (e.g., organizational charts, complex legal cases) where multi-hop reasoning between entities is required.

```mermaid
flowchart LR
    Q[User Query] --> E[Entity Extractor]
    E --> G((Knowledge Graph))
    G --> F[Connected Facts]
    F --> L[LLM]
    Q --> L
    L --> A[Final Answer]
```

---

### Complex Modalities & Agents

#### 7. Multimodal RAG

Handles diverse data types including images.

- **How it works**: Uses a `MultiVectorRetriever` that stores text summaries of images in a vector database, while keeping the raw images in a separate byte store. During retrieval, it searches the text summaries, but returns the raw base64 image to a Vision-capable LLM (like `llava`) for the final answer generation.
- **Best for**: Datasets containing charts, graphs, diagrams, or visual evidence.

```mermaid
flowchart LR
    I[Raw Image] --> L1[Vision LLM: Text Summary]
    L1 --> V[(Vector DB)]
    Q[User Query] --> V
    V --> I2[Base64 Raw Image]
    I2 --> L2[Vision LLM]
    Q --> L2
    L2 --> A[Final Answer]
```

#### 8. Agentic RAG

The most autonomous and complex architecture.

- **How it works**: Uses LangGraph's ReAct agent pattern. The LLM is provided with a suite of tools (e.g., Vector Search, Web Search, Calculator). The LLM acts autonomously in a loop: reasoning about the question, deciding which tools to call, analyzing the tool outputs, and deciding if it has enough information to formulate a final answer.
- **Best for**: Multi-hop questions that require combining local knowledge, external data, and computation (e.g., "Find our company revenue in the database, compare it to Apple's latest revenue on the web, and calculate the difference.").

```mermaid
flowchart TD
    Q[User Query] --> A[ReAct Agent]
    A <--> T1[(Vector DB Tool)]
    A <--> T2[Web Search Tool]
    A <--> T3[Calculator Tool]
    A --> O[Final Answer]
```

---

## Evaluation

Run `make test` to execute the LLM-as-a-Judge evaluation suite, which automatically tests the factual accuracy of all architectures.

[Evaluation code and prompts are available here.](evaluation_report.md)

## RAG Benchmark Results

| Architecture | Accuracy (%) | Pass | Fail | Error |
| ------------ | ------------ | ---- | ---- | ----- |
| Naive RAG    | 87.0%        | 87   | 13   | 0     |
| Hybrid RAG   | 100.0%       | 100  | 0    | 0     |
| HyDE         | 97.0%        | 97   | 3    | 0     |
| CRAG         | 92.0%        | 92   | 8    | 0     |
| Adaptive RAG | 93.0%        | 93   | 7    | 0     |
| Agentic RAG  | 82.0%        | 82   | 18   | 0     |

[Detailed benchmark results are available here.](benchmark_results.md)
