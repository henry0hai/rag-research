# RAG Architectures: Performance & Trade-off Report

While our test suite (`make test`) guarantees that all 8 architectures are structurally sound and factually capable, selecting the right RAG architecture for a production environment comes down to balancing **Speed (Latency)**, **Token Usage (Cost)**, and **Accuracy (Performance)**.

Here is a detailed breakdown of the trade-offs for each implemented technique.

---

## 1. Naive RAG

The baseline standard. It embeds the query, searches the vector store, and generates an answer.

- **Accuracy**: **Baseline** (Struggles with abstract queries or keyword-heavy searches).
- **Speed**: **Very Fast** (Only 1 embedding call + 1 LLM generation).
- **Token Usage**: **Low** (Only consumes tokens for the retrieved context and final answer).
- **Verdict**: Use this when you need absolute maximum speed and lowest cost on clean, straightforward datasets.

## 2. Hybrid RAG

Combines Semantic (Vector) and Lexical (Keyword/BM25) search.

- **Accuracy**: **High** (Significantly better than Naive RAG on technical docs, IDs, and acronyms).
- **Speed**: **Fast** (BM25 search adds negligible latency over Naive RAG).
- **Token Usage**: **Low** (Same as Naive RAG; the context size passed to the LLM remains the same).
- **Verdict**: The best "bang for your buck" upgrade over Naive RAG. Almost no penalty to speed or cost, but a major boost to retrieval accuracy.

## 3. HyDE (Hypothetical Document Embeddings)

Generates a "fake" hypothetical answer to search the vector database instead of the raw query.

- **Accuracy**: **High** (Excellent for short, vague, or highly abstract user queries).
- **Speed**: **Slow** (Requires _two_ sequential LLM generation steps).
- **Token Usage**: **High** (You pay for the LLM to generate the hypothetical document, plus the final answer).
- **Verdict**: Use only when user queries are notoriously short or mismatched from the underlying document terminology.

## 4. Corrective RAG (CRAG)

Grades the retrieved documents. If they are irrelevant, it executes a web search.

- **Accuracy**: **Very High** (Acts as a strong guardrail against hallucinations).
- **Speed**: **Variable** (Fast if local documents are relevant; Slow if it has to wait for a Web Search API).
- **Token Usage**: **Medium** (Requires an extra LLM call just to output a "yes/no" grade).
- **Verdict**: Essential for systems where factual hallucinations are unacceptable and internet-fallback is required.

## 5. Adaptive RAG

Routes the query upfront based on complexity (Direct LLM vs. Vector Search vs. Web Search).

- **Accuracy**: **High** (Ensures the query goes to the most capable retrieval mechanism).
- **Speed**: **Optimized** (Can be _Very Fast_ if it routes to Direct LLM, skipping retrieval entirely).
- **Token Usage**: **Optimized** (Saves massive amounts of tokens by not injecting retrieved context for simple conversational queries).
- **Verdict**: The best architecture for production chatbots that handle a mix of casual conversation and deep domain questions.

## 6. Graph RAG

Retrieves data by traversing relationships (Entity A -> loves -> Entity B) rather than vector embeddings.

- **Accuracy**: **High** (Unbeatable for multi-hop reasoning and explicitly relational data).
- **Speed**: **Fast** (Graph traversal is deterministic and fast).
- **Token Usage**: **Low to Medium** (Depends on how many graph edges are extracted into the context).
- **Verdict**: Mandatory for organizational charts, legal case connections, or heavily structured relationship data.

## 7. Multimodal RAG

Passes both text and raw images to a Vision LLM (`llava`).

- **Accuracy**: **Niche** (Enables visual QA that text-only models literally cannot do).
- **Speed**: **Very Slow** (Vision models take significantly longer to parse and encode image tensors).
- **Token Usage**: **Very High** (Images are split into hundreds or thousands of tokens).
- **Verdict**: Only use when the dataset explicitly relies on charts, diagrams, or photographs.

## 8. Agentic RAG

An autonomous ReAct loop where the LLM decides which tools to use and when to stop.

- **Accuracy**: **Maximum** (The LLM can double-check its own work, search multiple times, and perform math).
- **Speed**: **Very Slow** (Can loop 3-5 times before returning an answer to the user).
- **Token Usage**: **Maximum** (The LLM context grows massively with every tool call and observation loop).
- **Verdict**: The ultimate architecture for complex research tasks, but too slow and expensive for standard customer-facing Q&A.

---

### Summary Matrix

| Architecture   | Speed        | Token Usage (Cost) | Accuracy / Capability        | Best For                      |
| -------------- | ------------ | ------------------ | ---------------------------- | ----------------------------- |
| **Naive**      | 🟢 Very Fast | 🟢 Low             | 🟡 Baseline                  | Simple text                   |
| **Hybrid**     | 🟢 Fast      | 🟢 Low             | 🟢 High                      | Technical docs, keywords      |
| **HyDE**       | 🔴 Slow      | 🔴 High            | 🟢 High (Abstract queries)   | Abstract queries              |
| **CRAG**       | 🟡 Variable  | 🟡 Medium          | 🟢 Very High                 | Preventing hallucinations     |
| **Adaptive**   | 🟢 Optimized | 🟢 Optimized       | 🟢 High                      | Mixed casual and deep queries |
| **Graph**      | 🟢 Fast      | 🟢 Low             | 🟢 High (Relational queries) | Relational data, org charts   |
| **Multimodal** | 🔴 Very Slow | 🔴 Very High       | 🟣 Unique (Visuals)          | Images, charts                |
| **Agentic**    | 🔴 Very Slow | 🔴 Maximum         | 🌟 Maximum                   | Multi-hop complex research    |
