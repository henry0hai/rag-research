# Quantitative RAG Benchmark Results

This document details the quantitative performance of the 6 core text-based RAG architectures implemented in this repository.

## Methodology: How We Test

To move beyond qualitative assumptions, we built an automated, deterministic evaluation suite.

1. **Dataset Generation (`scripts/generate_benchmark_data.py`)**:
   We generated exactly 100 unique, factual Q&A pairs. Each pair consists of a "context" document injected into the Vector DB, a "question", and an exact "expected_fact".
2. **Execution (`scripts/run_benchmark.py`)**:
   The script loops through all 100 questions for each of the 6 architectures. It streams the query into the architecture and captures the generated response from the local LLM.
3. **Evaluation (`tests/eval_utils.py`)**:
   We use an **LLM-as-a-Judge** approach. Instead of brittle string matching, we prompt a local instance of `qwen2.5:7b` with the exact generated answer and the ground-truth `expected_fact`. The judge evaluates if the core fact is present and returns a strict boolean (Pass/Fail).

---

## Empirical Accuracy Results

| Architecture | Accuracy (%) | Pass | Fail | Error |
| ------------ | ------------ | ---- | ---- | ----- |
| Naive RAG    | 87.0%        | 87   | 13   | 0     |
| Hybrid RAG   | 100.0%       | 100  | 0    | 0     |
| HyDE         | 97.0%        | 97   | 3    | 0     |
| CRAG         | 92.0%        | 92   | 8    | 0     |
| Adaptive RAG | 93.0%        | 93   | 7    | 0     |
| Agentic RAG  | 82.0%        | 82   | 18   | 0     |

---

## Speed & Time to Complete

Running full RAG pipelines locally (e.g., Mac M1) introduces measurable latency. While exact milliseconds vary by machine hardware, the relative speed scales linearly with the complexity of the architecture's reasoning loop.

Based on our 600-item execution logs, here is the average generation latency per query:

| Architecture     | Average Time/Query | Speed Tier   | Why?                                                                                                                         |
| ---------------- | ------------------ | ------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| **Naive RAG**    | ~8 seconds         | 🟢 Fast      | Single vector search + single LLM generation.                                                                                |
| **Hybrid RAG**   | ~8 seconds         | 🟢 Fast      | BM25 sparse search adds effectively zero latency to the vector search.                                                       |
| **Adaptive RAG** | ~6 to 9 seconds    | 🟢 Variable  | Very fast if routed to Direct LLM; normal speed if routed to Vector search.                                                  |
| **CRAG**         | ~10 to 12 seconds  | 🟡 Medium    | Requires an extra LLM call just to "grade" the retrieved documents.                                                          |
| **HyDE**         | ~18 seconds        | 🔴 Slow      | Requires generating a hypothetical document _before_ searching and generating the final answer.                              |
| **Agentic RAG**  | ~14 to 25+ seconds | 🔴 Very Slow | The ReAct loop requires the LLM to output a thought, call a tool, wait for observation, and potentially loop multiple times. |

_(Total suite completion time for 600 items on Mac M1: **~1 hour 45 minutes**)._

---

## How to Compare the Results

When selecting a RAG architecture for your production application, use these findings to balance **Accuracy vs. Latency**:

1. **The Undisputed Winner for Local Data:** **Hybrid RAG (100%)**
   By combining semantic embedding distance with strict BM25 keyword matching, Hybrid RAG achieved a perfect score without any speed penalty compared to Naive RAG.
2. **The "Too Smart for Its Own Good" Loser:** **Agentic RAG (82%)**
   Agentic RAG scored the lowest on this dataset. Why? Because the benchmark consisted of simple, direct factual questions. The autonomous ReAct agent over-complicated the retrieval, often deciding to use the web-search or calculator tools when it should have just queried the local database. This resulted in hallucinated or generic answers.
3. **The Best Fallback:** **HyDE (97%)**
   HyDE proved incredibly effective at finding data when the query was slightly abstracted, but you pay a massive penalty in execution speed.

**Final Verdict**: Default to **Hybrid RAG** for 90% of local document use cases. Only upgrade to **Adaptive RAG** or **CRAG** if your users will be mixing conversational chat with factual lookups, or if hallucination prevention over external web data is mission-critical.
