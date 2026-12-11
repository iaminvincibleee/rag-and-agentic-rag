# RAG & Agentic RAG

A portfolio exploring retrieval-augmented generation, from a transparent baseline to agentic retrieval workflows. The emphasis is on grounding, retrieval quality, and evaluation—not just fluent answers.

## Project showcase

- **Baseline RAG** — ingest and chunk a small public corpus, retrieve relevant passages, and generate answers with source references.
- **Retrieval experiments** — compare chunking, metadata filters, embedding models, and reranking using a fixed question set.
- **Agentic RAG** — let an agent choose among bounded retrieval actions (for example, search, refine, or stop) and compare it with baseline RAG.
- **Evaluation** — inspect answer correctness, faithfulness, retrieval relevance, latency, and cost; retain examples of failures.

## Responsible use

Use sources you have permission to process. Cite retrieved evidence, acknowledge when evidence is insufficient, and protect sensitive content in indexes and logs. An agent should not be allowed to access arbitrary files or take consequential actions without explicit approval.
