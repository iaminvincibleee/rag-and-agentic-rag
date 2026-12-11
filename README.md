# RAG & Agentic RAG

A fully local, runnable retrieval demo. The baseline uses TF-IDF to retrieve passages from the included mini knowledge base and returns an extractive answer with source IDs. The agentic path can perform one bounded query-expansion/retrieval step when initial relevance is weak. No LLM, vector database, API key, or external corpus download is required.

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.app --query "How does RAG ground an answer?" --mode rag
python -m src.app --query "How does RAG ground an answer?" --mode agentic --environment dev
pytest
```

## Project contents

- `src/retrieval.py` — local TF-IDF index, ranking, and bounded query expansion.
- `data/kb/` — short illustrative source documents.
- `config/environments/` — non-secret retrieval settings for dev/SIT/UAT/prod.
- `tests/` — grounding, abstention, and retrieval-budget checks.
- `Dockerfile` — reproducible CLI container.

This is an educational retrieval baseline, not a production RAG service. It does not generate free-form LLM answers. For a production extension, add a licensed corpus, access controls, index refresh strategy, a model adapter, and retrieval/answer evaluations; keep citations and abstention behavior.
