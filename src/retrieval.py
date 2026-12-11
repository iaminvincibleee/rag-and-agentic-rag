"""Local extractive RAG baseline and bounded agentic retrieval strategy."""

from dataclasses import dataclass
from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Passage:
    source: str
    text: str


class LocalRetriever:
    def __init__(self, passages: list[Passage]):
        if not passages:
            raise ValueError("Knowledge base is empty")
        self.passages = passages
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([passage.text for passage in passages])

    @classmethod
    def from_directory(cls, directory: Path) -> "LocalRetriever":
        passages = [
            Passage(path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob("*.md"))
        ]
        return cls(passages)

    def search(self, query: str, top_k: int) -> list[tuple[Passage, float]]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [(self.passages[index], float(score)) for index, score in ranked[:top_k] if score > 0]


def load_config(environment: str) -> dict:
    path = ROOT / "config" / "environments" / f"{environment}.yaml"
    with path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def answer_query(query: str, mode: str = "rag", environment: str = "dev") -> dict[str, object]:
    if not query.strip():
        raise ValueError("Query must not be empty")
    if mode not in {"rag", "agentic"}:
        raise ValueError("mode must be 'rag' or 'agentic'")

    config = load_config(environment)
    retriever = LocalRetriever.from_directory(ROOT / "data" / "kb")
    results = retriever.search(query, config["top_k"])
    steps = ["retrieve"]

    if mode == "agentic" and (not results or results[0][1] < config["min_relevance"]):
        if config["max_retrieval_steps"] > 1:
            expanded_query = f"{query} retrieval evidence grounding"
            expanded_results = retriever.search(expanded_query, config["top_k"])
            steps.append("expand_query_and_retrieve")
            by_source = {passage.source: (passage, score) for passage, score in results}
            for passage, score in expanded_results:
                current = by_source.get(passage.source)
                if current is None or score > current[1]:
                    by_source[passage.source] = (passage, score)
            results = sorted(by_source.values(), key=lambda item: item[1], reverse=True)[:config["top_k"]]

    if not results or results[0][1] < config["min_relevance"]:
        return {"mode": mode, "answer": "I could not find supporting evidence in the local knowledge base.", "sources": [], "steps": steps}

    selected = results[:config["top_k"]]
    return {
        "mode": mode,
        "answer": " ".join(passage.text.strip() for passage, _ in selected),
        "sources": [{"id": passage.source, "score": round(score, 4)} for passage, score in selected],
        "steps": steps,
    }
