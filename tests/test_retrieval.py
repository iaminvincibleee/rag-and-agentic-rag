import pytest

from src.retrieval import answer_query


def test_rag_returns_supporting_sources():
    result = answer_query("How does RAG ground generated answers?", mode="rag")
    assert result["sources"]
    assert "retrieves relevant external evidence" in result["answer"]


def test_agentic_mode_stays_within_retrieval_budget():
    result = answer_query("How can retrieval and evidence be grounded?", mode="agentic")
    assert result["steps"][0] == "retrieve"
    assert len(result["steps"]) <= 2


def test_empty_query_is_rejected():
    with pytest.raises(ValueError, match="Query must not be empty"):
        answer_query("   ")
