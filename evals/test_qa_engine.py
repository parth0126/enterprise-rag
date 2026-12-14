
import json

import pytest

from src.qa_engine import QAEngine, REFUSAL


def make_chunk(
    doc_id="hr_travel_policy",
    chunk_id="hr_travel_policy:1",
    text="The daily meal limit is $75 per traveller.",
    role="employee",
):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "doc_id": doc_id,
            "title": "Travel and Expense Policy",
            "classification": "internal",
            "allowed_roles": "employee,finance_manager,executive",
            f"allow_{role}": True,
        },
        "dense_rank": 1,
        "bm25_rank": 1,
        "rrf_score": 0.03,
    }


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, role, top_k):
        return self.results[:top_k]


def make_engine(tmp_path, monkeypatch, results):
    monkeypatch.setattr(
        "src.qa_engine.TRACE_DIR",
        tmp_path / "traces",
    )

    engine = QAEngine(
        retriever=FakeRetriever(results),
    )

    return engine


def test_grounded_answer_has_valid_citation(tmp_path, monkeypatch):
    chunk = make_chunk()

    engine = make_engine(tmp_path, monkeypatch, [chunk])

    engine._generate_answer = lambda prompt: (
        "The daily meal limit is $75 per traveller [1]."
    )

    result = engine.ask(
        "What is the daily meal limit?",
        "employee",
    )

    assert result["grounded"] is True
    assert result["citations"]
    assert result["citations"][0]["doc_id"] == "hr_travel_policy"
    assert result["citations"][0]["chunk_id"] == "hr_travel_policy:1"


def test_no_retrieved_context_returns_refusal(tmp_path, monkeypatch):
    engine = make_engine(tmp_path, monkeypatch, [])

    def should_not_generate(prompt):
        raise AssertionError("LLM must not run without context")

    engine._generate_answer = should_not_generate

    result = engine.ask(
        "What was the company's Q3 revenue?",
        "intern",
    )

    assert result["answer"] == REFUSAL
    assert result["grounded"] is False
    assert result["citations"] == []


def test_unauthorized_chunk_never_reaches_model(tmp_path, monkeypatch):
    # Finance document is not authorized for an intern.
    restricted_chunk = {
        "chunk_id": "finance_q3_financial_summary:1",
        "text": "Q3 revenue was $2.4 million.",
        "metadata": {
            "doc_id": "finance_q3_financial_summary",
            "title": "Q3 Financial Summary",
            "classification": "confidential",
            "allowed_roles": "finance_manager,executive",
            "allow_finance_manager": True,
            "allow_executive": True,
            "allow_intern": False,
        },
    }

    engine = make_engine(
        tmp_path,
        monkeypatch,
        [restricted_chunk],
    )

    def should_not_generate(prompt):
        assert "$2.4 million" not in prompt
        raise AssertionError("Unauthorized context reached the model")

    engine._generate_answer = should_not_generate

    result = engine.ask(
        "What was the company's Q3 revenue?",
        "intern",
    )

    assert result["answer"] == REFUSAL
    assert result["citations"] == []
    assert result["grounded"] is False


def test_invalid_citation_is_rejected(tmp_path, monkeypatch):
    engine = make_engine(
        tmp_path,
        monkeypatch,
        [make_chunk()],
    )

    engine._generate_answer = lambda prompt: (
        "The meal limit is $75 [9]."
    )

    result = engine.ask(
        "What is the meal limit?",
        "employee",
    )

    assert result["answer"] == REFUSAL
    assert result["citations"] == []
    assert result["grounded"] is False


def test_trace_is_written_and_trace_ids_are_unique(
    tmp_path,
    monkeypatch,
):
    engine = make_engine(
        tmp_path,
        monkeypatch,
        [make_chunk()],
    )

    engine._generate_answer = lambda prompt: (
        "The daily meal limit is $75 [1]."
    )

    first = engine.ask("What is the meal limit?", "employee")
    second = engine.ask("What is the meal limit?", "employee")

    assert first["trace_id"] != second["trace_id"]

    trace_file = tmp_path / "traces" / "qa_traces.jsonl"

    assert trace_file.exists()

    lines = trace_file.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2

    first_trace = json.loads(lines[0])

    assert first_trace["trace_id"] == first["trace_id"]
    assert first_trace["user_role"] == "employee"
    assert first_trace["access_filters"] == {
        "allow_employee": True
    }
    assert "prompt" in first_trace
    assert "latency_ms" in first_trace
