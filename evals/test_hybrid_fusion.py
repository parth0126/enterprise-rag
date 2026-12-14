
import pytest

from src.hybrid_search import HybridRetriever


def metadata():
    return {
        "doc_id": "test_document",
        "classification": "internal",
        "allowed_roles": "employee",
        "allow_employee": True,
        "allow_intern": False,
        "allow_finance_manager": False,
        "allow_executive": False,
    }


def result(chunk_id):
    return {
        "chunk_id": chunk_id,
        "text": f"Content of {chunk_id}",
        "metadata": metadata(),
    }


class MockRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, role, top_k):
        return self.results[:top_k]


def test_rrf_combines_both_rankings():
    dense = MockRetriever([
        result("A"),
        result("B"),
    ])

    bm25 = MockRetriever([
        result("B"),
        result("C"),
    ])

    retriever = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        rrf_k=60,
    )

    results = retriever.search(
        query="test query",
        role="employee",
        top_k=3,
    )

    scores = {
        item["chunk_id"]: item["rrf_score"]
        for item in results
    }

    # B appears at rank 2 in dense and rank 1 in BM25.
    expected_b = (1 / 62) + (1 / 61)

    # A appears only at rank 1 in dense.
    expected_a = 1 / 61

    assert scores["B"] == pytest.approx(expected_b)
    assert scores["A"] == pytest.approx(expected_a)

    # B should rank first because it appears in both lists.
    assert results[0]["chunk_id"] == "B"


def test_rrf_preserves_individual_ranks():
    retriever = HybridRetriever(
        dense_retriever=MockRetriever([
            result("A"),
            result("B"),
        ]),
        bm25_retriever=MockRetriever([
            result("B"),
            result("C"),
        ]),
    )

    results = retriever.search(
        "test query",
        "employee",
        top_k=3,
    )

    by_id = {
        item["chunk_id"]: item
        for item in results
    }

    assert by_id["B"]["dense_rank"] == 2
    assert by_id["B"]["bm25_rank"] == 1

    assert by_id["A"]["dense_rank"] == 1
    assert by_id["A"]["bm25_rank"] is None

    assert by_id["C"]["dense_rank"] is None
    assert by_id["C"]["bm25_rank"] == 2


def test_rrf_excludes_unauthorized_results():
    unauthorized = {
        "doc_id": "restricted_document",
        "classification": "restricted",
        "allowed_roles": "executive",
        "allow_employee": False,
        "allow_intern": False,
        "allow_finance_manager": False,
        "allow_executive": True,
    }

    restricted_result = {
        "chunk_id": "SECRET",
        "text": "Confidential information",
        "metadata": unauthorized,
    }

    retriever = HybridRetriever(
        dense_retriever=MockRetriever([
            restricted_result,
            result("PUBLIC"),
        ]),
        bm25_retriever=MockRetriever([
            restricted_result,
        ]),
    )

    results = retriever.search(
        "test query",
        "employee",
        top_k=5,
    )

    returned_ids = [
        item["chunk_id"]
        for item in results
    ]

    assert "SECRET" not in returned_ids
    assert "PUBLIC" in returned_ids


def test_invalid_role_is_rejected():
    retriever = HybridRetriever(
        dense_retriever=MockRetriever([]),
        bm25_retriever=MockRetriever([]),
    )

    with pytest.raises(ValueError):
        retriever.search("test query", "guest")


def test_empty_query_is_rejected():
    retriever = HybridRetriever(
        dense_retriever=MockRetriever([]),
        bm25_retriever=MockRetriever([]),
    )

    with pytest.raises(ValueError):
        retriever.search("", "employee")
