
from typing import Any

from config import TOP_K
from src.retrieval import DenseRetriever
from src.bm25_retriever import BM25Retriever
from src.permissions import validate_role, is_authorized


class HybridRetriever:
    """
    Combines dense and BM25 retrieval using
    Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        dense_retriever=None,
        bm25_retriever=None,
        rrf_k: int = 60,
    ):
        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")

        self.dense = dense_retriever or DenseRetriever()
        self.bm25 = bm25_retriever or BM25Retriever()
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        role: str,
        top_k: int = TOP_K,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        role = validate_role(role)

        # Retrieve authorized results independently.
        dense_results = self.dense.search(
            query=query,
            role=role,
            top_k=top_k,
        )

        bm25_results = self.bm25.search(
            query=query,
            role=role,
            top_k=top_k,
        )

        fused = {}

        # Add dense retrieval ranking contributions.
        for rank, result in enumerate(dense_results, start=1):
            chunk_id = result["chunk_id"]

            if not is_authorized(result["metadata"], role):
                continue

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                }

            fused[chunk_id]["rrf_score"] += (
                1.0 / (self.rrf_k + rank)
            )
            fused[chunk_id]["dense_rank"] = rank

        # Add BM25 retrieval ranking contributions.
        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result["chunk_id"]

            if not is_authorized(result["metadata"], role):
                continue

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                }

            fused[chunk_id]["rrf_score"] += (
                1.0 / (self.rrf_k + rank)
            )
            fused[chunk_id]["bm25_rank"] = rank

        # Highest RRF score first.
        ranked_results = sorted(
            fused.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        return ranked_results[:top_k]
