
import re
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from config import STORAGE_DIR, CHROMA_COLLECTION, TOP_K
from src.permissions import validate_role, is_authorized


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase alphanumeric tokens.
    """
    if not isinstance(text, str):
        return []

    return re.findall(r"\b[a-z0-9]+\b", text.lower())


class BM25Retriever:
    """
    Keyword-based retrieval using BM25Okapi.

    Loads document chunks and metadata from ChromaDB.
    Only authorized documents are included in each search.
    """

    def __init__(
        self,
        storage_dir: Path = STORAGE_DIR,
        collection_name: str = CHROMA_COLLECTION,
    ):
        self.client = chromadb.PersistentClient(
            path=str(storage_dir)
        )

        self.collection = self.client.get_collection(
            name=collection_name
        )

        # Load all ingested chunks and metadata.
        stored_data = self.collection.get(
            include=["documents", "metadatas"]
        )

        self.documents = stored_data["documents"] or []
        self.metadatas = stored_data["metadatas"] or []
        self.ids = stored_data["ids"]

        # Tokenize documents once during initialization.
        self.tokenized_documents = [
            tokenize(document)
            for document in self.documents
        ]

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

        # Validate the user's role.
        role = validate_role(role)

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        # Apply authorization before BM25 scoring.
        authorized_indices = [
            index
            for index, metadata in enumerate(self.metadatas)
            if is_authorized(metadata, role)
        ]

        if not authorized_indices:
            return []

        # Construct a role-specific corpus.
        authorized_corpus = [
            self.tokenized_documents[index]
            for index in authorized_indices
        ]

        # Build BM25 index for authorized documents only.
        bm25 = BM25Okapi(authorized_corpus)

        scores = bm25.get_scores(query_tokens)

        # Rank documents by BM25 score.
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results = []

        for ranked_index in ranked_indices:
            score = float(scores[ranked_index])

            # Skip documents without matching terms.
            if score <= 0:
                continue

            original_index = authorized_indices[ranked_index]
            metadata = self.metadatas[original_index]

            # Additional permission validation.
            if not is_authorized(metadata, role):
                continue

            results.append({
                "chunk_id": self.ids[original_index],
                "text": self.documents[original_index],
                "metadata": metadata,
                "score": score,
            })

            if len(results) >= top_k:
                break

        return results
