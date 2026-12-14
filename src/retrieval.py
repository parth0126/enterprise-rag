
from pathlib import Path
from typing import Any

import chromadb

from config import (
    STORAGE_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    TOP_K,
)
from src.embeddings import LocalEmbedder
from src.permissions import (
    validate_role,
    build_role_filter,
    is_authorized,
)


class DenseRetriever:
    def __init__(
        self,
        storage_dir: Path = STORAGE_DIR,
        collection_name: str = CHROMA_COLLECTION,
        model_name: str = EMBEDDING_MODEL,
    ):
        # Connect to the existing persistent ChromaDB database.
        self.client = chromadb.PersistentClient(
            path=str(storage_dir)
        )

        self.collection = self.client.get_collection(
            name=collection_name
        )

        # Reuse the same embedding model used during ingestion.
        self.embedder = LocalEmbedder(model_name)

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

        # Validate role before performing retrieval.
        role = validate_role(role)

        # Convert the query into an embedding.
        query_embedding = self.embedder.encode(
            [query.strip()]
        )[0]

        # Enforce permissions inside ChromaDB.
        role_filter = build_role_filter(role)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=role_filter,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results["ids"][0]

        authorized_results = []

        # Defense-in-depth: independently validate each result.
        for chunk_id, document, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            if not is_authorized(metadata, role):
                continue

            authorized_results.append({
                "chunk_id": chunk_id,
                "text": document,
                "metadata": metadata,
                "distance": float(distance),
            })

        return authorized_results
