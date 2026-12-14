from pathlib import Path
import hashlib
from typing import Any
import chromadb

from config import DATA_DIR, STORAGE_DIR, MANIFEST_PATH, EMBEDDING_MODEL, CHROMA_COLLECTION
from src.document_loader import load_document, load_manifest, discover_documents
from src.chunking import structure_aware_chunks
from src.embeddings import LocalEmbedder

def _stable_doc_id(path: Path, data_dir: Path) -> str:
    return path.relative_to(data_dir).with_suffix("").as_posix().replace("/", "_").replace("\\", "_")

def _access_metadata(doc_id: str, manifest: dict, path: Path, data_dir: Path) -> dict[str, Any]:
    # Fail closed: missing or malformed access rules are restricted to nobody.
    rule = manifest.get(doc_id)
    if not isinstance(rule, dict) or not isinstance(rule.get("allowed_roles"), list):
        rule = {
            "title": path.stem.replace("_", " ").title(),
            "department": path.parent.name,
            "classification": "restricted",
            "allowed_roles": []
        }
    return {
        "doc_id": doc_id,
        "title": str(rule.get("title", path.stem)),
        "department": str(rule.get("department", path.parent.name)),
        "classification": str(rule.get("classification", "restricted")),
        "allowed_roles": [str(x) for x in rule.get("allowed_roles", [])],
    }

def ingest(data_dir: Path = DATA_DIR, storage_dir: Path = STORAGE_DIR,
           manifest_path: Path = MANIFEST_PATH, reset: bool = False) -> dict:
    data_dir, storage_dir = Path(data_dir), Path(storage_dir)
    manifest = load_manifest(Path(manifest_path))
    paths = discover_documents(data_dir)
    if not paths:
        raise RuntimeError(f"No supported documents found under {data_dir}")

    all_chunks = []
    for path in paths:
        doc_id = _stable_doc_id(path, data_dir)
        loaded = load_document(path)
        meta = _access_metadata(doc_id, manifest, path, data_dir)
        meta["file_type"] = loaded["file_type"]
        chunks = structure_aware_chunks(
            loaded["text"], meta, str(path.relative_to(data_dir))
        )
        all_chunks.extend(chunks)

    storage_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(storage_dir))
    if reset:
        try:
            client.delete_collection(CHROMA_COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )
    embedder = LocalEmbedder(EMBEDDING_MODEL)

    # Upsert is repeatable: stable chunk IDs prevent duplicate rows.
    batch_size = 64
    for start in range(0, len(all_chunks), batch_size):
        batch = all_chunks[start:start + batch_size]
        ids = [c.chunk_id for c in batch]
        docs = [c.text for c in batch]
        metadatas = [c.to_metadata() for c in batch]
        vectors = embedder.encode(docs)
        collection.upsert(ids=ids, documents=docs, metadatas=metadatas, embeddings=vectors)

    return {
        "documents_found": len(paths),
        "chunks_created": len(all_chunks),
        "collection": CHROMA_COLLECTION,
        "storage_path": str(storage_dir.resolve())
    }

def main():
    result = ingest(reset=True)
    print("INGESTION COMPLETE")
    for k, v in result.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
