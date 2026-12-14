from src.rag_pipeline import ingest

if __name__ == "__main__":
    result = ingest(reset=True)
    print(result)
