from pathlib import Path
import os
from dotenv import load_dotenv

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(DEFAULT_PROJECT_ROOT / ".env")
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", DEFAULT_PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage" / "chroma_db"
TRACE_DIR = PROJECT_ROOT / "traces"
MANIFEST_PATH = DATA_DIR / "access_rules.json"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "company_docs")
TOP_K = int(os.getenv("TOP_K", "5"))

# Roles are deliberately explicit. Unknown roles receive no documents.
KNOWN_ROLES = {"intern", "employee", "finance_manager", "executive"}
