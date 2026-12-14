from pathlib import Path
from typing import Any
import json
import re

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

def _load_pdf(path: Path) -> str:
    import fitz
    parts = []
    with fitz.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                parts.append(f"\n\n<!-- Page {page_no} -->\n\n{text}")
    return "\n".join(parts)

def _load_docx(path: Path) -> str:
    from docx import Document
    doc = Document(path)
    parts = []
    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name or "").lower()
        if "heading" in style:
            level_match = re.search(r"(\d+)", style)
            level = int(level_match.group(1)) if level_match else 1
            parts.append(f'{"#" * min(level, 6)} {text}')
        else:
            parts.append(text)
    for table in doc.tables:
        rows = []
        for row in table.rows:
            rows.append([cell.text.replace("\n", " ").strip() for cell in row.cells])
        if rows:
            parts.append("\n" + _rows_to_markdown(rows))
    return "\n\n".join(parts)

def _rows_to_markdown(rows: list[list[str]]) -> str:
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header = rows[0]
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * width) + " |"]
    out.extend("| " + " | ".join(r) + " |" for r in rows[1:])
    return "\n".join(out)

def load_document(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported document type: {suffix}")
    if suffix == ".pdf":
        text = _load_pdf(path)
    elif suffix == ".docx":
        text = _load_docx(path)
    else:
        text = path.read_text(encoding="utf-8")
    return {"path": path, "text": text, "file_type": suffix[1:]}

def load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))

def discover_documents(data_dir: Path) -> list[Path]:
    return sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED
        and p.name.lower() != "readme.md"
    )
