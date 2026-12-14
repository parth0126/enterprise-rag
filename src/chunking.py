from dataclasses import dataclass, asdict
import re
from typing import Any

@dataclass
class Chunk:
    doc_id: str
    title: str
    chunk_id: str
    text: str
    heading_path: str
    department: str
    classification: str
    allowed_roles: list[str]
    file_type: str
    source_path: str
    chunk_index: int

    def to_metadata(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("text")
        d["allowed_roles"] = ",".join(self.allowed_roles)
        # Boolean fields allow exact, server-side Chroma metadata filters per role.
        for role in ("intern", "employee", "finance_manager", "executive"):
            d[f"allow_{role}"] = role in self.allowed_roles
        return d

def _split_blocks(text: str) -> list[str]:
    # Blank-line boundaries preserve paragraphs and most Markdown tables.
    blocks, current = [], []
    for line in text.splitlines():
        if not line.strip() and current:
            blocks.append("\n".join(current).strip())
            current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]

def _heading_update(line: str, headings: list[str]) -> None:
    m = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
    if not m:
        return
    level, title = len(m.group(1)), m.group(2).strip()
    while len(headings) >= level:
        headings.pop()
    headings.append(title)

def structure_aware_chunks(text: str, metadata: dict, source_path: str,
                           max_chars: int = 1200) -> list[Chunk]:
    blocks = _split_blocks(text)
    output, current, headings = [], [], []
    current_len = 0
    index = 0

    def flush():
        nonlocal current, current_len, index
        if not current:
            return
        body = "\n\n".join(current).strip()
        if body:
            doc_id = metadata["doc_id"]
            output.append(Chunk(
                doc_id=doc_id, title=metadata.get("title", doc_id),
                chunk_id=f"{doc_id}:{index}", text=body,
                heading_path=" > ".join(headings) or "Document",
                department=metadata.get("department", "unknown"),
                classification=metadata.get("classification", "restricted"),
                allowed_roles=metadata.get("allowed_roles", []),
                file_type=metadata.get("file_type", "unknown"),
                source_path=source_path, chunk_index=index
            ))
            index += 1
        current, current_len = [], 0

    for block in blocks:
        first_line = block.splitlines()[0] if block.splitlines() else ""
        if re.match(r"^#{1,6}\s+", first_line):
            # Flush before changing the heading path so a chunk never mixes section labels.
            if current:
                flush()
            _heading_update(first_line, headings)

        # Keep a table together, and do not split paragraphs across chunks.
        if current and current_len + len(block) > max_chars:
            flush()
        if len(block) > max_chars:
            # Oversized prose is split only as a fallback; tables remain intact.
            if block.lstrip().startswith("|"):
                current.append(block)
                current_len += len(block)
                flush()
            else:
                words = block.split()
                part = []
                part_len = 0
                for word in words:
                    if part and part_len + len(word) + 1 > max_chars:
                        current.append(" ".join(part))
                        flush()
                        part, part_len = [], 0
                    part.append(word)
                    part_len += len(word) + 1
                if part:
                    current.append(" ".join(part))
                    current_len += part_len
        else:
            current.append(block)
            current_len += len(block)
    flush()
    return output
