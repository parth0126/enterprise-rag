from pathlib import Path
import json
from src.chunking import structure_aware_chunks
from src.rag_pipeline import _access_metadata

def test_heading_path_is_attached():
    text = "# Travel Policy\n\n## Meals\n\nDaily meal cap is $75.\n\n## Hotels\n\nUse approved hotels."
    meta = {"doc_id":"hr_travel","title":"Travel","department":"hr",
            "classification":"internal","allowed_roles":["employee"],"file_type":"md"}
    chunks = structure_aware_chunks(text, meta, "travel.md", max_chars=500)
    assert chunks
    assert any("Travel Policy > Meals" in c.heading_path for c in chunks)

def test_missing_access_defaults_to_deny(tmp_path):
    path = tmp_path / "unknown.md"
    result = _access_metadata("unknown", {}, path, tmp_path)
    assert result["allowed_roles"] == []
    assert result["classification"] == "restricted"

def test_manifest_has_30_docs():
    manifest = json.loads(Path("data/access_rules.json").read_text(encoding="utf-8"))
    assert len(manifest) == 30
    assert all(isinstance(v.get("allowed_roles"), list) for v in manifest.values())


def test_chunk_metadata_has_role_filter_booleans():
    text = "# Section\n\nPolicy text."
    meta = {"doc_id":"finance_x", "title":"Finance", "department":"finance",
            "classification":"confidential", "allowed_roles":["finance_manager"], "file_type":"md"}
    chunk = structure_aware_chunks(text, meta, "finance/x.md")[0]
    stored = chunk.to_metadata()
    assert stored["allow_finance_manager"] is True
    assert stored["allow_intern"] is False
