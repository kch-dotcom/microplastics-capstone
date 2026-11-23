"""Verify current result pointers and finish Markdown table formatting."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(r"E:\Microplastics-capstone")
sys.path.insert(0, str(ROOT))
from dataset_protocol import file_hash, write_json

revision = ROOT / "deduplication_revision"
acceptance = json.loads((revision / "acceptance.json").read_text(encoding="utf-8"))
assert acceptance["passed"] and acceptance["accepted_training_runs"] == 345
for stage in acceptance["stages"]:
    run = Path(stage["accepted_run"])
    pointer = json.loads((run.parent.parent / "latest_run.json").read_text(encoding="utf-8"))
    assert Path(pointer["directory"]) == run
    assert pointer["data_identity_sha256"] == acceptance["data_identity_sha256"]
target = revision / "MIGRATION_ZH.md"
text = target.read_text(encoding="utf-8")
text = re.sub(r"(?m)^(\|[^\n]+\|)\n\n(?=\|)", r"\1\n", text)
assert not re.search(r"(?m)^\|[^\n]+\|\n\n\|", text)
links = re.findall(r"\]\(([^)]+)\)", text)
assert all((target.parent / link).exists() for link in links)
target.write_text(text, encoding="utf-8")
write_json(revision / "publication_acceptance.json", {
    "passed": True, "current_stage_pointers_checked": len(acceptance["stages"]),
    "chinese_report_links_checked": len(links), "markdown_table_verified": True,
    "report_sha256": file_hash(target), "locked_training_artifacts_modified": False,
})
print("Publication accepted: 6 current pointers and Chinese report verified.")
