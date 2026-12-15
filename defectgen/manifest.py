"""manifest.jsonl of a task: one line per finished plan item (PRD 7.4). No model imports, so
export and the web service can read it without loading runner."""

import json
import os
import threading
from pathlib import Path


def read_manifest(job_dir):
    """{item name: record}. Each finished item has one line."""
    path = Path(job_dir) / "manifest.jsonl"
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["id"]] = record
    return records


def write_manifest(job_dir, records):
    """Replace manifest.jsonl with these records, atomically (the platform rebuilds it from the
    results committed to its database, so it never holds an item twice)."""
    path = Path(job_dir) / "manifest.jsonl"
    temporary = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")   # one per writer
    temporary.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                         encoding="utf-8")
    temporary.replace(path)


def append_manifest(job_dir, record):
    with (Path(job_dir) / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
