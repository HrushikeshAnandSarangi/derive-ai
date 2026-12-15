"""JSON I/O helpers and downstream product output formatter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def load_json(path: str | Path) -> Any:
    """Read and parse a JSON file from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    return json.loads(file_path.read_text(encoding="utf-8"))


def save_json(path: str | Path, data: Any) -> Path:
    """Write data to disk as formatted UTF-8 JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return file_path


def build_final_responses(final_answers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Produce cleaned, validated product responses ready for downstream consumption."""
    return [
        {
            "query_id": item["query_id"],
            "question": item["question"],
            "answer": item["answer"],
            "citations": list(item.get("citations", [])),
            "used_fallback": bool(item.get("used_fallback", False)),
        }
        for item in final_answers
    ]
