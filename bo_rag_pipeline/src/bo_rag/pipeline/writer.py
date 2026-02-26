from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def remove_if_exists(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        # best-effort
        pass


def init_tmp_writer(tmp_path: Path) -> None:
    """
    Ensure tmp file exists (for streaming writes).
    If it already exists, we keep it to allow resume.
    """
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    if not tmp_path.exists():
        tmp_path.touch()


def append_page_jsonl(tmp_path: Path, page_record: Dict[str, Any]) -> None:
    """
    Append one page record to JSONL tmp file.
    """
    with tmp_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(page_record, ensure_ascii=False) + "\n")


def get_written_pages_count(tmp_path: Path) -> int:
    """
    Counts how many JSONL lines are already written.
    Used to resume inside a PDF safely.
    """
    if not tmp_path.exists():
        return 0
    count = 0
    with tmp_path.open("r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def finalize_tmp_writer(tmp_path: Path, out_path: Path) -> None:
    """
    Atomically finalize: rename tmp -> final output.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    tmp_path.replace(out_path)