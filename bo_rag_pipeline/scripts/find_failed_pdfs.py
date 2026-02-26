from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF


def find_pdfs(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*.pdf") if p.is_file()])


def map_output_path(input_root: Path, output_root: Path, pdf_path: Path) -> Path:
    rel = pdf_path.relative_to(input_root)
    return (output_root / rel).with_suffix(".pages.jsonl")


def count_pdf_pages(pdf_path: Path) -> int:
    doc = fitz.open(pdf_path)
    n = doc.page_count
    doc.close()
    return n


def count_jsonl_lines(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def validate_jsonl(path: Path, max_bad: int = 3) -> Tuple[bool, int]:
    """
    Returns (ok, bad_lines_count). Stops early if too many bad lines.
    """
    bad = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except Exception:
                bad += 1
                if bad >= max_bad:
                    return False, bad
    return True, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path, help="raw_pdfs/fr root")
    ap.add_argument("--output-dir", required=True, type=Path, help="ocr_pages/fr root")
    ap.add_argument("--write-list", type=Path, default=None, help="write failed PDF paths to this file")
    args = ap.parse_args()

    input_dir: Path = args.input_dir.resolve()
    output_dir: Path = args.output_dir.resolve()

    pdfs = find_pdfs(input_dir)
    if not pdfs:
        print(f"No PDFs under {input_dir}")
        return

    failed: List[Dict] = []

    for pdf in pdfs:
        out = map_output_path(input_dir, output_dir, pdf)
        tmp = out.with_suffix(out.suffix + ".tmp")

        # Case 1: unfinished tmp exists
        if tmp.exists() and not out.exists():
            failed.append({
                "pdf": str(pdf),
                "reason": "TMP_EXISTS_UNFINISHED",
                "tmp": str(tmp),
            })
            continue

        # Case 2: missing output
        if not out.exists():
            failed.append({
                "pdf": str(pdf),
                "reason": "MISSING_OUTPUT",
                "expected_output": str(out),
            })
            continue

        # Case 3: output exists but page count mismatch (partial)
        try:
            pdf_pages = count_pdf_pages(pdf)
        except Exception as e:
            failed.append({
                "pdf": str(pdf),
                "reason": "PDF_OPEN_ERROR",
                "error": str(e),
            })
            continue

        try:
            out_lines = count_jsonl_lines(out)
        except Exception as e:
            failed.append({
                "pdf": str(pdf),
                "reason": "OUTPUT_READ_ERROR",
                "output": str(out),
                "error": str(e),
            })
            continue

        if out_lines != pdf_pages:
            failed.append({
                "pdf": str(pdf),
                "reason": "PAGE_COUNT_MISMATCH",
                "pdf_pages": pdf_pages,
                "jsonl_lines": out_lines,
                "output": str(out),
            })
            continue

        # Case 4: JSONL is corrupted
        ok, bad = validate_jsonl(out)
        if not ok:
            failed.append({
                "pdf": str(pdf),
                "reason": "JSONL_PARSE_ERROR",
                "bad_lines": bad,
                "output": str(out),
            })
            continue

    print(f"Total PDFs checked: {len(pdfs)}")
    print(f"Failed PDFs: {len(failed)}")

    # Print a short summary
    by_reason = {}
    for item in failed:
        by_reason[item["reason"]] = by_reason.get(item["reason"], 0) + 1
    if by_reason:
        print("Reasons:")
        for k, v in sorted(by_reason.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {k}: {v}")

    # Save list if requested
    if args.write_list:
        args.write_list.parent.mkdir(parents=True, exist_ok=True)
        with args.write_list.open("w", encoding="utf-8") as f:
            for item in failed:
                f.write(item["pdf"] + "\n")
        print(f"Wrote failed list to: {args.write_list}")

    # Also print the first few failures for inspection
    for item in failed[:10]:
        print("\n---")
        for k, v in item.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()