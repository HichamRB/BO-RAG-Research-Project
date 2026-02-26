from __future__ import annotations

import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import fitz  # PyMuPDF


def find_pdfs(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*.pdf") if p.is_file()])


def map_output_path(input_root: Path, output_root: Path, pdf_path: Path) -> Path:
    rel = pdf_path.relative_to(input_root)
    return (output_root / rel).with_suffix(".pages.jsonl")


def count_pdf_pages(pdf_path: Path) -> Tuple[Optional[int], Optional[str]]:
    try:
        doc = fitz.open(pdf_path)
        n = doc.page_count
        doc.close()
        return n, None
    except Exception as e:
        return None, str(e)


def count_jsonl_lines(path: Path) -> Tuple[Optional[int], Optional[str]]:
    try:
        n = 0
        with path.open("r", encoding="utf-8") as f:
            for _ in f:
                n += 1
        return n, None
    except Exception as e:
        return None, str(e)


def validate_jsonl(path: Path, max_bad: int = 3) -> Tuple[bool, int, Optional[str]]:
    bad = 0
    try:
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
                        return False, bad, "Too many JSON parse errors"
        return True, bad, None
    except Exception as e:
        return False, bad, str(e)


def guess_year_from_path(pdf_path: Path) -> Optional[str]:
    for part in pdf_path.parts:
        if part.isdigit() and len(part) == 4:
            return part
    return None


def safe_int(x) -> int:
    try:
        return int(x)
    except Exception:
        return 0


def compute_metrics_from_jsonl(path: Path) -> Dict[str, object]:
    """
    Reads per-page records and computes summary metrics.
    Assumes JSONL per page.
    """
    embedded_pages = 0
    ocr_pages = 0
    unknown_pages = 0

    total_blocks = 0
    total_text_len = 0

    ocr_text_len_sum = 0
    ocr_pages_count_for_text = 0

    min_text_len = None
    max_text_len = None

    pages_seen = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pages_seen += 1

            src = rec.get("source", "")
            if src == "embedded_text":
                embedded_pages += 1
            elif src == "deepseek_ocr2_vllm":
                ocr_pages += 1
            else:
                unknown_pages += 1

            blocks = rec.get("blocks") or []
            total_blocks += len(blocks)

            # text length:
            # - embedded_text: rec["text"]
            # - ocr: join block texts as approximation (better than ocr_raw)
            if src == "embedded_text":
                text = rec.get("text", "") or ""
                tlen = len(text)
            else:
                # OCR: sum of blocks text lengths
                tlen = 0
                for b in blocks:
                    tlen += len((b.get("text") or ""))

            total_text_len += tlen

            if min_text_len is None or tlen < min_text_len:
                min_text_len = tlen
            if max_text_len is None or tlen > max_text_len:
                max_text_len = tlen

            if src == "deepseek_ocr2_vllm":
                ocr_text_len_sum += tlen
                ocr_pages_count_for_text += 1

    if pages_seen == 0:
        return {
            "pages_seen": 0,
            "embedded_pages": 0,
            "ocr_pages": 0,
            "unknown_pages": 0,
            "pct_embedded": "",
            "pct_ocr": "",
            "avg_blocks_per_page": "",
            "avg_text_len_per_page": "",
            "avg_ocr_text_len_per_ocr_page": "",
            "min_text_len_page": "",
            "max_text_len_page": "",
        }

    pct_embedded = (embedded_pages / pages_seen) * 100.0
    pct_ocr = (ocr_pages / pages_seen) * 100.0
    avg_blocks = total_blocks / pages_seen
    avg_text_len = total_text_len / pages_seen

    avg_ocr_text_len = ""
    if ocr_pages_count_for_text > 0:
        avg_ocr_text_len = ocr_text_len_sum / ocr_pages_count_for_text

    return {
        "pages_seen": pages_seen,
        "embedded_pages": embedded_pages,
        "ocr_pages": ocr_pages,
        "unknown_pages": unknown_pages,
        "pct_embedded": round(pct_embedded, 2),
        "pct_ocr": round(pct_ocr, 2),
        "avg_blocks_per_page": round(avg_blocks, 3),
        "avg_text_len_per_page": round(avg_text_len, 1),
        "avg_ocr_text_len_per_ocr_page": round(avg_ocr_text_len, 1) if avg_ocr_text_len != "" else "",
        "min_text_len_page": min_text_len if min_text_len is not None else "",
        "max_text_len_page": max_text_len if max_text_len is not None else "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path, help="raw_pdfs/fr root")
    ap.add_argument("--output-dir", required=True, type=Path, help="ocr_pages/fr root")
    ap.add_argument("--csv-out", required=True, type=Path, help="output csv path")
    ap.add_argument("--worst-n", type=int, default=20, help="how many worst PDFs to output")
    args = ap.parse_args()

    input_dir: Path = args.input_dir.resolve()
    output_dir: Path = args.output_dir.resolve()
    csv_out: Path = args.csv_out.resolve()
    worst_n: int = args.worst_n

    pdfs = find_pdfs(input_dir)
    if not pdfs:
        print(f"No PDFs under {input_dir}")
        return

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    worst_out = csv_out.with_name(csv_out.stem + "_worst_pdfs.csv")

    fieldnames = [
        "year",
        "pdf_path",
        "pdf_pages",
        "output_jsonl_path",
        "tmp_exists",
        "output_exists",
        "jsonl_lines",
        "page_count_match",
        "jsonl_valid",
        "bad_json_lines",
        "status",
        "reason",
        # Extended metrics
        "embedded_pages",
        "ocr_pages",
        "unknown_pages",
        "pct_embedded",
        "pct_ocr",
        "avg_blocks_per_page",
        "avg_text_len_per_page",
        "avg_ocr_text_len_per_ocr_page",
        "min_text_len_page",
        "max_text_len_page",
    ]

    rows: List[Dict] = []

    for pdf in pdfs:
        out = map_output_path(input_dir, output_dir, pdf)
        tmp = out.with_suffix(out.suffix + ".tmp")

        year = guess_year_from_path(pdf)
        tmp_exists = tmp.exists()
        output_exists = out.exists()

        pdf_pages, pdf_err = count_pdf_pages(pdf)
        jsonl_lines, out_err = (None, None)

        jsonl_valid = ""
        bad_lines = ""
        page_count_match = ""
        reason = ""
        status = ""

        metrics: Dict[str, object] = {
            "embedded_pages": "",
            "ocr_pages": "",
            "unknown_pages": "",
            "pct_embedded": "",
            "pct_ocr": "",
            "avg_blocks_per_page": "",
            "avg_text_len_per_page": "",
            "avg_ocr_text_len_per_ocr_page": "",
            "min_text_len_page": "",
            "max_text_len_page": "",
        }

        if pdf_err is not None:
            status = "FAIL"
            reason = f"PDF_OPEN_ERROR: {pdf_err}"

        elif tmp_exists and not output_exists:
            status = "FAIL"
            reason = "TMP_EXISTS_UNFINISHED"

        elif not output_exists:
            status = "FAIL"
            reason = "MISSING_OUTPUT"

        else:
            jsonl_lines, out_err = count_jsonl_lines(out)
            if out_err is not None:
                status = "FAIL"
                reason = f"OUTPUT_READ_ERROR: {out_err}"
            else:
                page_count_match = (pdf_pages == jsonl_lines)
                if not page_count_match:
                    status = "FAIL"
                    reason = "PAGE_COUNT_MISMATCH"
                else:
                    ok, bad, v_err = validate_jsonl(out)
                    jsonl_valid = ok
                    bad_lines = bad
                    if not ok:
                        status = "FAIL"
                        reason = f"JSONL_PARSE_ERROR: {v_err}"
                    else:
                        status = "OK"
                        reason = ""
                        # compute metrics only if OK
                        try:
                            metrics = compute_metrics_from_jsonl(out)
                        except Exception as e:
                            # Metrics failure should not mark OCR as failed
                            metrics = {**metrics, "metrics_error": str(e)}

        row = {
            "year": year or "",
            "pdf_path": str(pdf),
            "pdf_pages": pdf_pages if pdf_pages is not None else "",
            "output_jsonl_path": str(out),
            "tmp_exists": tmp_exists,
            "output_exists": output_exists,
            "jsonl_lines": jsonl_lines if jsonl_lines is not None else "",
            "page_count_match": page_count_match if page_count_match != "" else "",
            "jsonl_valid": jsonl_valid if jsonl_valid != "" else "",
            "bad_json_lines": bad_lines if bad_lines != "" else "",
            "status": status,
            "reason": reason,
        }

        # merge metrics
        for k in [
            "embedded_pages", "ocr_pages", "unknown_pages",
            "pct_embedded", "pct_ocr",
            "avg_blocks_per_page", "avg_text_len_per_page",
            "avg_ocr_text_len_per_ocr_page",
            "min_text_len_page", "max_text_len_page"
        ]:
            row[k] = metrics.get(k, "")

        rows.append(row)

    # Write main CSV
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Build "worst PDFs" list
    # Priority:
    # 1) FAIL first
    # 2) then lowest avg_text_len_per_page (often indicates empty OCR)
    # 3) then lowest avg_blocks_per_page
    def score(r: Dict) -> Tuple[int, float, float]:
        is_fail = 0 if r["status"] == "FAIL" else 1  # FAIL comes first (0)
        avg_text = float(r["avg_text_len_per_page"]) if str(r["avg_text_len_per_page"]).strip() != "" else 0.0
        avg_blocks = float(r["avg_blocks_per_page"]) if str(r["avg_blocks_per_page"]).strip() != "" else 0.0
        # For sorting: fail first, then ascending text, then ascending blocks
        return (is_fail, avg_text, avg_blocks)

    worst_sorted = sorted(rows, key=score)[:worst_n]

    with worst_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(worst_sorted)

    # Print summary
    total = len(rows)
    ok_count = sum(1 for r in rows if r["status"] == "OK")
    fail_count = total - ok_count

    by_reason: Dict[str, int] = {}
    for r in rows:
        if r["status"] == "FAIL":
            key = r["reason"] or "UNKNOWN"
            by_reason[key] = by_reason.get(key, 0) + 1

    print(f"Total PDFs: {total}")
    print(f"OK: {ok_count}")
    print(f"FAIL: {fail_count}")
    print(f"CSV written to: {csv_out}")
    print(f"Worst PDFs written to: {worst_out}")

    if by_reason:
        print("Failure reasons:")
        for k, v in sorted(by_reason.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()