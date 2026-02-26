from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm

from bo_rag.pipeline.writer import (
    init_tmp_writer,
    append_page_jsonl,
    finalize_tmp_writer,
    get_written_pages_count,
    remove_if_exists,
)
from bo_rag.pipeline.pdf_render import iter_pdf_pages
from bo_rag.pipeline.vllm_client import VLLMOCRClient
from bo_rag.pipeline.deepseek_parser import parse_deepseek_ocr2
from bo_rag.pipeline.preprocess import preprocess_for_ocr


@dataclass
class JobConfig:
    vllm_url: str
    model: str
    dpi: int
    force: bool


def find_pdfs(root: Path) -> list[Path]:
    return sorted([p for p in root.rglob("*.pdf") if p.is_file()])


def map_output_path(input_root: Path, output_root: Path, pdf_path: Path) -> Path:
    rel = pdf_path.relative_to(input_root)
    return (output_root / rel).with_suffix(".pages.jsonl")


def ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _process_one_pdf(args: Tuple[Path, Path, JobConfig]) -> Tuple[Path, bool, Optional[str]]:
    pdf_path, out_path, cfg = args

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    try:
        ensure_parent(out_path)

        # FORCE: delete final + tmp and restart
        if cfg.force:
            remove_if_exists(out_path)
            remove_if_exists(tmp_path)

        # If final exists and not force => skip
        if out_path.exists() and not cfg.force:
            return pdf_path, True, "SKIP_EXISTS"

        # Create tmp writer if needed
        init_tmp_writer(tmp_path)

        # Resume: count how many pages already written in tmp
        already_written = get_written_pages_count(tmp_path)

        client = VLLMOCRClient(base_url=cfg.vllm_url, model=cfg.model)

        for page in iter_pdf_pages(pdf_path, dpi=cfg.dpi):
            # Resume inside this PDF
            if page.page_index < already_written:
                continue

            embedded = page.embedded_text.strip() if page.embedded_text else ""
            use_embedded = len(embedded) >= 200  # threshold; can adjust later

            if use_embedded:
                rec = {
                    "doc_id": page.doc_id,
                    "pdf_path": str(pdf_path),
                    "page_index": page.page_index,
                    "page_count": page.page_count,
                    "source": "embedded_text",
                    "text": embedded,
                    "blocks": [],
                    "reading_order": [],
                    "render": {"dpi": cfg.dpi, "width": page.width, "height": page.height},
                }
                append_page_jsonl(tmp_path, rec)
                continue

            img = preprocess_for_ocr(page.image_bgr)
            ocr_raw = client.ocr_image_bgr(img)

            blocks = parse_deepseek_ocr2(ocr_raw)
            order = (
                sorted(range(len(blocks)), key=lambda i: (blocks[i]["bbox"][1], blocks[i]["bbox"][0]))
                if blocks else []
            )

            rec = {
                "doc_id": page.doc_id,
                "pdf_path": str(pdf_path),
                "page_index": page.page_index,
                "page_count": page.page_count,
                "source": "deepseek_ocr2_vllm",
                "ocr_raw": ocr_raw,
                "blocks": blocks,
                "reading_order": order,
                "render": {"dpi": cfg.dpi, "width": page.width, "height": page.height},
            }
            append_page_jsonl(tmp_path, rec)

        # Done successfully: rename tmp -> final atomically
        finalize_tmp_writer(tmp_path, out_path)
        return pdf_path, True, None

    except Exception as e:
        # Keep tmp for resume/debug. Do NOT delete it.
        return pdf_path, False, f"{e}\n{traceback.format_exc()}"


def run_ocr_over_tree(
    input_root: Path,
    output_root: Path,
    vllm_url: str,
    model: str,
    dpi: int,
    workers: int,
    force: bool,
) -> None:
    pdfs = find_pdfs(input_root)
    if not pdfs:
        print(f"No PDFs found under {input_root}")
        return

    cfg = JobConfig(vllm_url=vllm_url, model=model, dpi=dpi, force=force)

    jobs = []
    for pdf in pdfs:
        out = map_output_path(input_root, output_root, pdf)
        jobs.append((pdf, out, cfg))

    errors = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_one_pdf, j) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="OCR PDFs"):
            pdf_path, ok, err = fut.result()
            if not ok:
                errors.append((pdf_path, err))

    if errors:
        print("\nSome PDFs failed:")
        for p, msg in errors[:20]:
            print(f"- {p}\n{msg}\n")
        print(f"Total failures: {len(errors)}")