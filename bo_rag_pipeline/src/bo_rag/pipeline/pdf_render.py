from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
import hashlib

import fitz  # PyMuPDF
import numpy as np


@dataclass
class PDFPage:
    doc_id: str
    page_index: int
    page_count: int
    embedded_text: str
    image_bgr: np.ndarray
    width: int
    height: int


def _doc_id_from_path(p: Path) -> str:
    h = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:16]
    return f"{p.stem}_{h}"


def iter_pdf_pages(pdf_path: Path, dpi: int = 300) -> Iterator[PDFPage]:
    doc = fitz.open(pdf_path)
    doc_id = _doc_id_from_path(pdf_path)
    page_count = doc.page_count

    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for i in range(page_count):
        page = doc.load_page(i)

        embedded = page.get_text("text") or ""

        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        # pix.n is usually 3 (RGB)
        if pix.n == 3:
            rgb = img
        else:
            rgb = img[:, :, :3]

        # convert RGB -> BGR (opencv expects BGR)
        bgr = rgb[:, :, ::-1].copy()

        yield PDFPage(
            doc_id=doc_id,
            page_index=i,
            page_count=page_count,
            embedded_text=embedded,
            image_bgr=bgr,
            width=pix.width,
            height=pix.height,
        )

    doc.close()